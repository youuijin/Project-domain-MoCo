"""Blind sparse-prompt inference followed by common, offline pose scoring."""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from configuration import PROJECT
from ..contrastive_projection_representation_pilot.evaluate import specs
from ..contrastive_projection_representation_pilot.learn import Data
from ..direction_aware_geometric_motion_pilot.deploy import Frozen
from ..direction_aware_geometric_motion_pilot.tracking import evaluate as track_score
from ..scalable_direction_aware_motion_pilot.common import P1, P3, save_arrays
from ..scalable_direction_aware_motion_pilot.evaluate import Observations, stats
from .common import ARMS, OUT, PACKAGE, PILOT4, RATE
from .io import write, save


def metadata(file):
    _,subject,scene,seed,arm=file.stem.split("_",4)
    return dict(subject=subject,scene=scene,seed=seed,arm=arm,observation=file.stem)


def labels(subject,scene):
    archive=P1/f"observed_{scene}.npz" if subject=="04" else PILOT4/f"subject_acq_{subject}_{scene}.npz"
    roi=P1/"brain_roi_moments.npy" if subject=="04" else PILOT4/"subjects"/f"subject_{subject}_roi.npy"
    with np.load(archive) as f:
        return f["midpoint"],f["truth"],np.load(roi)


def score(meta,estimate,*,anchor=0,first=1):
    truth,fine,roi=labels(meta["subject"],meta["scene"])
    ix=np.arange(first,60)
    if isinstance(anchor,tuple):
        a,b=anchor
        seconds=(a+b)/2
        # Evaluate at the center of the actually selected interval on the sampled trajectory.
        from scipy.spatial.transform import Slerp
        sample=(np.arange(len(fine))+.5)/10
        reference=np.eye(4)
        reference[:3,:3]=Slerp(sample,Rotation.from_matrix(fine[:,:3,:3]))([seconds]).as_matrix()[0]
        reference[:3,3]=[np.interp(seconds,sample,fine[:,j,3]) for j in range(3)]
        start=a
        end=b
    else:
        reference=truth[anchor]
        start=anchor
        end=anchor+1
    row,frames=track_score(
        meta["method"],meta["scene"],meta["seed"],meta["track"],estimate,start,reference,ix,truth,fine,roi,{})
    row.update(meta)
    row["tre_le1"]=float(np.mean([r["brain_tre_mm"]<=1 for r in frames]))
    row["ref_start"]=start
    row["ref_end"]=end
    change=fine[start*10:end*10,:3]-reference[:3]
    row["reference_contamination_mm"]=float(np.sqrt(np.einsum("nij,jk,nik->n",change,roi,change).mean()))
    row["first_scored"]=first
    return row,[r|meta for r in frames]


def models():
    yield "B0",PILOT4/"checkpoints"/"inference","expanded_integrated"
    for path in sorted(PACKAGE.glob("B*.pt")):
        yield path.stem,PACKAGE,path.stem


@torch.inference_mode()
def predict(model,archive):
    load_start=perf_counter()
    native="indices" in archive.files
    if native:
        indices,counts,offsets=(archive[k] for k in ("indices","counts","offsets"))
    else:
        grouped=archive["coarse"]
    loading=perf_counter()-load_start
    if not native:
        started=perf_counter()
        vectors=model.encode_pooled(grouped,np.ones(60))
        estimate=model.predict(vectors[:1].expand(59,-1),vectors[1:])[0].cpu().numpy()
        elapsed=perf_counter()-started
        adjacent=model.predict(vectors[:-1],vectors[1:])[0].cpu().numpy()
        return estimate,adjacent,False,loading,elapsed
    reference, estimates, vectors = None,[],[]
    started=perf_counter()
    for i in range(60):
        a,b=offsets[i:i+2]
        vector=model.encode_sparse(indices[a:b],counts[a:b],1.)
        if i:
            estimates.append(model.predict(reference,vector)[0][0].cpu().numpy())
        else:
            reference=vector
        vectors.append(vector)
    torch.cuda.synchronize()
    elapsed=perf_counter()-started
    vectors=torch.cat(vectors)
    adjacent=model.predict(vectors[:-1],vectors[1:])[0].cpu().numpy()
    return np.stack(estimates),adjacent,native,loading,elapsed


def grid_observations():
    with np.load(OUT/"background_profiles.npz") as f:
        random,scatter=f["random"],f["scatter"]
    for seed in (192911,192913):
        with np.load(P3/f"observed_complex_{seed}.npz") as f:
            clean=f["coarse"]
        for r in (0,5,10,20):
            for s in (0,10,20,30):
                mode=f"grid_r{r:02d}_s{s:02d}"
                file=OUT/f"native_04_complex_{seed}_{mode}.npz"
                if file.exists():
                    continue
                rng=np.random.default_rng(np.random.SeedSequence([513882,seed,r,s]))
                background=RATE*(r*random+s*scatter)/(100-r-s)
                save_arrays(file,coarse=clean+rng.poisson(background,size=clean.shape).astype(np.float32))


def prediction_runs(preview=False):
    if not preview:
        grid_observations()
    paths=sorted(OUT.glob("native_*.npz"))
    # The two replicated Pilot 4 realizations remain explicitly grouped.
    for case in sorted(PILOT4.glob("background_complex_*.npz")):
        seed=case.stem.rsplit("_",1)[-1]
        for arm,source in (("combined",case),("true",P3/f"observed_complex_{seed}.npz")):
            dest=OUT/f"native_04_complex_{seed}_{arm}.npz"
            if not dest.exists():
                with np.load(source) as f:
                    save_arrays(dest,coarse=f["coarse"])
            paths.append(dest)
    paths=sorted(set(paths))
    obs=set(paths)
    allowed_roots={PILOT4/"checkpoints"/"inference",PACKAGE}
    touched=set()
    active=[False]
    def watch(event,args):
        if active[0] and event=="open" and isinstance(args[0],str):
            path=Path(args[0]).resolve()
            if PROJECT not in path.parents:
                return
            if path not in obs and path.parent not in allowed_roots:
                raise RuntimeError(f"Unexpected inference input: {path}")
            touched.add(str(path.relative_to(PROJECT)))
    sys.addaudithook(watch)
    results,frames=[],[]
    for name,folder,key in models():
        active[0]=True
        torch.cuda.reset_peak_memory_stats()
        t=perf_counter()
        model=Frozen(folder,key)
        torch.cuda.synchronize()
        init=perf_counter()-t
        active[0]=False
        for file in paths:
            meta=metadata(file)
            broad=name=="B0" or name.startswith(("B3_tuned","B4_tuned","B5_tuned","B4_replay"))
            if preview and (not broad or meta["subject"]!="04" or meta["seed"]!="archived"
                            or meta["arm"] not in ("true","combined") or meta["scene"]!="complex"):
                continue
            if not broad and meta["arm"].startswith("grid_"):
                continue
            if not broad and (meta["subject"]!="04" or meta["scene"]!="complex"):
                continue
            active[0]=True
            torch.cuda.reset_peak_memory_stats()
            with np.load(file) as f:
                pred,adj,native,load_s,run_s=predict(model,f)
            active[0]=False
            meta.update(method=name,track="fixed_first1",input="native" if native else "grouped",
                        loading_s=load_s,inference_s=run_s,complete_s=load_s+run_s,model_init_s=init,
                        peak_torch_mib=torch.cuda.max_memory_allocated()/2**20)
            meta["count_protocol"]="fixed_prompt" if meta["arm"]=="fixedprompt" else "fixed_nominal_true"
            meta["nominal_count_s"]={"150k":150000,"75k":75000}.get(meta["arm"],RATE)
            if meta["scene"]=="stationary":
                product=np.eye(4)
                for step in adj:
                    product=step@product
                gt,_,roi=labels(meta["subject"],meta["scene"])
                delta=(product@gt[0]-gt[-1])[:3]
                meta["stationary_cumulative_drift_mm"]=float(np.sqrt(np.einsum("ij,jk,ik->",delta,roi,delta)))
            row,series=score(meta,pred)
            results.append(row)
            if not meta["arm"].startswith("grid_") and name in ("B0","B3_tuned_184113","B4_tuned_184113","B5_tuned_184113","B4_replay_184113"):
                frames.extend(series)
        print("Prompt inference",name,flush=True)
    if preview:
        write("preliminary_neural.csv",results)
        return
    write("background_generalization.csv",results)
    write("neural_frames.csv",frames)
    save("inference_dependency_audit.json",dict(neural_workspace_reads=sorted(touched),training_cache_in_inference=False,
        gt_activity=False,gt_pose=False,gt_projection=False,gt_background_or_true_event_labels=False,
        reference="first observed second",raw_list_mode_decoding=False))


@torch.inference_mode()
def direction_runs():
    data=Data("cuda:0")
    rates=Observations(data).expected("brainweb04")
    proposals=[r for r in specs(data,"test",4) if r[4]==r[5]==RATE]
    a,b=np.array([(r[0],r[1]) for r in proposals]).T
    truth=data.transforms[b]@np.linalg.inv(data.transforms[a])
    with np.load(OUT/"background_profiles.npz") as f:
        bases=torch.as_tensor(np.stack((f["random"],f["scatter"])),device=data.device)
    out=[]
    for tag,folder,key in models():
        model=Frozen(folder,key)
        conditions=[(name,RATE) for name in ("true","random","scatter","combined","unseen")]
        if tag=="B0" or tag.startswith(("B3_tuned","B4_tuned","B5_tuned","B4_replay")):
            conditions.extend((name,count) for count in (150000,75000) for name in ("true","combined"))
        for name,count in conditions:
            frac=torch.tensor(ARMS[name],device=data.device)
            background=frac@bases*RATE/(1-frac.sum())
            generator=data.rng(505321)
            lat=[]
            for left,right in zip(np.array_split(a,20),np.array_split(b,20),strict=True):
                y=torch.poisson((torch.cat((rates[left],rates[right]))+background)*(count/RATE),generator=generator)
                lat.append(model.encode_pooled(y,torch.ones(len(y),device=data.device)).chunk(2))
            u,v=(torch.cat(z) for z in zip(*lat,strict=True))
            pred,_=model.predict(u,v)
            rows=[(*r[:4],count,count,r[6]) for r in proposals]
            out.extend(dict(method=tag,arm=name)|r for r in stats(u,v,pred,truth,rows,"static_test")
                       if r["kind"] in ("all","rotation","translation"))
    write("direction_sensitivity.csv",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("temporal","direction","conventional","preview"))
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.phase in ("temporal","preview"):
        prediction_runs(preview=args.phase=="preview")
    elif args.phase=="direction":
        direction_runs()
    else:
        conventional_scores()


def conventional_scores():
    rows,detail=[],[]
    for file in sorted((OUT/"estimates").glob("*.npz")):
        with np.load(file,allow_pickle=False) as f:
            import json
            information=json.loads(str(f["metadata"]))
            row,frames=score(information,f["poses"],anchor=tuple(f["anchor"]) if f["anchor"].ndim else int(f["anchor"]),
                             first=int(f["first"]))
            if information["method"].startswith("DL_HMC"):
                row["max_pose_matrix_std"]=float(np.std(f["poses"],axis=0).max())
        rows.append(row)
        detail.extend(frames)
    write("conventional_scores.csv",rows)
    write("conventional_frames.csv",detail)
    write("park_matched_comparison.csv",[r for r in rows if r["method"]=="Park_projected_MI"])
    write("park_original_pipeline.csv",[r for r in rows if r["method"]=="Park_MAC_Summing_Tree"])


if __name__=="__main__":
    main()
