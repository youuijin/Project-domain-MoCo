"""Package frozen inference, run matched tracking, and save observed-only initializers."""
import argparse
import json
import shutil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.evaluate import specs
from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import marker_error, matrix
from ..direction_aware_geometric_motion_pilot import tracking as prior
from ..direction_aware_geometric_motion_pilot.deploy import Frozen
from ..direction_aware_geometric_motion_pilot.evaluate import features, restore
from .common import CKPT, CONFIG, OUT, P1, P3, read, save, write
from .evaluate import Observations, checkpoints

PACKAGE=CKPT/"inference"


def best(rows,labels,subject,split):
    arrangements=[]
    for label in labels:
        eligible=[r for r in rows if r["model"]==label and r["subject"]==subject and r["split"]==split and
                  r["ref_count"]==r["moving_count"]=="300000" and r["kind"]==r["stratum"]=="all" and r["target_roi"]=="six_point_70mm"]
        if eligible:
            values=[float(r["p95_tre"]) for r in eligible]
            arrangements.append((np.median(values),min(eligible,key=lambda r:float(r["p95_tre"]))))
    return min(arrangements,key=lambda x:x[0])[1] if arrangements else None


@torch.inference_mode()
def export(final):
    PACKAGE.mkdir(parents=True,exist_ok=True)
    old=P3/"checkpoints/inference"
    for name in ("direct_reference","direction_reference","geometric","expanded"):
        mapped="pilot3_geometric" if name=="geometric" else f"prior_{name}"
        shutil.copy2(old/f"{name}.pt",PACKAGE/f"{mapped}.pt")
    shutil.copy2(old/"geometry_B0_coarse.npz",PACKAGE/"geometry_B0_coarse.npz")
    paths=checkpoints()
    primary=read("integrated_model_comparison.csv")
    choices={"geometric":best(primary,("A4_fixed","A4_scaled"),"04","validation")}
    if final:
        subjects=read("subject_generalization.csv")
        choices["expanded_integrated"]=best(primary,("A5_fixed","A5_scaled","A6_fixed","A6_scaled"),"04","validation")
        choices["multi_subject"]=best(subjects,("B2","B3"),"06","validation")
        for label in ("res_intermediate","res_fine"):
            choices[label]=best(primary,(label,),"04","validation")
    data=Data("cuda:0")
    picked={key:dict(checkpoint=torch.load(PACKAGE/f"{key}.pt",map_location="cpu",weights_only=True)["source"])
            for key in ("prior_direct_reference","prior_direction_reference","pilot3_geometric","prior_expanded")}
    for label,row in choices.items():
        if not row:
            continue
        path=next(p for p in paths[row["model"]] if p.stem==row["checkpoint"])
        layout=row["layout"]
        observations=Observations(data,layout)
        state,encoder,_=restore(path,observations.geometry,data.device)
        v=[s for s in specs(data,"validation",6) if s[4]==s[5]==300000]
        a,b=features(observations,encoder,v,193900,"brainweb04")
        d=(F.normalize(a)-F.normalize(b)).norm(dim=-1).cpu().numpy()
        stationary=d[[r[3]==0 for r in v]]
        threshold=float(np.quantile(stationary,.95))
        width=float(max(np.quantile(stationary,.75)-np.quantile(stationary,.25),1e-5))
        package_layout="B0_coarse" if layout=="coarse" else layout
        if layout!="coarse":
            shutil.copy2(CKPT/f"geometry_{layout}.npz",PACKAGE/f"geometry_{layout}.npz")
        torch.save(dict(encoder=state["encoder"],head=state["head"],kind=state["kind"],layout=package_layout,
                        source=path.stem,threshold=threshold,width=width),PACKAGE/f"{label}.pt")
        # The limited selective policy uses a fixed validation distance quantile.
        valid_path=OUT/"subjects/subject_06_roi.npy"
        if layout=="coarse" and valid_path.exists() and (OUT/"training_cache/subject_06").exists() and len(list((OUT/"training_cache/subject_06").glob("*.npz")))==24:
            subject06=Observations(data,"coarse","06")
            a06,b06=features(subject06,encoder,v,193910,"brainweb06")
            thresh_refine=float(np.quantile((F.normalize(a06)-F.normalize(b06)).norm(dim=-1).cpu().numpy(),
                                           CONFIG["refinement_selection_quantile"]))
            calibration="BrainWeb 06 validation pairs, distance upper quartile"
        else:
            thresh_refine=float(np.quantile(d,CONFIG["refinement_selection_quantile"]))
            calibration="BrainWeb 04 validation pairs, distance upper quartile"
        picked[label]=dict(checkpoint=path.stem,kind=state["kind"],model_label=row["model"],layout=package_layout,
                           threshold=threshold,width=width,refine_threshold=thresh_refine,
                           selection_subject=row["subject"],validation_p95_mm=float(row["p95_tre"]),calibration=calibration)
    save("tracking_model_selection.json",picked)
    return picked


def stable_interval(model,z):
    stable=F.normalize(z[:12],dim=-1)
    gap=(stable[1:]-stable[:-1]).norm(dim=-1).cpu().numpy()
    for j in range(3,len(stable)):
        if np.all(gap[j-3:j]<=model.threshold):
            return j-3,j+1,j+1
    return 0,1,12


@torch.inference_mode()
def initializers(choice):
    # The primary physical run starts from a validation-selected coarse integrated model.
    candidates=[name for name in ("geometric","expanded_integrated") if name in choice]
    selected=min(candidates,key=lambda label:choice[label]["validation_p95_mm"])
    model=Frozen(PACKAGE,selected)
    rows=[]
    for scenario in ("stationary","sudden","gradual","complex"):
        source=prior.file_observations(scenario)
        scene_start=perf_counter()
        # CPU extraction and GPU encode boundaries are actual per-frame measurements.
        z=torch.cat([model.encode_sparse(*prior.sparse_frame(source,i)) for i in range(60)])
        torch.cuda.synchronize()
        encoding=perf_counter()-scene_start
        begin,stop,first=stable_interval(model,z)
        records=[]
        for policy,start,end,ready in (("first1",0,1,1),("first5",0,5,5),("stable",begin,stop,first)):
            started=perf_counter()
            ref=model.encode_sparse(*prior.sparse_frame(source,start,end-start))
            estimates=[]
            distances=[]
            for i in range(ready,60):
                answer,discrepancy=model.predict(ref,z[i:i+1])
                estimates.append(answer[0].cpu().double().numpy())
                distances.append(discrepancy.item())
            rows.append(dict(scenario=scenario,policy=policy,ref_start=start,ref_end=end,ready=ready,
                             dl_model=selected,encoding_s=encoding,policy_pass_s=perf_counter()-started,
                             refine_threshold=choice[selected]["refine_threshold"]))
            records.extend(zip(np.full(len(estimates),policy),range(ready,60),estimates,distances))
        np.savez(OUT/f"initializers_{scenario}.npz",policy=[x[0] for x in records],frame=[x[1] for x in records],
                 transform=[x[2] for x in records],distance=[x[3] for x in records])
    write("observed_reference_plan.csv",rows)
    save("refinement_initialization.json",dict(model=selected,artifact=choice[selected]["checkpoint"],
        calibration=choice[selected]["calibration"],trigger="observed latent distance > fixed validation upper quartile",
        ground_truth_consumed=False))


@torch.inference_mode()
def subject_tracking(choices):
    models={name:Frozen(PACKAGE,name) for name in ("geometric","expanded_integrated","multi_subject") if name in choices}
    rows=[]
    series=[]
    for path in sorted(OUT.glob("subject_acq_*.npz")):
        _,_,subject,scene=path.stem.split("_",3)
        roi=np.load(OUT/"subjects"/f"subject_{subject}_roi.npy")
        with np.load(path) as f:
            truth,within,observations,seeds=(f[k] for k in ("midpoint","truth","coarse","seed"))
        for name,model in models.items():
            for seed,y in zip(seeds,observations,strict=True):
                z=model.encode_pooled(y,np.ones(60))
                ref5=model.encode_pooled(y[:5].sum(0),[5.])
                a,b=prior.track(model,z,ref5,truth,within,roi,name,scene,int(seed),gate="none")
                rows.extend(dict(subject=subject)|i for i in a)
                series.extend(dict(subject=subject)|i for i in b)
    if rows:
        write("subject_temporal.csv",rows)
        write("subject_temporal_frames.csv",series)


@torch.inference_mode()
def background_tracking(choices):
    paths=sorted(OUT.glob("background_complex_*.npz"))
    if not paths:
        return
    roi=np.load(P1/"brain_roi_moments.npy")
    rows,frames=[],[]
    for name,metadata in choices.items():
        if metadata.get("layout","B0_coarse")!="B0_coarse":
            continue
        model=Frozen(PACKAGE,name)
        for path in paths:
            seed=int(path.stem.rsplit("_",1)[1])
            with np.load(path) as f:
                y,truth,within=(f[k] for k in ("coarse","midpoint","truth"))
            z=model.encode_pooled(y,np.ones(60))
            ref5=model.encode_pooled(y[:5].sum(0),[5.])
            values,trajectory=prior.track(model,z,ref5,truth,within,roi,name,"complex_random_scatter",seed)
            rows.extend(values)
            frames.extend(trajectory)
    for filename,values in (("temporal_tracking.csv",rows),("temporal_frames.csv",frames)):
        original=read(filename)
        write(filename,original+values)


def gate_diagnostics():
    rows=read("temporal_frames.csv")
    output=[]
    for scene in ("stationary","gradual","complex"):
        for policy in ("adjacent","first_observed_1s","adjacent_cumulative"):
            for gate in ("none","hard","soft"):
                sample=[r for r in rows if r["model"]=="geometric" and r["acquisition"]==scene and
                        r["seed"]=="archived" and r["policy"]==policy and r["gate"]==gate]
                if not sample:
                    continue
                def displacement(prefix):
                    coords=np.array([[float(r[f"{prefix}_t{a}"]) for a in "xyz"]+
                        [np.deg2rad(float(r[f"{prefix}_r{a}_deg"])) for a in "xyz"] for r in sample])
                    return marker_error(matrix(coords),np.eye(4),70)
                ground,predicted=displacement("target"),displacement("estimated")
                moving=ground>1e-4
                slow=moving&(ground<=.25)
                errors=np.array([float(r["brain_tre_mm"]) for r in sample])
                output.append(dict(scene=scene,policy=policy,gate=gate,p95_tre_mm=np.quantile(errors,.95),
                    motion_frames=int(moving.sum()),subquarter_motion_frames=int(slow.sum()),
                    motion_suppressed_to_10pct=np.mean(predicted[moving]<.1*ground[moving]) if moving.any() else None,
                    subquarter_suppressed_to_10pct=np.mean(predicted[slow]<.1*ground[slow]) if slow.any() else None,
                    stationary_over_quarter=np.mean(predicted[~moving]>.25) if (~moving).any() else None))
    write("gate_motion_preservation.csv",output)


@torch.inference_mode()
def timing_inventory(choices):
    rows=read("runtime_memory.csv")
    for scene in ("stationary","sudden","gradual","complex"):
        started=perf_counter()
        source=prior.file_observations(scene)
        elapsed=(perf_counter()-started)*1000
        rows.append(dict(acquisition=scene,kind="sparse_file_open",sparse_file_open_ms=elapsed,
                         frames=60,raw_list_decoding_available=False))
    for name in choices:
        model=Frozen(PACKAGE,name)
        ref=model.encode_sparse(*prior.sparse_frame(source,0))
        moving=model.encode_sparse(*prior.sparse_frame(source,21))
        torch.cuda.synchronize()
        # Frame-level distance reuses the features encoded for pose prediction.
        started=perf_counter()
        for _ in range(32):
            score=(F.normalize(ref)-F.normalize(moving)).norm(dim=-1)
            score.cpu()
        rows.append(dict(model=name,acquisition="complex",kind="confidence_only",confidence_ms=(perf_counter()-started)*1000/32,
                         model_bytes=(PACKAGE/f"{name}.pt").stat().st_size,patient_specific_file_bytes=0,
                         observed_reference_feature_bytes=ref.numel()*ref.element_size()))
    write("runtime_memory.csv",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("initial","interim","final"))
    a=p.parse_args()
    torch.set_num_threads(2)
    prior.OUT=OUT
    prior.CKPT=CKPT
    prior.PACKAGE=PACKAGE
    prior.emit=write
    prior.save_json=save
    if a.phase=="interim":
        choices=json.loads((OUT/"tracking_model_selection.json").read_text())
    else:
        choices=export(a.phase=="final")
        initializers(choices)
    if a.phase in ("interim","final"):
        for s in P3.glob("observed_*_192*.npz"):
            target=OUT/s.name
            if not target.exists():
                shutil.copy2(s,target)
        prior.tracking({label:info for label,info in choices.items() if not label.startswith("res_")})
        background_tracking(choices)
        subject_tracking(choices)
        gate_diagnostics()
        if a.phase=="final":
            prior.timing(choices)
            timing_inventory(choices)
        prior.audit(choices)
        if a.phase=="final":
            gradients=[]
            for name,paths in checkpoints().items():
                for path in paths:
                    state=torch.load(path,map_location="cpu",weights_only=True)
                    gradients.extend(dict(model=name,seed=state["seed"],direction_weight=state["weight"])|row
                                     for row in state.get("gradient",[]))
            if gradients:
                write("training_gradient_contributions.csv",gradients)


if __name__=="__main__":
    main()
