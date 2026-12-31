"""Causal tracking policies, complete runtime, and standalone-artifact audit."""
import argparse
import json
import shutil
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.evaluate import specs
from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import marker_error
from ..motion_information_preservation_pilot.deploy import FrozenInference
from .common import CFG, CKPT, OUT, PILOT1, PILOT2, emit, read, save_json
from .deploy import Frozen
from .evaluate import features, restore
from .geometric import se3
from .learn import Rates

NATIVE=PILOT1.parent.parent/"exp10_acquisition_motion_estimation/results/native/acquisitions/brainweb"
PACKAGE=CKPT/"inference"


def validation_source(rows,tag):
    values=[r for r in rows if r["tag"]==tag and r["split"]=="validation" and r["family"]=="all"
            and int(r["ref_count"])==int(r["moving_count"])==300000]
    if not values:
        raise ValueError(f"No validation result for {tag}")
    return min(values,key=lambda row:float(row["moving_p95_tre_mm"]))


@torch.inference_mode()
def export():
    objectives=read("direction_objective_ablation.csv")
    heads=read("pose_head_comparison.csv")
    spec=json.loads((OUT/"objective_selection.json").read_text())
    options=("A3_C2_e2e","A3_C3_e2e","A3_C4_e2e")
    best_geom=min(options,key=lambda tag:np.median([float(r["moving_p95_tre_mm"]) for r in heads if
        r["tag"]==tag and r["split"]=="validation" and r["family"]=="all" and r["ref_count"]==r["moving_count"]=="300000"]))
    choice={"direct_reference":validation_source(objectives,"A0"),
            "direction_reference":validation_source(objectives,spec["selected"]),
            "geometric":validation_source(heads,best_geom)}
    if (OUT/"pooling_learning_comparison.csv").exists():
        pools=read("pooling_learning_comparison.csv")
        selected=json.loads((OUT/"pooling_selection.json").read_text())["selected"]
        tags=[f"{s}__{s}__A3" for s in selected]
        choice["layout_candidate"]=min([validation_source(pools,t) for t in tags],
                                       key=lambda row:float(row["moving_p95_tre_mm"]))
    if (OUT/"learning_curve.csv").exists():
        expanded=read("learning_curve.csv")
        eligible=sorted({r["tag"] for r in expanded if r["tag"].startswith("D")})
        if eligible:
            choice["expanded"]=min([validation_source(expanded,t) for t in eligible],
                                    key=lambda row:float(row["moving_p95_tre_mm"]))
    PACKAGE.mkdir(exist_ok=True,parents=True)
    data=Data("cuda:0")
    for label,row in choice.items():
        file=CKPT/f"{row['checkpoint']}.pt"
        state=torch.load(file,map_location="cpu",weights_only=True)
        layout=state["layout"]
        shutil.copy2(CKPT/f"geometry_{layout}.npz",PACKAGE/f"geometry_{layout}.npz")
        rates=Rates(data,state["joint"],layout)
        _,model,head=restore(file,rates.geometry,data.device)
        rows=specs(data,"validation",6)
        rows=[r for r in rows if r[4]==r[5]==300000 and r[3]==0]
        a,b=features(rates,model,rows,193900,"brainweb04")
        negative=(F.normalize(a)-F.normalize(b)).norm(dim=-1).cpu().numpy()
        threshold=float(np.quantile(negative,.95))
        width=float(max(np.quantile(negative,.75)-np.quantile(negative,.25),1e-5))
        torch.save(dict(encoder=state["encoder"],head=state["head"],layout=layout,kind=state["kind"],
            source=row["checkpoint"],threshold=threshold,width=width),PACKAGE/f"{label}.pt")
        choice[label]=dict(checkpoint=row["checkpoint"],layout=layout,kind=state["kind"],
                           validation_p95_mm=float(row["moving_p95_tre_mm"]),threshold=threshold,width=width)
    save_json("tracking_model_selection.json",choice)
    return choice


def file_observations(acquisition):
    root=NATIVE/acquisition
    return tuple(np.load(root/f"{k}.npy",mmap_mode="r") for k in ("offsets","indices","counts"))


def sparse_frame(source,second,extent=1):
    offsets,ids,counts=source
    region=slice(offsets[second*10],offsets[(second+extent)*10])
    return ids[region],counts[region],float(extent)


def compose(relative):
    pose=np.eye(4)
    frames=[pose]
    for delta in relative:
        pose=delta@pose
        frames.append(pose)
    return np.stack(frames)


def physical_error(pred,target,roi,reference):
    change=pred[...,:3,:]-target[...,:3,:]
    points=reference@roi@reference.swapaxes(-1,-2)
    return np.sqrt(np.maximum(0,np.einsum("...ij,...jk,...ik->...",change,points,change)))


def choose_reference(z,threshold):
    norm=F.normalize(z[:12],dim=-1)
    dist=(norm[1:]-norm[:-1]).norm(dim=-1).cpu().numpy()
    # At time j the stability test only examines four already-observed frames.
    for j in range(3,len(norm)):
        if np.all(dist[j-3:j] <= threshold):
            return j-1,j+1
    return 0,12


def evaluate(tag,name,seed,strategy,estimate,ref_idx,ref_pose,indices,truth,within,roi,extra):
    reference=np.repeat(ref_pose[None],len(indices),axis=0) if ref_pose.ndim==2 else ref_pose
    target=truth[indices]@np.linalg.inv(reference)
    error=physical_error(estimate,target,roi,reference)
    fine=within.reshape(60,10,4,4)[indices]
    relative=fine@np.linalg.inv(reference[:,None])
    residual=np.sqrt(np.mean(physical_error(estimate[:,None],relative,roi,reference[:,None])**2,axis=1))
    intra=np.sqrt(np.mean(physical_error(np.broadcast_to(target[:,None],relative.shape),relative,roi,reference[:,None])**2,axis=1))
    delta_rot=estimate[:,:3,:3]@target[:,:3,:3].transpose(0,2,1)
    rot_error=np.rad2deg(Rotation.from_matrix(delta_rot).magnitude())
    translation=estimate[:,:3,3]-target[:,:3,3]
    rot_bias=np.rad2deg(Rotation.from_matrix(delta_rot).as_rotvec())
    actual_motion=marker_error(target,np.eye(4),70)>.25
    moved=marker_error(estimate,np.eye(4),70)>.25
    true_angle=np.rad2deg(Rotation.from_matrix(target[:,:3,:3]).magnitude())
    estimated_angle=np.rad2deg(Rotation.from_matrix(estimate[:,:3,:3]).magnitude())
    pure=(true_angle>=.2)&(np.linalg.norm(target[:,:3,3],axis=1)<.15)&actual_motion
    end=None
    if name=="sudden":
        changes=np.flatnonzero(marker_error(truth[1:],truth[:-1],70)>.25)+1
        if len(changes):
            then=int(changes[-1])
            ready=[i for i in range(len(error)-2) if indices[i]>=then and np.all(error[i:i+3]<1.)]
            end=int(indices[ready[0]]-then) if ready else None
    stats=dict(model=tag,acquisition=name,seed=seed,policy=strategy,frames=len(indices),
        median_tre_mm=np.median(error),p95_tre_mm=np.quantile(error,.95),terminal_tre_mm=error[-1],
        median_rotation_error_deg=np.median(rot_error),median_translation_error_mm=np.median(np.linalg.norm(translation,axis=-1)),
        median_within_frame_residual_mm=np.median(residual),p95_within_frame_residual_mm=np.quantile(residual,.95),
        median_intrinsic_within_frame_mm=np.median(intra),stationary_drift_mm=error[-1] if name=="stationary" and "cumulative" in strategy else None,
        motion_sensitivity=np.mean(moved[actual_motion]) if actual_motion.any() else None,
        false_alarms_per_min=np.count_nonzero(moved&~actual_motion)*60/len(indices),
        pure_rotation_sensitivity=np.mean(estimated_angle[pure]>=.2) if pure.any() else None,pure_rotation_pairs=int(pure.sum()),
        sudden_recovery_seconds=end,**{f"bias_t{k}_mm":v for k,v in zip("xyz",translation.mean(0))},
        **{f"bias_r{k}_deg":v for k,v in zip("xyz",rot_bias.mean(0))})|extra
    predicted_rot=np.rad2deg(Rotation.from_matrix(estimate[:,:3,:3]).as_rotvec())
    true_rot=np.rad2deg(Rotation.from_matrix(target[:,:3,:3]).as_rotvec())
    sample=[dict(model=tag,acquisition=name,seed=seed,policy=strategy,second=int(i),reference=ref_idx,
        brain_tre_mm=e,residual_mm=w,intrinsic_mm=f,rotation_error_deg=d,
        estimated_tx=v[0],estimated_ty=v[1],estimated_tz=v[2],target_tx=t[0],target_ty=t[1],target_tz=t[2],
        estimated_rx_deg=a[0],estimated_ry_deg=a[1],estimated_rz_deg=a[2],target_rx_deg=b[0],target_ry_deg=b[1],target_rz_deg=b[2])
        for i,e,w,f,d,v,t,a,b in zip(indices,error,residual,intra,rot_error,estimate[:,:3,3],target[:,:3,3],predicted_rot,true_rot)]
    return stats,sample


def track(model,z,ref5,truth,within,roi,tag,name,seed,gate="none"):
    def estimate(a,b):
        t,_=model.predict(a,b,gate)
        return t.cpu().double().numpy()

    adjacent=estimate(z[:-1],z[1:])
    fixed=estimate(z[:1].expand(59,-1),z[1:])
    start5=estimate(ref5.expand(55,-1),z[5:])
    selected,ready=choose_reference(z,model.threshold)
    keep=np.arange(ready,60)
    stable=estimate(z[selected:selected+1].expand(len(keep),-1),z[keep])
    composite=compose(adjacent)
    keyframes=[0]
    anchored=[np.eye(4)]
    origin=0
    for j in range(1,len(z)):
        if j%10==0 and (F.normalize(z[j:j+1])-F.normalize(z[origin:origin+1])).norm().item()>model.threshold:
            # A periodically refreshed observed keyframe stays linked to the first observed frame.
            anchored.append(fixed[j-1])
            origin=j
            keyframes.append(j)
        elif origin==0:
            anchored.append(fixed[j-1])
        else:
            local=estimate(z[origin:origin+1],z[j:j+1])[0]
            anchored.append(local@anchored[origin])
    rows=[]; series=[]
    items=[("adjacent",adjacent,truth[:-1],np.arange(1,60),-1,0),
           ("adjacent_cumulative",composite[1:],truth[0],np.arange(1,60),0,0),
           ("first_observed_1s",fixed,truth[0],np.arange(1,60),0,0),
           ("first_observed_5s",start5,truth[2],np.arange(5,60),2,0),
           ("causal_stable_reference",stable,truth[selected],keep,selected,int(selected!=0)),
           ("anchored_keyframes",np.asarray(anchored)[1:],truth[0],np.arange(1,60),0,len(keyframes)-1)]
    for policy,value,truth_ref,ix,ref,updates in items:
        contamination=None
        if ref>=0:
            selected_frames=within[:50] if policy=="first_observed_5s" else within[ref*10:ref*10+10]
            contamination=float(np.sqrt(np.mean(marker_error(selected_frames,truth[ref],70)**2)))
        stats,frames=evaluate(tag,name,seed,policy,value,ref,truth_ref,ix,truth,within,roi,
            dict(gate=gate,reference_updates=updates,reference_contamination_mm=contamination,reference_ready_s=int(ix[0])))
        for row in frames:
            row["gate"]=gate
        rows.append(stats)
        series.extend(frames)
    return rows,series


@torch.inference_mode()
def tracking(choice):
    roi=np.load(PILOT1/"brain_roi_moments.npy")
    rows=[]; series=[]; runtimes=[]
    for tag in choice:
        model=Frozen(PACKAGE,tag)
        gates=("none","hard","soft") if model.head.kind=="antisymmetric" and tag=="geometric" else ("none",)
        for acquisition in ("stationary","sudden","gradual","complex","complex_random_scatter"):
            with np.load(PILOT1/f"observed_{acquisition}.npz") as archive:
                truth=archive["midpoint"]
                within=archive["truth"]
                base=archive["coarse"] if acquisition.endswith("scatter") else None
            if acquisition.endswith("scatter") and model.layout!="B0_coarse":
                continue
            start=perf_counter()
            if base is None:
                storage=file_observations(acquisition)
                z=torch.cat([model.encode_sparse(*sparse_frame(storage,i)) for i in range(60)])
                five=model.encode_sparse(*sparse_frame(storage,0,5))
            else:
                z=model.encode_pooled(base,np.ones(60))
                five=model.encode_pooled(base[:5].sum(0),[5.])
            torch.cuda.synchronize()
            encoding_s=perf_counter()-start
            for gate in gates:
                track_start=perf_counter()
                a,b=track(model,z,five,truth,within,roi,tag,acquisition,"archived",gate)
                seconds=perf_counter()-track_start
                rows.extend(a); series.extend(b)
                runtimes.append(dict(model=tag,acquisition=acquisition,gate=gate,kind="all_policy_comparison",
                    acquisition_seconds=60,encoding_seconds=encoding_s,tracking_and_scoring_seconds=seconds))
        for file in sorted(OUT.glob("observed_*_192*.npz")):
            tokens=file.stem.split("_")
            acquisition,seed=tokens[1:]
            with np.load(file) as archive:
                if model.layout not in ("B0_coarse",str(archive["layout"])):
                    continue
                truth=archive["midpoint"]
                within=archive["truth"]
                pooled=archive["coarse" if model.layout=="B0_coarse" else "selected"]
            z=model.encode_pooled(pooled,np.ones(60))
            five=model.encode_pooled(pooled[:5].sum(0),[5.])
            for gate in gates:
                a,b=track(model,z,five,truth,within,roi,tag,acquisition,int(seed),gate)
                rows.extend(a); series.extend(b)
        print("Tracking",tag,flush=True)
    # Exact Pilot 2 distance gate with its original encoder and frozen probe, for reference.
    old=FrozenInference(PILOT2/"checkpoints/inference/T4_detection_gate.pt","cuda:0")
    for acquisition in ("stationary","complex","complex_random_scatter"):
        with np.load(PILOT1/f"observed_{acquisition}.npz") as archive:
            truth=archive["midpoint"]; within=archive["truth"]; counts=archive["coarse"]
        y=torch.as_tensor(counts,device="cuda:0")
        z=old.encoder(y,torch.ones(60,device="cuda:0"))
        for gated in (False,True):
            old.gated=gated
            p,_=old.predict(z[:-1],z[1:])
            relative=se3(p*old.scale,twist=False).cpu().double().numpy()
            gate="existing_hard" if gated else "none"
            tag="pilot2_existing_gate" if gated else "pilot2_existing_ungated"
            for policy,values,reference in (("adjacent",relative,truth[:-1]),("adjacent_cumulative",compose(relative)[1:],truth[0])):
                a,b=evaluate(tag,acquisition,"archived",policy,values,0,reference,np.arange(1,60),truth,within,roi,
                             dict(gate=gate,reference_updates=0))
                rows.append(a)
                for row in b:
                    row["gate"]=gate
                series.extend(b)
    emit("temporal_tracking.csv",rows)
    emit("temporal_frames.csv",series)
    emit("reference_policy_comparison.csv",[r for r in rows if r["policy"] not in ("adjacent","adjacent_cumulative")])
    emit("trajectory_analysis_runtime.csv",runtimes)


@torch.inference_mode()
def timing(choice):
    rows=[]
    for tag in choice:
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        model=Frozen(PACKAGE,tag)
        torch.cuda.synchronize()
        load=(perf_counter()-start)*1000
        for acquisition in ("stationary","sudden","gradual","complex"):
            source=file_observations(acquisition)
            start=perf_counter()
            ref=model.encode_sparse(*sparse_frame(source,0))
            torch.cuda.synchronize()
            setup=(perf_counter()-start)*1000
            start=perf_counter()
            for i in range(1,60):
                moving=model.encode_sparse(*sparse_frame(source,i))
                transform,distance=model.predict(ref,moving)
                transform.cpu()
                distance.cpu()
            run=(perf_counter()-start)*1000
            rows.append(dict(model=tag,acquisition=acquisition,kind="fixed_first1_entire_acquisition",
                frames=60,complete_trajectory_ms=run+setup,complete_ms=run/59,reference_ms=setup,scanner_and_model_ms=load,
                patient_fitting_ms=0,latent_bytes=256,scanner_lookup_bytes=(PACKAGE/f"geometry_{model.layout}.npz").stat().st_size,
                peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                parameters=sum(p.numel() for p in model.encoder.parameters())+sum(p.numel() for p in model.head.parameters())))
            if acquisition!="complex":
                continue
            total=perf_counter()
            anchored=ref
            anchor_from_first=torch.eye(4,device=model.device)
            for i in range(1,60):
                moving=model.encode_sparse(*sparse_frame(source,i))
                transform,distance=model.predict(anchored,moving)
                (transform@anchor_from_first).cpu(); distance.cpu()
                if i%10==0 and (F.normalize(moving)-F.normalize(anchored)).norm().item()>model.threshold:
                    start_update=perf_counter()
                    anchored=moving
                    anchor_from_first=model.predict(ref,anchored)[0][0]
                    anchor_from_first.cpu()
                    rows.append(dict(model=tag,acquisition=acquisition,kind="keyframe_update",second=i,
                                     complete_ms=(perf_counter()-start_update)*1000,reference_bytes=512))
            rows.append(dict(model=tag,acquisition=acquisition,kind="anchored_entire_acquisition",frames=60,
                complete_trajectory_ms=(perf_counter()-total)*1000+setup))
            for i in range(12):
                second=(2,21,47)[i%3]
                begin=perf_counter()
                frame=sparse_frame(source,second)
                extraction=perf_counter()
                ids,c,e=model.pipeline.send_sparse(*frame)
                torch.cuda.synchronize()
                transfer=perf_counter()
                mapping=model.pipeline.device_lookup(ids)
                torch.cuda.synchronize()
                lookup=perf_counter()
                grouped=model.pipeline.device_group(mapping,c)
                torch.cuda.synchronize()
                pooling=perf_counter()
                latent=model.encoder(grouped,e)
                torch.cuda.synchronize()
                encoding=perf_counter()
                vector=model.head.coordinates(ref,latent)
                torch.cuda.synchronize()
                head=perf_counter()
                se3(vector,twist=model.head.kind!="direct").cpu()
                constructed=perf_counter()
                start=perf_counter()
                candidate=model.encode_sparse(*sparse_frame(source,second))
                model.predict(ref,candidate)[0].cpu()
                complete=(perf_counter()-start)*1000
                if i>2:
                    rows.append(dict(model=tag,acquisition=acquisition,kind="batch1",repeat=i-3,
                        complete_ms=complete,extraction_ms=(extraction-begin)*1000,transfer_ms=(transfer-extraction)*1000,
                        geometry_lookup_ms=(lookup-transfer)*1000,grouping_ms=(pooling-lookup)*1000,
                        moving_encoder_ms=(encoding-pooling)*1000,head_ms=(head-encoding)*1000,
                        se3_and_host_ms=(constructed-head)*1000,peak_torch_mib=torch.cuda.max_memory_allocated()/2**20))
    emit("runtime_memory.csv",rows)


@torch.inference_mode()
def audit(choice):
    storage=file_observations("complex")
    ref,moving=sparse_frame(storage,0),sparse_frame(storage,21)
    touched=set()
    active=[False]
    root=OUT.parents[2]
    def watch(event,args):
        if not active[0] or event!="open" or not isinstance(args[0],str):
            return
        from pathlib import Path
        path=Path(args[0]).resolve()
        if root in path.parents:
            assert path.parent==PACKAGE,f"Unexpected workspace read: {path}"
            touched.add(path.name)
    sys.addaudithook(watch)
    assays=[]
    active[0]=True
    try:
        for tag in choice:
            cpu,gpu=Frozen(PACKAGE,tag,"cpu"),Frozen(PACKAGE,tag,"cuda:0")
            a,b=cpu.encode_sparse(*ref),cpu.encode_sparse(*moving)
            c,d=gpu.encode_sparse(*ref),gpu.encode_sparse(*moving)
            p=cpu.predict(a,b)[0].numpy()
            q=gpu.predict(c,d)[0].cpu().numpy()
            np.testing.assert_allclose(p,q,atol=5e-4,rtol=2e-3)
            inverse=(gpu.predict(d,c)[0]@gpu.predict(c,d)[0]).cpu().numpy()
            if gpu.head.kind=="antisymmetric":
                np.testing.assert_allclose(inverse,np.eye(4)[None],atol=5e-6)
            assays.append(dict(model=tag,cpu_gpu_agree=True,exact_inverse_structure=gpu.head.kind=="antisymmetric"))
    finally:
        active[0]=False
    assert len(touched)>=len(choice)+1
    save_json("inference_dependency_audit.json",dict(inputs=["observed sparse counts","exposure","scanner geometry",
        "frozen model","observed reference features"],workspace_files=sorted(touched),assays=assays,
        dense_native_sinogram=False,expected_rate=False,oracle_reference=False,patient_specific_fitting=False,
        patient_specific_projection_bank=False,patient_specific_jacobian=False,list_mode_decoding_included=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("tracking","timing","all"),default="all")
    args=p.parse_args()
    torch.set_num_threads(2)
    choice=export()
    if args.mode in ("tracking","all"):
        tracking(choice)
    if args.mode in ("timing","all"):
        timing(choice)
        audit(choice)


if __name__=="__main__":
    main()
