"""Analyze developmental frame errors, motion support, frame integration and observed references."""
import argparse
from collections import Counter
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation,Slerp
import torch
from torch.nn import functional as F

from ..direction_aware_geometric_motion_pilot.deploy import Frozen
from ..direction_aware_geometric_motion_pilot.learn import supervised_pairs
from ..motion_information_preservation_pilot.common import SCALE
from ..scalable_direction_aware_motion_pilot.common import P2
from .common import ARMS,CONFIG,MODELS,OUT,P4,P5,RATE,SCENES,checkpoint,labels,relative,rms,save,write,xyzr


def load_model(name):
    directory,tag=checkpoint(name,CONFIG["method_seed"])
    return Frozen(directory,tag)


def load_prompts(scene,arm):
    with np.load(P5/f"native_04_{scene}_archived_{arm}.npz") as f:
        return f["coarse"]


def distance(a,b):
    return (F.normalize(a,dim=-1)-F.normalize(b,dim=-1)).norm(dim=-1)


def encode(model,y,exposure=1.):
    return model.encode_pooled(y,np.broadcast_to(exposure,(len(y),)).copy())


def prediction(model,a,b):
    a,b=torch.broadcast_tensors(a,b)
    transform,d=model.predict(a,b)
    return transform.cpu().double().numpy(),d.cpu().numpy()


def reference_at(fine,first,last):
    time=(first+last)/2
    fine=fine.reshape(600,4,4)
    grid=(np.arange(600)+.5)/10
    ans=np.eye(4)
    ans[:3,:3]=Slerp(grid,Rotation.from_matrix(fine[:,:3,:3]))([time]).as_matrix()[0]
    ans[:3,3]=[np.interp(time,grid,fine[:,i,3]) for i in range(3)]
    return ans


def per_frame(pred,latent,counts,reference_counts,truth,fine,roi,tag,indices=None,*,ref=None):
    if indices is None:
        indices=np.arange(1,60)
    indices=np.asarray(indices)
    ref=truth[0] if ref is None else ref
    q=ref@roi@ref.T
    truth_relative=relative(ref,truth[indices])
    fine_relative=relative(ref,fine[indices])
    local=relative(truth[indices,None],fine[indices])
    within=np.sqrt(np.mean(rms(local,np.eye(4),truth[indices,None]@roi@truth[indices,None].transpose(0,1,3,2))**2,axis=1))
    # Consecutive truth displacements are evaluation descriptors, not switch inputs.
    frame_move=rms(truth[indices],truth[np.maximum(indices-1,0)],roi)
    state=np.where((within>CONFIG["transition_rms_mm"])|(frame_move>.75),"transition",
                   np.where(frame_move<.035,"held","moving"))
    gt=xyzr(truth_relative)
    est=xyzr(pred)
    deg=np.rad2deg(Rotation.from_matrix(pred[:,:3,:3]@truth_relative[:,:3,:3].transpose(0,2,1)).magnitude())
    tre=rms(pred,truth_relative,q)
    physical=rms(truth_relative,np.eye(4),q)
    predicted=rms(pred,np.eye(4),q)
    residual=np.sqrt(np.mean(rms(pred[:,None],fine_relative,q)**2,axis=1))
    names=("tx_mm","ty_mm","tz_mm","rx_deg","ry_deg","rz_deg")
    gt[:,3:]=np.rad2deg(gt[:,3:])
    est[:,3:]=np.rad2deg(est[:,3:])
    rows=[]
    for n,i in enumerate(indices):
        rows.append(tag|dict(frame=int(i),time_s=i+.5,phase=state[n],observed_count=int(counts[i]),
            reference_count=int(reference_counts),latent_distance=latent[n],
            within_frame_rms_mm=within[n],midpoint_step_mm=frame_move[n],tre_mm=tre[n],
            within_frame_residual_mm=residual[n],translation_error_mm=np.linalg.norm(gt[n,:3]-est[n,:3]),
            rotation_geodesic_deg=deg[n],reference_distance_mm=physical[n],estimated_magnitude_mm=predicted[n],
            magnitude_bias_mm=predicted[n]-physical[n],axis_translation="xyz"[np.argmax(abs(gt[n,:3]))],
            axis_rotation="xyz"[np.argmax(abs(gt[n,3:]))])|
            dict(zip(("gt_"+k for k in names),gt[n]))|dict(zip(("est_"+k for k in names),est[n])))
    return rows


def summarize(rows):
    tre=np.array([r["tre_mm"] for r in rows])
    return dict(median_tre_mm=np.median(tre),p95_tre_mm=np.quantile(tre,.95),tre_le1=np.mean(tre<=1),
                median_bias_mm=np.median([r["magnitude_bias_mm"] for r in rows]),
                rotation_error_deg=np.median([r["rotation_geodesic_deg"] for r in rows]),
                translation_error_mm=np.median([r["translation_error_mm"] for r in rows]),frames=len(rows))


def localize():
    rows,worst,groups=[],[],[]
    for name in MODELS:
        model=load_model(name)
        for scene in SCENES:
            truth,fine,roi=labels(scene)
            for arm in (*ARMS,"mismatch") if scene=="complex" else ARMS:
                if arm=="mismatch":
                    with np.load(P5/"native_04_complex_50817_mismatch.npz") as f:
                        y=f["coarse"]
                else:
                    y=load_prompts(scene,arm)
                z=encode(model,y)
                pred,dist=prediction(model,z[:1],z)
                tag=dict(model=name,scene=scene,arm=arm,reference="first1",checkpoint_seed=CONFIG["method_seed"],
                         nominal_random_fraction=.1 if arm!="true" else 0.,
                         nominal_scatter_fraction=.2 if arm!="true" else 0.)
                r=per_frame(pred,dist,y.sum(1),y[0].sum(),truth,fine,roi,tag,np.arange(60))
                rows.extend(r)
                phases={key:[x for x in r[1:] if x["phase"]==key] for key in ("held","moving","transition")}
                phases["all"]=r[1:]
                for key,g in phases.items():
                    if g:
                        groups.append(tag|dict(phase=key)|summarize(g))
                post=[x for x in phases["held"] if x["reference_distance_mm"]>5.]
                if post:
                    groups.append(tag|dict(phase="held_far")|summarize(post))
                top=sorted(r[1:],key=lambda x:x["tre_mm"],reverse=True)[:8]
                worst.extend(x|dict(rank=j+1) for j,x in enumerate(top))
    write("frame_level_errors.csv",rows)
    write("worst_frame_analysis.csv",worst)
    write("development_phase_summary.csv",groups)


def seed_check():
    rows=[]
    for name in ("B3","B4","B4_replay"):
        for seed in (184111,184113,184117):
            folder,model_key=checkpoint(name,seed)
            model=Frozen(folder,model_key)
            for scene in SCENES:
                truth,fine,roi=labels(scene)
                for arm in ARMS:
                    y=load_prompts(scene,arm)
                    z=encode(model,y)
                    pred,dist=prediction(model,z[:1],z[1:])
                    tag=dict(model=name,seed=seed,scene=scene,arm=arm)
                    items=per_frame(pred,dist,y.sum(1),y[0].sum(),truth,fine,roi,tag)
                    held=[r for r in items if r["phase"]=="held" and r["reference_distance_mm"]>5]
                    rows.append(tag|summarize(items)|dict(held_far_p95_mm=np.quantile([r["tre_mm"] for r in held],.95) if held else None))
    write("development_seed_check.csv",rows)


def coverage():
    with np.load(P4/"training_cache"/"poses.npz") as f:
        poses=f["poses"]
        table=f["training"]
    from ..direction_aware_geometric_motion_pilot.common import CFG
    positions=np.unique(table[:,:2].astype(int))
    rng=np.random.default_rng(CONFIG["method_seed"])
    count=Counter()
    random_dev=Counter()
    for _ in range(8533):
        a,b=supervised_pairs(table,positions,rng,True)
        count.update(zip(a,b,strict=True))
        n=int(rng.integers(6))
        ids=rng.integers(13,21,size=6)
        random_dev.update((n,i) for i in ids)
        ca=rng.choice(CFG["counts"],len(a)+len(ids))
        rng.random(len(ca))
        rng.choice(CFG["counts"],len(ca))
    with np.load(P2/"training_cache"/"development.npz") as f:
        dev=f["labels"]/SCALE
    from ..contrastive_projection_representation_pilot.poses import matrix
    roi=labels("complex")[2]
    actual=[]
    for (a,b),weight in count.items():
        actual.append((poses[a],relative(poses[a],poses[b]),weight,"stationary" if a==b else "supervised_pose_bank"))
    for (n,i),weight in random_dev.items():
        actual.append((poses[(0,12,24,36,48,60)[n]],matrix(dev[n,i]),weight,"supervised_local_challenge"))
    pairs=[x for x in actual if x[3]!="stationary"]
    t=np.stack([x[1] for x in pairs])
    # A common 70 mm six-point metric supplies a interpretable SE(3) coordinate neighborhood.
    scale=np.r_[np.ones(3),np.repeat(70*np.sqrt(2/3),3)]
    tree=cKDTree(xyzr(t)*scale)
    rows=[]
    def add(source,scene,j,ref,t,weight):
        x=xyzr(t)
        rows.append(dict(source=source,scene=scene,pair=j,weight=weight,
            reference_translation_mm=np.linalg.norm(ref[:3,3]),reference_rotation_deg=np.rad2deg(Rotation.from_matrix(ref[:3,:3]).magnitude()),
            translation_mm=np.linalg.norm(x[:3]),rotation_deg=np.rad2deg(np.linalg.norm(x[3:])),
            rms_mm=rms(t,np.eye(4),ref@roi@ref.T),
            nearest_training_pair_mm=float(tree.query(x*scale)[0]) if source=="evaluation" else "",
            **dict(zip(("tx","ty","tz","rx_rad","ry_rad","rz_rad"),x))))
    for i,(ref,t,weight,kind) in enumerate(actual):
        add(kind,"",i,ref,t,weight)
    for scene in SCENES:
        truth,_,_=labels(scene)
        for i,t in enumerate(truth):
            add("evaluation",scene,i,truth[0],relative(truth[0],t),1)
    write("training_motion_coverage.csv",rows)


def backgrounds():
    with np.load(P5/"background_profiles.npz") as f:
        return RATE*(.1*f["random"]+.2*f["scatter"])/.7


def poisson(rates,count,rng,arm):
    # In controlled tests the nominal true total is explicitly matched across poses.
    total=rates.sum(-1,keepdims=True)
    values=RATE*rates/np.maximum(total,1e-8)
    if arm=="combined":
        values=values+backgrounds()
    return rng.poisson(values*(count/RATE)).astype(np.float32)


def capture(model_names=MODELS,filename="capture_range.csv"):
    with np.load(OUT/"capture_rates.npz") as f:
        data={k:f[k] for k in f.files}
    keep=np.isin(data["magnitude"],CONFIG["capture_magnitudes_mm"])
    native_references=len(data["references"])
    data["rates"]=np.concatenate((data["rates"][:native_references],data["rates"][native_references:][keep]))
    for key in ("poses","reference","families","magnitude","direction"):
        data[key]=data[key][keep]
    roi=labels("complex")[2]
    ref=data["references"][data["reference"]]
    truth=relative(ref,data["poses"])
    q=ref@roi@ref.transpose(0,2,1)
    cases=len(truth)
    reps=CONFIG["capture_draws"]
    rows=[]
    for count in CONFIG["capture_counts"]:
        for arm in ARMS:
            rng=np.random.default_rng(CONFIG["capture_seed"]+count)
            rates=data["rates"]
            a=np.repeat(rates[data["reference"]],reps,axis=0)
            b=np.repeat(rates[len(data["references"]):],reps,axis=0)
            x=poisson(a,count,rng,arm)
            y=poisson(b,count,rng,arm)
            # Independent stationary pair draws provide an empirical score threshold.
            zero1=poisson(a,count,rng,arm)
            zero2=poisson(a,count,rng,arm)
            for name in model_names:
                model=load_model(name)
                def batches(s):
                    return torch.cat([encode(model,v) for v in np.array_split(s,max(1,len(s)//64))])
                za,zb=batches(x),batches(y)
                zeros=distance(batches(zero1),batches(zero2)).cpu().numpy()
                pred,dist=prediction(model,za,zb)
                p=pred.reshape(cases,reps,4,4)
                target=truth[:,None]
                estimate_size=rms(p,np.eye(4),q[:,None])
                tre=rms(p,target,q[:,None])
                delta=Rotation.from_matrix((p[:,:,:3,:3]@target[:,:,:3,:3].swapaxes(-1,-2)).reshape(-1,3,3)).magnitude().reshape(cases,reps)
                signed=np.sum(xyzr(np.repeat(truth,reps,axis=0))*xyzr(pred)*np.r_[np.ones(3),np.repeat(70*70*2/3,3)],axis=-1)>0
                for j in range(cases):
                    group=(data["families"]==data["families"][j])&(data["magnitude"]==data["magnitude"][j])
                    cutoff=np.quantile(zeros.reshape(cases,reps)[group],.95,method="higher")
                    rows.append(dict(model=name,counts=count,arm=arm,reference=int(data["reference"][j]),family=data["families"][j],
                        magnitude_mm=data["magnitude"][j],axis=int(data["direction"][j]),median_tre_mm=np.median(tre[j]),
                        p95_tre_mm=np.quantile(tre[j],.95),median_estimated_mm=np.median(estimate_size[j]),
                        magnitude_bias_mm=np.median(estimate_size[j])-data["magnitude"][j],
                        signed_accuracy=np.mean(signed.reshape(cases,reps)[j]),
                        rotation_error_deg=np.rad2deg(np.median(delta[j])),
                        translation_error_mm=np.median(np.linalg.norm(p[j,:,:3,3]-target[j,:,:3,3],axis=-1)),
                        latent_distance=np.median(dist.reshape(cases,reps)[j]),
                        sensitivity_5pct=np.mean(dist.reshape(cases,reps)[j]>cutoff),
                        fpr_measured=np.mean(zeros.reshape(cases,reps)[group]>cutoff)))
            print("Capture diagnostic",count,arm,flush=True)
    write(filename,rows)


def mixing():
    rows=[]
    models={name:load_model(name) for name in ("B0","B4_replay")}
    for scene in ("sudden","gradual","complex"):
        truth,fine,roi=labels(scene)
        with np.load(OUT/f"mixing_rates_{scene}.npz") as f:
            integrated=f["integrated1"]
            target_count=integrated.sum(1)
            for arm in ARMS:
                archive=load_prompts(scene,arm)
                ref_counts=archive[:1]
                for name,model in models.items():
                    pred,gap=prediction(model,encode(model,ref_counts),encode(model,archive))
                    tag=dict(model=name,scene=scene,arm=arm,protocol="archived_C0",observation="integrated1",
                             replicate="archived",exposure_s=1.,diagnostic_oracle=False)
                    rows.extend(per_frame(pred[1:],gap[1:],archive.sum(1),ref_counts.sum(),truth,fine,roi,tag))
                for duration_mode in ("matched_expected_count","realistic_exposure"):
                    for mode in ("integrated1","midpoint","integrated05"):
                        rates=f[mode]*((target_count/np.maximum(f[mode].sum(1),1e-8))[:,None])
                        dt=.5 if duration_mode=="realistic_exposure" and mode=="integrated05" else 1.
                        rate=(rates+(backgrounds() if arm=="combined" else 0.))*dt
                        exposure=np.ones(60)*dt
                        for replicate in range(8):
                            rng=np.random.default_rng(615777+replicate)
                            y=rng.poisson(rate).astype(np.float32)
                            for name in ("B0","B4_replay"):
                                model=models[name]
                                a,b=encode(model,ref_counts),encode(model,y,exposure)
                                pred,gap=prediction(model,a,b)
                                tag=dict(model=name,scene=scene,arm=arm,protocol=duration_mode,observation=mode,
                                         replicate=replicate,exposure_s=dt,diagnostic_oracle=mode=="midpoint")
                                rows.extend(per_frame(pred[1:],gap[1:],y.sum(1),ref_counts.sum(),truth,fine,roi,tag))
    write("within_frame_motion.csv",rows)


def policies(model,z,y):
    first,dist=prediction(model,z[:1],z)
    steps,_=prediction(model,z[:-1],z[1:])
    adj=[np.eye(4)]
    for step in steps:
        adj.append(step@adj[-1])
    output={"R0":(first,1,0,1,[]),"R3":(np.stack(adj),1,0,1,[])}
    def anchor(a,b,ready):
        selected=encode(model,y[a:b].sum(0,keepdims=True),float(b-a))
        p,_=prediction(model,selected,z)
        direct,_=prediction(model,z[:1],selected)
        return p@direct[0],ready,a,b,[]
    output["R1"]=anchor(0,5,5)
    neighbor=distance(z[1:12],z[:11]).cpu().numpy()
    stable=np.flatnonzero(np.convolve((neighbor<=model.threshold).astype(int),np.ones(3,dtype=int),"valid")==3)
    a,b,ready=(int(stable[0]),int(stable[0])+4,int(stable[0])+4) if len(stable) else (0,1,12)
    output["R2"]=anchor(a,b,ready)
    scaled=np.r_[np.ones(3),np.repeat(70*np.sqrt(2/3),3)]
    for method in ("R4","R5"):
        bank=[(0,np.eye(4))]
        total=[np.eye(4)]
        switches=[]
        last=0
        for j in range(1,len(z)):
            lookup=[key for key,_ in bank]
            offsets=distance(z[lookup],z[j:j+1]).cpu().numpy()
            choice=int(np.argmin(offsets))
            k,world=bank[choice]
            p,_=prediction(model,z[k:k+1],z[j:j+1])
            proposed=p[0]@world
            # Compare fixed and local in observed pose space, with a fixed-reference fallback.
            if method=="R5" and np.linalg.norm(xyzr(relative(first[j],proposed))*scaled)>1.25:
                proposed=first[j]
            total.append(proposed)
            if j-last>=4 and np.linalg.norm(xyzr(p[0])*scaled)>3.5 and float(y[j].sum())>=180000:
                pivot=proposed if method=="R4" else first[j]
                bank.append((j,pivot))
                bank=bank[:1]+bank[-2:] if len(bank)>3 else bank
                switches.append(j)
                last=j
        output[method]=(np.stack(total),1,0,1,switches)
    return output


def references():
    rows,detail=[],[]
    for name in MODELS:
        model=load_model(name)
        if model.threshold<=0:
            # Reuse the operating threshold calibrated on separate Pilot 4 validation pairs.
            model.threshold=.01653
        for scene in SCENES:
            truth,fine,roi=labels(scene)
            for arm in ARMS:
                y=load_prompts(scene,arm)
                z=encode(model,y)
                for policy,(pred,ready,a,b,switches) in policies(model,z,y).items():
                    ref=reference_at(fine,a,b)
                    contamination=np.sqrt(np.mean(rms(fine[a:b],ref,roi)**2))
                    ix=np.arange(12,60)
                    gap=distance(z[:1],z[ix]).cpu().numpy()
                    jump=max((rms(pred[t],pred[t-1],truth[0]@roi@truth[0].T) for t in switches),default=0.)
                    tag=dict(model=name,scene=scene,arm=arm,policy=policy,diagnostic=False,ready_s=ready,
                        reference_start=a,reference_end=b,reference_contamination_mm=contamination,
                        reference_switches=len(switches),maximum_switch_jump_mm=jump,latent_distance_anchor="first1",
                        scoring_alignment="observed_first1")
                    scores=per_frame(pred[ix],gap,y.sum(1),y[a:b].sum(),truth,fine,roi,tag,ix)
                    rows.append(tag|summarize(scores)|dict(terminal_tre_mm=scores[-1]["tre_mm"]))
                    detail.extend(scores)
                # Paired moving-frame experiment: the same held-out target is evaluated from several observed references.
                for anchor in (0,10,20,30,40):
                    select=np.arange(45,60)
                    pred,gap=prediction(model,z[anchor:anchor+1],z[select])
                    tag=dict(model=name,scene=scene,arm=arm,policy="direct_across_references",diagnostic=True,reference_start=anchor)
                    detail.extend(per_frame(pred,gap,y.sum(1),y[anchor].sum(),truth,fine,roi,tag,select,ref=truth[anchor]))
    write("reference_policy_summary.csv",rows)
    write("reference_dependence.csv",detail)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("localize","coverage","capture","mixing","references","seed_check"))
    args=p.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    globals()[args.stage]()
    save(f"diagnose_{args.stage}.json",dict(seconds=perf_counter()-start))


if __name__=="__main__":
    main()
