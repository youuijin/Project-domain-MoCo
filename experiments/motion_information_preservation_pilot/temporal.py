"""Disentangle stationary bias, order asymmetry, and SE(3) drift."""

import csv
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.encoder import pair_features
from ..contrastive_projection_representation_pilot.evaluate import specs, views
from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import marker_error, matrix, vector
from .common import AXES, CACHE, CFG, OUT, PILOT, SCALE, write
from .information import restore

ORIGINAL="R1_M4_coarse"
CONTROLS=("T0","T1_identity","T2_reverse","T3_composition","T4_detection_gate","T0_finetune")


class FrozenPair(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(dim*4,96),nn.SiLU(),nn.Linear(96,6))
        self.register_buffer("mean",torch.zeros(dim*4))
        self.register_buffer("std",torch.ones(dim*4))

    def forward(self,a,b):
        f=(pair_features(a,b)-self.mean)/self.std
        return self.head(f)


def original(data):
    encoder,_,_=restore(ORIGINAL,data.geometry)
    previous=torch.load(PILOT/"checkpoints"/f"{ORIGINAL}_probes.pt",map_location=data.device,weights_only=True)
    head=FrozenPair().to(data.device)
    head.head.load_state_dict(previous["fit"]["pose"])
    head.mean.copy_(previous["fit"]["mean"])
    head.std.copy_(previous["fit"]["std"])
    return encoder,head.eval(),previous["thresholds"]["distance"]


def blocks(p):
    u=p[:,3:]/SCALE[3]
    x,y,z=u.T
    zero=torch.zeros_like(x)
    cross=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),dim=-1).reshape(-1,3,3)
    angle=torch.linalg.vector_norm(u,dim=-1)/torch.pi
    sin=torch.sinc(angle)[:,None,None]
    cos=.5*torch.sinc(angle/2)[:,None,None].square()
    identity=torch.eye(3,device=p.device)
    return identity+sin*cross+cos*(cross@cross),p[:,:3]


def consistency(a,b,target):
    ra,ta=blocks(a)
    rb,tb=blocks(b)
    rc,tc=blocks(target)
    r=rb@ra
    t=(rb@ta[...,None])[...,0]+tb
    return F.smooth_l1_loss(t,tc,beta=.5)+F.smooth_l1_loss((r-rc)*SCALE[3],torch.zeros_like(r),beta=.5)


def adapt(data,encoder,baseline,kind):
    module=FrozenPair().to(data.device)
    module.load_state_dict(baseline.state_dict())
    optimizer=torch.optim.AdamW(module.parameters(),lr=.00035,weight_decay=.0001)
    rng=np.random.default_rng(CFG["seed"]+281)
    noise=data.rng(CFG["seed"]+284)
    rows=np.asarray([r[1:3] for r in data.audit["pairs"] if r[0]=="train"],dtype=int)
    train=np.asarray(data.audit["splits"]["train"])
    for i in range(CFG["adaptation_steps"]):
        a,b=rows[rng.integers(len(rows),size=24)].T.copy()
        c=rng.choice(train,len(a))
        if i%2:
            c=b.copy()
            b=np.where(rng.random(len(a))>.65,b,a)
        idx=np.r_[a,b,c,a]
        count=rng.choice(CFG["nominal_counts"],len(idx))
        count[:len(a)]=300000
        with torch.no_grad():
            observed,e=data.draw(idx,count,0,noise)
            za,zb,zc,za2=encoder(observed,e).chunk(4)
        ab=module(za,zb)
        bc=module(zb,zc)
        ac=module(za,zc)
        loss=F.smooth_l1_loss(ab,data.relative[a,b],beta=.5)
        if kind=="T1_identity":
            loss=loss+2*F.smooth_l1_loss(module(za,za),torch.zeros_like(ab),beta=.5)
            loss=loss+2*F.smooth_l1_loss(module(za,za2),torch.zeros_like(ab),beta=.5)
        elif kind=="T2_reverse":
            ba=module(zb,za)
            loss=loss+.5*F.smooth_l1_loss(ba,data.relative[b,a],beta=.5)
            loss=loss+2*consistency(ab,ba,torch.zeros_like(ab))
        elif kind=="T3_composition":
            loss=loss+.25*(F.smooth_l1_loss(ac,data.relative[a,c],beta=.5)+
                           F.smooth_l1_loss(bc,data.relative[b,c],beta=.5))
            loss=loss+2*consistency(ab,bc,ac)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(),5)
        optimizer.step()
    return module.eval()


@torch.inference_mode()
def predict(a,b,kind,head,threshold):
    raw=head(a,b).cpu().double().numpy()
    if kind=="T4_detection_gate":
        distance=(F.normalize(a)-F.normalize(b)).norm(dim=-1).cpu().numpy()
        raw[distance<=threshold]=0.
    return matrix(raw/SCALE)


def composition(pairs):
    result=np.eye(4)
    sequence=[result]
    for incremental in pairs:
        result=incremental@result
        sequence.append(result)
    return np.stack(sequence)


def bias_row(mode,scene,seed,t,reverse=None,triplet=None):
    value=vector(t)*SCALE
    tre=marker_error(t,np.eye(4),CFG["marker_radius_mm"])
    return dict(control=mode,diagnostic=scene,replicate=seed,pairs=len(t),median_pair_tre_mm=np.median(tre),
        pair_p95_mm=np.quantile(tre,.95),final_stationary_drift_mm=marker_error(composition(t)[-1],np.eye(4),CFG["marker_radius_mm"]),
        reverse_error_mm=None if reverse is None else np.median(marker_error(reverse@t,np.eye(4),CFG["marker_radius_mm"])),
        triple_error_mm=None if triplet is None else np.median(marker_error(triplet[0],triplet[1],CFG["marker_radius_mm"])),
        **{f"mean_{axis}":v for axis,v in zip(AXES,value.mean(0))},
        **{f"std_{axis}":v for axis,v in zip(AXES,value.std(0,ddof=1))},
        **{f"mean_{axis}_deg":v for axis,v in zip(AXES[3:],np.rad2deg(vector(t)[:,3:].mean(0)))})


@torch.inference_mode()
def metrics(data,encoder,heads,threshold):
    shape=300000
    roi=np.load(PILOT/"brain_roi_moments.npy")
    clean=[]
    tracking=[]
    drift=[]
    roi_radius=CFG["marker_radius_mm"]
    transform_truth=np.load(PILOT/"training_cache/transforms.npy")
    check=transform_truth[[120,152,184]]
    np.testing.assert_allclose(composition(check[1:]@np.linalg.inv(check[:-1]))[-1],
                               check[-1]@np.linalg.inv(check[0]),atol=1e-12)
    for idx,file in enumerate(sorted(CACHE.glob("diagnostic_brainweb04_*.npz"))):
        if idx>=2:
            break
        with np.load(file) as packed:
            rate=torch.as_tensor(packed["coarse"][0,0],device=data.device)
        for sample in range(4):
            rng=data.rng(CFG["seed"]+1001+sample+idx*10)
            obs=torch.poisson(rate[None].expand(60,-1),generator=rng)
            z=encoder(obs,torch.ones(60,device=obs.device))
            obs2=torch.poisson(rate[None].expand(60,-1)*5,generator=rng)
            extra=encoder(obs2,torch.full((60,),5.,device=obs.device))
            for kind,module in heads.items():
                a,b=z[:-1],z[1:]
                call=lambda a,b:predict(a,b,kind,module,threshold)
                t=call(a,b)
                swapped=call(b,a)
                triple=(t[1:]@t[:-1],call(z[:-2],z[2:]))
                clean.append(bias_row(kind,"repeated_stationary_acquisition",idx*4+sample,t,swapped,triple))
                if sample==0:
                    clean.append(bias_row(kind,"same_frame_twice",idx,call(a,a)))
                    clean.append(bias_row(kind,"unequal_count_stationary",idx,call(a,extra[:-1]),call(extra[:-1],a)))
    test=specs(data,"test",4)
    left,right=views(data,encoder,0,test,CFG["seed"]+1101)
    small=np.array([r[2]=="rotation" and 0.<r[3]<=.5 and r[4]==r[5]==shape for r in test])
    for kind,module in heads.items():
        estimated=predict(left[small],right[small],kind,module,threshold)
        too_small=marker_error(estimated,np.eye(4),roi_radius)<.25
        clean.append(dict(control=kind,diagnostic="heldout_small_rotation_under_0p25mm",
                          replicate=0,pairs=len(estimated),small_motion_false_negative=np.mean(too_small)))
    for scene in ("stationary","sudden","gradual","complex","complex_random_scatter"):
        if not (PILOT/f"observed_{scene}.npz").exists():
            continue
        with np.load(PILOT/f"observed_{scene}.npz") as obs:
            y=torch.as_tensor(obs["coarse"],device=data.device)
            truth=obs["midpoint"]
        z=encoder(y,torch.ones(60,device=y.device))
        ref=encoder(y[:5].sum(0,keepdim=True),torch.full((1,),5.,device=y.device))
        for kind,module in heads.items():
            adjacent=predict(z[:-1],z[1:],kind,module,threshold)
            accumulated=composition(adjacent)
            if scene=="stationary":
                clean.append(bias_row(kind,"archived_stationary",0,adjacent,predict(z[1:],z[:-1],kind,module,threshold)))
            for strategy,t,index,ref_pose in (
                ("adjacent",adjacent,np.arange(1,60),truth[:-1]),
                ("cumulative_adjacent",accumulated[1:],np.arange(1,60),np.repeat(truth[:1],59,axis=0)),
                ("observed_first_5s",predict(ref.expand(55,-1),z[5:],kind,module,threshold),
                 np.arange(5,60),np.repeat(truth[2:3],55,axis=0))):
                target=truth[index]@np.linalg.inv(ref_pose)
                delta=t[:,:3]-target[:,:3]
                points=ref_pose@roi@ref_pose.transpose(0,2,1)
                errors=np.sqrt(np.maximum(0,np.einsum("nij,njk,nik->n",delta,points,delta)))
                gt_motion=marker_error(target,np.eye(4),roi_radius)>.25
                pure=(np.linalg.norm(target[:,:3,3],axis=1)<.15)&(marker_error(target,np.eye(4),roi_radius)>.25)
                predicted=marker_error(t,np.eye(4),roi_radius)>.25
                tracking.append(dict(control=kind,acquisition=scene,strategy=strategy,pairs=len(errors),
                    median_brain_tre_mm=np.median(errors),p95_brain_tre_mm=np.quantile(errors,.95),final_brain_tre_mm=errors[-1],
                    final_marker_tre_mm=marker_error(t[-1],target[-1],roi_radius),tre_le1=np.mean(errors<=1),
                    motion_false_negative=np.mean(~predicted[gt_motion]) if gt_motion.any() else None,
                    pure_rotation_false_negative=np.mean(~predicted[pure]) if pure.any() else None,
                    pure_rotation_pairs=int(pure.sum())))
                drift.extend(dict(control=kind,acquisition=scene,strategy=strategy,second=i,brain_tre_mm=e,
                    predicted_motion=bool(c)) for i,e,c in zip(index,errors,predicted))
    return clean,tracking,drift


def main():
    torch.set_num_threads(2)
    data=Data("cuda:0")
    encoder,baseline,threshold=original(data)
    encoder.requires_grad_(False)
    heads={"T0":baseline}
    for kind in (*CONTROLS[1:4],"T0_finetune"):
        print("Temporal bias",kind,flush=True)
        module=adapt(data,encoder,baseline,kind)
        heads[kind]=module
        torch.save(dict(encoder_source=ORIGINAL,head=module.state_dict(),threshold=threshold),
                   OUT/"checkpoints"/f"{kind}.pt")
    heads["T4_detection_gate"]=baseline
    bias,tracking,drift=metrics(data,encoder,heads,threshold)
    with (OUT/"observability_learning.csv").open() as f:
        candidates=list(csv.DictReader(f))
    with (OUT/"autoencoder_comparison.csv").open() as f:
        candidates.extend(csv.DictReader(f))
    for mode in ("M0","M2","M4","M3_separation","AE4"):
        eligible=[r for r in candidates if r["model"]==mode and r["split"]=="validation" and r["head"]=="joint"
                  and r["family"]=="all" and int(r["ref_count"])==int(r["moving_count"])==300000]
        if not eligible:
            continue
        check=min(eligible,key=lambda r:float(r["moving_p95_tre_mm"]))
        model,reg,_=restore(check["checkpoint"],data.geometry,root=OUT/"checkpoints")
        direct=lambda x,y:reg(pair_features(x,y))
        a,b,c=metrics(data,model,{mode:direct},threshold)
        for rows in (a,b,c):
            for row in rows:
                row["checkpoint"]=check["checkpoint"]
        bias.extend(a)
        tracking.extend(b)
        drift.extend(c)
    write("stationary_bias.csv",bias)
    write("temporal_tracking.csv",tracking)
    write("temporal_frames.csv",drift)
    (OUT/"temporal_gate.json").write_text(json.dumps(dict(threshold=threshold,source="Pilot 1 held-out validation Poisson pairs",
        inference_input="normalized latent distance and observed frames"),indent=2))


if __name__=="__main__":
    main()
