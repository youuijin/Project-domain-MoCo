"""Matched noisy pose, signed direction, and geometric-head diagnostics."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.evaluate import roc, specs
from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import marker_error, vector
from ..motion_information_preservation_pilot.common import AXES, full_matrix
from ..motion_information_preservation_pilot.information import noise_information
from ..motion_information_preservation_pilot.models import GroupedEncoder
from .common import CACHE, CFG, CKPT, OUT, PILOT2, emit, read, save_json
from .geometric import PoseHead, ROT_SCALE, se3, skew
from .learn import Rates


def restore(path,geometry,device):
    state=torch.load(path,map_location="cpu",weights_only=True)
    model=GroupedEncoder(64,geometry).to(device).eval()
    model.load_state_dict(state["encoder"])
    decoder=PoseHead(state["kind"]).to(device).eval()
    decoder.load_state_dict(state["head"])
    return state,model,decoder


def math_check():
    rng=np.random.default_rng(198114)
    test=rng.normal(size=(128,6))*np.r_[20,20,20,70,70,70]
    test=np.concatenate((np.zeros((1,6)),test,test[:12]*1e-7))
    raw=torch.as_tensor(test)
    actual=se3(raw).numpy()
    operators=np.zeros_like(actual)
    operators[:,:3,:3]=skew(raw[:,3:]/ROT_SCALE).numpy()
    operators[:,:3,3]=test[:,:3]
    expected=np.stack([expm(x) for x in operators])
    inverse=se3(-raw).numpy()@actual
    np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=1e-11)
    np.testing.assert_allclose(inverse,np.broadcast_to(np.eye(4),inverse.shape),atol=1e-11)
    point=np.r_[1.4,7.2,-2.5,1.]
    composed=(actual[2]@actual[1])@point
    np.testing.assert_allclose(composed,actual[2]@(actual[1]@point),atol=1e-11)
    assert np.linalg.norm((actual[1]@actual[2])@point-composed)>1e-3
    return dict(checkpoint="float64_SE3_vs_scipy_expm",examples=len(raw),identical_tre_mm=0.,
                reverse_max_matrix_error=np.max(np.abs(inverse-np.eye(4))),
                composition_error_mm=np.linalg.norm(composed-actual[2]@(actual[1]@point)),
                max_expm_error=np.max(np.abs(actual-expected)))


@torch.inference_mode()
def features(rates,model,rows,seed,phantom):
    keys=np.asarray([[a,b,r,m] for a,b,_,_,r,m,_ in rows],dtype=np.int64)
    expected=rates.expected(phantom)
    rng=rates.rng(seed)
    a_features,b_features=[],[]
    for block in np.array_split(keys,(len(keys)+63)//64):
        a,b,r,m=block.T
        left=torch.as_tensor(r,device=rates.device,dtype=torch.float32)
        right=torch.as_tensor(m,device=rates.device,dtype=torch.float32)
        a_features.append(model(rates.sample(expected[a],left,rng),left/CFG["nominal_rate"]))
        b_features.append(model(rates.sample(expected[b],right,rng),right/CFG["nominal_rate"]))
    return torch.cat(a_features),torch.cat(b_features)


def assay(pred,truth,distance,rows):
    nominal=np.asarray([[r[4],r[5]] for r in rows])
    family=np.asarray([r[2] for r in rows])
    magnitude=np.asarray([r[3] for r in rows])
    tre=marker_error(pred,truth,70)
    rotation=np.rad2deg(Rotation.from_matrix(pred[:,:3,:3]@truth[:,:3,:3].transpose(0,2,1)).magnitude())
    translation=np.linalg.norm(pred[:,:3,3]-truth[:,:3,3],axis=1)
    v_pred=vector(pred)*np.r_[np.ones(3),[ROT_SCALE]*3]
    v_truth=vector(truth)*np.r_[np.ones(3),[ROT_SCALE]*3]
    cos=np.sum(v_pred*v_truth,axis=1)/(np.linalg.norm(v_pred,axis=1)*np.linalg.norm(v_truth,axis=1)+1e-12)
    for r,m in sorted(set(map(tuple,nominal))):
        same=np.all(nominal==[r,m],axis=1)
        for k in ("all","translation","rotation","combined","small_rotation"):
            included=same if k=="all" else same&(family==("rotation" if k=="small_rotation" else k))
            if k=="small_rotation":
                included&=magnitude<=.5
            observed=magnitude[included]>0
            if not observed.any() or observed.all():
                continue
            y=distance[included]
            move=included&(magnitude>0)
            none=included&~move
            area,pr=roc(observed,y)
            cut=np.quantile(y[~observed],.95,method="higher")
            axis=np.argmax(abs(v_truth[move]),axis=1)
            v1=np.take_along_axis(v_pred[move],axis[:,None],axis=1).ravel()
            v2=np.take_along_axis(v_truth[move],axis[:,None],axis=1).ravel()
            yield dict(ref_count=r,moving_count=m,family=k,pairs=int(included.sum()),auroc=area,auprc=pr,
                sensitivity_5pct=float(np.mean(y[observed]>cut)),moving_median_tre_mm=np.median(tre[move]),
                moving_p95_tre_mm=np.quantile(tre[move],.95),median_rotation_deg=np.median(rotation[move]),
                median_translation_mm=np.median(translation[move]),signed_dominant_accuracy=np.mean(v1*v2>0),
                direction_cosine_median=np.median(cos[move]),signed_direction_accuracy=np.mean(cos[move]>0),
                stationary_tre_mm=np.median(tre[none]),same_pose_distance=np.median(distance[none]))


@torch.inference_mode()
def paired(data,rates,encoder,head,scenes):
    result=[]
    for split,phantom,scope,seed in scenes:
        rows=specs(data,split,4)
        if not rows:
            continue
        a,b=features(rates,encoder,rows,seed,phantom)
        _,pred=head(a,b)
        pred=pred.cpu().double().numpy()
        truth=data.transforms[[r[1] for r in rows]]@np.linalg.inv(data.transforms[[r[0] for r in rows]])
        dist=(F.normalize(a)-F.normalize(b)).norm(dim=-1).cpu().numpy()
        result.extend(dict(split=scope,phantom=phantom)|x for x in assay(pred,truth,dist,rows))
    return result


def pack_direction(no):
    return np.r_[[f"+{a}" for a in AXES],[f"-{a}" for a in AXES]][no]


@torch.inference_mode()
def local(data,model,head,checkpoint):
    sensitivity=[]
    confusions=[]
    cosines=[]
    for path in sorted((PILOT2/"training_cache").glob("diagnostic_brainweb04_*.npz")):
        pose=int(path.stem.rsplit("_",1)[1])
        with np.load(path) as f:
            rate=torch.as_tensor(f["coarse"][1],device=data.device)
        rng=data.rng(191102+pose)
        obs=torch.poisson(rate[:,None].expand(-1,128,-1),generator=rng)
        pooled=torch.cat([model(x,torch.ones(len(x),device=data.device)) for x in obs.flatten(0,1).split(64)])
        z=pooled.reshape(13,128,-1)
        latent=F.normalize(z,dim=-1).cpu().double().numpy()
        info,extra=noise_information(latent,.5)
        sensitivity.append(full_matrix(dict(checkpoint=checkpoint,pose_id=pose,repeats=128,step_mm=.5)|extra,info))
        jac=(latent[2::2].mean(1)-latent[1::2].mean(1)).T
        unit=jac/np.maximum(np.linalg.norm(jac,axis=0),1e-12)
        gram=unit.T@unit
        cosines.extend(dict(checkpoint=checkpoint,pose_id=pose,axis_a=AXES[i],axis_b=AXES[j],cosine=gram[i,j])
                       for i in range(6) for j in range(6))
        target=np.array([i//2+(6 if i%2==0 else 0) for i in range(12)])
        ref=z[0].repeat(12,1)
        v,_=head(ref,z[1:].flatten(0,1))
        v=v.cpu().numpy()
        a=np.argmax(abs(v),axis=1)
        a+=6*(np.take_along_axis(v,a[:,None],axis=1).ravel()<0)
        for i,c in enumerate(target):
            counts=np.bincount(a[i*128:(i+1)*128],minlength=12)
            confusions.extend(dict(checkpoint=checkpoint,pose_id=pose,true_direction=pack_direction(c),
                predicted_direction=pack_direction(j),samples=int(n)) for j,n in enumerate(counts))
    return sensitivity,confusions,cosines


@torch.inference_mode()
def geometry(data,encoder,decoder,checkpoint):
    rates=data.rates("brainweb04",0)
    anchors=np.asarray(CFG["pool_holdout_anchors"])
    y=rates[anchors].repeat_interleave(64,dim=0)*CFG["nominal_rate"]
    rng=data.rng(193071)
    a,b,c=[encoder(torch.poisson(y,generator=rng),torch.ones(len(y),device=y.device)) for _ in range(3)]
    va,ab=decoder(a,b)
    _,same=decoder(a,a)
    _,ba=decoder(b,a)
    _,bc=decoder(b,c)
    _,ac=decoder(a,c)
    def error(x,target):
        return marker_error(x.cpu().double().numpy(),target,70)
    eye=np.eye(4)
    stationary=error(ab,eye)
    returning=ba@ab
    values=va.cpu().numpy()
    return dict(checkpoint=checkpoint,examples=len(a),identical_tre_mm=np.max(error(same,eye)),
        reverse_matrix_error=float(torch.max(torch.abs(returning-torch.eye(4,device=y.device)))),
        reverse_tre_mm=np.median(error(returning,eye)),composition_error_mm=np.median(error(bc@ab,ac.cpu().numpy())),
        independent_stationary_median=np.median(stationary),independent_stationary_p95=np.quantile(stationary,.95),
        **{f"stationary_mean_{k}":v for k,v in zip(AXES,values.mean(0))},
        **{f"stationary_std_{k}":v for k,v in zip(AXES,values.std(0,ddof=1))})


def selection(rows):
    weights={}
    for name in ("A3","A3w075","A3w225"):
        values=[r["moving_p95_tre_mm"] for r in rows if r["tag"]==name and r["split"]=="validation" and r["family"]=="all"
                and r["ref_count"]==r["moving_count"]==300000]
        if len(values)==3:
            weights[name]=float(np.median(values))
    if weights:
        best=min(weights,key=weights.get)
        save_json("objective_selection.json",dict(validation_moving_p95_mm=weights,selected=best,
            old_fixed="A3",tested_weights=[.075,.15,.225],selection_data="validation only"))
        # Keep the pose-count experiment on the same direction-aware head at every size.
        # Geometric-head effects are estimated separately on the original pose split.
        save_json("expansion_selection.json",dict(tag=best,objective="A3",kind="direct",control="C0",
                                                  validation=weights,selection="A3 coefficient and head fixed"))


@torch.inference_mode()
def mixed_test(data):
    output=[]
    for tag in ("A0","A1","A2","A3","A4","A3_C2_e2e","A3_C3_e2e","A3_C4_e2e"):
        for seed in CFG["seeds"]:
            _,encoder,head=restore(CKPT/f"{tag}_{seed}.pt",data.geometry,data.device)
            for diagnostic in sorted(CACHE.glob("direction_mixed_*.npz")):
                idx=int(diagnostic.stem.rsplit("_",1)[1])
                with np.load(diagnostic) as d:
                    rate=torch.as_tensor(d["counts"],device=data.device)
                    t=d["transforms"]
                    labels=d["labels"]
                rng=data.rng(194208+idx)
                a=torch.poisson(rate[0].expand(12,64,-1),generator=rng)
                b=torch.poisson(rate[1:,None,:].expand(-1,64,-1),generator=rng)
                e=torch.ones((len(a)*a.shape[1]),device=data.device)
                za=encoder(a.flatten(0,1),e)
                zb=encoder(b.flatten(0,1),e)
                _,got=head(za,zb)
                got=got.cpu().double().numpy().reshape(12,64,4,4)
                v=vector(got)*np.r_[np.ones(3),[ROT_SCALE]*3]
                truth=vector(t)*np.r_[np.ones(3),[ROT_SCALE]*3]
                cos=np.sum(v*truth[:,None],axis=-1)/(np.linalg.norm(v,axis=-1)*np.linalg.norm(truth,axis=-1)[:,None]+1e-12)
                for i,label in enumerate(labels):
                    tre=marker_error(got[i],t[i],70)
                    output.append(dict(tag=tag,seed=seed,pose_id=idx,direction=label,
                        marker_mm=marker_error(t[i],np.eye(4),70),signed_cosine_median=np.median(cos[i]),
                        signed_accuracy=np.mean(cos[i]>0),median_tre_mm=np.median(tre),p95_tre_mm=np.quantile(tre,.95)))
    emit("arbitrary_motion_directions.csv",output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("core","objectives","layouts","expansion","directions"))
    args=parser.parse_args()
    if args.phase=="layouts" and (OUT/"pooling_learning_comparison.csv").exists():
        files=list(CKPT.glob("B*.pt"))
        completed={r["checkpoint"] for r in read("pooling_learning_comparison.csv")}
        if files and {f.stem for f in files}==completed and all(
                f.stat().st_mtime<=(OUT/"pooling_learning_comparison.csv").stat().st_mtime for f in files):
            print("Matched pooling evaluation is current.",flush=True)
            return
    torch.set_num_threads(2)
    data=Data("cuda:0")
    torch.set_float32_matmul_precision("high")
    if args.phase=="directions":
        mixed_test(data)
        return
    base=Rates(data)
    scenes=[("validation","brainweb04","validation",191201),("test","brainweb04","unseen_pose",191211),
            ("composition","brainweb04","unseen_combination",191222),("test","shepp_logan","phantom_holdout",191239)]
    objectives, heads, geometries, spectra, confusion, cosines, layout_rows, expanded=[],[],[math_check()],[],[],[],[],[]
    key=None
    for file in sorted(CKPT.glob("*.pt")):
        tag=file.stem.rsplit("_",1)[0]
        if args.phase in ("core","objectives") and not tag.startswith("A"):
            continue
        if args.phase=="objectives" and "_C" in tag:
            continue
        if args.phase=="layouts" and not tag.startswith("B"):
            continue
        if args.phase=="expansion" and not tag.startswith("D"):
            continue
        state=torch.load(file,map_location="cpu",weights_only=True)
        if state["joint"]:
            new=(state["joint"],state["layout"])
            if key!=new:
                active=Rates(data,*new)
                key=new
        else:
            active=base
        state,encoder,head=restore(file,active.geometry,data.device)
        metadata=dict(checkpoint=file.stem,tag=tag,seed=state["seed"],objective=state["objective"],
                      head_kind=state["kind"],layout=state["layout"],joint_partition=state["joint"],
                      pose_count=state["expand"] or 96,steps=state["steps"],training_s=state["training_s"])
        is_head="_C" in tag
        use=scenes if not is_head else scenes[:3]
        values=[metadata|x for x in paired(data,active,encoder,head,use)]
        if args.phase=="layouts":
            layout_rows.extend(values)
        elif args.phase=="expansion":
            expanded.extend(values)
        elif is_head:
            heads.extend(values)
            geometries.append(geometry(data,encoder,head,file.stem))
        else:
            objectives.extend(values)
            if tag in ("A0","A1","A2","A3","A4"):
                s,c,d=local(data,encoder,head,file.stem)
                spectra.extend(s)
                confusion.extend(c)
                cosines.extend(d)
            if tag in ("A0","A3"):
                geometries.append(geometry(data,encoder,head,file.stem))
        print("Evaluated",file.stem,flush=True)
    if args.phase in ("core","objectives"):
        # Original Pilot 2 weights are also replayed on the exact same held-out observations.
        replay=[]
        for name in ("M0","M3_separation"):
            for seed in CFG["seeds"]:
                raw=torch.load(PILOT2/"checkpoints"/f"{name}_{seed}.pt",map_location="cpu",weights_only=True)
                encoder=GroupedEncoder(64,data.geometry).to(data.device).eval()
                encoder.load_state_dict(raw["encoder"])
                head=PoseHead("direct").to(data.device).eval()
                head.network.load_state_dict(raw["joint_head"])
                replay.extend(dict(checkpoint=f"pilot2_{name}_{seed}",tag=f"pilot2_{name}",seed=seed,
                    objective=name,head_kind="direct",layout="B0_coarse",pose_count=96,steps=800)|r
                    for r in paired(data,base,encoder,head,scenes[:2]))
        emit("direction_objective_ablation.csv",objectives+replay)
        if args.phase=="core":
            emit("pose_head_comparison.csv",heads)
            from ..motion_information_preservation_pilot.temporal import original
            old_encoder,old_head,_=original(data)

            def prior_prediction(a,b):
                estimate=old_head(a,b)
                return estimate,se3(estimate,twist=False)

            geometries.append(geometry(data,old_encoder,prior_prediction,"pilot2_existing_frozen_probe"))
        emit("geometry_head_validation.csv",geometries)
        emit("local_direction_sensitivity.csv",spectra)
        emit("direction_confusion.csv",confusion)
        emit("direction_cosines.csv",cosines)
        selection(objectives)
        if args.phase=="objectives":
            return
        head_options={"A3":("direct","C0"),"A3_C2_e2e":("antisymmetric","C2"),
                      "A3_C3_e2e":("antisymmetric","C3"),"A3_C4_e2e":("antisymmetric","C4")}
        scores={}
        for tag in head_options:
            found=[r["moving_p95_tre_mm"] for r in objectives+heads if r["tag"]==tag and r["split"]=="validation" and
                   r["family"]=="all" and r["ref_count"]==r["moving_count"]==300000]
            if found:
                scores[tag]=float(np.median(found))
        save_json("head_validation_selection.json",dict(validation_p95_mm=scores,best=min(scores,key=scores.get)))
    elif args.phase=="layouts":
        emit("pooling_learning_comparison.csv",layout_rows)
    else:
        reference=json_data(OUT/"expansion_selection.json")["tag"]
        source="direction_objective_ablation.csv" if reference=="A3" else "pose_head_comparison.csv"
        comparison=[r for r in read(source) if r["tag"]==reference]
        emit("learning_curve.csv",comparison+expanded)


def json_data(path):
    import json
    return json.loads(Path(path).read_text())


if __name__=="__main__":
    main()
