"""Matched frozen-probe, local spectrum and pose evaluation."""

import argparse
import csv

import numpy as np
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.evaluate import (
    additional_pairs, probes, roc, specs, views,
)
from ..contrastive_projection_representation_pilot.encoder import pair_features
from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import marker_error, matrix
from .common import CACHE, CFG, OUT, SCALE, full_matrix, write
from .information import noise_information, restore, sample, selected_latents


def measure(rows,a,b,pose_outputs,transforms):
    y=np.asarray([r[3]>0 for r in rows])
    dist=torch.linalg.vector_norm(F.normalize(a)-F.normalize(b),dim=-1).cpu().numpy()
    nominal=np.array([(r[4],r[5]) for r in rows])
    family=np.asarray([r[2] for r in rows])
    magnitude=np.asarray([r[3] for r in rows])
    truth=transforms[[r[1] for r in rows]]@np.linalg.inv(transforms[[r[0] for r in rows]])
    results=[]
    for r,m in sorted(set(map(tuple,nominal))):
        matched=np.all(nominal==[r,m],axis=1)
        for group in ("all","translation","rotation","combined","small_rotation"):
            sel=matched if group=="all" else matched&(family==(group if group!="small_rotation" else "rotation"))
            if group=="small_rotation":
                sel&=magnitude<=.5
            dummy=y[sel]
            if not dummy.any() or dummy.all():
                continue
            score=dist[sel]
            auc,ap=roc(dummy,score)
            threshold=np.quantile(score[~dummy],.95,method="higher")
            noise=np.median(score[~dummy])
            for k,output in pose_outputs.items():
                prediction=matrix(output[sel]/SCALE)
                errors=marker_error(prediction,truth[sel],CFG["marker_radius_mm"])
                results.append(dict(ref_count=r,moving_count=m,family=group,head=k,auroc=auc,auprc=ap,
                    sensitivity_5pctFPR=np.mean(score[dummy]>threshold),realized_fpr=np.mean(score[~dummy]>threshold),
                    same_pose_noise_distance=noise,moving_distance=np.median(score[dummy]),pairs=len(errors),
                    all_median_tre_mm=np.median(errors),moving_median_tre_mm=np.median(errors[dummy]),
                    moving_p95_tre_mm=np.quantile(errors[dummy],.95),moving_le_1mm=np.mean(errors[dummy]<=1.)))
    return results


@torch.inference_mode()
def prediction(a,b,fit,reg):
    pair=pair_features(a,b)
    z=(pair-fit["mean"])/fit["std"]
    design=torch.cat((z,torch.ones((len(z),1),device=z.device)),dim=-1)
    outputs=dict(frozen_linear=design@fit["linear"],frozen_ridge=design@fit["ridge"],frozen_mlp=fit["pose"](z))
    if reg is not None:
        outputs["joint"]=reg(pair)
    return {k:v.cpu().numpy() for k,v in outputs.items()}


@torch.inference_mode()
def sensitivity(data,name,model):
    rows=[]
    for file in sorted(CACHE.glob("diagnostic_brainweb04_*")):
        pose=int(file.stem.rsplit("_",1)[1])
        with np.load(file) as bank:
            rate=torch.as_tensor(bank["coarse"][1],device=data.device)
        obs=sample(rate,CFG["poisson_repeats"],data.rng(CFG["seed"]+pose))
        latent,_=selected_latents(rate,obs,model,None,data.rng(CFG["seed"]+pose+1))
        latent=F.normalize(latent,dim=-1).cpu().double().numpy()
        info,extra=noise_information(latent,.5)
        rows.append(full_matrix(dict(checkpoint=name,pose_id=pose,displacement_mm=.5)|extra,info))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix",nargs="+")
    args=parser.parse_args()
    torch.set_num_threads(2)
    data=Data("cuda:0")
    torch.set_float32_matmul_precision("high")
    seed=CFG["seed"]
    train=additional_pairs(data,np.random.default_rng(seed+4),1536)
    test=specs(data,"test",6)
    val=specs(data,"validation",4)
    def previous(file):
        if args.prefix and (OUT/file).exists():
            with (OUT/file).open() as f:
                return [row for row in csv.DictReader(f) if not any(row["checkpoint"].startswith(p) for p in args.prefix)]
        return []
    probes_rows=previous("observability_learning.csv")+previous("autoencoder_comparison.csv")
    local=previous("trained_local_sensitivity.csv")
    for file in sorted((OUT/"checkpoints").glob("*.pt")):
        name=file.stem
        if not (name.startswith("M") or name.startswith("AE")) or (args.prefix and not any(name.startswith(p) for p in args.prefix)):
            continue
        if name.endswith("_probe"):
            continue
        saved=torch.load(file,map_location="cpu",weights_only=True)
        model,reg,layout=restore(name,data.geometry,root=OUT/"checkpoints")
        a,b=views(data,model,0,train,seed+5)
        fit=probes(data,a,b,train)
        safe={k:v.state_dict() if isinstance(v,torch.nn.Module) else v.cpu() for k,v in fit.items()}
        torch.save(safe,OUT/"checkpoints"/f"{name}_probe.pt")
        dev_a,dev_b=views(data,model,0,val,seed+8)
        norm=(F.normalize(dev_a)-F.normalize(dev_b)).norm(dim=-1).cpu().numpy()
        idx=[r[3]==0 and r[4]==r[5]==300000 for r in val]
        threshold=np.quantile(norm[idx],.95,method="higher")
        for scope,phantom,source,draw_seed in (
            ("validation","brainweb04",val,seed+8),
            ("unseen_pose","brainweb04",test,seed+9),
            ("unseen_phantom","modified_shepp_logan",test,seed+10)):
            a,b=views(data,model,layout,source,draw_seed,phantom)
            found=measure(source,a,b,prediction(a,b,fit,reg),data.transforms)
            tag=dict(checkpoint=name,model=saved["objective"],seed=saved["seed"],split=scope,validation_threshold=threshold,
                     reconstruction_deviance=saved["reconstruction_deviance"],training_s=saved["training_s"],
                     local_host_dispatch_s=saved["local_host_dispatch_s"],peak_training_mib=saved["peak_allocated_mib"])
            probes_rows.extend(tag|row for row in found)
        local.extend(dict(model=saved["objective"],seed=saved["seed"])|r for r in sensitivity(data,name,model))
        print(name,"evaluated",flush=True)
        for path,found in (
            ("observability_learning.csv",[row for row in probes_rows if row["model"].startswith("M")]),
            ("autoencoder_comparison.csv",[row for row in probes_rows if row["model"].startswith("AE")]),
            ("trained_local_sensitivity.csv",local)):
            if found:
                write(path,found)


if __name__=="__main__":
    main()
