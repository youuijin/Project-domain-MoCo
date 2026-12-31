"""Matched independent Poisson pair evaluation and submillimeter strata."""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.evaluate import roc, specs
from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import marker_error, vector
from ..direction_aware_geometric_motion_pilot.evaluate import features, geometry, restore
from ..direction_aware_geometric_motion_pilot.geometric import ROT_SCALE
from ..direction_aware_geometric_motion_pilot.learn import Rates
from .common import CACHE, CKPT, CONFIG, OUT, P3, save, write

OLDER = {"A0": "A0", "A1": "A3", "A2": "A3_C2_e2e", "A3_fixed": "D512_fixed", "A3_scaled": "D512_scaled"}
ACTIVITY_VARIANTS = {"04alt":"activity_alt","18alt":"activity_18_alt"}


def checkpoints():
    files={key:[P3/"checkpoints"/f"{name}_{seed}.pt" for seed in CONFIG["seeds"]] for key,name in OLDER.items()}
    for path in CKPT.glob("*_184111.pt"):
        key=path.stem.rsplit("_",1)[0]
        extras=[CKPT/f"{key}_{seed}.pt" for seed in CONFIG["seeds"]]
        if all(p.exists() for p in extras):
            files[key]=extras
    return files


class Observations(Rates):
    """Use unchanged test poses; only simulation rates and grid choice vary."""
    def __init__(self, data, layout="coarse", subject="04"):
        super().__init__(data)
        self.layout=layout
        self.subject=subject
        if layout!="coarse":
            self.geometry=dict(np.load(CKPT/f"geometry_{layout}.npz"))

    def expected(self, name):
        if name not in self.caches:
            if self.layout=="coarse" and self.subject=="04":
                return super().expected(name)
            pattern=("resolution_04" if self.layout!="coarse" else
                     ACTIVITY_VARIANTS.get(self.subject,f"subject_{self.subject}"))
            directory=CACHE/pattern
            values=np.zeros((len(self.data.transforms),int(np.prod(self.geometry["shape0"]))),np.float32)
            for path in directory.glob("*.npz"):
                i=int(path.stem)
                if i<len(values):
                    with np.load(path) as archive:
                        values[i]=archive[self.layout]
            self.caches[name]=torch.as_tensor(values,device=self.device)
        return self.caches[name]


def thresholds(values, truth):
    rest=values[~truth]
    return {q:float(np.quantile(rest,1-q,method="higher")) for q in (.01,.05)}


def stats(a,b,pred,truth,rows,poisson_split,roi=None):
    size=np.asarray([r[3] for r in rows])
    pair=np.asarray([(r[4],r[5]) for r in rows])
    family=np.asarray([r[2] for r in rows])
    distances=(F.normalize(a)-F.normalize(b)).norm(dim=-1).cpu().numpy()
    p=pred.cpu().double().numpy()
    actual=vector(truth)*np.r_[np.ones(3),[ROT_SCALE]*3]
    model=vector(p)*np.r_[np.ones(3),[ROT_SCALE]*3]
    signed=np.sum(model*actual,axis=1)>0
    rotation_signed=np.sum(model[:,3:]*actual[:,3:],axis=1)>0
    magnitude=marker_error(p,np.eye(4),70)
    if roi is None:
        error=marker_error(p,truth,70)
        target_roi="six_point_70mm"
    else:
        delta=p[:,:3]-truth[:,:3]
        error=np.sqrt(np.maximum(0,np.einsum("nij,njk,nik->n",delta,roi,delta)))
        target_roi="subject_GM_WM"
    translation=np.linalg.norm(p[:,:3,3]-truth[:,:3,3],axis=1)
    geodesic=Rotation.from_matrix(p[:,:3,:3]@truth[:,:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
    for cr,cm in sorted(set(map(tuple,pair))):
        exposure=np.all(pair==[cr,cm],axis=1)
        for typ in ("all","rotation","translation","combined"):
            sub=exposure if typ=="all" else exposure&(family==typ)
            for stratum in ("all","small",.25,.5,1.,2.,5.):
                if stratum!="all" and typ not in ("translation","rotation"):
                    continue
                if stratum=="all":
                    scope=sub
                elif stratum=="small":
                    scope=sub&(size<=.5)
                else:
                    scope=sub&((size==0)|np.isclose(size,stratum))
                move=scope&(size>0)
                still=scope&~move
                if not np.any(move) or not np.any(still):
                    continue
                d=distances[scope]
                y=size[scope]>0
                cutoff=thresholds(d,y)
                area,pr=roc(y,d)
                yield dict(split=poisson_split,ref_count=cr,moving_count=cm,kind=typ,stratum=stratum,target_roi=target_roi,
                    observations=int(scope.sum()),moving=int(move.sum()),auc=area,auprc=pr,sensitivity_1pct=np.mean(d[y]>cutoff[.01]),
                    sensitivity_5pct=np.mean(d[y]>cutoff[.05]),matched_fpr_1=np.mean(d[~y]>cutoff[.01]),
                    matched_fpr_5=np.mean(d[~y]>cutoff[.05]),median_tre=np.median(error[move]),p95_tre=np.quantile(error[move],.95),
                    tre_le1=np.mean(error[move]<=1),median_translation_mm=np.median(translation[move]),
                    median_rotation_deg=np.median(geodesic[move]),signed_accuracy=np.mean(signed[move]),
                    signed_rotation_accuracy=np.mean(rotation_signed[move]),stationary_tre=np.median(error[still]),
                    stationary_fp_mag025=np.mean(magnitude[still]>.25),suppression_mag025=np.mean(magnitude[move]<.25),
                    magnitude_bias_mm=np.mean(magnitude[move]-size[move]))


@torch.inference_mode()
def compare(state,model,head,data,source,subject,split,seed):
    rows=specs(data,split,4)
    if not rows:
        return []
    a,b=features(source,model,rows,seed,"brainweb04" if subject=="04" else subject)
    _,p=head(a,b)
    references=data.transforms[[r[0] for r in rows]]
    t=data.transforms[[r[1] for r in rows]]@np.linalg.inv(references)
    roi_path=OUT/"subjects"/f"subject_{subject.replace('alt','_activity_alt')}_roi.npy"
    roi=None
    if subject not in ("04","shepp_logan") and roi_path.exists():
        # All rows use different reference poses. Carry each point moment into that reference.
        base=np.load(roi_path)
        roi=references@base@references.transpose(0,2,1)
    if roi is None:
        return list(stats(a,b,p,t,rows,split))
    # Keep the equal 70 mm comparison across subject changes, with actual anatomy as a second metric.
    common=list(stats(a,b,p,t,rows,split))
    for row in stats(a,b,p,t,rows,split,roi=roi):
        common.append(row)
    return common


def mean_p95(rows,tag,split="test"):
    a=[r["p95_tre"] for r in rows if r["model"]==tag and r["split"]==split and r["subject"]=="04" and
       r["kind"]=="all" and r["stratum"]=="all" and r["ref_count"]==r["moving_count"]==300000]
    return float(np.median(a)) if a else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("primary","subjects","all"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    data=Data("cuda:0")
    all_rows=[]
    stable=[]
    lookup={}
    for label,paths in checkpoints().items():
        if args.phase=="primary" and label not in {*OLDER.keys(),"A4_fixed","A4_scaled"}:
            continue
        if args.phase=="subjects" and label not in ("A4_fixed","A6_fixed","B2","B3"):
            continue
        for path in paths:
            payload=torch.load(path,map_location="cpu",weights_only=True)
            layout=payload.get("resolution","coarse")
            scenes=[("04","validation",191201),("04","test",191211),("04","composition",191222)]
            if layout=="coarse" and not label.startswith("small_"):
                scenes.append(("shepp_logan","test",191239))
            if args.phase in ("subjects","all") and layout=="coarse":
                for subject in ("06","18","20",*ACTIVITY_VARIANTS):
                    folder=CACHE/ACTIVITY_VARIANTS.get(subject,f"subject_{subject}")
                    held_out=data.audit["splits"]["validation" if subject=="06" else "test"]
                    if all((folder/f"{i:04d}.npz").exists() for i in held_out):
                        scenes.append((subject,"validation" if subject=="06" else "test",191211))
            if (layout,"04") not in lookup:
                lookup[layout,"04"]=Observations(data,layout)
            source=lookup[layout,"04"]
            state,model,head=restore(path,source.geometry,data.device)
            labels=dict(model=label,checkpoint=path.stem,layout=layout,seed=state["seed"],training_s=state["training_s"],
                        train_poses=state.get("expand") or 96,steps=state["steps"],head=state["kind"],
                        encoder_parameters=sum(p.numel() for p in model.parameters()),head_parameters=sum(p.numel() for p in head.parameters()))
            for name,split,seed in scenes:
                # Some holdout packages only contain test poses.
                if layout!="coarse" and split=="composition":
                    continue
                if (layout,name) not in lookup:
                    lookup[layout,name]=Observations(data,layout,"04" if name=="shepp_logan" else name)
                use=lookup[layout,name]
                with torch.inference_mode():
                    info=compare(state,model,head,data,use,name,split,seed)
                all_rows.extend(labels|dict(subject=name)|r for r in info)
            if layout=="coarse" and args.phase!="subjects":
                st=geometry(data,model,head,path.stem)
                st["model"]=label
                st["seed"]=state["seed"]
                stable.append(st)
            print("Evaluated",label,state["seed"],flush=True)
    primary=[r for r in all_rows if r["subject"] in ("04","shepp_logan") and r["stratum"]=="all"]
    if args.phase in ("subjects","all"):
        write("subject_generalization.csv",[r for r in all_rows if r["subject"] in ("04","06","18","20","shepp_logan")])
        write("activity_generalization.csv",[r for r in all_rows if r["subject"] in ("04","18",*ACTIVITY_VARIANTS) and r["stratum"]=="all"])
    if args.phase=="subjects":
        return
    write("integrated_model_comparison.csv",primary)
    write("pose_scaling.csv",[r for r in primary if r["model"].startswith(("A","B"))])
    write("small_rotation_sensitivity.csv",[r for r in all_rows if r["kind"] in ("rotation","translation") and
                                            r["stratum"]!="all" and r["subject"]=="04"])
    write("stationary_bias.csv",stable)
    if args.phase=="all":
        write("input_resolution_comparison.csv",[r for r in all_rows if r["model"].startswith("res_") or r["model"]=="A4_fixed"])
    stage= {name:mean_p95(primary,name,"validation") for name in checkpoints()}
    result=dict(validation_p95=stage,matched_512_direct=mean_p95(primary,"A3_fixed"),
                matched_512_antisymmetric=mean_p95(primary,"A4_fixed"),scaled_512_antisymmetric=mean_p95(primary,"A4_scaled"))
    save(f"evaluation_{args.phase}.json",result)


if __name__=="__main__":
    main()
