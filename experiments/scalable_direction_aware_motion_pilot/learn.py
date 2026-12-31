"""Controlled anatomy, pose count, resolution and sampling ablations."""
import argparse

import numpy as np
import torch

from ..contrastive_projection_representation_pilot.learn import Data
from ..contrastive_projection_representation_pilot.poses import vector
from ..direction_aware_geometric_motion_pilot.geometric import ROT_SCALE
from ..direction_aware_geometric_motion_pilot.learn import train
from .common import CACHE, CKPT, CONFIG, P1, P2, P3
from .integrate import train_save


class PairTargets:
    """Evaluate only requested pair targets instead of allocating an N-by-N matrix."""
    def __init__(self, matrices, device):
        self.matrices=matrices
        self.inverse=np.linalg.inv(matrices)
        self.device=device

    def __getitem__(self,pair):
        a,b=pair
        t=self.matrices[b]@self.inverse[a]
        return torch.as_tensor(vector(t)*np.r_[np.ones(3),[ROT_SCALE]*3],dtype=torch.float32,device=self.device)


def prefix_bank(budget):
    d=np.load(CACHE/"poses.npz")
    return d["poses"],d["training"][:budget//2]


class Training:
    def __init__(self, budget, *, subjects=("04",), resolution="coarse", regime="balanced"):
        self.device="cuda:0"
        self.layout=resolution
        self.key=None
        self.joint=None
        self.expand=budget
        self.subjects=subjects
        self.regime=regime
        self.mapping=None
        if resolution=="coarse":
            self.geometry=dict(np.load(P1/"checkpoints/scanner_geometry.npz"))
        else:
            self.geometry=dict(np.load(CKPT/f"geometry_{resolution}.npz"))
        all_poses,pairs=prefix_bank(budget//len(subjects))
        previous_count=len(np.load(P1/"training_cache/transforms.npy"))
        older=np.load(P3/"training_cache/expanded_512.npz")["rates"]
        values=[]; matrices=[]; table=[]
        for subject in subjects:
            n=len(matrices)
            for a,b,family,h in pairs:
                for pos in (int(a),int(b)):
                    if subject=="05":
                        path=CACHE/"subject_05"/f"{pos:04d}.npz"
                        with np.load(path) as data:
                            y=data["coarse"]
                    elif resolution!="coarse":
                        with np.load(CACHE/"resolution_04"/f"{pos:04d}.npz") as data:
                            y=data[resolution]
                    elif pos<previous_count:
                        with np.load(P1/"training_cache"/f"brainweb04_{pos:03d}.npz") as data:
                            y=data["coarse"]*CONFIG["nominal_rate"]
                    elif pos<previous_count+416:
                        y=older[pos-previous_count]
                    else:
                        with np.load(CACHE/"extended_04"/f"{pos:04d}.npz") as data:
                            y=data["coarse"]
                    values.append(y)
                    matrices.append(all_poses[pos])
                a=len(matrices)-2
                repeats=5 if regime in ("oversample","multiscale") and family=="rotation" and float(h)<=.5 else 1
                table.extend(("train",a,a+1,family,float(h)) for _ in range(repeats))
            assert len(matrices)-n==budget//len(subjects)
        self.splits={"train":list(range(len(matrices)))}
        self.pairs=table
        self.relative=PairTargets(np.stack(matrices),self.device)
        self.train_rate=torch.as_tensor(np.stack(values),device=self.device)
        with np.load(P2/"training_cache/development.npz") as f:
            old_rates, labels=f["rates"],f["labels"]
        development=[]
        labels_all=[]
        for j,i in enumerate((0,12,24,36,48,60)):
            if resolution!="coarse":
                with np.load(CACHE/f"dev_resolution_04_{i}.npz") as f:
                    actual=f[resolution]
            else:
                actual=old_rates[j]
            if regime not in ("quarter","one"):
                development.append(actual)
                labels_all.append(labels[j])
            if regime in ("quarter","one","multiscale"):
                scales={"quarter":(.25,),"one":(1.,),"multiscale":(.25,1.)}[regime]
                with np.load(CACHE/f"dev_multiscale_04_{i}.npz") as f:
                    for h in scales:
                        development.append(np.concatenate((f[str(h)],actual[13:])))
                        labels_all.append(labels[j])
        self.dev=torch.as_tensor(np.stack(development),device=self.device)
        self.dev_labels=torch.as_tensor(np.stack(labels_all),dtype=torch.float32,device=self.device)

    def expected(self, name):
        assert name=="brainweb04"
        return self.train_rate

    def rng(self, seed):
        return torch.Generator(device=self.device).manual_seed(seed)

    def sample(self,rate,counts,rng):
        return torch.poisson(rate*counts[...,None]/CONFIG["nominal_rate"],generator=rng)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("expanded","subjects","resolution","small"))
    p.add_argument("--only",nargs="+")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.device_count()==1
    if args.stage=="expanded":
        plans=[(f"A{key}_{kind}",n,("04",),"coarse","balanced",steps) for key,n in ((5,1024),(6,2048))
               for kind,steps in (("fixed",CONFIG["matched_steps"]),("scaled",CONFIG["expanded_longer_steps"]))]
    elif args.stage=="subjects":
        plans=[("B2",512,("04","05"),"coarse","balanced",800),("B3",2048,("04","05"),"coarse","balanced",800)]
    elif args.stage=="resolution":
        plans=[(f"res_{r}",512,("04",),r,"balanced",800) for r in ("intermediate","fine")]
    else:
        plans=[(f"small_{r}",512,("04",),"coarse",r,800) for r in ("oversample","multiscale","quarter","one")]
    for label,budget,subjects,resolution,regime,steps in plans:
        if args.only and label not in args.only:
            continue
        rates=Training(budget,subjects=subjects,resolution=resolution,regime=regime)
        def trainer(source,seed,**kw):
            value=train(source,seed,**kw)
            return value|dict(resolution=resolution,subjects=list(subjects),sampling=regime)
        for seed in CONFIG["seeds"]:
            train_save(rates,label,seed,steps,trainer)
        del rates
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
