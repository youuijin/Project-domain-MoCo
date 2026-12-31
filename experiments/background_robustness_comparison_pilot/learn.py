"""Fit the existing projection encoder under explicit prompt background conditions."""
import argparse
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from ..direction_aware_geometric_motion_pilot.learn import train
from ..scalable_direction_aware_motion_pilot.common import CKPT as PRIOR
from ..scalable_direction_aware_motion_pilot.learn import Training
from .common import OUT, PACKAGE, PILOT4, RATE, SEEDS


class PromptTraining(Training):
    def __init__(self):
        super().__init__(2048)
        with np.load(OUT/"background_profiles.npz") as f:
            self.profiles=torch.as_tensor(np.stack([f["random"],f["scatter"]]),device=self.device)
        self.fixed=torch.tensor([[0.,0.],[.10,0.],[0.,.20],[.10,.20]],device=self.device)
        self.candidates=torch.cartesian_prod(torch.tensor([0.,.05,.10,.20],device=self.device),
                                            torch.tensor([0.,.10,.20,.30],device=self.device))
        self.arm=0
        self.replay=False

    def draw(self,rate,count,generator,*,shared_fraction=False):
        if self.arm<4:
            fractions=self.fixed[self.arm]
        else:
            size=() if shared_fraction else rate.shape[:-1]
            fractions=self.candidates[torch.randint(len(self.candidates),size,generator=generator,device=self.device)]
            if self.replay:
                keep=torch.rand(size,device=self.device,generator=generator)>.5
                fractions=fractions*keep[...,None]
        ratio=fractions/(1-fractions.sum(dim=-1,keepdim=True))
        background=ratio@self.profiles*RATE
        return torch.poisson((rate+background)*(count[...,None]/RATE),generator=generator)

    def sample(self,rate,counts,rng):
        return self.draw(rate,counts,rng)


def direction(encoder,rates,n,noise,mode):
    points=rates.dev[n,:13,None,:].expand(-1,4,-1)
    counts=torch.full((13,4),RATE,device=rates.device)
    x=rates.draw(points,counts,noise,shared_fraction=rates.arm!=5)
    z=F.normalize(encoder(x.flatten(0,1),torch.ones(52,device=rates.device)),dim=-1).reshape(13,4,-1)
    jac=(z[2::2].mean(1)-z[1::2].mean(1)).T
    unit=F.normalize(jac,dim=0)
    return (unit.T@unit-torch.eye(6,device=rates.device)).square().sum()/30-.15*jac.square().sum(0).mean()


def export_original():
    for seed in SEEDS:
        state=torch.load(PRIOR/f"A6_scaled_{seed}.pt",weights_only=True,map_location="cpu")
        label=f"B0_original_{seed}"
        frozen={key:state[key] for key in ("encoder","head","kind")}
        frozen.update(layout="B0_coarse",source=label,threshold=0.,width=1.)
        torch.save(frozen,PACKAGE/f"{label}.pt")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=800)
    parser.add_argument("--only",nargs="+")
    parser.add_argument("--export-original",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.device_count()==1
    PACKAGE.mkdir(parents=True,exist_ok=True)
    shutil.copy2(PILOT4/"checkpoints"/"inference"/"geometry_B0_coarse.npz",PACKAGE/"geometry_B0_coarse.npz")
    export_original()
    if args.export_original:
        return
    rates=PromptTraining()
    for arm,scheme in [(3,"tuned"),(4,"tuned"),(5,"tuned"),(1,"tuned"),(2,"tuned"),(0,"tuned"),
                       (3,"scratch"),(4,"scratch"),(4,"no_direction"),(4,"direct"),(4,"replay")]:
        label=f"B{arm}_{scheme}"
        if args.only and label not in args.only:
            continue
        rates.arm=arm
        rates.replay=scheme=="replay"
        for seed in SEEDS:
            path=PACKAGE/f"{label}_{seed}.pt"
            if path.exists():
                continue
            initial=torch.load(PRIOR/f"A6_scaled_{seed}.pt",weights_only=True,map_location="cpu") if scheme in ("tuned","replay") else None
            state=train(rates,seed,kind="direct" if scheme=="direct" else "antisymmetric",control="C2",
                        weight=0. if scheme=="no_direction" else .15,steps=args.steps,initial=initial,local_loss=direction)
            state.update(layout="B0_coarse",source=f"{label}_{seed}",threshold=0.,width=1.,arm=arm,training=scheme)
            torch.save(state,PACKAGE.parent/path.name)
            frozen={key:state[key] for key in ("encoder","head","kind","layout","source","threshold","width")}
            temp=path.with_suffix(".partial")
            torch.save(frozen,temp)
            temp.replace(path)
            print(path.stem,round(state["training_s"],2),flush=True)


if __name__=="__main__":
    main()
