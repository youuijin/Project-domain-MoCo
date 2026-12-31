"""Train only the identified capture-range adjustment and its matched step control."""
import numpy as np
import torch

from ..background_robustness_comparison_pilot.learn import PromptTraining,direction
from ..direction_aware_geometric_motion_pilot.learn import train
from ..scalable_direction_aware_motion_pilot.learn import PairTargets
from .common import CHECKPOINTS,CONFIG,OUT,P5,save


def extend(rates):
    with np.load(OUT/"development_extension.npz") as f:
        y,p,family,targets=[f[k] for k in ("rates","poses","family","targets")]
    original=rates.expand
    a=np.arange(original,original+len(p),2)
    rates.relative=PairTargets(np.concatenate((rates.relative.matrices,p)),rates.device)
    rates.train_rate=torch.cat((rates.train_rate,torch.as_tensor(y,device=rates.device)))
    rates.pairs.extend(("train",i,i+1,j,h) for i,j,h in zip(a,family,targets,strict=True))
    rates.splits={"train":list(range(original+len(p)))}
    rates.expand=original+len(p)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    CHECKPOINTS.mkdir(exist_ok=True,parents=True)
    from shutil import copy2
    from .common import P4
    copy2(P4/"checkpoints"/"inference"/"geometry_B0_coarse.npz",CHECKPOINTS/"geometry_B0_coarse.npz")
    summary=[]
    for mode in ("matched_steps","extended_range"):
        rates=PromptTraining()
        rates.arm=4
        rates.replay=True
        if mode=="extended_range":
            extend(rates)
        for seed in (184111,184113,184117):
            name=f"{mode}_{seed}"
            source=P5/"checkpoints"/"inference"/f"B4_replay_{seed}.pt"
            state=torch.load(source,weights_only=True,map_location="cpu")
            dst=CHECKPOINTS/f"{name}.pt"
            if dst.exists():
                continue
            result=train(rates,seed,kind="antisymmetric",control="C2",weight=.15,
                         steps=CONFIG["trial_additional_steps"],initial=state,local_loss=direction)
            summary.append(dict(model=name,seconds=result["training_s"],steps=result["steps"],poses=rates.expand,
                                original_checkpoint=source.name))
            torch.save(result,CHECKPOINTS/f"{name}_learning.pt")
            package={key:result[key] for key in ("encoder","head","kind")}
            package.update(layout="B0_coarse",source=name,threshold=.01653,width=.00455)
            torch.save(package,dst)
            print("Mitigation",name,round(result["training_s"],2),flush=True)
        del rates
    save("mitigation_training.json",summary)


if __name__=="__main__":
    main()
