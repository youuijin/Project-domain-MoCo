"""Inference entry point for one native sparse acquisition and a locked prototype."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..direction_aware_geometric_motion_pilot.deploy import Frozen
from .common import xyzr,relative


class Tracker:
    """Only observed latent features and previously estimated poses enter the tracker."""
    def __init__(self,model,policy):
        if policy not in ("R0","R4","R5"):
            raise ValueError("Unsupported locked reference policy")
        self.model=model
        self.policy=policy
        self.index=-1
        self.last_switch=0
        self.bank=[]
        self.switches=[]
        self.scale=np.r_[np.ones(3),np.repeat(70*np.sqrt(2/3),3)]

    def pose(self,reference,moving):
        matrix,gap=self.model.predict(reference,moving)
        return matrix[0].cpu().double().numpy(),float(gap[0])

    @torch.inference_mode()
    def step(self,z,count):
        self.index+=1
        if not self.bank:
            self.bank=[(0,z,np.eye(4))]
            return np.eye(4),0.
        first=self.bank[0][1]
        fixed,gap=self.pose(first,z)
        if self.policy=="R0":
            return fixed,gap
        features=torch.cat([v for _,v,_ in self.bank])
        difference=(F.normalize(features,dim=-1)-F.normalize(z,dim=-1)).norm(dim=-1)
        key=int(torch.argmin(difference))
        _,latent,anchor=self.bank[key]
        p,_=self.pose(latent,z)
        estimate=p@anchor
        if self.policy=="R5" and np.linalg.norm(xyzr(relative(fixed,estimate))*self.scale)>1.25:
            estimate=fixed
        if self.index-self.last_switch>=4 and np.linalg.norm(xyzr(p)*self.scale)>3.5 and count>=180000:
            self.bank.append((self.index,z,estimate if self.policy=="R4" else fixed))
            if len(self.bank)>3:
                self.bank=self.bank[:1]+self.bank[-2:]
            self.last_switch=self.index
            self.switches.append(self.index)
        return estimate,gap


@torch.inference_mode()
def process(model,archive,policy):
    start=perf_counter()
    ids,counts,offsets=(archive[k] for k in ("indices","counts","offsets"))
    loading=perf_counter()-start
    tracker=Tracker(model,policy)
    estimates,gaps,counts_by_frame,timings=[],[],[],[]
    for start,end in zip(offsets[:-1],offsets[1:],strict=True):
        t=perf_counter()
        frame_count=int(counts[start:end].sum(dtype=np.int64))
        z=model.encode_sparse(ids[start:end],counts[start:end],1.)
        p,gap=tracker.step(z,frame_count)
        if model.device.type=="cuda":
            torch.cuda.synchronize()
        timings.append(perf_counter()-t)
        estimates.append(p)
        gaps.append(gap)
        counts_by_frame.append(frame_count)
    return np.stack(estimates),np.array(gaps),np.array(counts_by_frame),np.array(timings),loading,tracker.switches


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--observation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    final=json.loads((args.package/"protocol.json").read_text(encoding="utf-8"))
    model=Frozen(args.package,"prototype",args.device)
    with np.load(args.observation,allow_pickle=False) as f:
        result,_,_,_,_,switches=process(model,f,final["policy"])
    np.savez_compressed(args.output,relative_transform=result,reference_switches=switches)


if __name__=="__main__":
    main()
