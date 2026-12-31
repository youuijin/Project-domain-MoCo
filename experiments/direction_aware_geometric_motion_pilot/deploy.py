"""Standalone relative pose estimation from two sparse observed frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..contrastive_projection_representation_pilot.encoder import ObservationPipeline
from ..motion_information_preservation_pilot.models import GroupedEncoder
from .geometric import PoseHead, se3


class Frozen:
    def __init__(self,directory,model,device="cuda:0"):
        root=Path(directory)
        state=torch.load(root/f"{model}.pt",map_location="cpu",weights_only=True)
        with np.load(root/f"geometry_{state['layout']}.npz") as file:
            geometry=dict(file)
        self.encoder=GroupedEncoder(64,geometry).to(device).eval()
        self.encoder.load_state_dict(state["encoder"])
        self.head=PoseHead(state["kind"]).to(device).eval()
        self.head.load_state_dict(state["head"])
        self.pipeline=ObservationPipeline(geometry,0,self.encoder)
        self.layout=state["layout"]
        self.device=torch.device(device)
        self.threshold=state["threshold"]
        self.width=state["width"]
        self.source=state["source"]

    @torch.inference_mode()
    def encode_sparse(self,ids,counts,exposure):
        return self.pipeline.encode(ids,counts,exposure)

    @torch.inference_mode()
    def encode_pooled(self,counts,exposure):
        a=torch.as_tensor(counts,dtype=torch.float32,device=self.device)
        e=torch.as_tensor(exposure,dtype=torch.float32,device=self.device).reshape(-1)
        return self.encoder(a.reshape(len(e),-1),e)

    @torch.inference_mode()
    def predict(self,a,b,gate="none"):
        vector=self.head.coordinates(a,b)
        distance=(torch.nn.functional.normalize(a)-torch.nn.functional.normalize(b)).norm(dim=-1)
        if gate=="hard":
            vector=vector*(distance>self.threshold)[...,None]
        elif gate=="soft":
            # Lie algebra weighting. Soft mode is deployed with antisymmetric models.
            if self.head.kind=="direct":
                raise ValueError("Soft Lie weighting requires a twist head.")
            factor=torch.sigmoid((distance-self.threshold)/self.width)
            vector=vector*factor[...,None]
        return se3(vector,twist=self.head.kind!="direct"),distance


def observed(path,exposure):
    with np.load(path) as f:
        ids,counts=f["indices"],f["counts"]
    if (ids.ndim!=1 or ids.shape!=counts.shape or not len(ids) or ids.dtype.kind not in "iu"
            or np.any(ids<0) or not np.isfinite(counts).all() or np.any(counts<=0) or not np.isfinite(exposure) or exposure<=0):
        raise ValueError("Provide one-dimensional valid LOR indices, positive counts and positive exposure.")
    return ids,counts,exposure


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--package",type=Path,required=True)
    args.add_argument("--model",required=True)
    args.add_argument("--reference",type=Path,required=True)
    args.add_argument("--moving",type=Path,required=True)
    args.add_argument("--reference-exposure",type=float,required=True)
    args.add_argument("--moving-exposure",type=float,required=True)
    args.add_argument("--device",default="cuda:0")
    args=args.parse_args()
    model=Frozen(args.package,args.model,args.device)
    a=model.encode_sparse(*observed(args.reference,args.reference_exposure))
    b=model.encode_sparse(*observed(args.moving,args.moving_exposure))
    motion,d=model.predict(a,b)
    print(json.dumps(dict(moving_from_reference=motion[0].cpu().tolist(),latent_distance=d.item()),allow_nan=False))


if __name__=="__main__":
    main()
