"""Observation-only pose inference from a compact, decoder-free package."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..contrastive_projection_representation_pilot.encoder import ObservationPipeline, head, pair_features
from .models import GroupedEncoder
from .native_geometry import cell_approximation, native_aggregate
from .native_models import MomentEncoder


class FrozenInference:
    def __init__(self,artifact,device):
        payload=torch.load(artifact,map_location="cpu",weights_only=True)
        self.device=torch.device(device)
        self.kind=payload["kind"]
        with np.load(artifact.parent/"scanner_geometry.npz") as data:
            geometry=dict(data)
        if self.kind in ("D1","D2","D3"):
            encoder=MomentEncoder(self.kind!="D2")
        else:
            encoder=GroupedEncoder(64,geometry,0,payload["input_mode"])
        encoder.load_state_dict(payload["encoder"])
        self.encoder=encoder.to(device).eval()
        self.grouped=ObservationPipeline(geometry,0,encoder)
        if self.kind in ("D2","D3"):
            with np.load(artifact.parent/"native_scanner_geometry.npz") as native:
                self.native={k:torch.as_tensor(native[k],device=device) for k in native.files}
        elif self.kind=="D1":
            self.cell_basis=torch.as_tensor(cell_approximation(geometry),device=device)
        self.pose=head(64).to(device).eval()
        self.pose.load_state_dict(payload["pose"])
        self.mean=payload["mean"].to(device)
        self.std=payload["std"].to(device)
        self.scale=payload["scale"].to(device)
        self.threshold=payload["threshold"]
        self.gated=payload["gated"]

    @torch.inference_mode()
    def encode(self,indices,counts,exposure):
        if self.kind in ("D2","D3"):
            ids,w,e=self.grouped.send_sparse(indices,counts,exposure)
            stats=native_aggregate(ids,w,self.native,torch)
            return self.encoder(stats.unsqueeze(0),e)
        if self.device.type=="cuda":
            ids,w,e=self.grouped.send_sparse(indices,counts,exposure)
            x=self.grouped.device_group(self.grouped.device_lookup(ids),w)
        else:
            x,e=self.grouped.send(self.grouped.group(self.grouped.lookup(indices),counts),exposure)
        if self.kind=="D1":
            x=torch.einsum("bvi,vic->bvc",x.reshape(-1,8,self.cell_basis.shape[1]),self.cell_basis)
        return self.encoder(x,e)

    @torch.inference_mode()
    def predict(self,reference,moving):
        distance=(torch.nn.functional.normalize(reference)-torch.nn.functional.normalize(moving)).norm(dim=-1)
        result=self.pose((pair_features(reference,moving)-self.mean)/self.std)
        if self.gated:
            result=torch.where((distance>self.threshold)[:,None],result,torch.zeros_like(result))
        return result/self.scale,distance


def load_observation(path,exposure):
    with np.load(path) as data:
        index=np.asarray(data["indices"])
        count=np.asarray(data["counts"])
    if index.ndim!=1 or not len(index) or index.shape!=count.shape or np.any(index<0) or not np.isfinite(count).all():
        raise ValueError("Expected finite one-dimensional sparse LOR indices and counts.")
    if index.dtype.kind not in "iu" or np.any(count<=0) or not np.isfinite(exposure) or exposure<=0:
        raise ValueError("Counts, integer indices and acquisition exposure must be valid.")
    return index,count,exposure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--moving",type=Path,required=True)
    parser.add_argument("--ref-exposure",type=float,required=True)
    parser.add_argument("--moving-exposure",type=float,required=True)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    model=FrozenInference(args.artifact,args.device)
    a=model.encode(*load_observation(args.reference,args.ref_exposure))
    b=model.encode(*load_observation(args.moving,args.moving_exposure))
    p,d=model.predict(a,b)
    value=p.cpu().numpy().ravel()
    print(json.dumps(dict(translation_mm=value[:3].tolist(),rotation_vector_rad=value[3:].tolist(),
                          distance=d.item(),convention="moving @ inverse(reference)"),allow_nan=False))


if __name__=="__main__":
    main()
