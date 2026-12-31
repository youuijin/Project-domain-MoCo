"""Differentiable SE(3) heads with deterministic identity and reversal."""
import math
import torch
from torch import nn

from ..contrastive_projection_representation_pilot.encoder import head, pair_features

ROT_SCALE = 70 * math.sqrt(2 / 3)


def skew(w):
    x,y,z=w.unbind(-1)
    o=torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),dim=-1).reshape(*w.shape[:-1],3,3)


def se3(raw, *, twist=True):
    """Coordinates are [translation in mm, rotation in mm-equivalent]."""
    w=raw[...,3:]/ROT_SCALE
    a=skew(w)
    aa=a@a
    theta=torch.linalg.vector_norm(w,dim=-1)
    ts=theta.square()
    one=torch.sinc(theta/torch.pi)
    two=.5*torch.sinc(theta/(2*torch.pi)).square()
    small=ts<1e-4
    three=torch.where(small,1/6-ts/120+ts.square()/5040,
                      (1-one)/torch.where(small,torch.ones_like(ts),ts))
    identity=torch.eye(3,device=raw.device,dtype=raw.dtype)
    rotation=identity+one[...,None,None]*a+two[...,None,None]*aa
    t=raw[...,:3,None]
    if twist:
        t=(identity+two[...,None,None]*a+three[...,None,None]*aa)@t
    upper=torch.cat((rotation,t),dim=-1)
    bottom=torch.zeros_like(upper[...,:1,:])
    bottom[...,0,3]=1
    return torch.cat((upper,bottom),dim=-2)


class PoseHead(nn.Module):
    def __init__(self,kind,dimension=64):
        super().__init__()
        self.kind=kind
        if kind=="odd":
            self.network=nn.Sequential(nn.Linear(dimension,96,bias=False),nn.Tanh(),nn.Linear(96,6,bias=False))
        else:
            self.network=head(dimension)

    def coordinates(self,a,b):
        if self.kind=="odd":
            return self.network(b-a)
        result=self.network(pair_features(a,b))
        if self.kind=="antisymmetric":
            result=.5*(result-self.network(pair_features(b,a)))
        return result

    def forward(self,a,b):
        raw=self.coordinates(a,b)
        transform=se3(raw,twist=self.kind!="direct")
        physical=torch.cat((transform[...,:3,3],raw[...,3:]),dim=-1)
        return physical,transform
