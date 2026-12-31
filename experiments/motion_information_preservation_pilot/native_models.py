"""Compact encoders for exact and cell-approximated geometry moments."""

import torch
from torch import nn


class MomentEncoder(nn.Module):
    def __init__(self, learned, dim=64):
        super().__init__()
        self.learned=learned
        self.basis=nn.Linear(25,25,bias=False) if learned else nn.Identity()
        self.latent=nn.Sequential(nn.Linear(201,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,dim))
        if learned:
            with torch.no_grad():
                self.basis.weight.copy_(torch.eye(25))

    def forward(self,moments,exposure):
        total=moments[:,:,-1].sum(-1,keepdim=True).clamp_min(1)
        coefficients=self.basis(moments/total[:,:,None])
        metadata=torch.log((total+1)/(300000*exposure[:,None]))
        return self.latent(torch.cat((coefficients.flatten(1)*8,metadata),dim=-1))
