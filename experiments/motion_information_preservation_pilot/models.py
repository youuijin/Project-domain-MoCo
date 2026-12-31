"""Controlled input normalization for the same Pilot 1 R1 encoder."""

import torch

from ..contrastive_projection_representation_pilot.encoder import Encoder


class GroupedEncoder(Encoder):
    def __init__(self,dimension,geometry,layout=0,input_mode="sqrt_normalized"):
        super().__init__("R1",dimension,geometry,layout)
        self.input_mode=input_mode

    def forward(self,y,exposure):
        if self.input_mode=="sqrt_normalized":
            return super().forward(y,exposure)
        count=y.sum(-1,keepdim=True)
        exposure=exposure.reshape(-1,1)
        meta=torch.cat((exposure.log(),((count+1)/(300000*exposure)).log()),dim=-1)
        if self.input_mode=="raw_with_exposure":
            values=y*(self.views/300000)
        elif self.input_mode=="total_normalized":
            values=y/count.clamp_min(1)*self.views
            meta=torch.cat((meta[:,:1],torch.zeros_like(meta[:,1:])),dim=-1)
        else:
            raise ValueError(self.input_mode)
        return self.output(torch.cat((self.compress(values),meta),dim=-1))
