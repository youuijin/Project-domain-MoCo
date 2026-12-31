"""Train matched D0–D3 inputs on the same independent native Poisson observations."""

from time import perf_counter

import argparse
import numpy as np
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.encoder import Encoder, head, pair_features
from ..contrastive_projection_representation_pilot.learn import Data
from .common import CACHE, CFG, OUT, full_matrix, write
from .evaluate import measure
from .native_geometry import cell_approximation
from .native_models import MomentEncoder
from .train import pair_schedule
from .information import noise_information


def observations(data):
    n=len(data.transforms)
    coarse=np.zeros((n,4,13824),dtype=np.float32)
    native=np.zeros((n,4,8,25),dtype=np.float32)
    cell=np.zeros_like(native)
    basis=torch.as_tensor(cell_approximation(data.geometry),device=data.device)
    for p in CACHE.glob("native_[0-9][0-9][0-9].npz"):
        idx=int(p.stem.rsplit("_",1)[1])
        with np.load(p) as bag:
            coarse[idx],native[idx]=bag["coarse"],bag["native"]
            x=torch.as_tensor(coarse[idx],device=data.device).reshape(4,8,-1)
            cell[idx]=torch.einsum("bvi,vic->bvc",x,basis).cpu().numpy()
    return {key:torch.as_tensor(v,device=data.device) for key,v in zip(("D0","D1","D2","D3"),(coarse,cell,native,native))}


def design(data,split):
    entries=[]
    for kind,a,b,f,v in data.audit["pairs"]:
        if kind!=split:
            continue
        for sample in range(4):
            entries.extend(((a,a,f,0.,300000,300000,sample),(a,b,f,v,300000,300000,sample)))
    return entries


def make_model(data,kind):
    return Encoder("R1",64,data.geometry,0) if kind=="D0" else MomentEncoder(kind!="D2")


def fit(data,source,kind,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    module=make_model(data,kind).to(data.device)
    reg=head(64).to(data.device)
    optimizer=torch.optim.AdamW(list(module.parameters())+list(reg.parameters()),lr=.0015,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,CFG["train_steps"],eta_min=.00015)
    train=np.array(data.audit["splits"]["train"])
    tab=np.asarray([row[1:] for row in data.audit["pairs"] if row[0]=="train"])
    for _ in range(CFG["train_steps"]):
        a,b=pair_schedule(tab,rng,36,True).T
        static=rng.choice(train,6)
        a,b=np.r_[a,static],np.r_[b,static]
        flip=rng.random(len(a))<.5
        a,b=np.where(flip,b,a),np.where(flip,a,b)
        r=rng.integers(4,size=len(a))
        m=(r+rng.integers(1,4,size=len(a)))%4
        inputs=torch.cat((source[a,r],source[b,m]))
        a_features,b_features=module(inputs,torch.ones(len(inputs),device=data.device)).chunk(2)
        loss=F.smooth_l1_loss(reg(pair_features(a_features,b_features)),data.relative[a,b],beta=.5)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    return module.eval(),reg.eval()


@torch.inference_mode()
def stats(data,source,module,reg,kind,seed,start,scope):
    rows=design(data,scope)
    a,b,rep=np.array([[r[0],r[1],r[6]] for r in rows]).T
    za,zb=[],[]
    for block in np.array_split(np.arange(len(a)),16):
        za.append(module(source[a[block],rep[block]],torch.ones(len(block),device=data.device)))
        zb.append(module(source[b[block],(rep[block]+1)%4],torch.ones(len(block),device=data.device)))
    a,b=torch.cat(za),torch.cat(zb)
    outputs={"joint":reg(pair_features(a,b)).cpu().numpy()}
    tag=dict(model=kind,seed=seed,split=scope,parameters=sum(p.numel() for p in module.parameters()),
             pose_parameters=sum(p.numel() for p in reg.parameters()),training_s=perf_counter()-start,
             peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return [tag|row for row in measure(rows,a,b,outputs,data.transforms)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    data=Data("cuda:0")
    if args.local:
        local_spectra(data)
        return
    sources=observations(data)
    rows=[]
    for kind,source in sources.items():
        for seed in CFG["training_seeds"]:
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            module,reg=fit(data,source,kind,seed)
            for scope in ("validation","test"):
                rows+=stats(data,source,module,reg,kind,seed,start,scope)
            torch.save(dict(model=kind,seed=seed,encoder=module.cpu().state_dict(),joint_head=reg.cpu().state_dict(),
                            dim=64,layout=0),OUT/"checkpoints"/f"{kind}_{seed}.pt")
            print(kind,seed,round(perf_counter()-start,2),flush=True)
            write("native_geometry_comparison.csv",rows)


@torch.inference_mode()
def local_spectra(data):
    rows=[]
    basis=torch.as_tensor(cell_approximation(data.geometry),device=data.device)
    for file in sorted(CACHE.glob("native_local_*.npz")):
        pose_id=int(file.stem.rsplit("_",1)[1])
        with np.load(file) as expected:
            coarse=torch.as_tensor(expected["coarse"],device=data.device)
            native=torch.as_tensor(expected["native"],device=data.device)
        inputs=dict(D0=coarse,D1=torch.einsum("bnvi,vic->bnvc",coarse.reshape(13,32,8,-1),basis),
                    D2=native,D3=native)
        for name,x in inputs.items():
            for seed in CFG["training_seeds"]:
                saved=torch.load(OUT/"checkpoints"/f"{name}_{seed}.pt",map_location=data.device,weights_only=True)
                encoder=make_model(data,name).to(data.device).eval()
                encoder.load_state_dict(saved["encoder"])
                value=F.normalize(encoder(x.flatten(0,1),torch.ones(416,device=data.device)),dim=-1)
                info,extra=noise_information(value.reshape(13,32,64).cpu().double().numpy(),.5,.5)
                rows.append(full_matrix(dict(model=name,seed=seed,pose_id=pose_id,displacement_mm=.5)|extra,info))
    write("native_geometry_local_sensitivity.csv",rows)


if __name__=="__main__":
    main()
