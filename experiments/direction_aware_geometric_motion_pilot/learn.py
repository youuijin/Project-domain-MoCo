"""Matched direction objectives and geometric-head training."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.learn import Data
from ..motion_information_preservation_pilot.models import GroupedEncoder
from ..motion_information_preservation_pilot.train import pair_schedule
from .common import CACHE, CFG, CKPT, OUT, PILOT1, PILOT2, emit
from .geometric import PoseHead, ROT_SCALE


def local_objective(encoder, rates, noise, mode):
    sample=torch.poisson(rates[:,None,:].expand(-1,4,-1),generator=noise)
    latent=F.normalize(encoder(sample.flatten(0,1),torch.ones(52,device=rates.device)),dim=-1).reshape(13,4,-1)
    jac=(latent[2::2].mean(1)-latent[1::2].mean(1)).T
    eye=torch.eye(6,device=rates.device)
    if mode=="A4":
        variance=(latent-latent.mean(1,keepdim=True)).square().sum((0,1))/39
        whitened=jac/(.7*variance+.3*variance.mean()+1e-5).sqrt()[:,None]
        return -torch.linalg.slogdet(eye+.1*whitened.T@whitened)[1]/6
    unit=F.normalize(jac,dim=0)
    return (unit.T@unit-eye).square().sum()/30-.15*jac.square().sum(0).mean()


def sum_atoms(values,mapping):
    out=values.new_zeros((*values.shape[:-1],13824))
    return out.scatter_add_(-1,mapping.expand_as(values),values)


class Rates:
    """Experimental rates. Standalone inference does not import this class."""
    def __init__(self,data,joint=None,layout=None,expand=0):
        self.data=data
        self.device=data.device
        self.expand=expand
        self.geometry=data.geometry
        self.layout=layout or "B0_coarse"
        self.key=joint
        self.mapping=None
        self.caches={}
        self.transforms=data.transforms
        self.pairs=data.audit["pairs"]
        self.splits=data.audit["splits"]
        self.relative=data.relative
        dev=dict(np.load(PILOT2/"training_cache/development.npz"))
        self.dev_labels=torch.as_tensor(dev["labels"],device=self.device,dtype=torch.float32)
        if joint:
            edges=dict(np.load(CACHE/f"marginals_{joint}.npz"))
            use="base" if self.layout=="B0_coarse" else "selected"
            self.mapping=torch.as_tensor(edges[use],dtype=torch.long,device=self.device)
            self.geometry=dict(np.load(CKPT/f"geometry_{self.layout}.npz"))
            self.dev=torch.as_tensor(np.stack([np.load(CACHE/f"joint_dev_{i}.npz")[joint] for i in (0,12,24,36,48,60)]),
                                      device=self.device)
        else:
            self.dev=torch.as_tensor(dev["rates"],device=self.device)
        if expand:
            path=CACHE/f"expanded_{expand}.npz"
            with np.load(path) as file:
                self.extra=torch.as_tensor(file["rates"],device=self.device)
                self.transforms=np.concatenate((self.transforms,file["poses"]))
                actual=file["pairs"]
            self.pairs=self.pairs+[("train",int(a)+len(data.transforms),int(b)+len(data.transforms),family,float(m))
                                   for a,b,family,m in actual]
            self.splits=dict(self.splits)
            self.splits["train"]=self.splits["train"]+list(range(len(data.transforms),len(self.transforms)))
            from ..contrastive_projection_representation_pilot.poses import vector
            relative=self.transforms[None,:]@np.linalg.inv(self.transforms[:,None])
            self.relative=torch.as_tensor(vector(relative)*np.r_[np.ones(3),[ROT_SCALE]*3],
                                          dtype=torch.float32,device=self.device)

    def expected(self,name):
        if name not in self.caches:
            if self.key:
                ids=sorted({i for k,v in self.splits.items() if k!="diagnostic" for i in v}) if name=="brainweb04" else self.splits["test"]
                a=np.zeros((len(self.transforms),len(self.mapping)),np.float32)
                for i in ids:
                    with np.load(CACHE/f"joint_{name}_{i}.npz") as file:
                        a[i]=file[self.key]
                rate=torch.as_tensor(a,device=self.device)
            else:
                rate=self.data.rates("brainweb04" if name=="brainweb04" else "modified_shepp_logan",0)*CFG["nominal_rate"]
                if self.expand and name=="brainweb04":
                    rate=torch.cat((rate,self.extra))
            self.caches[name]=rate
        return self.caches[name]

    def sample(self,rate,counts,noise):
        y=torch.poisson(rate*counts[...,None]/CFG["nominal_rate"],generator=noise)
        return y if self.mapping is None else sum_atoms(y,self.mapping)

    def rng(self,seed):
        return torch.Generator(device=self.device).manual_seed(seed)


def supervised_pairs(tab,train,rng,balanced):
    a,b=pair_schedule(tab,rng,36,balanced).T
    flip=rng.random(len(a))<.5
    a,b=np.where(flip,b,a),np.where(flip,a,b)
    if balanced:
        stationary=rng.choice(train,6)
        return np.r_[a,stationary],np.r_[b,stationary]
    b[:6]=a[:6]
    b[6:12]=rng.choice(train,6)
    return a,b


def regularizer(encoder,rates,n,noise,mode):
    if rates.mapping is None:
        return local_objective(encoder,rates.dev[n,:13],noise,mode)
    points=rates.dev[n,:13]
    count=torch.full((13,4),CFG["nominal_rate"],device=rates.device)
    raw=rates.sample(points[:,None].expand(-1,4,-1),count,noise)
    latent=F.normalize(encoder(raw.flatten(0,1),torch.ones(52,device=rates.device)),dim=-1).reshape(13,4,-1)
    jac=(latent[2::2].mean(1)-latent[1::2].mean(1)).T
    unit=F.normalize(jac,dim=0)
    return (unit.T@unit-torch.eye(6,device=rates.device)).square().sum()/30-.15*jac.square().sum(0).mean()


def train(rates,seed,objective="A3",weight=.15,kind="direct",control="C0",frozen=None,steps=None,
          initial=None,local_loss=None):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    noise=rates.rng(seed+1)
    extra=rates.rng(seed+379)
    encoder=GroupedEncoder(64,rates.geometry).to(rates.device)
    reg=PoseHead(kind).to(rates.device)
    if initial is not None:
        encoder.load_state_dict(initial["encoder"])
        reg.load_state_dict(initial["head"])
    if frozen is not None:
        encoder.load_state_dict(frozen)
        encoder.requires_grad_(False)
    encoder_params=list(encoder.parameters()) if frozen is None else []
    params=encoder_params+list(reg.parameters())
    optimizer=torch.optim.AdamW(params,lr=.0014,weight_decay=.001)
    steps=steps or CFG["steps"]
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00015)
    positions=np.array(rates.splits["train"])
    tab=np.array([r[1:] for r in rates.pairs if r[0]=="train"])
    expected=rates.expected("brainweb04")
    clock=perf_counter()
    log=[]
    for i in range(steps):
        balanced=objective!="A0"
        a,b=supervised_pairs(tab,positions,rng,balanced)
        ref,mov=expected[a],expected[b]
        target=rates.relative[a,b]
        n=int(rng.integers(len(rates.dev)))
        if balanced:
            index=rng.integers(13,21,size=6)
            ref=torch.cat((ref,rates.dev[n,0].expand(6,-1)))
            mov=torch.cat((mov,rates.dev[n,index]))
            target=torch.cat((target,rates.dev_labels[n,index]))
        ca=rng.choice(CFG["counts"],len(ref))
        cb=np.where(rng.random(len(ref))<.65,ca,rng.choice(CFG["counts"],len(ref)))
        c=torch.as_tensor(np.r_[ca,cb],device=rates.device,dtype=torch.float32)
        pooled=rates.sample(torch.cat((ref,mov)),c,noise)
        za,zb=encoder(pooled,c/CFG["nominal_rate"]).chunk(2)
        if kind=="direct":
            # Retain the original pose-loss computation and avoid unused matrices.
            pred=reg.coordinates(za,zb)
            tab_pose=None
        else:
            pred,tab_pose=reg(za,zb)
        pose_loss=F.smooth_l1_loss(pred,target,beta=.5)
        loss=pose_loss
        auxiliary=None
        if objective=="A2":
            positive=rates.sample(ref,c[:len(ref)],extra)
            repeat=encoder(positive,c[:len(ref)]/CFG["nominal_rate"])
            logits=F.normalize(za)@F.normalize(repeat).T/.13
            mask=torch.zeros_like(logits,dtype=torch.bool)
            mask[:len(a),:len(a)]=torch.as_tensor(a[:,None]==a[None,:],device=rates.device)
            mask[len(a):,len(a):]=True
            mask.fill_diagonal_(False)
            logits=logits.masked_fill(mask,-1e4)
            labels=torch.arange(len(za),device=rates.device)
            auxiliary=.25*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
        elif objective in ("A3","A4") and frozen is None and weight:
            regularize=local_loss or regularizer
            auxiliary=weight*regularize(encoder,rates,n,extra,objective)
        if auxiliary is not None:
            loss=loss+auxiliary
        if control in ("C3","C4"):
            # Independently sampled equal-pose views can still have different latents.
            stationary=expected[a[:12]]
            exposure=c[:12]
            two=rates.sample(stationary,exposure,extra)
            z0=encoder(two,exposure/CFG["nominal_rate"])
            t=reg(za[:12],z0)[0]
            loss=loss+.75*F.smooth_l1_loss(t,torch.zeros_like(t),beta=.5)
        if control=="C4":
            count=12
            c_ids=rng.choice(positions,count)
            yc=rates.sample(expected[c_ids],c[:count],extra)
            zc=encoder(yc,c[:count]/CFG["nominal_rate"])
            _,bc=reg(zb[:count],zc)
            _,ac=reg(za[:count],zc)
            discrepancy=bc@tab_pose[:count]-ac
            loss=loss+.55*(F.smooth_l1_loss(discrepancy[...,:3,3],torch.zeros_like(discrepancy[...,:3,3]),beta=.5)+
                           F.smooth_l1_loss(discrepancy[...,:3,:3]*ROT_SCALE,
                                            torch.zeros_like(discrepancy[...,:3,:3]),beta=.5))
        optimizer.zero_grad(set_to_none=True)
        if i in (0,39,199,399,599,799) and encoder_params:
            norm=lambda values: float(torch.sqrt(sum(g.detach().square().sum() for g in values if g is not None)))
            g=norm(torch.autograd.grad(pose_loss,encoder_params,retain_graph=True,allow_unused=True))
            direction_grad=None if auxiliary is None else norm(torch.autograd.grad(auxiliary,encoder_params,retain_graph=True,allow_unused=True))
            log.append(dict(step=i,pose_loss=float(pose_loss.detach()),auxiliary_loss=None if auxiliary is None else float(auxiliary.detach()),
                            pose_gradient=g,weighted_aux_gradient=direction_grad))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,5.)
        optimizer.step()
        decay.step()
    torch.cuda.synchronize()
    return dict(encoder=encoder.cpu().state_dict(),head=reg.cpu().state_dict(),kind=kind,training_s=perf_counter()-clock,
                layout=rates.layout,joint=rates.key,seed=seed,objective=objective,weight=weight,control=control,
                steps=steps,expand=rates.expand,gradient=log)


def record(tag,rates,seed,**kwargs):
    path=CKPT/f"{tag}_{seed}.pt"
    if not path.exists():
        state=train(rates,seed,**kwargs)
        temporary=path.with_suffix(".tmp")
        torch.save(state,temporary)
        temporary.replace(path)
        print(tag,seed,round(state["training_s"],2),flush=True)
    return path


def scalar_label(weight):
    return str(int(round(weight*1000))).zfill(3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("objectives","heads","layouts","expansion"))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.device_count()==1
    data=Data("cuda:0")
    base=Rates(data)
    CKPT.mkdir(exist_ok=True,parents=True)
    if args.phase=="objectives":
        for mode in ("A0","A1","A2","A3","A4"):
            for seed in CFG["seeds"]:
                record(mode,base,seed,objective=mode)
        for w in CFG["direction_weight_candidates"]:
            if w==CFG["direction_weight"]:
                continue
            for seed in CFG["seeds"]:
                record(f"A3w{scalar_label(w)}",base,seed,objective="A3",weight=w)
    elif args.phase=="heads":
        for mode in ("A0","A3"):
            for seed in CFG["seeds"]:
                frozen=torch.load(CKPT/f"{mode}_{seed}.pt",map_location="cpu",weights_only=True)["encoder"]
                for control,kind in (("C0","direct"),("C1","odd"),("C2","antisymmetric"),
                                     ("C3","antisymmetric"),("C4","antisymmetric")):
                    record(f"{mode}_{control}_frozen",base,seed,frozen=frozen,objective=mode,kind=kind,control=control)
                for control in ("C2","C3","C4"):
                    record(f"{mode}_{control}_e2e",base,seed,objective=mode,kind="antisymmetric",control=control)
    elif args.phase=="layouts":
        for selected in json.loads((OUT/"pooling_selection.json").read_text())["selected"]:
            for layout in ("B0_coarse",selected):
                rates=Rates(data,selected,layout)
                for mode in ("A0","A3"):
                    for seed in CFG["seeds"]:
                        record(f"{selected}__{layout}__{mode}",rates,seed,objective=mode)
                del rates
    else:
        spec=json.loads((OUT/"expansion_selection.json").read_text())
        for n in (256,512):
            path=CACHE/f"expanded_{n}.npz"
            if not path.exists():
                continue
            rates=Rates(data,expand=n)
            for seed in CFG["seeds"]:
                weight=int(spec["tag"].removeprefix("A3w"))/1000 if spec["tag"].startswith("A3w") else CFG["direction_weight"]
                settings=dict(objective=spec["objective"],kind=spec["kind"],control=spec["control"],weight=weight)
                record(f"D{n}_fixed",rates,seed,**settings)
                first=CFG["steps"]
                record(f"D{n}_scaled",rates,seed,steps=round(first*n/96),**settings)
    rows=[]
    for f in CKPT.glob("*.pt"):
        state=torch.load(f,map_location="cpu",weights_only=True)
        if "gradient" in state:
            rows.extend(dict(checkpoint=f.stem,objective=state["objective"],weight=state["weight"],seed=state["seed"])|x for x in state["gradient"])
    emit("gradient_contributions.csv",rows)


if __name__=="__main__":
    main()
