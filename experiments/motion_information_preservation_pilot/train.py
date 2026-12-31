"""Matched supervised, observability, and reconstruction training."""

import argparse
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.encoder import head, pair_features
from ..contrastive_projection_representation_pilot.learn import Data
from .common import CACHE, CFG, OUT
from .models import GroupedEncoder

B_MODELS=("M0","M1","M2","M3","M4")
AE_MODELS=("AE1","AE2_independent","AE2_expected","AE3")
SUPPLEMENTARY=("M3_min","M3_separation","M0_raw","M0_total")


def draw_rates(rate,count,noise):
    return torch.poisson(rate*count[...,None]/CFG["nominal_rate"],generator=noise)


def pose_head(d=64):
    return head(d)


def pair_schedule(labels,rng,count=36,balanced=True):
    if not balanced:
        rows=rng.choice(len(labels),count)
        return labels[rows,:2].astype(int)
    rows=[]
    for k in ("translation","rotation","combined"):
        family=labels[labels[:,2]==k]
        for small in (True,False):
            pool=family[(family[:,3].astype(float)<=1)==small]
            rows_pool=pool[rng.choice(len(pool),count//6)]
            rows.extend(rows_pool[:,:2].astype(int))
    return np.asarray(rows)


def reconstruction_loss(model, z, targets, exposure, base_log, regional=False):
    prediction=(base_log+model(z)).clamp(-12,12)
    log_observed=prediction+exposure.log()[:,None]
    y=torch.exp(log_observed)
    # Poisson deviance without terms constant in the prediction.
    scale=(targets.sum(-1).mean()+1)
    value=y-targets*log_observed
    if regional:
        nominal=base_log.exp()
        weights=(nominal+1).rsqrt()
        weights/=((weights*nominal).sum()/nominal.sum())
        value=value*weights
    return value.sum(-1).mean()/scale


def local_loss(model, rates, selector, noise, mode):
    points=rates[selector,:13]
    repetitions=4
    repeated=torch.poisson(points[:,None].expand(-1,repetitions,-1),generator=noise)
    z=F.normalize(model(repeated.reshape(-1,points.shape[-1]),
                  torch.ones(13*repetitions,device=points.device)),dim=-1).reshape(13,repetitions,-1)
    jac=(z[2::2].mean(1)-z[1::2].mean(1)).T
    if mode=="M4" or mode=="AE4":
        # Same-pose variance only. Pool the residual variance separately at the 13 poses.
        diagonal=(z-z.mean(1,keepdim=True)).square().sum(dim=(0,1))/(13*(repetitions-1))
        diag=.7*diagonal+.3*diagonal.mean()
        jac=jac/(diag+1e-5).sqrt()[:,None]
        gram=jac.T@jac
        return -torch.linalg.slogdet(torch.eye(6,device=points.device)+gram*.1)[1]/6
    if mode=="M3_separation":
        normalized=F.normalize(jac,dim=0)
        gram=normalized.T@normalized
        return (gram-torch.eye(6,device=points.device)).square().sum()/30 - .15*jac.square().sum(0).mean()
    gram=jac.T@jac
    if mode=="M3_min":
        return -torch.log1p(1000*torch.linalg.eigvalsh(gram)[0].clamp_min(0))
    return -torch.linalg.slogdet(torch.eye(6,device=points.device)+100*gram)[1]/6


def training(data,mode,seed):
    device=data.device
    rng=np.random.default_rng(seed)
    noise=data.rng(seed+1)
    torch.manual_seed(seed)
    input_mode={"M0_raw":"raw_with_exposure","M0_total":"total_normalized"}.get(mode,"sqrt_normalized")
    encoder=GroupedEncoder(CFG["latent_dimension"],data.geometry,0,input_mode).to(device)
    only_ae=mode in ("AE1","AE2_independent","AE2_expected")
    reg=None if only_ae else pose_head().to(device)
    aux=mode.startswith("AE")
    decoder=nn.Sequential(nn.Linear(CFG["latent_dimension"],96),nn.SiLU(),
                          nn.Linear(96,13824)).to(device) if aux else None
    parameters=list(encoder.parameters())+([] if reg is None else list(reg.parameters()))+(
        [] if decoder is None else list(decoder.parameters()))
    if decoder is not None:
        nn.init.zeros_(decoder[-1].weight)
        nn.init.zeros_(decoder[-1].bias)
    optimizer=torch.optim.AdamW(parameters,lr=.0014,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,CFG["train_steps"],eta_min=.00015)
    train=np.array(data.audit["splits"]["train"])
    tab=np.asarray([row[1:] for row in data.audit["pairs"] if row[0]=="train"])
    expected=data.rates("brainweb04",0)*CFG["nominal_rate"]
    base_log=expected[train].mean(0).clamp_min(.02).log()
    with np.load(CACHE/"development.npz") as dev:
        dev_rates=torch.as_tensor(dev["rates"],device=device)
        dev_labels=torch.as_tensor(dev["labels"],device=device,dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats()
    started=perf_counter()
    local_seconds=0.
    history=[]
    for i in range(CFG["train_steps"]):
        balanced=mode not in ("M0","M1","M0_raw","M0_total")
        table=pair_schedule(tab,rng,36,balanced)
        a,b=table.T
        flip=rng.random(len(a))<.5
        a,b=np.where(flip,b,a),np.where(flip,a,b)
        if balanced:
            static=rng.choice(train,6)
            a,b=np.r_[a,static],np.r_[b,static]
        else:
            b[:6]=a[:6]
            b[6:12]=rng.choice(train,6)
        a_rate,b_rate=expected[a],expected[b]
        truth=data.relative[a,b]
        selector=int(rng.integers(len(dev_rates)))
        if balanced and not only_ae:
            # Preserve balanced families in the primary batch and append development-only weak directions.
            indices=rng.integers(13,21,size=6)
            a_rate=torch.cat((a_rate,dev_rates[selector,0].expand(6,-1)))
            b_rate=torch.cat((b_rate,dev_rates[selector,indices]))
            truth=torch.cat((truth,dev_labels[selector,indices]))
        count=rng.choice(CFG["nominal_counts"],len(a_rate))
        count2=np.where(rng.random(len(a_rate))<.65,count,rng.choice(CFG["nominal_counts"],len(a_rate)))
        e=torch.as_tensor(np.r_[count,count2],device=device,dtype=torch.float32)
        rate=torch.cat((a_rate,b_rate))
        observation=draw_rates(rate,e,noise)
        z=encoder(observation,e/CFG["nominal_rate"])
        za,zb=z.chunk(2)
        loss=z.new_zeros(())
        if reg is not None:
            prediction=reg(pair_features(za,zb))
            pose_loss=F.smooth_l1_loss(prediction,truth,beta=.5)
            loss=loss+pose_loss
        else:
            pose_loss=z.new_zeros(())
        if mode=="M1":
            positive=draw_rates(a_rate,e[:len(za)],noise)
            za2=encoder(positive,e[:len(za)]/CFG["nominal_rate"])
            logits=F.normalize(za)@F.normalize(za2).T/.13
            mask=torch.as_tensor(a[:,None]==a[None,:],device=device)
            mask.fill_diagonal_(False)
            logits=logits.masked_fill(mask,-1e4)
            identity=torch.arange(len(za),device=device)
            loss=loss+.25*(F.cross_entropy(logits,identity)+F.cross_entropy(logits.T,identity))/2
        if mode.startswith("M3") or mode in ("M4","AE4"):
            local_start=perf_counter()
            local=local_loss(encoder,dev_rates,selector,noise,mode)
            local_seconds+=perf_counter()-local_start
            loss=loss+CFG["sensitivity_loss_weight"]*local
        if decoder is not None:
            if mode=="AE1":
                target=observation
            elif mode=="AE2_independent":
                target=draw_rates(rate,e,noise)
            else:
                target=rate*e[:,None]/CFG["nominal_rate"]
            aux_loss=reconstruction_loss(decoder,z,target,e/CFG["nominal_rate"],base_log,mode=="AE3_regional")
            loss=loss+CFG["reconstruction_loss_weight"]*aux_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,5.)
        optimizer.step()
        schedule.step()
        if i%100==0 or i==CFG["train_steps"]-1:
            history.append(dict(step=i,total_loss=float(loss.detach()),pose_loss=float(pose_loss.detach())))
    torch.cuda.synchronize()
    sample_val=np.array(data.audit["splits"]["validation"])
    validation_deviance=None
    if decoder is not None:
        evaluate_ae=torch.Generator(device).manual_seed(CFG["seed"]+209)
        with torch.inference_mode():
            truth=expected[sample_val].repeat_interleave(4,dim=0)
            positive=torch.poisson(truth,generator=evaluate_ae)
            tested=encoder(positive,torch.ones(len(positive),device=device))
            predicted=(base_log+decoder(tested)).clamp(-12,12).exp()
            term=truth*(truth.clamp_min(1e-12).log()-predicted.clamp_min(1e-12).log())+predicted-truth
            validation_deviance=float(2*term.sum()/truth.sum())
    return dict(representation="R1",dim=CFG["latent_dimension"],layout=0,objective=mode,seed=seed,input_mode=input_mode,
                encoder=encoder.cpu().state_dict(),joint_head=None if reg is None else reg.cpu().state_dict(),
                training_decoder=None if decoder is None else decoder.cpu().state_dict(), decoder_base_log=base_log.cpu() if aux else None,
                reconstruction_deviance=validation_deviance,history=history,training_s=perf_counter()-started,
                local_host_dispatch_s=local_seconds,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("observability","autoencoder","auxiliary","separation"),default="observability")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.device_count()==1
    data=Data("cuda:0")
    if args.phase=="observability":
        modes=B_MODELS+SUPPLEMENTARY
    elif args.phase=="autoencoder":
        modes=AE_MODELS+("AE3_regional",)
    elif args.phase=="auxiliary":
        modes=("AE4",)
    else:
        modes=("M3_separation",)
    for mode in modes:
        seeds=CFG["training_seeds"] if mode in B_MODELS+AE_MODELS+("AE4","M0_raw","M0_total","M3_separation") else CFG["training_seeds"][:1]
        for seed in seeds:
            destination=OUT/"checkpoints"/f"{mode}_{seed}.pt"
            if destination.exists():
                continue
            model=training(data,mode,seed)
            temporary=destination.with_suffix(".tmp")
            torch.save(model,temporary)
            temporary.replace(destination)
            print(mode,seed,round(model["training_s"],2),flush=True)


if __name__=="__main__":
    main()
