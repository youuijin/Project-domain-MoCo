"""Train the two released model definitions on matched Vision 600 pose observations."""
import argparse
from functools import lru_cache
import json
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from ..background_robustness_comparison_pilot.official import network
from ..prototype_failure_analysis_pilot.common import roi_for
from .common import CACHE,CKPT,CONFIG,OUT,read,save,write

ARCHITECTURES=("DL_HMC","DL_HMC_plus")
VARIABLE_DRAW_PROBABILITY=.20


def matrix(params):
    params=np.asarray(params)
    if not np.isfinite(params).all():
        raise RuntimeError("Non-finite motion prediction")
    out=np.tile(np.eye(4),(len(params),1,1))
    out[:,:3,:3]=Rotation.from_euler("XYZ",params[:,3:],degrees=True).as_matrix()
    out[:,:3,3]=params[:,:3]
    return out


def label_vectors(poses,a,b):
    # Official targets map moving coordinates into reference coordinates.
    inverse=poses[a]@np.linalg.inv(poses[b])
    return np.c_[inverse[:,:3,3],Rotation.from_matrix(inverse[:,:3,:3]).as_euler("XYZ",degrees=True)]


def errors(pred,truth,ref):
    p=np.linalg.inv(matrix(pred))
    t=np.linalg.inv(matrix(truth))
    q=ref@roi_for("04")@ref.swapaxes(-1,-2)
    delta=p[:,:3]-t[:,:3]
    tre=np.sqrt(np.maximum(0,np.einsum("nij,njk,nik->n",delta,q,delta)))
    rotation=Rotation.from_matrix(p[:,:3,:3]@t[:,:3,:3].swapaxes(-1,-2)).magnitude()*180/np.pi
    translation=np.linalg.norm(p[:,:3,3]-t[:,:3,3],axis=1)
    return tre,translation,rotation


@lru_cache(maxsize=96)
def pcis(i):
    with np.load(CACHE/f"{int(i):04d}.npz") as f:
        return f["pci"]


class Corpus:
    def __init__(self,smoke=False):
        with np.load(CACHE/"pose_plan.npz") as f:
            self.poses=f["poses"]
            self.primary=f["pairs"][:1408]
            self.local=f["pairs"][1408:]
            self.val=f["validation"]
            self.train_size=int(f["train_size"])
        if smoke:
            first=[i for i in range(min(256,self.train_size)) if (CACHE/f"{i:04d}.npz").exists()]
            have=set(first)
            reachable=np.array([r for r in self.primary if int(r[0]) in have and int(r[1]) in have])
            subset=[]
            for family in ("translation","rotation","combined"):
                block=reachable[reachable[:,2]==family]
                if len(block)<3:
                    raise RuntimeError("The smoke test needs all three motion families in the cached prefix.")
                amplitude=block[:,3].astype(float)
                subset.extend([block[np.argmin(abs(amplitude-.5))],block[np.argmax(amplitude)]])
                if family!="rotation":
                    subset.append(block[np.argmin(abs(amplitude-2.))])
            self.val=np.stack(subset)
            scale_idx=first[::max(1,len(first)//12)]
        else:
            scale_idx=np.linspace(0,self.train_size-1,96).astype(int)
        self.scale=max(float(np.median([np.quantile(pcis(i)[0],.99) for i in scale_idx])),1e-12)
        self.pools=self.make_pools(self.primary)
        self.original_pools=self.make_pools(self.primary[:1024])

    @staticmethod
    def make_pools(pairs):
        return [pairs[(pairs[:,2]==k)&((pairs[:,3].astype(float)<=1.)==small),:2].astype(int)
                for k in ("translation","rotation","combined") for small in (True,False)]

    def draws(self,rng,shape):
        # Choose the variable-count draw independently. Within the fixed-count
        # stratum, retain equal true-only and combined-background probabilities.
        variant=rng.integers(2,size=shape)
        variant+=2*(rng.random(shape)>=CONFIG["true_replay_fraction"])
        variant[rng.random(shape)<VARIABLE_DRAW_PROBABILITY]=4
        return variant

    def sample(self,rng,num,step,warm=False):
        schedule=(np.arange(num)+step*num)%8
        pair=np.empty((num,2),dtype=int)
        for k,pool in enumerate(self.original_pools if warm else self.pools):
            select=schedule==k
            pair[select]=pool[rng.integers(len(pool),size=select.sum())]
        equal=schedule==6
        pair[equal]=rng.integers(0,2048 if warm else 2816,size=(equal.sum(),1))
        local=schedule==7
        pair[local]=self.local[rng.integers(len(self.local),size=local.sum()),:2].astype(int)
        reverse=rng.random(num)<.5
        pair[reverse]=pair[reverse,::-1]
        ids=rng.integers(2,size=(num,2)) if warm else self.draws(rng,(num,2))
        same=(pair[:,0]==pair[:,1])&(ids[:,0]==ids[:,1])
        ids[same,1]^=1
        ids[same & (ids[:,0]==4),1]=0
        dt=rng.integers(1,60,size=num,dtype=np.int32)
        return self.pack(pair,ids,dt)

    def pack(self,pair,ids,dt):
        a,b=pair.T
        x=np.stack([pcis(i)[k] for i,k in zip(a,ids[:,0],strict=True)])[:,None]/self.scale
        y=np.stack([pcis(i)[k] for i,k in zip(b,ids[:,1],strict=True)])[:,None]/self.scale
        z=label_vectors(self.poses,a,b).astype(np.float32)
        return tuple(torch.as_tensor(k,device="cuda:0") for k in (x,y,dt,z))+(self.poses[a],)

    def validation(self,variant):
        pair=self.val[:,:2].astype(int)
        selector={"true":(0,1),"combined":(2,3),"variable":(0,4)}[variant]
        ids=np.tile(selector,(len(pair),1))
        dt=np.random.default_rng(811001).integers(1,60,size=len(pair),dtype=np.int32)
        return pair,ids,dt


def forward(model,arch,batch):
    a,b,dt,_,_=batch
    return model(a,b) if arch=="DL_HMC_plus" else model(a,b,dt)


def amp(mixed=True):
    return torch.autocast("cuda",dtype=torch.bfloat16,enabled=mixed and torch.cuda.is_bf16_supported())


@torch.inference_mode()
def validate(model,arch,corpus,variants=("true","combined","variable"),mixed=True):
    model.eval()
    result=[]
    for variant in variants:
        pair,ids,dt=corpus.validation(variant)
        predictions,truths,refs=[],[],[]
        for j in range(0,len(pair),8):
            take=slice(j,j+8)
            batch=corpus.pack(pair[take],ids[take],dt[take])
            with amp(mixed):
                pred=forward(model,arch,batch).float()
            predictions.append(pred.cpu().numpy())
            truths.append(batch[3].cpu().numpy())
            refs.append(batch[4])
        p,t,q=[np.concatenate(x) for x in (predictions,truths,refs)]
        tre,tr,rot=errors(p,t,q)
        result.append(dict(variant=variant,mse=float(np.mean((p-t)**2)),median_tre=float(np.median(tre)),
            p95_tre=float(np.quantile(tre,.95)),zero_p95_tre=float(np.quantile(errors(np.zeros_like(p),t,q)[0],.95)),
            translation_mm=float(np.median(tr)),rotation_deg=float(np.median(rot)),
            prediction_rms_variation=float(np.linalg.norm(p.std(axis=0)))))
    return result


def checkpoint(model,path,scale,arch,protocol,seed,step,metric):
    temp=path.with_suffix(".partial")
    torch.save(dict(weights={k:v.cpu() for k,v in model.state_dict().items()},pci_scale=scale,architecture=arch,
                    protocol=protocol,seed=seed,step=step,validation_p95=metric),temp)
    temp.replace(path)


def audit_corpus():
    with np.load(CACHE/"pose_plan.npz") as f:
        length=len(f["poses"])
        train_size=int(f["train_size"])
    if not all((CACHE/f"{i:04d}.npz").exists() and (CACHE/"native"/f"{i:04d}.npz").exists()
               for i in range(length)):
        raise RuntimeError("A native or derived pose observation is missing.")
    sample=np.r_[np.linspace(0,train_size-1,12).astype(int),np.linspace(train_size,length-1,4).astype(int)]
    probe=[]
    for i in sample:
        name=f"{i:04d}.npz"
        with np.load(CACHE/name) as f:
            grouped=f["grouped"]
            images=f["pci"]
            settings=f["settings"]
        with np.load(CACHE/"native"/name) as f:
            y,offsets=f["counts"],f["offsets"]
        counts=np.array([y[a:b].sum(dtype=np.int64) for a,b in zip(offsets[:-1],offsets[1:],strict=True)])
        if images.shape!=(CONFIG["native_realizations_per_pose"],*CONFIG["pci_shape"]) or not np.isfinite(images).all():
            raise RuntimeError(f"PCI format mismatch at pose {i}")
        np.testing.assert_array_equal(grouped.reshape(len(counts),-1).sum(axis=1),counts)
        probe.append(dict(pose=int(i),split="train" if i<train_size else "validation",
                          nominal_true_counts=settings[:,0].astype(int).tolist(),observed_counts=counts.tolist()))
    data=json.loads((OUT/"dl_training_data_audit.json").read_text())
    data.update(native_pose_files=length,derived_pose_files=length,checked_grouped_count_conservation=probe,
                library_draw_probability={"variable_count_and_background":VARIABLE_DRAW_PROBABILITY,
                    "true_only_given_fixed_count":CONFIG["true_replay_fraction"]})
    save("dl_training_data_audit.json",data)


def train(arch,protocol,seed,corpus,smoke=False,diagnostic=False,staged=False):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+83100)
    started=perf_counter()
    m=network(arch=="DL_HMC_plus",pretrained=protocol=="finetune").train()
    protocol=protocol+"_f32_b32" if diagnostic else protocol
    protocol=protocol+"_staged" if staged else protocol
    tag=f"{arch}_{protocol}_{seed}"
    torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.Adam(m.parameters(),lr=5e-4)
    decay=torch.optim.lr_scheduler.StepLR(opt,100 if arch=="DL_HMC" else 200,gamma=.98)
    best=np.inf
    plateau_best=np.inf
    stale=0
    history_name="dl_overfit_smoke.csv" if smoke else "dl_training_curves.csv"
    if diagnostic:
        history_name="dl_diagnostic_curves.csv"
    if staged:
        history_name="dl_staged_curves.csv"
    history=read(history_name) if (OUT/history_name).exists() else []
    resume=CKPT/f"{tag}_resume.pt"
    step0=0
    elapsed=0.
    if not smoke and resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        decay.load_state_dict(state["scheduler"])
        rng.bit_generator.state=state["rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        step0,stale,best,plateau_best,elapsed=(state[k] for k in ("step","stale","best","plateau_best","elapsed"))
        del state
    history=[r for r in history if r.get("run")!=tag or 0<int(r["step"])<=step0]
    max_steps=400 if smoke else CONFIG["maximum_steps"]+CONFIG["extension_steps"]
    batch_size=CONFIG["training_batch"]
    if diagnostic:
        max_steps=1600
        batch_size=32
    warm_steps=1600 if staged else 0
    if staged:
        max_steps=CONFIG["maximum_steps"]
    train_loss=[]
    stopping="maximum step budget"
    if smoke:
        pairs,ids,dt=corpus.validation("true")
        fixed=corpus.pack(pairs,ids,dt)
    for step in range(step0,max_steps+1):
        assess=(step==0 or step%CONFIG["validation_every"]==0 or step==max_steps) and (step0==0 or step!=step0)
        if assess:
            val=validate(m,arch,corpus,("true",) if smoke else ("true","combined","variable"),mixed=not diagnostic)
            metric=float(np.mean([r["p95_tre"] for r in val]))
            if metric<plateau_best*(1-CONFIG["minimum_validation_relative_gain"]):
                plateau_best=metric
                stale=0
            else:
                stale+=1
            if not smoke:
                if step>warm_steps and metric<best:
                    best=metric
                    checkpoint(m,CKPT/f"{tag}_best.pt",corpus.scale,arch,protocol,seed,step,metric)
                if step==CONFIG["matched_steps"] and not staged:
                    checkpoint(m,CKPT/f"{tag}_800.pt",corpus.scale,arch,protocol,seed,step,metric)
            history.extend(dict(run=tag,step=step,train_mse=float(np.mean(train_loss)) if train_loss else "",
                seconds=perf_counter()-started+elapsed,peak_torch_mib=torch.cuda.max_memory_allocated()/2**20)|r for r in val)
            write(history_name,history)
            train_loss.clear()
            print(tag,"step",step,"validation P95",round(metric,3),"seconds",round(perf_counter()-started,2),flush=True)
            if not smoke and step>=CONFIG["minimum_steps"]+warm_steps and stale>=CONFIG["validation_patience"]:
                stopping="validation plateau"
                break
            if not smoke and step==CONFIG["maximum_steps"]:
                past=step-3*CONFIG["validation_every"]
                base=np.mean([float(r["p95_tre"]) for r in history if r["run"]==tag and int(r["step"])==past])
                if metric>=base*(1-CONFIG["minimum_extension_gain"]):
                    stopping="stable at standard step budget"
                    break
            if not smoke and step:
                temp=resume.with_suffix(".partial")
                torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=decay.state_dict(),
                    rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                    step=step,stale=stale,best=best,plateau_best=plateau_best,elapsed=perf_counter()-started+elapsed),temp)
                temp.replace(resume)
        if step==max_steps:
            break
        m.train()
        opt.zero_grad(set_to_none=True)
        if smoke:
            batch=fixed
        else:
            batch=corpus.sample(rng,batch_size,step,warm=step<warm_steps)
        with amp(not diagnostic):
            prediction=forward(m,arch,batch)
            loss=F.mse_loss(prediction.float(),batch[3])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Training diverged at {tag} step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),20.)
        opt.step()
        decay.step()
        train_loss.append(float(loss.detach()))
    if not smoke:
        save(f"trained_{tag}.json",dict(architecture=arch,protocol=protocol,seed=seed,steps=step,
             best_validation_p95_mm=best,elapsed_s=perf_counter()-started+elapsed,scale=corpus.scale,
             stopping=stopping))
        resume.unlink(missing_ok=True)
    del m
    torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--architecture",choices=ARCHITECTURES)
    p.add_argument("--protocol",choices=("scratch","finetune"))
    p.add_argument("--fp32-large-batch",action="store_true")
    p.add_argument("--staged",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Select GPU 0 only.")
    CKPT.mkdir(exist_ok=True,parents=True)
    if not args.smoke:
        audit_corpus()
    data=Corpus(smoke=args.smoke)
    if args.fp32_large_batch:
        torch.set_float32_matmul_precision("highest")
        train("DL_HMC","scratch",CONFIG["seeds"][0],data,diagnostic=True)
        return
    if args.staged:
        for arch in (args.architecture,) if args.architecture else ARCHITECTURES[::-1]:
            if not (OUT/f"trained_{arch}_scratch_staged_{CONFIG['seeds'][0]}.json").exists():
                train(arch,"scratch",CONFIG["seeds"][0],data,staged=True)
        return
    for seed in CONFIG["seeds"][:1] if args.smoke else CONFIG["seeds"]:
        for arch in (args.architecture,) if args.architecture else ARCHITECTURES:
            for protocol in (args.protocol,) if args.protocol else ("scratch",) if args.smoke else ("scratch","finetune"):
                tag=f"{arch}_{protocol}_{seed}"
                if not args.smoke and (OUT/f"trained_{tag}.json").exists():
                    continue
                train(arch,protocol,seed,data,args.smoke)


if __name__=="__main__":
    main()
