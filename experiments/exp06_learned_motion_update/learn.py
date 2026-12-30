"""Standalone CUDA training worker. Only NumPy and PyTorch are required."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens=nn.Sequential(nn.Linear(26,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(70,64),nn.SiLU(),nn.Linear(64,6))
    def forward(self,token,pose):
        h=self.tokens(token)
        return self.head(torch.cat([h.sum(1),h.amax(1),pose],1))


def rotate(v,angles):
    x,y,z=np.moveaxis(v,1,0)
    a,b,c=np.deg2rad(angles).T
    y,z=np.cos(a)*y-np.sin(a)*z,np.sin(a)*y+np.cos(a)*z
    x,z=np.cos(b)*x+np.sin(b)*z,-np.sin(b)*x+np.cos(b)*z
    return np.column_stack((np.cos(c)*x-np.sin(c)*y,np.sin(c)*x+np.cos(c)*y,z))


def run():
    torch.manual_seed(62027)
    torch.set_num_threads(2)
    checkpoints=HERE/"checkpoints"
    checkpoints.mkdir(exist_ok=True)
    rows=[]
    for file in sorted(HERE.glob("*_teacher.npz")):
        data=np.load(file)
        phantom=file.name.removesuffix("_teacher.npz")
        train=data["split"]=="train"
        val=data["split"]=="validation"
        test=data["split"]=="test"
        for n in (16,64,128):
            pair=np.concatenate([data[f"moving{n}"],data[f"reference{n}"]],axis=2)
            center=pair[train].mean(axis=0)
            scale=np.maximum(pair[train].std(axis=0),1e-4)
            normalized=(pair-center)/scale
            tensor=torch.tensor(normalized,device="cuda",dtype=torch.float32)
            for method in ("direct","residual","score","distilled_update"):
                p=np.zeros_like(data["init"]) if method=="direct" else data["init"]
                if method in ("score","distilled_update"):
                    p=data["candidate"]
                pose=torch.tensor(p/5,device="cuda",dtype=torch.float32)
                raw={"direct":data["gt"],"residual":data["residual"],"score":data["score"],
                     "distilled_update":data["update"]}[method]
                if method=="residual":
                    raw=raw.copy()
                    raw[:,:3]=data["gt"][:,:3]-rotate(data["init"][:,:3],raw[:,3:])
                keep=np.isfinite(raw).all(axis=1)
                z=np.maximum(np.std(raw[train&keep],axis=0),1e-5)
                y=torch.tensor(np.nan_to_num(raw/z),device="cuda",dtype=torch.float32)
                w=None
                if method=="score":
                    h=data["info"]
                    q=h[train&keep].mean(axis=0)
                    w=torch.tensor(np.linalg.cholesky(np.diag(z)@np.linalg.inv(q)@np.diag(z)).astype(np.float32),device="cuda")
                    w/=w.norm()
                tr=torch.tensor(np.flatnonzero(train&keep),device="cuda")
                va=torch.tensor(np.flatnonzero(val&keep),device="cuda")
                model=Encoder().cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=.002)
                def loss(ids):
                    err=model(tensor[ids],pose[ids])-y[ids]
                    return ((err@w if w is not None else err)**2).mean()
                start=perf_counter()
                best=float("inf")
                state=None
                for epoch in range(220):
                    model.train()
                    for ids in tr[torch.randperm(len(tr),device="cuda")].split(12):
                        opt.zero_grad()
                        ls=loss(ids)
                        ls.backward()
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        cost=float(loss(va))
                    if cost<best-1e-6:
                        best=cost
                        state={k:v.clone() for k,v in model.state_dict().items()}
                        last=epoch
                    if epoch-last>=20:
                        break
                model.load_state_dict(state)
                torch.cuda.synchronize()
                elapsed=perf_counter()-start
                torch.save({"weights":state,"scale":z,"token_mean":center,"token_scale":scale,"tokens":n},checkpoints/f"{phantom}_{method}_{n}.pt")
                for i in np.flatnonzero(test):
                    start=perf_counter()
                    with torch.no_grad():
                        frame=torch.as_tensor((pair[i:i+1]-center)/scale,device="cuda",dtype=torch.float32)
                        candidate=torch.as_tensor(p[i:i+1]/5,device="cuda",dtype=torch.float32)
                        pred=model(frame,candidate)[0].cpu().numpy()*z
                    dt=perf_counter()-start
                    rows.append(dict(phantom=phantom,pose=data["pose"][i],seed=data["seed"][i],method=method,tokens=n,
                        row=i,inference_s=dt,preprocess_s=data["prep_s"][i],training_s=elapsed,validation_loss=best,
                        **{f"p{k}":x for k,x in enumerate(pred)}))
    with (HERE/"predictions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run()
