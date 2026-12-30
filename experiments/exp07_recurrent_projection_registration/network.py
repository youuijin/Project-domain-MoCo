"""Bounded CUDA PyTorch correspondence and recurrent ablation worker."""
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
MODES=("direct","global","correlation","shared","untied","feedback","guided")
STEPS=4
N=16*4*4*3


def targets(pose):
    """Use extrinsic xyz Euler input and construct forward centered poses."""
    a,b,c=torch.deg2rad(pose[:,3:]).unbind(1)
    ca,cb,cc=a.cos(),b.cos(),c.cos()
    sa,sb,sc=a.sin(),b.sin(),c.sin()
    r=torch.stack((cc*cb,cc*sb*sa-sc*ca,cc*sb*ca+sc*sa,sc*cb,sc*sb*sa+cc*ca,
                   sc*sb*ca-cc*sa,-sb,cb*sa,cb*ca),1).reshape(-1,3,3)
    t=torch.eye(4,device=pose.device).expand(len(pose),4,4).clone()
    t[:,:3,:3]=r
    t[:,:3,3]=pose[:,:3]
    return t


def exp(delta):
    t=torch.zeros((len(delta),4,4),device=delta.device,dtype=delta.dtype)
    x,y,z=(torch.deg2rad(delta[:,3:])*2).unbind(1)
    t[:,:3,3]=delta[:,:3]*2
    t[:,0,1]=-z
    t[:,0,2]=y
    t[:,1,0]=z
    t[:,1,2]=-x
    t[:,2,0]=-y
    t[:,2,1]=x
    return torch.matrix_exp(t)


def anchors(device):
    a,r,z,o=torch.meshgrid((torch.arange(16,device=device)+.5)*torch.pi/16,
                           torch.linspace(-93,93,4,device=device),torch.linspace(-99,99,4,device=device),
                           torch.tensor([-.065,0.,.065],device=device),indexing="ij")
    p=torch.stack((a.cos()*r,a.sin()*r,z),-1).reshape(-1,3)
    d=F.normalize(torch.stack((a.sin(),-a.cos(),o),-1).reshape(-1,3))
    return p,d,torch.cross(p,d,dim=1)


def neighbors(t,d,m,k=16):
    # Moving line pulled back to reference via T^{-1}. Use the shorter of
    # the two signed Plücker distances because non-TOF lines are unoriented.
    r=t[:,:3,:3]
    pulled_d=d@r
    pulled_m=(m-torch.cross(t[:,:3,3][:,None,:].expand_as(pulled_d),
                            d.expand_as(pulled_d),dim=2))@r
    q=torch.cat((pulled_d,pulled_m/90),2)
    atlas=torch.cat((d,m/90),1)
    dot=q@atlas.T
    distance=q.square().sum(2,keepdim=True)+atlas.square().sum(1)-2*dot.abs()
    return torch.topk(distance,k,dim=-1,largest=False)


def geometry_validation(device):
    p,d,m=anchors(device)
    t=targets(torch.tensor([[2.3,-1.2,.9,4.,-3.,2.]],device=device))
    r=t[0,:3,:3]
    s=t[0,:3,3]
    moved_p=p@r.T+s
    moved_d=d@r.T
    moved_m=m@r.T+torch.cross(s.expand_as(d),moved_d,dim=1)
    torch.testing.assert_close(moved_m,torch.cross(moved_p,moved_d,dim=1),atol=4e-5,rtol=2e-5)
    torch.testing.assert_close((moved_m-torch.cross(s.expand_as(d),moved_d,dim=1))@r,m,atol=4e-5,rtol=2e-5)
    dist,ids=neighbors(torch.eye(4,device=device)[None],d,m)
    rev,rev_ids=neighbors(torch.eye(4,device=device)[None],-d,-m)
    torch.testing.assert_close(dist,rev)
    torch.testing.assert_close(ids,rev_ids)


class Update(nn.Module):
    def __init__(self,width):
        super().__init__()
        middle=32 if width==20 else 56
        self.linear=nn.Sequential(nn.Linear(72,middle),nn.SiLU(),nn.Linear(middle,width))
        self.rnn=nn.GRUCell(width,width)
        self.head=nn.Linear(width,6)
        nn.init.normal_(self.head.weight,std=.012)
        nn.init.zeros_(self.head.bias)

    def forward(self,features,hidden):
        hidden=self.rnn(self.linear(features),hidden)
        return self.head(hidden),hidden


class Registrar(nn.Module):
    def __init__(self,mode,device):
        super().__init__()
        self.mode=mode
        self.encoder=nn.Sequential(nn.Conv2d(1,12,5,stride=2,padding=2),nn.SiLU(),
                                   nn.Conv2d(12,20,3,stride=2,padding=1),nn.SiLU(),
                                   nn.AdaptiveAvgPool2d((4,4)))
        self.position=nn.Linear(6,20,bias=False)
        self.query=nn.Linear(20,20,bias=False)
        self.key=nn.Linear(20,20,bias=False)
        self.value=nn.Linear(20,20,bias=False)
        self.read=nn.Sequential(nn.Linear(61,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.width=20 if mode=="untied" else 48
        self.update=nn.ModuleList(Update(self.width) for _ in range(4 if mode=="untied" else 1))
        # Keep both neighbor data and indices outside the trainable parameters.
        p,d,m=anchors(device)
        self.register_buffer("d",d)
        self.register_buffer("m",m)
        self.register_buffer("pos",torch.cat((p/120,d),1))
        distances,ids=neighbors(torch.eye(4,device=device)[None],d,m)
        self.register_buffer("static_ids",ids)
        self.register_buffer("static_distances",distances)

    def encode(self,grid):
        # Crop the overflow cells only after count-conservation bookkeeping.
        # Preserve three signed obliqueness channels at correspondence nodes.
        grid=grid[:,:,1:-1,1:-1]
        grouped=torch.stack((grid[...,0]+grid[...,1],grid[...,2],grid[...,3]+grid[...,4]),2)
        x=self.encoder(grouped.reshape(-1,1,*grid.shape[2:4]))
        x=x.reshape(-1,16,3,20,4,4).permute(0,1,4,5,2,3).reshape(-1,N,20)
        return x+self.position(self.pos)[None]

    def ref(self,grid):
        x=self.encode(grid)
        return x,self.key(x),self.value(x)

    def forward(self,moving,reference,loops):
        x=self.encode(moving)
        ref,k,v=reference
        n=len(x)
        q=self.query(x)
        t=torch.eye(4,device=x.device).expand(n,4,4).clone()
        hidden=x.new_zeros(n,self.width)
        work=[]
        for step in range(loops):
            if self.mode=="direct":
                matched=ref.expand(n,-1,-1)
                quality=x.new_zeros(n,N,1)
            elif self.mode=="global":
                weight=(q@k.transpose(1,2)/20**.5).softmax(-1)
                matched=weight@v
                quality=weight.amax(-1,keepdim=True)
            else:
                if self.mode=="guided":
                    dist,idx=neighbors(t,self.d,self.m)
                else:
                    idx=self.static_ids.expand(n,-1,-1)
                    dist=self.static_distances.expand(n,-1,-1)
                batch=torch.arange(n,device=x.device)[:,None,None]
                local_k=k.expand(n,-1,-1)[batch,idx]
                local_v=v.expand(n,-1,-1)[batch,idx]
                if self.mode=="correlation":
                    score=(F.normalize(x,dim=-1)[:,:,None]*F.normalize(ref.expand(n,-1,-1)[batch,idx],dim=-1)).sum(-1)*4
                else:
                    score=(q[:,:,None]*local_k).sum(-1)/20**.5
                weight=(score-3*dist).softmax(-1)
                matched=(weight[:,:,:,None]*local_v).sum(2)
                quality=weight.amax(-1,keepdim=True)
            read=self.read(torch.cat((x,matched,x-matched,quality),2))
            evidence=torch.cat((read.mean(1),read.amax(1)),1)
            feedback=x.new_zeros(n,8)
            if self.mode in ("feedback","guided"):
                feedback=torch.cat((t[:,:3,3]/5,t[:,2,1:2]*8,t[:,0,2:3]*8,t[:,1,0:1]*8,
                                    x.new_full((n,1),step/3),x.new_ones(n,1)),1)
            head=self.update[step if self.mode=="untied" else 0]
            delta,hidden=head(torch.cat((evidence,feedback),1),hidden)
            t=exp(delta)@t
            work.append(t)
        return work


def discrepancy(pred,truth,points):
    # Mean squared displacement on a fixed, approximately isotropic set of
    # evaluation points couples angular and translational errors in mm.
    x=points@pred[:,:3,:3].transpose(1,2)+pred[:,None,:3,3]
    z=points@truth[:,:3,:3].transpose(1,2)+truth[:,None,:3,3]
    return (x-z).square().sum(2).mean()


def normalize(x):
    y=x/(x.sum(axis=(1,2,3,4),keepdims=True).clamp(min=1))
    return torch.log1p(y*18000)


def write_checkpoints(out,rows,curves):
    for filename,items in (("neural_predictions.csv",rows),("learning_curve.csv",curves)):
        if items:
            with (out/filename).open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)


def train(out):
    if not (out/"validation_references.json").exists():
        subprocess.run(["/opt/conda/envs/pet_motion/bin/python","-m",
                        "experiments.exp07_recurrent_projection_registration.spatial","validation"],
                       check=True,timeout=300)
    device="cuda"
    torch.manual_seed(72027)
    torch.set_num_threads(2)
    geometry_validation(device)
    (out/"checkpoints").mkdir(exist_ok=True)
    data_files=sorted(out.glob("*_spatial.npz"))
    assert len(data_files)==2
    rows=[]
    curves=[]
    gates={}
    for file in data_files:
        phantom=file.name.removesuffix("_spatial.npz")
        data=np.load(file)
        raw=data["moving"]
        raw_refs=np.concatenate((data["refs"],np.load(out/f"{phantom}_validation_reference.npy")[None]),axis=0)
        moving=normalize(torch.from_numpy(raw).to(device))
        refs=normalize(torch.from_numpy(raw_refs).to(device))
        gt=targets(torch.from_numpy(data["gt"]).to(device=device,dtype=torch.float32))
        points=torch.from_numpy((data["points"]-data["center"])[::31].astype(np.float32)).to(device)
        split=data["split"]
        train_idx=np.flatnonzero(split=="train")
        dev=torch.tensor(np.flatnonzero(split=="validation"),device=device)
        test_idx=np.flatnonzero(split=="test")
        initial=discrepancy(torch.eye(4,device=device)[None].expand(len(dev),-1,-1),gt[dev],points).item()
        versions=[("correlation",48),("direct",96),("global",96),("correlation",96),
                  ("shared",96),("untied",96),("feedback",96),("guided",96)]
        viable=False
        for method,limit in versions:
            if method in ("shared","untied","feedback","guided") and not viable:
                continue
            loops=1 if method in ("direct","global","correlation") else 4
            model=Registrar(method,device).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            best=float("inf")
            last=0
            start=perf_counter()
            idx=torch.tensor(train_idx[:limit],device=device)
            for epoch in range(48):
                model.train()
                for ids in idx[torch.randperm(len(idx),device=device)].split(8):
                    opt.zero_grad()
                    values=model(moving[ids],model.ref(refs[:1]),loops)
                    loss=sum(discrepancy(x,gt[ids],points) for x in values)/len(values)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),5)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    val=discrepancy(model(moving[dev],model.ref(refs[2:3]),loops)[-1],gt[dev],points).item()
                if val<best-1e-4:
                    best=val
                    state={k:v.detach().clone() for k,v in model.state_dict().items()}
                    last=epoch
                if epoch-last>=9 or perf_counter()-start>85:
                    break
            model.load_state_dict(state)
            training=perf_counter()-start
            if method in ("direct","global","correlation") and limit==96:
                viable|=best<.90*initial
            curves.append(dict(phantom=phantom,method=method,training_poses=limit,validation_mse=best,
                               identity_mse=initial,training_s=training,epochs=epoch+1))
            torch.save(state,out/"checkpoints"/f"{phantom}_{method}_{limit}.pt")
            with torch.no_grad():
                torch.cuda.synchronize()
                start=perf_counter()
                ref_cache=model.ref(refs[1:2])
                torch.cuda.synchronize()
                encoding=perf_counter()-start
                for i in test_idx:
                    for used in range(1,loops+1):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        allocated=torch.cuda.memory_allocated()
                        start=perf_counter()
                        frame=normalize(torch.from_numpy(raw[i:i+1]).to(device))
                        pose=model(frame,ref_cache,used)[-1][0].cpu().numpy()
                        neural=perf_counter()-start
                        peak=torch.cuda.max_memory_allocated()-allocated
                        rows.append(dict(phantom=phantom,pose=str(data["pose"][i]),seed=int(data["seed"][i]),
                                         method=method,training_poses=limit,loops=used,prep_s=float(data["prep_s"][i]),
                                         inference_s=neural,reference_encoding_s=encoding,
                                         runtime_s=neural+float(data["prep_s"][i]),peak_increment_bytes=peak,
                                         parameters=sum(x.numel() for x in model.parameters()),validation_mse=best,
                                         **{f"matrix_{j}":float(v) for j,v in enumerate(pose.ravel())}))
            write_checkpoints(out,rows,curves)
            print(phantom,method,limit,"validation RMS",round(best**.5,3),"identity",round(initial**.5,3),flush=True)
        gates[phantom]=viable
    (out/"network_complete.json").write_text(json.dumps(dict(status="PASS",recurrent_validation_gate=gates),indent=2)+"\n")


if __name__=="__main__":
    train(HERE)
