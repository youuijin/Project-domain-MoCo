"""Evaluate existing Torch models and bounded overfit controls."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..exp07_recurrent_projection_registration.network import Registrar, targets, exp, discrepancy, normalize, geometry_validation

HERE=Path(__file__).resolve().parent
EXP7=HERE.parent/"exp07_recurrent_projection_registration"


def save(path,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def scalar(model,x,ref,gt,pts):
    t=model(x,model.ref(ref),1)[0]
    a=pts@t[:,:3,:3].transpose(1,2)+t[:,None,:3,3]
    b=pts@gt[:,:3,:3].transpose(1,2)+gt[:,None,:3,3]
    e=(a-b).square().sum(2).mean(1).sqrt().detach().cpu().numpy()
    d=t[:,:3,3].detach().cpu().numpy()
    rotation=torch.rad2deg(torch.acos(((t[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)/2).clamp(-1,1))).detach().cpu().numpy()
    return dict(prediction_rotation_sd_deg=float(np.std(rotation)),median_tre_mm=float(np.median(e)),p95_tre_mm=float(np.quantile(e,.95)),
                hit_1mm=np.mean(e<=1),prediction_translation_sd=float(np.linalg.norm(d.std(0))),
                prediction_pose_rms=float(np.sqrt(np.mean(t[:, :3,3].detach().cpu().numpy()**2))))


def main():
    torch.manual_seed(82075)
    torch.set_num_threads(2)
    device="cuda"
    geometry_validation(device)
    known=targets(torch.tensor([[3.,-2.,1.,0.,0.,90.]],device=device))
    torch.testing.assert_close(known[0,:3,:3]@torch.tensor([1.,0.,0.],device=device),
                               torch.tensor([0.,1.,0.],device=device),atol=1e-6,rtol=1e-6)
    x=exp(torch.tensor([[.5,0.,0.,0.,0.,0.]],device=device))
    torch.testing.assert_close(x[0,:3,3],torch.tensor([1.,0.,0.],device=device))
    # Independent SE(3) composition check on actual transformed probe points.
    p=torch.tensor([8.,9.,-5.,1.],device=device)
    torch.testing.assert_close((x@known)[0]@p,x[0]@(known[0]@p))
    rows=[]
    curves=[]
    matching=[]
    for name in ("brainweb","shepp_logan"):
        def tensor(a):
            return torch.as_tensor(a,device=device,dtype=torch.float32)
        with np.load(HERE/f"{name}_audit_input.npz") as d:
            pos=targets(tensor(d["gt"]))
            eval_pts=tensor(d["points"]-d["center"])
            pts=eval_pts[::31]
            r=normalize(tensor(d["stationary"][None]))
            other=normalize(tensor(d["other_reference"][None]))
            raw=tensor(d["expected"][None])
            x0=normalize(raw)
            torch.testing.assert_close(x0,normalize(raw*2),atol=2e-6,rtol=2e-6)
            assert torch.isfinite(x0).all()
            xsmall=normalize(tensor(d["original"]))
            repeat=normalize(tensor(d["repeat"]))
        cached=Registrar("correlation",device).to(device)
        checkpoint=EXP7/"checkpoints"/f"{name}_correlation_96.pt"
        cached.load_state_dict(torch.load(checkpoint,map_location=device))
        cached.eval()
        with np.load(EXP7/f"{name}_spatial.npz") as d:
            refs=normalize(tensor(d["refs"]))
            g=targets(tensor(d["gt"]))
            split=d["split"]
            raw=d["moving"]
            data=normalize(tensor(raw))
            replay=[(i,str(d["pose"][i]),int(d["seed"][i]),float(d["prep_s"][i])) for i in range(len(split))
                    if split[i]=="test" and str(d["pose"][i]) in ("rz_plus5","combined_2","combined_3")]
        validation=normalize(tensor(np.load(EXP7/f"{name}_validation_reference.npy")[None]))
        with torch.no_grad():
            for label,ref in (("train",refs[:1]),("validation",validation),("test",refs[1:])):
                sel=np.flatnonzero(split==label)
                # Keep exact frame statistics without holding all attention activations.
                chunks=[]
                for idx in np.array_split(sel,max(1,(len(sel)+5)//6)):
                    chunks.append(cached(data[idx],cached.ref(ref),1)[0])
                t=torch.cat(chunks)
                z=g[sel]
                a=eval_pts@t[:,:3,:3].transpose(1,2)+t[:,None,:3,3]
                b=eval_pts@z[:,:3,:3].transpose(1,2)+z[:,None,:3,3]
                e=(a-b).square().sum(2).mean(1).sqrt().cpu().numpy()
                translation=t[:,:3,3].cpu().numpy()
                rotation=torch.rad2deg(torch.acos(((t[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)/2).clamp(-1,1))).cpu().numpy()
                rows.append(dict(phantom=name,model="Exp7 frozen correlation",condition=label,n=len(sel),
                                 median_tre_mm=float(np.median(e)),p95_tre_mm=float(np.quantile(e,.95)),
                                 hit_1mm=np.mean(e<=1),prediction_translation_sd=float(np.linalg.norm(translation.std(0))),
                                 prediction_pose_rms=float(np.sqrt(np.mean(translation**2))),
                                 prediction_rotation_sd_deg=float(np.std(rotation)),
                                 loss_mse_mm2=float((e*e).mean()),
                                 identity_tre_mm=float((eval_pts@z[:,:3,:3].transpose(1,2)+z[:,None,:3,3]-eval_pts).square()
                                                       .sum(2).mean(1).sqrt().median())))
            direct=Registrar("direct",device).to(device)
            direct.load_state_dict(torch.load(EXP7/"checkpoints"/f"{name}_direct_96.pt",map_location=device))
            direct.eval()
            reference_cache=direct.ref(refs[:1])
            for i,pose,seed,prep in replay:
                torch.cuda.synchronize()
                start=perf_counter()
                pred=direct(normalize(tensor(raw[i:i+1])),reference_cache,1)[0]
                torch.cuda.synchronize()
                elapsed=perf_counter()-start+prep
                err=float(discrepancy(pred,g[i:i+1],eval_pts).sqrt())
                matching.append(dict(phantom=name,pose=pose,seed=seed,target=300000,method="Exp7 direct same-reference",
                                     runtime_s=elapsed,tre_mm=err))
        for condition,frames,target,count in (("noise_free_single",x0,pos[:1],1),("small_training",xsmall,pos,12)):
            model=Registrar("correlation",device).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            start=perf_counter()
            remaining=0
            best=np.inf
            for updates in range(1,601):
                opt.zero_grad()
                pred=model(frames,model.ref(r),1)[0]
                loss=discrepancy(pred,target,pts)
                loss.backward()
                grad=sum(float(p.grad.square().sum()) for p in model.encoder.parameters() if p.grad is not None)**.5
                readout=sum(float(p.grad.square().sum()) for p in model.update.parameters() if p.grad is not None)**.5
                if updates==1 or updates%25==0:
                    curves.append(dict(phantom=name,condition=condition,n=count,optimizer_step=updates,
                                       loss_mse_mm2=float(loss),encoder_gradient=grad,update_gradient=readout))
                opt.step()
                if float(loss)<best:
                    best=float(loss)
                    state={k:v.detach().clone() for k,v in model.state_dict().items()}
                    remaining=0
                else:
                    remaining+=1
                if best<.075 or remaining>=100 or perf_counter()-start>100:
                    break
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                rows.append(dict(phantom=name,model="Exp7 correlation retrained",condition=condition,n=count,
                                 steps=updates,fit_s=perf_counter()-start,loss_mse_mm2=best,
                                 normalized_input_norm=float(frames.norm()/max(1,len(frames))),
                                 encoded_pair_difference=float((model.encode(frames)-model.encode(r)).square().mean().sqrt()),
                                 **scalar(model,frames,r,target,eval_pts)))
                if count==12:
                    for label,y,reference in (("independent_Poisson",repeat,r),("independent_reference",repeat,other)):
                        rows.append(dict(phantom=name,model="Exp7 correlation retrained",condition=label,n=12,
                                         **scalar(model,y,reference,pos,eval_pts)))
            print(name,condition,"training RMS",round(best**.5,3),flush=True)
            save(HERE/"training_audit.csv",rows)
            save(HERE/"audit_optimization_trace.csv",curves)
    old=[]
    with (EXP7/"learning_curve.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"]=="correlation":
                old.append(dict(phantom=row["phantom"],training_poses=row["training_poses"],validation_mse=row["validation_mse"],
                                status="Exp7 measured independent-reference validation"))
    for name in ("brainweb","shepp_logan"):
        for n in (256,512,1024):
            old.append(dict(phantom=name,training_poses=n,validation_mse="",
                            status="deferred after 96-pose held-out and optimization audit"))
    save(HERE/"learning_curve.csv",old)
    save(HERE/"matching_regression.csv",matching)
    (HERE/"audit_complete.json").write_text(json.dumps(dict(status="PASS",geometry_and_units="PASS",
         expanded_sizes="not run",model="Exp7 correlation"))+"\n")


if __name__=="__main__":
    main()
