"""Independent small-angle Poisson diagnostics and causal observed aggregation."""
import numpy as np
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.learn import Data
from ..direction_aware_geometric_motion_pilot.evaluate import restore
from ..motion_information_preservation_pilot.information import noise_information
from .common import CACHE, CONFIG, P2, write
from .evaluate import checkpoints


def cosine(a,b):
    return (F.normalize(a,dim=-1)-F.normalize(b,dim=-1)).norm(dim=-1)


def encode(model,y,exposure):
    shape=y.shape[:-1]
    y=y.reshape(-1,y.shape[-1])
    exposure=exposure.reshape(-1)
    return torch.cat([model(x,e) for x,e in zip(y.split(64),exposure.split(64),strict=True)]).reshape(*shape,-1)


def aggregate(model,y,z,cut):
    tests=[]
    for t in range(1,y.shape[1]):
        prefix=[torch.ones(len(y),device=y.device,dtype=torch.bool)]
        for j in range(1,min(4,t)+1):
            prefix.append(prefix[-1]&(cosine(z[:,t],z[:,t-j])<=cut))
        mask=torch.stack(prefix,dim=1)
        weights=mask.flip(dims=(1,))
        step=y[:,t+1-len(prefix):t+1]
        count=weights.sum(1)
        combined=(step*weights[...,None]).sum(1)
        tests.append((encode(model,combined,count),count,weights))
    features=torch.stack([r[0] for r in tests],dim=1)
    counts=torch.stack([r[1] for r in tests],dim=1)
    return features,counts,tests


@torch.inference_mode()
def measurements(data,model,tag,seed):
    empirical=[]
    detect=[]
    sources=sorted((P2/"training_cache").glob("diagnostic_brainweb04_*.npz"))
    known=data.rates("brainweb04",0)[data.audit["splits"]["validation"]]
    budget=torch.ones((len(known),10),device=data.device)
    eval_rng=data.rng(204121)
    stationary=torch.poisson(known[:,None,:].expand(-1,10,-1)*300000,generator=eval_rng)
    latent=encode(model,stationary,budget)
    thresh=float(torch.quantile(cosine(latent[:,1:],latent[:,:-1]),.95))
    aggregate_negative,_,_=aggregate(model,stationary,latent,thresh)
    operating=[float(torch.quantile(cosine(latent[:,0:1],z),.95)) for z in (latent[:,1:],aggregate_negative)]
    for path in sources:
        i=int(path.stem.rsplit("_",1)[1])
        with np.load(path) as f:
            array=torch.as_tensor(f["coarse"],device=data.device)
        for c in CONFIG["counts"]:
            for h,j in ((.25,0),(.5,1),(1.,2)):
                expected=array[j]*(c/300000)
                y=torch.poisson(expected[:,None,:].expand(-1,96,-1),generator=data.rng(204122+i+int(4*h)+c))
                z=F.normalize(encode(model,y,torch.full((13,96),c/300000,device=data.device)),dim=-1)
                info,extra=noise_information(z.cpu().double().numpy(),h,.25)
                eig=np.linalg.eigvalsh(info)
                empirical.append(dict(model=tag,seed=seed,pose_id=i,nominal_count=c,perturbation_mm=h,
                    weakest_information=eig[0],max_information=eig[-1],stationary_noise=extra["noise_rms"],
                    weakest_jacobian_singular=extra["jac_s6"]))
        for h,j in ((.25,0),(.5,1)):
            base=array[j,0]
            for u,k in enumerate((8,10,12)):
                target=array[j,k]
                pattern=torch.cat([base[None,:].expand(4,-1),target[None,:].expand(6,-1)])
                y=torch.poisson(pattern[None].expand(16,-1,-1),generator=data.rng(204322+i+int(4*h)+u))
                z=encode(model,y,torch.ones((16,10),device=data.device))
                agg,n,kept=aggregate(model,y,z,thresh)
                delay_mass=[]
                for t,(_,count,mask) in enumerate(kept,1):
                    if t>=4:
                        indices=np.arange(t+1-mask.shape[1],t+1)
                        pre=torch.as_tensor(indices<4,device=data.device)
                        delay_mass.append(mask[:,pre].sum(1)/count)
                contamination=torch.stack(delay_mass,dim=1)
                for k,features in enumerate((z[:,1:],agg)):
                    score=cosine(z[:,:1],features)
                    mask=(score[:,3:]>operating[k]).cpu().numpy()
                    detected=mask.any(1)
                    detect.append(dict(model=tag,seed=seed,pose_id=i,axis=("rx","ry","rz")[u],motion_mm=h,
                        policy=("single","observed_aggregate")[k],stable_cut=thresh,frozen_5pct_cut=operating[k],
                        detected_by_6s_frac=detected.mean(),median_delay_s=np.median(mask[detected].argmax(1)) if detected.any() else None,
                        first_motion_detection_frac=mask[:,0].mean(),predetection_false_alarm=float((score[:,:3]>operating[k]).float().mean()),
                        observed_frames_post_switch=float(n[:,3:].float().mean()) if k else 1.,
                        previous_pose_count_fraction=float(contamination.mean()) if k else 0.))
    return empirical,detect


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    data=Data("cuda:0")
    available=checkpoints()
    rows=[]; aggregation=[]
    cross=[]
    for tag in ("A4_fixed","small_oversample","small_multiscale","small_quarter","small_one"):
        for file in available.get(tag,[]):
            meta,encoder,_=restore(file,data.geometry,data.device)
            a,b=measurements(data,encoder,tag,meta["seed"])
            rows.extend(a); aggregation.extend(b)
    for tag in ("A4_fixed","A6_fixed","B2","B3"):
        for file in available.get(tag,[]):
            meta,encoder,_=restore(file,data.geometry,data.device)
            with torch.inference_mode():
                for path in sorted(CACHE.glob("diagnostic_subject_*.npz")):
                    _,_,subject,anchor=path.stem.split("_")
                    with np.load(path) as f:
                        rate=torch.as_tensor(f["coarse"],device=data.device)
                    for count in CONFIG["counts"]:
                        y=torch.poisson(rate[:,None].expand(-1,64,-1)*(count/300000),
                            generator=data.rng(204521+count+int(anchor)))
                        z=F.normalize(encode(encoder,y,torch.full((13,64),count/300000,device=data.device)),dim=-1)
                        info,extra=noise_information(z.cpu().double().numpy(),.5,.25)
                        cross.append(dict(model=tag,seed=meta["seed"],subject=subject,pose_id=int(anchor),count=count,
                            weakest_information=np.linalg.eigvalsh(info)[0],stationary_noise=extra["noise_rms"]))
    write("small_rotation_empirical_information.csv",rows)
    write("observed_small_rotation_aggregation.csv",aggregation)
    if cross:
        write("subject_empirical_information.csv",cross)


if __name__=="__main__":
    main()
