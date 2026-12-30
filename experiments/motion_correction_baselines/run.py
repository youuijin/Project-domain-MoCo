"""Matched image-domain motion correction baselines on the archived trajectories."""
import argparse
import csv
import json
from pathlib import Path

import cupy as cp
import nibabel as nib
import numpy as np
from cupyx.scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.stats import chi2

from motion import warp_volume_transform, KeyframedMotion, MotionKeyframe, motion_integration_edges
from projection import configured_scanner
from simulation_environment.common import ENV
from ..exp01_motion_modeling.run import Scanner, clock, rigid, sample
from ..exp03_conventional_comparison.run import ProjectedFrames, MOTION, choose, reg_result

HERE=Path(__file__).resolve().parent
RATE=300000
SECONDS=60
ITERATIONS=10
FRAME_ITERATIONS=5

ADJOINT=cp.RawKernel(r'''
extern "C" __global__ void scatter(const float* input,const float* a,float* output,int nx,int ny,int nz){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=nx*ny*nz || input[i]==0) return;
 int x=i/(ny*nz), y=(i/nz)%ny, z=i%nz;
 float p=a[0]*x+a[1]*y+a[2]*z+a[3], q=a[4]*x+a[5]*y+a[6]*z+a[7], r=a[8]*x+a[9]*y+a[10]*z+a[11];
 if(p<0 || q<0 || r<0 || p>nx-1 || q>ny-1 || r>nz-1) return;
 int X=(int)p,Y=(int)q,Z=(int)r;
 float u=p-X,v=q-Y,w=r-Z;
 for(int j=0;j<2 && X+j<nx;j++) for(int k=0;k<2 && Y+k<ny;k++) for(int l=0;l<2 && Z+l<nz;l++){
  float weight=(j?u:1-u)*(k?v:1-v)*(l?w:1-w);
  if(weight>0) atomicAdd(output+((X+j)*ny+Y+k)*nz+Z+l,input[i]*weight);
 }
}''',"scatter")


def warp(a,t,g):
    return warp_volume_transform(a,t,g.spacing,g.origin)


def adjoint(a,t,g):
    if np.array_equal(t,np.eye(4)):
        return a
    out=cp.zeros_like(a)
    affine=np.linalg.solve(g.affine,np.linalg.solve(t,g.affine))[:3]
    ADJOINT(((a.size+255)//256,),(256,),(
        cp.ascontiguousarray(a),cp.asarray(affine,dtype=cp.float32),out,*map(np.int32,a.shape)))
    return out


def aggregate(frames):
    idx=cp.concatenate([cp.asarray(e[0]) for e in frames])
    y=cp.concatenate([e[1] for e in frames])
    order=cp.argsort(idx)
    idx=idx[order]
    starts=cp.r_[0,cp.flatnonzero(idx[1:]!=idx[:-1])+1]
    unique,counts=idx[starts],cp.add.reduceat(y[order],starts)
    return dict(idx=cp.asnumpy(unique),y=counts)


def simulate(scanner,image,distribution,mass,path,seed):
    rng=np.random.default_rng(seed)
    frames=[]
    last=None
    current=None
    for sec in range(SECONDS):
        edges=motion_integration_edges(path,[sec,sec+1.],.25) if path else np.array([sec,sec+1])
        mats=[path((lo+hi)/2).matrix() for lo,hi in zip(edges[:-1],edges[1:])] if path else [np.eye(4)]
        if len(mats)==1 and np.array_equal(mats[0],np.eye(4)):
            rate,dist=mass,distribution
        elif len(mats)==1 and last is not None and np.array_equal(mats[0],last):
            rate,dist=current
        else:
            mixed=cp.zeros_like(image)
            for t,dt in zip(mats,np.diff(edges)):
                mixed+=warp(image,t,scanner.grid)*dt
            raw,dist,_=scanner.full(mixed,distribution=True)
            rate=raw[0]
        last=mats[0] if len(mats)==1 else None
        current=rate,dist
        frames.append(sample(scanner,dist,RATE*rate/mass,rng))
    return frames


def clustering(frames,scanner):
    signal=np.stack([scanner.feature_sample(idx,y)[:3] for idx,y in frames])
    delta=np.diff(signal,axis=0)
    scale=np.maximum(1.4826*np.median(abs(delta-np.median(delta,axis=0)),axis=0)/np.sqrt(2),.01)
    q=signal/scale
    hz=np.arange(len(q))
    w=np.exp(-.5*((hz[:,None]-hz)/2.)**2-.5*np.sum((q[:,None]-q)**2,axis=2)/3.**2)
    smooth=w@q/w.sum(axis=1)[:,None]
    nodes=[(i,i+1,v) for i,v in enumerate(smooth)]
    threshold=chi2.ppf(.999,3)
    while len(nodes)>1:
        amounts=np.array([b-a for a,b,_ in nodes])
        cost=np.array([np.sum((x[2]-y[2])**2) for x,y in zip(nodes[:-1],nodes[1:])])
        cost*=amounts[:-1]*amounts[1:]/(amounts[:-1]+amounts[1:])
        small=(amounts[:-1]<3)|(amounts[1:]<3)
        k=int(np.argmin(np.where(small,cost,np.inf))) if small.any() else int(np.argmin(cost))
        if not small.any() and cost[k]>threshold:
            break
        a,b=nodes[k:k+2]
        mean=(a[2]*amounts[k]+b[2]*amounts[k+1])/(amounts[k]+amounts[k+1])
        nodes[k:k+2]=[(a[0],b[1],mean)]
    return [(a,b) for a,b,_ in nodes],signal,smooth*scale,scale


def projected_mi(fixed,moving,g):
    # Two orthogonal summed projections. Transform the 3D volume at every objective evaluation.
    def projections(v):
        return [v.sum(axis=axis) for axis in (2,0)]
    a=gaussian_filter(fixed,0.8)
    b=gaussian_filter(moving,0.8)
    valid=[]
    def quantize(v,scale):
        return cp.minimum((cp.maximum(v,0)/scale*31).astype(cp.int32),31)
    for image in projections(a):
        keep=image>.025*image.max()
        valid.append((keep,quantize(image[keep],cp.maximum(image.max(),1e-12))))
    scales=[cp.maximum(p.max(),1e-12) for p in projections(b)]
    def objective(x):
        m=warp(b,rigid(x,g.center).matrix(),g)
        values=[]
        for (keep,a),p,scale in zip(valid,projections(m),scales):
            hist=cp.bincount(a*32+quantize(p[keep],scale),minlength=1024).reshape(32,32).astype(cp.float32)
            hist/=cp.maximum(hist.sum(),1)
            independent=hist.sum(axis=0)[None,:]*hist.sum(axis=1)[:,None]
            values.append(cp.sum(hist*(cp.log(cp.maximum(hist,1e-12))-cp.log(cp.maximum(independent,1e-12)))))
        return -float(sum(values))
    zero=np.zeros(6)
    initial=objective(zero)
    out=minimize(objective,zero,method="Powell",bounds=[(-18,18)]*6,
                 options=dict(maxfev=220,xtol=.12,ftol=.0004))
    x=out.x if np.isfinite(out.fun) and out.fun<initial else zero
    return rigid(x,g.center).matrix(),out.nfev


def tree(images,g):
    level=[(img,{i:np.eye(4)}) for i,img in enumerate(images)]
    records=[]
    depth=0
    while len(level)>1:
        next_level=[]
        for start in range(0,len(level),3):
            target,mats=level[start]
            mats=dict(mats)
            for floating,child in level[start+1:start+3]:
                t=clock()
                mapping,n=projected_mi(target,floating,g)
                target=target+warp(floating,mapping,g)
                records.append(dict(level=depth,target=min(mats),source=min(child),evaluations=n,elapsed_s=clock()-t))
                mats.update({i:mapping@old for i,old in child.items()})
            next_level.append((target,mats))
        level=next_level
        depth+=1
    return level[0][1],records


def motion_em(scanner,observations,intervals,mats):
    t=clock()
    denom=cp.zeros_like(scanner.sens)
    parts=[]
    for k,(a,b) in enumerate(intervals):
        to_scanner=np.linalg.inv(mats[k])
        denom+=(b-a)*adjoint(scanner.sens,to_scanner,scanner.grid)
        ob=observations[k]
        parts.append((scanner.op(scanner.endpoints(ob["idx"])),ob["y"].astype(cp.float32),to_scanner))
    x=(denom>0).astype(cp.float32)
    den=cp.where(denom>0,denom,1)
    setup=clock()-t
    t=clock()
    for _ in range(ITERATIONS):
        num=cp.zeros_like(x)
        for op,y,fwd in parts:
            moved=warp(x,fwd,scanner.grid)
            pred=op(moved)
            back=op.adjoint(y/cp.maximum(pred,1e-16))
            num+=adjoint(back,fwd,scanner.grid)
        x*=num/den
    return x*SECONDS,setup,clock()-t


def first_frame_sum(recon,observations,iterations):
    grid=recon.grids[2]
    t=clock()
    images=[recon.reconstruct(o,2,1,(iterations,),0.)[iterations][0] for o in observations]
    reconstruction=clock()-t
    t=clock()
    total=images[0].copy()
    transforms=[np.eye(4)]
    for image in images[1:]:
        registration=reg_result(images[0],image,grid,grid.center,choose({}))
        mapping=np.linalg.inv(rigid(registration["x"],grid.center).matrix())
        transforms.append(mapping)
        total+=warp(image,mapping,grid)
    return total,transforms,reconstruction,clock()-t


def metrics(image,truth,fixed):
    a,b,c=map(cp.asnumpy,(image,truth,fixed))
    keep=b>0
    def compare(v):
        scale=np.dot(a[keep],v[keep])/max(np.dot(a[keep],a[keep]),1e-20)
        error=a*scale-v
        return float(np.linalg.norm(error[keep])/np.linalg.norm(v[keep])),float(np.corrcoef(a[keep],v[keep])[0,1])
    nrmse,ncc=compare(b)
    reference_error,reference_ncc=compare(c)
    return dict(nrmse_truth=nrmse,ncc_truth=ncc,nrmse_stationary=reference_error,ncc_stationary=reference_ncc)


def write(path,rows):
    ready=path.exists()
    with path.open("a",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        if not ready:
            w.writeheader()
        w.writerows(rows)


def main(name):
    scanner=Scanner()
    recon=ProjectedFrames(scanner)
    recon.scanner_config=configured_scanner()
    vol=cp.asarray(nib.load(ENV/"phantoms"/name/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
    cached=np.load(ENV/"projections"/name/"reference_vrp.npy",mmap_mode="r")
    raw,dist,_=scanner.full(cached=cached,distribution=True)
    mass=raw[0]
    grid=scanner.grid
    rng=np.random.default_rng(83054)
    check=np.eye(4); check[:3,3]=[1.2,-2.3,.7]
    u=cp.asarray(rng.random(grid.shape,dtype=np.float32)); v=cp.asarray(rng.random(grid.shape,dtype=np.float32))
    dots=np.array([float(cp.sum(warp(u,check,grid)*v,dtype=cp.float64)),
                   float(cp.sum(u*adjoint(v,check,grid),dtype=cp.float64))])
    assert abs(dots[0]/dots[1]-1)<1e-5
    # A single independent stationary draw over the identical nominal exposure.
    si,sy=sample(scanner,dist,RATE*SECONDS,np.random.default_rng(811))
    fixed=recon.reconstruct(dict(idx=si,y=sy),2,1,(ITERATIONS,),0.)[ITERATIONS][0]
    del si,sy,u,v
    scenarios=json.loads(MOTION.read_text())["scenarios"]
    for j,(scenario,config) in enumerate(scenarios.items()):
        if (HERE/f"{name}_{scenario}_images.npz").exists():
            continue
        path=KeyframedMotion([MotionKeyframe(**f) for f in config["keyframes"]],center_mm=grid.center)
        t=clock()
        frames=simulate(scanner,vol,dist,mass,path,8200+j)
        simulation=clock()-t
        print(name,scenario,"acquisition ready",flush=True)
        reference_path=path(.5).matrix()
        truth=warp(vol,reference_path,grid)
        expected_fixed=warp(fixed,reference_path,grid)
        results={}
        def record(method,img,intervals,seg,aggregate_time,frame_time,register_time,final_time,setup,
                   filename="metrics.csv"):
            if filename=="metrics.csv":
                results[method]=cp.asnumpy(img)
            write(HERE/filename,[dict(phantom=name,scenario=scenario,method=method,frames=len(intervals),
                 observed=observed,simulation_s=simulation,segmentation_s=seg,aggregation_s=aggregate_time,
                 frame_recon_s=frame_time,registration_and_merge_s=register_time,final_recon_s=final_time,
                 operator_setup_s=setup,total_s=seg+aggregate_time+frame_time+register_time+final_time+setup,
                 **metrics(img,truth,expected_fixed))])
        t=clock()
        all_obs=aggregate(frames)
        observed=int(all_obs["y"].sum())
        agg=clock()-t
        image,secs,setup=recon.reconstruct(all_obs,2,1,(ITERATIONS,),0.)[ITERATIONS]
        record("baseline_0",image,[(0,SECONDS)],0.,agg,0.,0.,secs,setup)
        del all_obs,image
        t=clock()
        intervals=[(s,s+10) for s in range(0,SECONDS,10)]
        observations=[aggregate(frames[a:b]) for a,b in intervals]
        agg=clock()-t
        assert sum(int(o["y"].sum()) for o in observations)==observed
        aligned,_,frame_sec,register_sec=first_frame_sum(recon,observations,FRAME_ITERATIONS)
        record("baseline_1",aligned,intervals,0.,agg,frame_sec,register_sec,0.,0.)
        aligned,transforms,frame_sec,register_sec=first_frame_sum(recon,observations,ITERATIONS)
        record("baseline_1_10iter",aligned,intervals,0.,agg,frame_sec,register_sec,0.,0.,"iteration_check.csv")
        nib.save(nib.Nifti1Image(cp.asnumpy(aligned),grid.affine),HERE/f"{name}_{scenario}_baseline_1_10iter.nii.gz")
        (HERE/f"{name}_{scenario}_baseline_1_10iter.json").write_text(json.dumps(
            {"intervals":intervals,"moving_to_first":[m.tolist() for m in transforms]},indent=2)+"\n")
        del observations,aligned
        t=clock()
        park_intervals,cod,smooth,noise=clustering(frames,scanner)
        seg=clock()-t
        t=clock()
        ob=[aggregate(frames[a:b]) for a,b in park_intervals]
        agg=clock()-t
        assert sum(int(o["y"].sum()) for o in ob)==observed
        t=clock()
        scans=[recon.reconstruct(o,4,1,(FRAME_ITERATIONS,),0.)[FRAME_ITERATIONS][0] for o in ob]
        frame_sec=clock()-t
        del frames
        t=clock()
        mats,nodes=tree(scans,recon.grids[4])
        register_sec=clock()-t
        image,setup,secs=motion_em(scanner,ob,park_intervals,mats)
        record("baseline_2_park_based",image,park_intervals,seg,agg,frame_sec,register_sec,secs,setup)
        with (HERE/f"{name}_{scenario}_motion.json").open("w") as f:
            json.dump(dict(intervals=park_intervals,cod=cod.tolist(),filtered=smooth.tolist(),noise=noise.tolist(),
                           transforms={k:m.tolist() for k,m in mats.items()},tree=nodes),f,indent=2)
        nib.save(nib.Nifti1Image(results["baseline_2_park_based"],grid.affine),HERE/f"{name}_{scenario}_park_based.nii.gz")
        np.savez_compressed(HERE/f"{name}_{scenario}_images.npz",truth=cp.asnumpy(truth),stationary=cp.asnumpy(expected_fixed),**results)
        print(name,scenario,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phantom",choices=("shepp_logan","brainweb"))
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    HERE=args.output.resolve()
    HERE.mkdir(parents=True,exist_ok=True)
    main(args.phantom)
