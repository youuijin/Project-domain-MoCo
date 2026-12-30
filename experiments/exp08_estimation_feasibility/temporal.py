"""Causal Local Fisher on one shared, frame-integrated 60 s realization."""
from pathlib import Path

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from motion import KeyframedMotion, MotionKeyframe, motion_integration_edges, warp_volume_transform
from simulation_environment.common import read_json, write_json
from ..exp03_conventional_comparison.run import MOTION
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid, sample, vector
from ..exp04_accelerated_estimation.run import Case, metric, objective, original_initial
from ..exp06_learned_motion_update.run import proposal,step

HERE=Path(__file__).resolve().parent
METHODS=("independent","previous","velocity","reset")
SEED=82107
RATE=300000


def extrapolate(last,previous,center):
    a=rigid(last,center).matrix()
    b=rigid(previous,center).matrix()
    t=a@np.linalg.inv(b)@a
    return np.r_[t[:3,3]-center+t[:3,:3]@center,Rotation.from_matrix(t[:3,:3]).as_euler("xyz",degrees=True)]


def change(a,b):
    return float(np.linalg.norm((a-b)/np.r_[[1.]*3,[2.]*3]))


def main():
    case=Case("brainweb")
    ref=case.refs(0.)[0]["R1"]
    s=case.scanner
    begin=clock()
    _,ref_distribution,_=s.full(ref["image"],distribution=True)
    prop=proposal(case,ref,ref_distribution,16000)
    fisher_setup_s=clock()-begin
    noise=np.random.default_rng(SEED+80)
    h0=[]
    for _ in range(48):
        idx,y=sample(s,case.still,RATE,noise)
        h0.append(original_initial(case,ref,dict(idx=idx,y=y,target=RATE,bg=0.))["jacobian"])
    threshold=float(np.quantile([change(b,a) for a,b in zip(h0[::2],h0[1::2],strict=True)],.95))
    cfg=read_json(MOTION)["scenarios"]
    events=[]
    for j,name in enumerate(("sudden","gradual","complex")):
        start_trajectory=clock()
        path=KeyframedMotion([MotionKeyframe(**f) for f in cfg[name]["keyframes"]],center_mm=case.center)
        midposes=[vector(path(i+.5)) for i in range(60)]
        highlight=1+int(np.argmax([metric(b,a,case.points)["tre_mm"] for a,b in zip(midposes[:-1],midposes[1:],strict=True)]))
        last_features=None
        previous_static=None
        held_sampler=None
        history={(method,k):[] for method in METHODS for k in (1,2,3)}
        rng=np.random.default_rng(SEED+j)
        sum_sim=0.
        for frame in range(60):
            t=clock()
            edges=motion_integration_edges(path,[float(frame),float(frame+1)],.25)
            times=(edges[:-1]+edges[1:])/2
            weights=np.diff(edges)
            poses=np.array([vector(path(float(i))) for i in times])
            static=poses[0] if len(poses)==1 else None
            if static is not None and previous_static is not None and np.array_equal(previous_static,static):
                mass,dist=held_sampler
            elif static is not None and np.allclose(static,0):
                mass,dist=case.base,case.still
            else:
                mixed=cp.zeros_like(case.image)
                for p,w in zip(poses,weights,strict=True):
                    mixed+=s.warp(case.image,rigid(p,case.center))*w
                raw,dist,_=s.full(mixed,distribution=True)
                mass=raw[0]
            previous_static=static
            held_sampler=(mass,dist) if static is not None else None
            seed=int(rng.integers(2**32))
            idx,y=sample(s,dist,RATE*mass/case.base,np.random.default_rng(seed))
            obs=dict(idx=idx,y=y,target=RATE,bg=0.)
            sim=clock()-t
            sum_sim+=sim
            t=clock()
            feature=original_initial(case,ref,obs)["jacobian"]
            score=change(feature,last_features) if last_features is not None else 0.
            reset=score>threshold
            feature_s=clock()-t
            last_features=feature
            t=clock()
            ob=objective(case,ref,obs)
            prep=clock()-t
            truth=vector(path(frame+.5))
            output=[]
            for (method,k),h in history.items():
                t=clock()
                x=(feature.copy() if not h or method=="independent" or (method=="reset" and reset) else h[-1].copy())
                if method=="velocity" and len(h)>=2:
                    x=extrapolate(h[-1],h[-2],case.center)
                x=np.clip(x,-18,18)
                valid=True
                calls=0
                for _ in range(k):
                    calls+=1
                    _,g,info,*_=step(case,ref,ob,x,prop)
                    if g is None:
                        valid=False
                        break
                    x=np.clip(x-.75*np.linalg.solve(info,g),-18,18)
                elapsed=clock()-t
                h.append(x.copy())
                stats=metric(x,truth,case.points)
                interval=np.sqrt(sum(w*metric(x,p,case.points)["tre_mm"]**2 for p,w in zip(poses,weights,strict=True)))
                output.append(dict(phantom=case.case,trajectory=name,frame=frame,count=RATE,observed=int(y.sum()),
                                   method=method,updates=k,seed=seed,subintervals=len(times),
                                   detection_score=score,detection_threshold=threshold,reset=bool(method=="reset" and reset),
                                   finite_update=valid,objective_calls=calls,simulation_s=sim,feature_s=feature_s,setup_s=prep,
                                   runtime_s=elapsed+prep+(feature_s if not frame or not valid or method in ("independent","reset") else 0.),
                                   residual_over_interval_mm=interval,**stats,
                                   **{f"gt{i}":v for i,v in enumerate(truth)},**{f"est{i}":v for i,v in enumerate(x)}))
            if name=="sudden" and frame==highlight:
                moving=case.recon.reconstruct(obs,2,1,(5,),0.)[5][0]
                grid=s.grid
                def aligned(p):
                    return warp_volume_transform(moving,np.linalg.inv(rigid(p,case.center).matrix()),
                                                  grid.spacing,grid.origin)
                pictures=[ref["image"],moving,*[aligned(history[m,1][-1])
                           for m in ("independent","previous","reset")],aligned(truth)]
                np.savez_compressed(HERE/"temporal_image_preview.npz",frame=frame,
                   views=np.array([[cp.asnumpy(v.take(v.shape[i]//2,axis=i)).T for i in range(3)] for v in pictures]))
            append_rows(HERE/"temporal_tracking.csv",output)
            if frame%15==14:
                print(name,frame+1,"frames complete",flush=True)
        events.append(dict(trajectory=name,total_wall_s=clock()-start_trajectory,simulation_s=sum_sim))
    write_json(HERE/"temporal_complete.json",dict(status="PASS",frames_per_trajectory=60,
               detection_threshold=threshold,fisher_setup_s=fisher_setup_s,reference_reconstruction_s=ref["common_s"],simulation=events))


if __name__=="__main__":
    main()
