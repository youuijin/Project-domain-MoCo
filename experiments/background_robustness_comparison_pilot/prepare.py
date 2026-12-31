"""Create reproducible sparse prompt streams and scanner-grouped training background profiles."""
import argparse
import json
from time import perf_counter

import cupy as cp
import numpy as np

from ..contrastive_projection_representation_pilot.prepare import NATIVE, grouped_sparse
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, StoredObservations, draw, integrate, make_path, merge
from ..exp10_acquisition_motion_estimation.background_pilot import PromptWindows
from ..scalable_direction_aware_motion_pilot.common import P1, P3, save_arrays
from ..scalable_direction_aware_motion_pilot.project import activity
from .common import ARMS, OUT, PILOT4, RATE


def sampler(scanner, template_start=0):
    source=StoredObservations(NATIVE/"stationary")
    lo,hi=source.offsets[[template_start*10,(template_start+20)*10]]
    template=source.indices[lo:hi],np.cumsum(source.counts[lo:hi],dtype=np.int64)
    return PromptWindows(None,scanner,0,1,{},template,0,("random","scatter"))


def profiles(scanner, geometry):
    standard=sampler(scanner)
    # Uniform accepted native LORs can be counted exactly from the separable lookup.
    shape=geometry["shape0"]
    rows=geometry["vr0"].reshape(scanner.nv,scanner.nr)[scanner.d.valid]
    reverse=geometry["reverse"].reshape(scanner.nv,scanner.nr)[scanner.d.valid]
    axial=int(np.prod(shape[2:]))
    lateral=int(np.prod(shape[:2]))
    random=np.zeros((lateral,axial),dtype=np.float64)
    for flag in (0,1):
        random+=np.outer(np.bincount(rows[reverse==flag],minlength=lateral),
                         np.bincount(geometry["ap0"][flag],minlength=axial))
    rng=np.random.default_rng(505171)
    scatter=np.zeros(random.size)
    for _ in range(40):
        ids=standard.scatter(rng,300000)
        distinct,count=np.unique(ids,return_counts=True)
        scatter+=grouped_sparse(distinct,count,geometry,0)
    save_arrays(OUT/"background_profiles.npz",random=(random/random.sum()).ravel().astype(np.float32),
                scatter=(scatter/scatter.sum()).astype(np.float32))


def prompts(frame,sample,fractions,rng,budget=RATE,total_fixed=False):
    r,s=fractions
    a,b=frame
    true_fraction=1-r-s
    thin=budget/RATE*(true_fraction if total_fixed else 1.)
    weights=rng.binomial(b,thin) if thin<1 else b
    parts=[(a[weights>0],weights[weights>0])]
    prompt_rate=budget if total_fixed else budget/true_fraction
    for fraction,generate in ((r,sample.randoms),(s,sample.scatter)):
        if fraction:
            event=generate(rng,rng.poisson(prompt_rate*fraction))
            parts.append((event,np.ones(len(event),dtype=np.int32)))
    return merge(parts)


def write_run(file,frames,geometry,*,native=True):
    y=np.stack([grouped_sparse(a,b,geometry,0) for a,b in frames])
    fields={"coarse":y}
    if native:
        fields.update(indices=np.concatenate([x[0] for x in frames]),
            counts=np.concatenate([x[1] for x in frames]),offsets=np.r_[0,np.cumsum([len(x[0]) for x in frames])])
    save_arrays(file,**fields)


def archived(scanner,geometry):
    standard=sampler(scanner)
    alternate=sampler(scanner,20)
    alternate.offsets=np.arange(-32,33)
    alternate.probability=np.exp(-.5*(alternate.offsets/8)**2)
    alternate.probability/=alternate.probability.sum()
    for scene in ("stationary","sudden","gradual","complex"):
        raw=StoredObservations(NATIVE/scene)
        frames=[merge(raw[i*10:i*10+10]) for i in range(60)]
        file=OUT/f"native_04_{scene}_archived_true.npz"
        if not file.exists():
            write_run(file,frames,geometry)
        for arm in ("random","scatter","combined"):
            file=OUT/f"native_04_{scene}_archived_{arm}.npz"
            if file.exists():
                continue
            seed=141007
            if scene=="complex" and arm=="combined":
                # Reproduce the original independent 0.1 s draws before merging to 1 s.
                sample=PromptWindows(raw,scanner,0,1,dict(random=30000*.1/.7,scatter=30000*.2/.7),
                                     standard.template,seed,("random","scatter"))
                mixed=[merge(sample[i*10:i*10+10]) for i in range(60)]
            else:
                rng=np.random.default_rng(seed)
                mixed=[prompts(frame,standard,ARMS[arm],rng) for frame in frames]
            write_run(file,mixed,geometry)
        print("Archived prompts",scene,flush=True)
        if scene=="complex":
            for arm,fractions,rate,total,sample in [
                ("unseen",ARMS["unseen"],RATE,False,standard),("high",ARMS["high"],RATE,False,standard),
                ("low",ARMS["low"],RATE,False,standard),("mismatch",ARMS["combined"],RATE,False,alternate),
                ("fixedprompt",ARMS["combined"],RATE,True,standard),
                ("150k",ARMS["combined"],150000,False,standard),("75k",ARMS["combined"],75000,False,standard)]:
                for number in (50817,50819):
                    rng=np.random.default_rng(number)
                    mixed=[prompts(frame,sample,fractions,rng,rate,total) for frame in frames]
                    write_run(OUT/f"native_04_complex_{number}_{arm}.npz",mixed,geometry,native=False)


def unseen(scanner,geometry):
    sample=sampler(scanner)
    for subject in ("18","20"):
        image,_=activity(subject,scanner)
        normalization=scanner.mass(image)/scanner.base
        for scene in ("stationary","sudden","gradual","complex"):
            path=make_path(scene,60.,(0.,0.,0.))
            plans=integrate(path,np.arange(61),.1)
            seeds=[505211+int(subject)*10000,505213+int(subject)*10000]
            if all((OUT/f"native_{subject}_{scene}_{seed}_combined.npz").exists() for seed in seeds):
                continue
            generators=[np.random.default_rng(s) for s in seeds]
            true=[[],[]]
            for poses,weights in plans:
                # Generate independent list-mode-equivalent bin realizations, including stationary repeats.
                mixed=sum((scanner.warp(image,pose)*w for pose,w in zip(poses,weights,strict=True)))
                data,_=draw(scanner,mixed,RATE/normalization,generators,lambda:None)
                for target,frame in zip(true,data,strict=True):
                    target.append(frame)
            for seed,frames in zip(seeds,true,strict=True):
                write_run(OUT/f"native_{subject}_{scene}_{seed}_true.npz",frames,geometry)
                rng=np.random.default_rng(seed+119)
                mixed=[prompts(frame,sample,ARMS["combined"],rng) for frame in frames]
                write_run(OUT/f"native_{subject}_{scene}_{seed}_combined.npz",mixed,geometry)
            print("Independent native prompts",subject,scene,flush=True)


def enrich(scanner,geometry):
    sample=sampler(scanner)
    for path in sorted(OUT.glob("native_*.npz")):
        _,subject,scene,seed,arm=path.stem.split("_",4)
        if subject=="04" or arm!="true":
            continue
        with np.load(path) as f:
            indices,y,offsets=(f[k] for k in ("indices","counts","offsets"))
        frames=[(indices[a:b],y[a:b]) for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
        for condition in ("random","scatter"):
            file=OUT/f"native_{subject}_{scene}_{seed}_{condition}.npz"
            if file.exists():
                continue
            rng=np.random.default_rng(int(seed)+217)
            write_run(file,[prompts(frame,sample,ARMS[condition],rng) for frame in frames],geometry,native=False)
        print("Single-component grouped prompts",subject,scene,seed,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("profiles","archived","unseen","enrich"))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    cp.get_default_memory_pool().set_limit(size=7*2**30)
    scanner=AcquisitionScanner("brainweb",{"view_batch_size":8})
    geometry=dict(np.load(PILOT4/"checkpoints/geometry_coarse.npz"))
    globals()[args.stage](scanner,geometry)
    (OUT/f"prepare_{args.stage}.json").write_text(json.dumps(dict(seconds=perf_counter()-start)))


if __name__=="__main__":
    main()
