"""Nested poses and independent continuous Poisson acquisitions."""
import argparse
import json
from time import perf_counter

import cupy as cp
import numpy as np

from ..contrastive_projection_representation_pilot.poses import matrix, marker_error
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, integrate, make_path
from ..motion_information_preservation_pilot.project import warp
from .common import CACHE, CFG, PILOT1, CKPT, OUT, save_json
from .pooling import Project, joint


def nested_poses():
    rng=np.random.default_rng(CFG["pose_seed"])
    anchor_count=(512-96)//2
    reference=matrix(np.c_[rng.uniform(-6,6,(anchor_count,3)),np.deg2rad(rng.uniform(-5,5,(anchor_count,3)))])
    transforms=np.zeros((anchor_count*2,4,4))
    pairs=[]
    scale=70*np.sqrt(2/3)
    for i,p in enumerate(reference):
        axis=rng.normal(size=(2,3))
        axis/=np.linalg.norm(axis,axis=1,keepdims=True)
        family=("translation","rotation","combined")[i%3]
        amount=(.25,.5,1.,2.,5.)[(i//3)%5]
        distance=0. if family=="rotation" else amount if family=="translation" else amount/np.sqrt(2)
        rotate=np.sqrt(max(0.,amount**2-distance**2))
        step=matrix(np.r_[distance*axis[0],2*np.arcsin(rotate/(2*scale))*axis[1]])
        transforms[2*i:2*i+2]=(p,step@p)
        np.testing.assert_allclose(marker_error(step,np.eye(4),70),amount,atol=1e-10)
        pairs.append([2*i,2*i+1,family,amount])
    previous=np.load(PILOT1/"training_cache/transforms.npy")
    together=np.concatenate((previous,transforms))
    assert len(np.unique(np.round(together,9),axis=0))==len(together)
    return transforms,np.asarray(pairs)


def extension(scanner,maximum):
    # The old two-output geometry is already available. Project only the coarse partition.
    old=dict(np.load(PILOT1/"checkpoints/scanner_geometry.npz"))
    geom={key:old[f"{key}0"] for key in ("vr","ap","shape")}
    project=Project(scanner,old["reverse"],{"coarse":geom})
    transforms,pairs=nested_poses()
    store=CACHE/"extension_rates"
    store.mkdir(exist_ok=True)
    for i,p in enumerate(transforms[:maximum-96]):
        target=store/f"{i:03d}.npy"
        if not target.exists():
            result,_=project.run([warp(scanner,scanner.image,p)],scanner.base)
            np.save(target,result["coarse"][0])
        if i%24==0:
            print("Nested pose",i+1,maximum-96,flush=True)
        count=i+97
        if count in (256,512):
            rate=np.stack([np.load(store/f"{j:03d}.npy") for j in range(count-96)])
            np.savez(CACHE/f"expanded_{count}.npz",rates=rate,poses=transforms[:count-96],pairs=pairs[:(count-96)//2])
    return project.peak


def acquisitions(scanner):
    selection=json.loads((OUT/"pooling_selection.json").read_text())["selected"][0]
    geometries=[dict(np.load(CKPT/f"geometry_{name}.npz")) for name in ("B0_coarse",selection)]
    geom=[{k:v[f"{k}0"] for k in ("vr","ap","shape")} for v in geometries]
    refinement,edge=joint(*geom)
    project=Project(scanner,geometries[0]["reverse"],{"atoms":refinement})
    for name in ("stationary","complex"):
        path=make_path(name,60.,(0.,0.,0.))
        plans=integrate(path,np.arange(61),.1)
        seeds=(192911,192913)
        observed=[[],[]]
        generators=[np.random.default_rng(s) for s in seeds]
        matrix_path=np.stack([path((i+.5)/10).matrix() for i in range(600)])
        midpoint=np.stack([path(i+.5).matrix() for i in range(60)])
        previous=None
        expected=None
        for i,(positions,weights) in enumerate(plans):
            key=positions[0] if all(p==positions[0] for p in positions) else i
            if key!=previous:
                image=cp.zeros_like(scanner.image)
                for p,w in zip(positions,weights,strict=True):
                    image+=scanner.warp(scanner.image,p)*w
                values,_=project.run([image],scanner.base)
                expected=values["atoms"][0]
                previous=key
            for seq,rng in zip(observed,generators,strict=True):
                sampled=rng.poisson(expected)
                seq.append([np.bincount(k,weights=sampled,minlength=13824).astype(np.float32) for k in edge])
        for seed,seq in zip(seeds,observed,strict=True):
            data=np.asarray(seq)
            np.testing.assert_array_equal(data[:,0].sum(1),data[:,1].sum(1))
            np.savez_compressed(OUT/f"observed_{name}_{seed}.npz",coarse=data[:,0],selected=data[:,1],
                                layout=selection,midpoint=midpoint,truth=matrix_path)
        print("Independent acquisition",name,seeds,flush=True)
    return project.peak


def directions(scanner):
    old=dict(np.load(PILOT1/"checkpoints/scanner_geometry.npz"))
    geom={key:old[f"{key}0"] for key in ("vr","ap","shape")}
    project=Project(scanner,old["reverse"],{"coarse":geom})
    anchors=np.load(PILOT1/"training_cache/transforms.npy")
    axis=np.asarray([[0,0,0,0,.30,.954], [.6,-.25,.2,.18,-.35,.55], [.21,.58,-.33,.52,.36,-.28]])
    axis/=np.linalg.norm(axis,axis=1,keepdims=True)
    parameters=np.stack([sign*h*v for v in axis for h in (.5,2.) for sign in (-1,1)])
    conv=np.r_[np.ones(3),[70*np.sqrt(2/3)]*3]
    labels=np.repeat(("previous_weak_rz_ry","arbitrary_mix_1","arbitrary_mix_2"),4)
    from ..contrastive_projection_representation_pilot.poses import vector
    for idx in CFG["pool_holdout_anchors"]:
        path=CACHE/f"direction_mixed_{idx}.npz"
        if path.exists():
            continue
        # Solve the physical marker norm using each combined translation/rotation balance.
        p=[]
        for target in parameters:
            trans=target[:3]
            theta=2*np.arcsin(np.linalg.norm(target[3:])/(2*conv[3]))
            rot=target[3:]/np.linalg.norm(target[3:])*theta
            p.append(matrix(np.r_[trans,rot]))
        frames=[anchors[idx],*(p@anchors[idx] for p in p)]
        rates,_=project.run([warp(scanner,scanner.image,t) for t in frames],scanner.base)
        np.savez_compressed(path,counts=rates["coarse"],transforms=np.stack(p),labels=labels,parameters=parameters)
        print("Mixed directions",idx,flush=True)
    return project.peak


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("extension","acquisitions","directions"))
    parser.add_argument("--maximum",type=int,choices=(256,512),default=512)
    args=parser.parse_args()
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    CACHE.mkdir(exist_ok=True,parents=True)
    scanner=AcquisitionScanner("brainweb",{"view_batch_size":8})
    start=perf_counter()
    if args.phase=="extension":
        peak=extension(scanner,args.maximum)
    else:
        peak=(acquisitions if args.phase=="acquisitions" else directions)(scanner)
    save_json(f"{args.phase}_resources.json",dict(wall_s=perf_counter()-start,device_peak_mib=peak))


if __name__=="__main__":
    main()
