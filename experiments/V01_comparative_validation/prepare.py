"""Build paired PCI/grouped training observations from shared native Poisson draws."""
import argparse
import json
from time import perf_counter

import cupy as cp
import numpy as np

from ..contrastive_projection_representation_pilot.prepare import grouped_sparse
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner,merge
from ..background_robustness_comparison_pilot.prepare import sampler
from ..background_robustness_comparison_pilot.pci import area_weights
from ..motion_information_preservation_pilot.project import warp
from ..motion_information_preservation_pilot.common import SCALE
from ..scalable_direction_aware_motion_pilot.common import P2
from ..contrastive_projection_representation_pilot.poses import matrix
from ..prototype_failure_analysis_pilot.simulate import scaled_difference
from ..prototype_failure_analysis_pilot.common import roi_for,pose
from .common import CACHE,CONFIG,OUT,PILOT1,PILOT4,PILOT6,arrays,save

WIDTH=8


def poses():
    f=np.load(PILOT4/"training_cache"/"poses.npz")
    original=f["poses"]
    train=f["training"]
    used=train[:,:2].astype(int).reshape(-1)
    bank=original[used]
    labels=[(i,i+1,*r[2:]) for i,r in zip(range(0,len(bank),2),train,strict=True)]
    with np.load(PILOT6/"development_extension.npz") as ext:
        labels.extend((len(bank)+2*i,len(bank)+2*i+1,k,float(h)) for i,(k,h) in
                      enumerate(zip(ext["family"],ext["targets"],strict=True)))
        bank=np.concatenate([bank,ext["poses"]])
    n_primary=len(bank)
    local=[]
    with np.load(P2/"training_cache"/"development.npz") as development:
        for i,anchor in enumerate((0,12,24,36,48,60)):
            start=len(bank)+len(local)
            local.extend(matrix(development["labels"][i]/SCALE)@original[anchor])
            for j in range(13,21):
                labels.append((start,start+j,"local",0))
    bank=np.concatenate((bank,np.stack(local)))
    train_size=len(bank)
    # Use the existing non-training pose validation split plus independent wide-relative validation poses.
    split=json.loads((PILOT1/"data_split_audit.json").read_text())
    valid=[]
    new=[]
    for tag,a,b,family,h in split["pairs"]:
        if tag=="validation":
            start=train_size+len(new)
            new.extend((original[a],original[b]))
            valid.append((start,start+1,family,h))
    rng=np.random.default_rng(CONFIG["generation_seed"]+47)
    roi=roi_for("04")
    while len(valid)<CONFIG["validation_pairs"]:
        i=len(valid)
        family=("translation","rotation","combined")[i%3]
        h=(.25,.5,1.,2.,5.,7.5,10.,15.,18.)[(i//3)%9]
        ref=pose(rng.uniform(-7,7,3),np.deg2rad(rng.uniform(-6,6,3)))
        axes=rng.normal(size=(2,3))
        axes/=np.linalg.norm(axes,axis=1,keepdims=True)
        step=scaled_difference(ref,axes.ravel(),family,h,roi)
        start=train_size+len(new)
        new.extend((ref,step@ref))
        valid.append((start,start+1,family,h))
    all_poses=np.concatenate((bank,np.stack(new)))
    assert len(np.unique(used))==2048 and n_primary==2816
    def keys(x):
        return {tuple(r) for r in np.round(x.reshape(-1,16),8)}
    assert not (keys(bank)&keys(np.stack(new)))
    arrays(CACHE/"pose_plan.npz",poses=all_poses,pairs=np.array(labels),validation=np.array(valid),train_size=train_size)
    save("dl_training_data_audit.json",dict(training_subject="04",original_poses=2048,extended_poses=n_primary-2048,
        supervised_primary_pairs=n_primary//2,local_bank_rows=len(local),local_supervised_pairs=len(local)//21*8,
        validation_pairs=len(valid),train_pose_rows=train_size,validation_pose_rows=len(new),
        training_confirmation_trajectories=False,unseen_subjects_in_training=False,
        file_roles={"pci":"sensitivity-normalized backprojection of native prompt bins",
                    "grouped":"same occupied bins under the proposed frozen 13824-cell lookup",
                    "native":"sparse observed counts with no per-event true/background identifiers"},
        native_samples_per_pose=5,rate_protocol="three count levels, two true 300k, two combined 300k, one variable-count/fraction; each draw independent",
        intensity_training="global scale estimated from train PCI only",
        time_input="positive synthetic frame separation in 1–59 s; no simulated tracer kinetics",
        proposed_history=["A6_scaled 8533 weighted original-bank steps","B4_replay 800 background-aware steps",
                          "extended_range_184113 800 with 384 extra paired motions"],
        resampling_difference="Proposed training draws grouped independent Poisson on demand. The comparator corpus uses a finite native library with independent draw IDs and frozen paired sampling."))
    return all_poses


def sample_settings(idx):
    rng=np.random.default_rng(np.random.SeedSequence([CONFIG["generation_seed"],idx,34]))
    r=float(rng.choice(CONFIG["random_fractions"]))
    s=float(rng.choice(CONFIG["scatter_fractions"]))
    rate=float(rng.choice(CONFIG["training_counts"]))
    return np.array([(300000,0,0),(300000,0,0),(300000,.1,.2),(300000,.1,.2),(rate,r,s)],dtype=float)


def draw_batch(scanner, images, plans, indices):
    """Reuse LOR endpoints across poses; sample each true bin by Poisson blocks."""
    supports=cp.asnumpy(cp.any(cp.stack([cp.any(im>0,axis=2) for im in images]),axis=0))
    xy=np.argwhere(supports)*scanner.grid.spacing[:2]+scanner.grid.origin[:2]
    bound=np.linalg.norm(xy,axis=1).max()+np.linalg.norm(scanner.grid.spacing[:2])+.01
    accepted=scanner.d.valid&(scanner.line_radius<=bound)
    planes=cp.arange(scanner.np)
    draws=[[[] for _ in setting] for setting in plans]
    reals=[[np.random.default_rng(np.random.SeedSequence([CONFIG["generation_seed"],idx,k,33]))
            for k in range(len(setting))] for idx,setting in zip(indices,plans,strict=True)]
    mass=np.zeros(len(images))
    for section in scanner.p.batches():
        view,rad=np.nonzero(accepted[section])
        if not len(view):
            continue
        view+=section.start
        endpoints=scanner.d.coordinates(view[:,None],rad[:,None],planes)
        op=scanner.op(tuple(x.reshape(-1,3) for x in endpoints))
        line=(view*scanner.nr+rad)*scanner.np
        for i,image in enumerate(images):
            cdf=cp.cumsum(cp.maximum(op(image),0),dtype=cp.float64)
            total=float(cdf[-1])
            mass[i]+=total
            if total<=0:
                continue
            rng=reals[i]
            n=[r.poisson(count*total/scanner.base) for r,(count,_,_) in zip(rng,plans[i],strict=True)]
            if not sum(n):
                continue
            point=np.concatenate([r.random(x) for r,x in zip(rng,n,strict=True)])
            selected=cp.asnumpy(cp.searchsorted(cdf,cp.asarray(point*total),side="right"))
            native=line[selected//scanner.np]+selected%scanner.np
            for j,block in enumerate(np.split(native,np.cumsum(n)[:-1])):
                if len(block):
                    u,v=np.unique(block,return_counts=True)
                    draws[i][j].append((u.astype(np.int32),v.astype(np.int32)))
    expected=np.array([scanner.mass(x) for x in images])
    np.testing.assert_allclose(mass,expected,rtol=5e-5)
    empty=(np.empty(0,np.int32),np.empty(0,np.int32))
    return [[merge(v) if v else empty for v in items] for items in draws]


class PCI:
    def __init__(self,scanner):
        self.scanner=scanner
        grid=scanner.grid
        self.area=[area_weights(n,d,c,f) for n,d,c,f in zip(grid.shape,grid.spacing,grid.center,
                                                              CONFIG["pci_field_of_view_mm"],strict=True)]
        self.inv=cp.where(scanner.sens>0,1/cp.maximum(scanner.sens,1e-12),0)

    def frame(self,indices,counts):
        s=self.scanner
        op=s.op(s.endpoints(indices))
        volume=op.adjoint(cp.asarray(counts,dtype=cp.float32))*self.inv
        x=cp.einsum("ia,abc->ibc",self.area[0],volume)
        x=cp.einsum("jb,ibc->ijc",self.area[1],x)
        return cp.asnumpy(cp.einsum("kc,ijc->ijk",self.area[2],x))


def generate(first=None,last=None):
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True)
    (CACHE/"native").mkdir(exist_ok=True)
    transformations=poses()
    cp.get_default_memory_pool().set_limit(size=8*2**30)
    scanner=AcquisitionScanner("brainweb",{"view_batch_size":12})
    transform=PCI(scanner)
    clutter=sampler(scanner)
    geo=dict(np.load(PILOT4/"checkpoints"/"inference"/"geometry_B0_coarse.npz"))
    end=len(transformations) if last is None else min(len(transformations),last)
    start_at=first or 0
    started=perf_counter()
    for j in range(start_at,end,WIDTH):
        use=[k for k in range(j,min(end,j+WIDTH)) if not (CACHE/f"{k:04d}.npz").exists()]
        if not use:
            continue
        plans=[sample_settings(k) for k in use]
        images=[warp(scanner,scanner.image,transformations[k]) for k in use]
        train=draw_batch(scanner,images,plans,use)
        for i,k in enumerate(use):
            records=[]
            for n,(obs,(count,r,s)) in enumerate(zip(train[i],plans[i],strict=True)):
                gen=np.random.default_rng(np.random.SeedSequence([CONFIG["generation_seed"],k,n,974]))
                items=[obs]
                for fraction,choose in ((r,clutter.randoms),(s,clutter.scatter)):
                    if fraction:
                        bg=choose(gen,gen.poisson(count*fraction/(1-r-s)))
                        items.append((bg,np.ones(len(bg),np.int32)))
                records.append(merge(items))
            grouped=np.stack([grouped_sparse(idx,y,geo,0) for idx,y in records])
            pci=np.stack([transform.frame(idx,y) for idx,y in records])
            arrays(CACHE/"native"/f"{k:04d}.npz",indices=np.concatenate([a for a,b in records]),
                   counts=np.concatenate([b for a,b in records]),offsets=np.r_[0,np.cumsum([len(a) for a,b in records])])
            arrays(CACHE/f"{k:04d}.npz",pci=pci,grouped=grouped,settings=plans[i])
        if j%64==start_at%64:
            print("native training corpus",j+len(use),"/",end,round(perf_counter()-started,1),flush=True)
    save(f"prepare_{start_at}_{end}.json",dict(first=start_at,last=end,seconds=perf_counter()-started))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first",type=int)
    p.add_argument("--last",type=int)
    args=p.parse_args()
    generate(args.first,args.last)


if __name__=="__main__":
    main()
