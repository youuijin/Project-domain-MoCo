"""Sample paired native observations for the physical geometry comparison."""

from time import perf_counter

import cupy as cp
import numpy as np

from simulation_environment.common import write_json
from ..contrastive_projection_representation_pilot.prepare import grouped_sparse
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, draw
from .common import CACHE, CFG, OUT, PILOT, audit_split
from .native_geometry import lookup, native_aggregate
from .project import axial_pair, warp


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local",action="store_true")
    options=parser.parse_args()
    start=perf_counter()
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    cfg=audit_split()
    train=cfg["splits"]["train"]
    val=cfg["splits"]["validation"]
    test=cfg["splits"]["test"]
    geometry=dict(np.load(PILOT/"checkpoints/scanner_geometry.npz"))
    poses=np.load(PILOT/"training_cache/transforms.npy")
    scanner=AcquisitionScanner("brainweb",{"view_batch_size":8})
    native=lookup(scanner,geometry,cp)
    np.savez_compressed(OUT/"checkpoints/native_scanner_geometry.npz",
                        **{k:cp.asnumpy(v) for k,v in native.items()})
    peak=0.
    if options.local:
        for i in CFG["diagnostic_pose_ids"][::2]:
            base=poses[i]
            result=CACHE/f"native_local_{i}.npz"
            if result.exists():
                continue
            coarse,native_set=[],[]
            for j,transform in enumerate([base,*axial_pair(base,.5)]):
                image=warp(scanner,scanner.image,transform)
                seeds=np.random.SeedSequence([CFG["seed"]+440,i,j]).spawn(32)
                observations,_=draw(scanner,image,CFG["nominal_rate"],[np.random.default_rng(s) for s in seeds],lambda:None)
                coarse.append([grouped_sparse(ids,counts,geometry,0) for ids,counts in observations])
                native_set.append([cp.asnumpy(native_aggregate(cp.asarray(ids),cp.asarray(counts,dtype=cp.float32),native,cp))
                                   for ids,counts in observations])
            np.savez(result,coarse=np.array(coarse,dtype=np.float32),native=np.array(native_set,dtype=np.float32))
            print("Native local perturbations",i,"s",round(perf_counter()-start,1),flush=True)
        return
    for j,i in enumerate(train+val+test):
        target=CACHE/f"native_{i:03d}.npz"
        if target.exists():
            continue
        image=warp(scanner,scanner.image,poses[i])
        rng=[np.random.default_rng(s) for s in np.random.SeedSequence([CFG["seed"]+410,i]).spawn(4)]
        observations,mean=draw(scanner,image,CFG["nominal_rate"],rng,lambda:None)
        a,b,total=[],[],[]
        for k,(indices,counts) in enumerate(observations):
            compact=grouped_sparse(indices,counts,geometry,0)
            ids,w=cp.asarray(indices),cp.asarray(counts,dtype=cp.float32)
            moments=native_aggregate(ids,w,native,cp)
            if j==k==0:
                reversed_moments=native_aggregate(ids,w,native,cp,reverse=True)
                cp.testing.assert_allclose(moments,reversed_moments,rtol=1e-10,atol=1e-9)
            b.append(cp.asnumpy(moments).astype(np.float32))
            a.append(compact)
            total.append(int(counts.sum()))
            np.testing.assert_allclose([compact.sum(),float(moments[:,-1].sum())],total[-1],rtol=1e-6)
        np.savez(target,coarse=a,native=b,counts=total,mean=mean)
        free,gpu=cp.cuda.runtime.memGetInfo()
        peak=max(peak,(gpu-free)/2**20)
        if j%12==0:
            print("Native matched observations",j+1,"of",len(train+val+test),"s",round(perf_counter()-start),flush=True)
    write_json(OUT/"native_data_resources.json",dict(wall_s=perf_counter()-start,peak_device_mib=peak,
        pose_count=len(train+val+test),independent_realizations_per_pose=4,contrast_reversal_verified=True))


if __name__=="__main__":
    main()
