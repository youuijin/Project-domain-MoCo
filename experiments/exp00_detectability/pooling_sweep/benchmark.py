"""GPU-resident two-frame footprint and latency for the Exp. 0 pooling sweep."""
import csv
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np

from simulation_environment.common import ENV
from ...exp01_motion_modeling.run import Scanner, rigid, sample
from .sweep import COUNTS, HERE, LAYOUTS, group, layout_geometry, score_grouped


def sync():
    cp.cuda.get_current_stream().synchronize()


def measure(scanner,left,right,geometry,rng):
    output=[]
    for index in rng.permutation(len(LAYOUTS)):
        key=list(LAYOUTS)[index]
        planes,nplanes,bins=geometry[key]
        sync()
        start=perf_counter()
        a=group(scanner,left,key,planes,nplanes)
        b=group(scanner,right,key,planes,nplanes)
        sync()
        group_ms=(perf_counter()-start)*1000
        start=perf_counter()
        value=score_grouped(a,b,bins)
        sync()
        score_ms=(perf_counter()-start)*1000
        assert bool(cp.all(cp.isfinite(value)))
        assert int(a[1].sum())==int(left[1].sum()) and int(b[1].sum())==int(right[1].sum())
        dv,dr,_=LAYOUTS[key]
        output.append(dict(layout=key,views=(scanner.nv+dv-1)//dv,radial_bins=(scanner.nr+dr-1)//dr,planes=nplanes,
                           dense_bins=bins,dense_float32_bytes=4*bins,occupied_a=len(a[0]),occupied_b=len(b[0]),
                           sparse_a_bytes=sum(x.nbytes for x in a),sparse_b_bytes=sum(x.nbytes for x in b),
                           group_ms=group_ms,score_ms=score_ms,total_ms=group_ms+score_ms))
    return output


def main():
    rows=[]
    for i,phantom in enumerate(("shepp_logan","brainweb")):
        scanner=Scanner()
        geometry=layout_geometry(scanner)
        rng=np.random.default_rng(391507+i)
        volume=cp.asarray(nib.load(ENV/"phantoms"/phantom/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
        cached=np.load(ENV/"projections"/phantom/"reference_vrp.npy",mmap_mode="r")
        raw,ref,_=scanner.full(cached=cached,distribution=True)
        for name,pose in (("static",np.zeros(6)),("translation_X_5",np.array([5.,0,0,0,0,0])),
                          ("rotation_Z_5",np.array([0.,0,0,0,0,5]))):
            if name=="static":
                mass,dist=raw[0],ref
            else:
                stats,dist,_=scanner.full(scanner.warp(volume,rigid(pose,scanner.grid.center)),distribution=True)
                mass=stats[0]
            for count in COUNTS:
                for repeat in range(13):
                    def frame(sampler,expected):
                        idx,y=sample(scanner,sampler,expected,rng)
                        return cp.asarray(idx),y
                    left=frame(ref,count)
                    right=frame(dist,count*mass/raw[0])
                    out=measure(scanner,left,right,geometry,rng)
                    if repeat:
                        rows.extend(dict(phantom=phantom,pose=name,count=count,repeat=repeat,**r) for r in out)
            print(phantom,name,flush=True)
            del dist
        del scanner,volume,geometry,ref
        cp.get_default_memory_pool().free_all_blocks()
    with (HERE/"pooling_cost_raw.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
