"""Three disjoint resolutions from the same native Poisson observations."""
import numpy as np
import cupy as cp

from ..contrastive_projection_representation_pilot.prepare import grouped_sparse
from ..exp10_acquisition_motion_estimation.acquisition import draw
from ..motion_information_preservation_pilot.project import warp
from .common import CACHE, CKPT, save_arrays


def run(scanner, poses, split):
    configs={k:dict(np.load(CKPT/f"geometry_{k}.npz")) for k in ("coarse","intermediate","fine")}
    directory=CACHE/"resolution_observed"
    directory.mkdir(exist_ok=True)
    peak=0.
    for j,i in enumerate(split["splits"]["test"]):
        output=directory/f"{i:04d}.npz"
        if output.exists():
            continue
        image=warp(scanner,scanner.image,poses[i])
        samples,_=draw(scanner,image,300000,
            [np.random.default_rng(s) for s in np.random.SeedSequence([202121,i]).spawn(4)],lambda:None)
        arrays={layout:np.stack([grouped_sparse(ids,y,geometry,0) for ids,y in samples])
                for layout,geometry in configs.items()}
        for g in arrays.values():
            np.testing.assert_array_equal(g.sum(1),[o[1].sum() for o in samples])
        save_arrays(output,**arrays)
        free,total=cp.cuda.runtime.memGetInfo()
        peak=max(peak,(total-free)/2**20)
        if j%12==0:
            print("Matched native resolution pairs",j+1,"of 80",flush=True)
    return peak
