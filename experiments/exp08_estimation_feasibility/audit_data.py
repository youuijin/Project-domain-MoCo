"""Controlled Exp. 7 input ablations using the same poses and grid."""
from pathlib import Path

import numpy as np

from ..exp01_motion_modeling.run import rigid
from ..exp04_accelerated_estimation.run import Case
from ..exp07_recurrent_projection_registration.spatial import Grid, PRIMARY
from simulation_environment.common import write_json

HERE=Path(__file__).resolve().parent


def main():
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        grid=Grid(case.scanner,PRIMARY)
        with np.load(HERE.parent/"exp07_recurrent_projection_registration"/f"{name}_spatial.npz") as source:
            train=np.flatnonzero(source["split"]=="train")[:12]
            poses=source["gt"][train]
            points=source["points"]
            center=source["center"]
            cached=source["moving"][train]
            other_reference=source["refs"][1]
        stationary=grid.exact(ref["image"])
        expected=grid.exact(case.scanner.warp(ref["image"],rigid(poses[0],case.center)))
        rng=np.random.default_rng(82075+(name=="brainweb"))
        new=[]
        for gt in poses:
            mean=grid.exact(case.scanner.warp(case.image,rigid(gt,case.center)))*300000/case.base
            new.append(rng.poisson(np.maximum(mean,0)))
        np.savez_compressed(HERE/f"{name}_audit_input.npz",gt=poses,stationary=stationary,expected=expected,
                            original=cached,repeat=np.array(new,dtype=np.float32),other_reference=other_reference,
                            points=points,center=center)
    write_json(HERE/"audit_input_complete.json",dict(status="PASS",repeat_seed=82075))


if __name__=="__main__":
    main()
