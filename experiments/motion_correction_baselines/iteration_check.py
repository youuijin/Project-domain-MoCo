"""Recheck fixed-frame correction with the same 10 MLEM iterations as B0."""
import csv
import json
import argparse
from pathlib import Path

import cupy as cp
import nibabel as nib
import numpy as np

from motion import KeyframedMotion, MotionKeyframe
from projection import configured_scanner
from simulation_environment.common import ENV
from ..exp01_motion_modeling.run import Scanner, clock
from ..exp03_conventional_comparison.run import ProjectedFrames, MOTION
from .run import HERE, SECONDS, ITERATIONS, aggregate, first_frame_sum, metrics, simulate, write


def run(name):
    scanner=Scanner()
    recon=ProjectedFrames(scanner)
    recon.scanner_config=configured_scanner()
    grid=scanner.grid
    volume=cp.asarray(nib.load(ENV/"phantoms"/name/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
    cached=np.load(ENV/"projections"/name/"reference_vrp.npy",mmap_mode="r")
    raw,dist,_=scanner.full(cached=cached,distribution=True)
    scenarios=json.loads(MOTION.read_text())["scenarios"]
    with (HERE/"metrics.csv").open() as f:
        archived={r["scenario"]:int(r["observed"]) for r in csv.DictReader(f)
                  if r["phantom"]==name and r["method"]=="baseline_1"}
    for i,(scenario,cfg) in enumerate(scenarios.items()):
        if (HERE/f"{name}_{scenario}_baseline_1_10iter.json").exists():
            continue
        path=KeyframedMotion([MotionKeyframe(**v) for v in cfg["keyframes"]],center_mm=grid.center)
        t=clock()
        frames=simulate(scanner,volume,dist,raw[0],path,8200+i)
        sim=clock()-t
        t=clock()
        intervals=[(s,s+10) for s in range(0,SECONDS,10)]
        obs=[aggregate(frames[a:b]) for a,b in intervals]
        observed=sum(int(o["y"].sum()) for o in obs)
        assert observed==archived[scenario]
        agg=clock()-t
        total,transforms,frame,register=first_frame_sum(recon,obs,ITERATIONS)
        with np.load(HERE/f"{name}_{scenario}_images.npz") as data:
            truth,stationary=[cp.asarray(data[k]) for k in ("truth","stationary")]
        write(HERE/"iteration_check.csv",[dict(phantom=name,scenario=scenario,method="baseline_1_10iter",frames=len(obs),
              observed=observed,simulation_s=sim,segmentation_s=0.,aggregation_s=agg,frame_recon_s=frame,
              registration_and_merge_s=register,final_recon_s=0.,operator_setup_s=0.,total_s=agg+frame+register,
              **metrics(total,truth,stationary))])
        nib.save(nib.Nifti1Image(cp.asnumpy(total),grid.affine),HERE/f"{name}_{scenario}_baseline_1_10iter.nii.gz")
        (HERE/f"{name}_{scenario}_baseline_1_10iter.json").write_text(json.dumps(
               {"intervals":intervals,"moving_to_first":[m.tolist() for m in transforms]},indent=2)+"\n")
        print(name,scenario,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phantom",choices=("shepp_logan","brainweb"))
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    HERE=args.output.resolve()
    run(args.phantom)
