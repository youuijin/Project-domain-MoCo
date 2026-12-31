"""Matched archived 1-second OSEM+NCC baseline against first observed frame."""
from time import perf_counter

import cupy as cp
import numpy as np

from motion import RigidPose
from simulation_environment.common import read_json
from ..contrastive_projection_representation_pilot.prepare import NATIVE
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, StoredObservations, merge
from ..exp10_acquisition_motion_estimation.estimation import Estimation
from .common import PILOT1, emit


def main():
    cfg=read_json(NATIVE.parents[1]/"config.json")
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    started=perf_counter()
    scanner=AcquisitionScanner("brainweb",cfg)
    engine=Estimation(scanner,cfg,lambda:None,lambda:None)
    scanner_ms=(perf_counter()-started)*1000
    roi=np.load(PILOT1/"brain_roi_moments.npy")
    rows=[]
    for scene in ("stationary","sudden","gradual","complex"):
        storage=StoredObservations(NATIVE/scene)
        truth=np.load(PILOT1/f"observed_{scene}.npz")["midpoint"]
        started=perf_counter()
        ref_events=merge(storage[:10])
        ref_image,_=engine.reconstruct(ref_events)
        cp.cuda.Stream.null.synchronize()
        ref_ms=(perf_counter()-started)*1000
        ref=dict(image=ref_image)
        pairs=[]
        for i in range(1,60):
            start=perf_counter()
            frame=merge(storage[i*10:(i+1)*10])
            moving,reconstruct_s=engine.reconstruct(frame)
            answer,reg_s,_=engine.registration(ref,frame,moving)
            cp.cuda.Stream.null.synchronize()
            ms=(perf_counter()-start)*1000
            error=None
            if answer is not None:
                pred=RigidPose(tuple(answer[:3]),tuple(answer[3:]),tuple(engine.center)).matrix()
                target=truth[i]@np.linalg.inv(truth[0])
                difference=pred[:3]-target[:3]
                points=truth[0]@roi@truth[0].T
                error=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->",difference,points,difference)))
            pairs.append(dict(model="OSEM_NCC",acquisition=scene,kind="pair",frame=i,complete_ms=ms,
                reference_ms=ref_ms,reference_preparation_ms=ref.get("registration_setup_s",0)*1000,
                scanner_ms=scanner_ms,scanner_sensitivity_ms=engine.sensitivity_elapsed*1000,
                brain_tre_mm=error,osem_ms=reconstruct_s*1000,ncc_ms=reg_s*1000,
                used_mib=(cp.cuda.runtime.memGetInfo()[1]-cp.cuda.runtime.memGetInfo()[0])/2**20))
        values=[r["brain_tre_mm"] for r in pairs if r["brain_tre_mm"] is not None]
        rows.extend(pairs)
        rows.append(dict(model="OSEM_NCC",acquisition=scene,kind="summary",frames=59,successes=len(values),
            median_tre_mm=np.median(values) if values else None,p95_tre_mm=np.quantile(values,.95) if values else None,
            median_ms=np.median([r["complete_ms"] for r in pairs]),complete_trajectory_ms=ref_ms+sum(r["complete_ms"] for r in pairs)))
        print("OSEM + NCC",scene,flush=True)
    emit("osem_ncc_matched.csv",rows)


if __name__=="__main__":
    main()
