"""Run and audit the established image baselines on the independent native prompt streams."""
import json
import os
from pathlib import Path
import sys
from threading import Event,Thread
from time import perf_counter

import cupy as cp

from configuration import PROJECT
from ..background_robustness_comparison_pilot import benchmark
from ..contrastive_projection_representation_pilot.prepare import NATIVE
from ..scalable_direction_aware_motion_pilot.physical import ObservedReconstruction
from .common import OUT,save


def main():
    if not (OUT/"locked_prototype.json").exists():
        raise RuntimeError("Lock the prototype before opening independent acquisitions.")
    cp.get_default_memory_pool().set_limit(size=8*2**30)
    benchmark.OUT=OUT
    dest=OUT/"estimates"
    dest.mkdir(exist_ok=True)
    observations=set((OUT/"observations").glob("native_*.npz"))
    if len(observations)!=48:
        raise RuntimeError(f"Expected all 48 matched acquisitions, have {len(observations)}.")
    cfg=json.loads((NATIVE.parents[1]/"config.json").read_text())
    cache=Path(os.environ["CUPY_CACHE_DIR"]).resolve() if "CUPY_CACHE_DIR" in os.environ else None
    touched=set()
    def guard(event,args):
        if event!="open" or not isinstance(args[0],str):
            return
        p=Path(args[0]).resolve()
        if PROJECT not in p.parents or p.parent in (dest,PROJECT/"configs") or p==OUT/"baseline_dependency_audit.json":
            return
        if p==cache or cache is not None and cache in p.parents and (
            args[2]&os.O_CREAT or p.suffix.lower() in (".cubin",".cu",".ptx",".h",".cuh",".log",".obj",".fatbin")):
            return
        if p not in observations:
            raise RuntimeError(f"Unexpected baseline input {p}")
        touched.add(str(p.relative_to(OUT)))
    sys.addaudithook(guard)
    start=perf_counter()
    engine=ObservedReconstruction(cfg)
    s=engine.scanner
    e=s.d.endpoints
    s.xy=((e[0,s.d.start_in_ring_index,:2]+e[0,s.d.end_in_ring_index,:2])*.5).astype(cp.float64)
    s.z=((e[s.d.start_plane_index,0,2]+e[s.d.end_plane_index,0,2])*.5).astype(cp.float64)
    engine.projected.sensitivities(4,1)
    engine.projected.sensitivities(2,cfg["osem_subsets"])
    cp.cuda.Stream.null.synchronize()
    cold=perf_counter()-start
    stop=Event()
    peaks=[]
    def monitor():
        while not stop.is_set():
            free,total=cp.cuda.runtime.memGetInfo()
            peaks.append((perf_counter(),(total-free)/2**20))
            stop.wait(.1)
    thread=Thread(target=monitor,daemon=True)
    thread.start()
    for file in sorted(observations):
        benchmark.run(file,engine,cold,peaks,exact=False,align_adaptive=True)
    stop.set()
    thread.join()
    save("baseline_dependency_audit.json",dict(observations=sorted(touched),gt_inputs=False,
         peak_device_mib=max((m for _,m in peaks),default=0.),cold_scanner_s=cold))


if __name__=="__main__":
    main()
