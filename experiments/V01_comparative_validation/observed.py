"""Generate evaluation PCI and an exact sparse reference baseline from observed prompts."""
import argparse
import json
from threading import Event, Thread
from time import perf_counter

import cupy as cp
import numpy as np

from ..contrastive_projection_representation_pilot.prepare import NATIVE
from ..exp01_motion_modeling.run import rigid
from ..scalable_direction_aware_motion_pilot.physical import GeometryScanner, ObservedReconstruction
from .common import CONFIG, OUT, PILOT6, InputAudit, arrays, save
from .prepare import PCI


def peak_mib():
    free, total = cp.cuda.runtime.memGetInfo()
    return (total-free)/2**20


def load_frames(file):
    with np.load(file, allow_pickle=False) as data:
        indices, counts, offsets = (data[k] for k in ("indices", "counts", "offsets"))
    return [(indices[a:b], counts[a:b]) for a, b in zip(offsets[:-1], offsets[1:], strict=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pci", "exact"))
    args=parser.parse_args()
    dest=OUT/args.stage
    dest.mkdir(exist_ok=True, parents=True)
    cp.get_default_memory_pool().set_limit(size=8*2**30)
    cases=sorted((PILOT6/"observations").glob("native_*.npz"))
    if len(cases)!=48:
        raise RuntimeError("The independent suite must contain 48 observed prompt files.")
    if args.stage=="exact":
        cases=[case for case in cases if case.stem.startswith("native_04_complex_")]
    cfg_path=NATIVE.parents[1]/"config.json"
    audit=InputAudit([*cases,cfg_path])
    start=perf_counter()
    if args.stage=="pci":
        with audit.inference():
            transform=PCI(GeometryScanner({"view_batch_size":12}))
    else:
        with audit.inference():
            cfg=json.loads(cfg_path.read_text())
            engine=ObservedReconstruction(cfg)
    cp.cuda.Stream.null.synchronize()
    setup=perf_counter()-start
    with audit.inference():
        warm=load_frames(cases[0])[0]
        if args.stage=="pci":
            transform.frame(*warm)
        else:
            ref,mass,_=engine.observed_reference(warm)
            engine.refine((ref,mass),warm,np.eye(4),maximum_updates=None,calls=35)
    peak=[]
    stop=Event()

    def sample():
        while not stop.wait(.05):
            peak.append(peak_mib())

    thread=Thread(target=sample,daemon=True)
    thread.start()
    try:
        for case in cases:
            target=dest/case.name
            if target.exists():
                continue
            peak.clear()
            repeats=CONFIG["runtime_repeats"] if args.stage=="pci" else 1
            loading=[]
            work=[]
            for _ in range(repeats):
                begin=perf_counter()
                with audit.inference():
                    frames=load_frames(case)
                loading.append(perf_counter()-begin)
                begin=perf_counter()
                with audit.inference():
                    if args.stage=="pci":
                        data=np.stack([transform.frame(*frame) for frame in frames])
                    else:
                        ref,mass,_=engine.observed_reference(frames[0])
                        ref_s=perf_counter()-begin
                        estimates=[]
                        calls=0
                        for moving in frames[1:]:
                            fit,_=engine.refine((ref,mass),moving,np.eye(4),maximum_updates=None,calls=35)
                            estimates.append(rigid(fit["x"],engine.center).matrix() if fit["finite"] else np.eye(4))
                            calls+=len(fit["trace"])
                        data=np.stack(estimates)
                cp.cuda.Stream.null.synchronize()
                work.append(perf_counter()-begin)
            info=dict(loading_s=loading,work_s=work,cold_setup_s=setup,
                      peak_device_sampled_mib=max(peak+[peak_mib()]),repeats=repeats)
            if args.stage=="exact":
                info.update(reference_recon_s=ref_s,objective_calls=calls)
            arrays(target,data=data,counts=[int(y.sum()) for _,y in frames],metadata=json.dumps(info))
            print(args.stage,case.stem,round(float(np.median(work)),3),flush=True)
    finally:
        stop.set()
        thread.join()
    save(args.stage+"_dependency_audit.json",dict(observed_native_files=[p.name for p in cases],reads=sorted(audit.reads),
         case_specific_activity_used=False,truth_opened=False,inference_backprojections=args.stage=="pci"))


if __name__=="__main__":
    main()
