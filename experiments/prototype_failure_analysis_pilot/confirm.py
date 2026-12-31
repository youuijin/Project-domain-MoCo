"""Evaluate locked and original models on independent native prompt acquisitions."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from configuration import PROJECT
from ..direction_aware_geometric_motion_pilot.deploy import Frozen
from .common import CHECKPOINTS,OUT,checkpoint,labels,rms,save,write
from .deploy import process
from .diagnose import per_frame,reference_at,summarize


def cases():
    return sorted((OUT/"observations").glob("native_*.npz"))


def meta(file):
    _,subject,scene,seed,arm=file.stem.split("_",4)
    return dict(observation=file.stem,subject=subject,scene=scene,seed=seed,arm=arm,input="native")


def run():
    lock=json.loads((OUT/"locked_prototype.json").read_text())
    paths=set(cases())
    if len(paths)!=48:
        raise RuntimeError(f"Expected exactly 48 fresh observations, found {len(paths)}")
    package=CHECKPOINTS/"final"
    specification=[("B0",*checkpoint("B0"),"R0"),("B4_replay",*checkpoint("B4_replay"),"R0"),
                   ("selected",package,"prototype",lock["policy"])]
    roots={x[1] for x in specification}
    active=[False]
    touched=set()
    def guard(event,args):
        if active[0] and event=="open" and isinstance(args[0],str):
            p=Path(args[0]).resolve()
            if PROJECT not in p.parents:
                return
            if p not in paths and p.parent not in roots:
                raise RuntimeError(f"Unexpected inference file: {p}")
            touched.add(str(p.relative_to(PROJECT)))
    sys.addaudithook(guard)
    rows,frames_out=[],[]
    for method,root,key,policy in specification:
        active[0]=True
        start=perf_counter()
        model=Frozen(root,key)
        torch.cuda.synchronize()
        setup=perf_counter()-start
        active[0]=False
        for path in sorted(paths):
            active[0]=True
            torch.cuda.reset_peak_memory_stats()
            with np.load(path,allow_pickle=False) as f:
                poses,latent,counts,ms,loading,switches=process(model,f,policy)
            peak=torch.cuda.max_memory_allocated()/2**20
            active[0]=False
            tag=meta(path)|dict(model=method,policy=policy,ref_start=0,ref_end=1,
                loading_s=loading,inference_s=ms.sum(),complete_s=loading+ms.sum(),cold_model_s=setup,
                batch1_median_ms=np.median(ms[1:])*1000,batch1_p95_ms=np.quantile(ms[1:],.95)*1000,
                peak_torch_mib=peak,reference_switches=len(switches))
            truth,within,roi=labels(tag["scene"],tag["subject"],fresh=True)
            reduced=per_frame(poses[1:],latent[1:],counts,counts[0],truth,within,roi,tag)
            endpoint={}
            if tag["scene"]=="stationary":
                q=truth[0]@roi@truth[0].T
                endpoint=dict(stationary_terminal_tre_mm=reduced[-1]["tre_mm"],
                              stationary_jitter_mm=float(np.median(rms(poses[1:],poses[:-1],q))))
            rows.append(tag|summarize(reduced)|endpoint)
            frames_out.extend(reduced)
        print("Independent inference",method,flush=True)
    write("independent_confirmation.csv",rows)
    write("confirmation_frames.csv",frames_out)
    save("inference_dependency_audit.json",dict(reads=sorted(touched),gt_open_during_inference=False,
        subject_fitting=False,reconstruction=False,raw_list_mode_decoding=False,maximum_keyframes=3 if lock["policy"]!="R0" else 1))


def baseline_scores():
    results=[]
    frames_out=[]
    for file in sorted((OUT/"estimates").glob("*.npz")):
        with np.load(file,allow_pickle=False) as f:
            item=json.loads(str(f["metadata"]))
            estimates=f["poses"]
            interval=f["anchor"]
            first=int(f["first"])
        truth,within,roi=labels(item["scene"],item["subject"],fresh=True)
        indices=np.arange(first,60)
        if interval.ndim:
            a,b=map(int,interval)
            reference=reference_at(within,a,b)
        else:
            a=int(interval)
            b=a+1
            reference=truth[a]
        counts=np.zeros(60,dtype=np.int64)
        with np.load(OUT/"observations"/f"{item['observation']}.npz") as f:
            counts=np.sum(f["coarse"],axis=1).astype(np.int64)
        policy=("adaptive_native_anchor" if interval.ndim else "adaptive_observed_bridge" if
                item["method"]=="Park_MAC_Tree_observed_anchor" else "first1_common_anchor")
        reference_error=rms(within[a:b],reference,roi)
        tag=item|dict(model=item["method"],policy=policy,ref_start=a,ref_end=b,
                     reference_contamination_mm=float(np.sqrt(np.mean(reference_error**2))))
        rows=per_frame(estimates,np.zeros(len(indices)),counts,counts[a:b].sum(),truth,within,roi,tag,indices,ref=reference)
        results.append(tag|summarize(rows))
        frames_out.extend(rows)
    write("matched_baselines.csv",read_neural()+results)
    write("baseline_frames.csv",frames_out)


def read_neural():
    from .common import read
    return read("independent_confirmation.csv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("run","baseline_scores"))
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.stage=="run":
        run()
    else:
        baseline_scores()


if __name__=="__main__":
    main()
