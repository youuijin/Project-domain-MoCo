"""Measure conventional estimators using identical native prompt observations."""
import argparse
import json
import os
import sys
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep

import cupy as cp
import numpy as np

from configuration import PROJECT
from ..contrastive_projection_representation_pilot.prepare import NATIVE
from ..exp01_motion_modeling.run import rigid
from ..exp10_acquisition_motion_estimation.acquisition import merge
from ..motion_correction_baselines.run import clustering, projected_mi, tree
from ..scalable_direction_aware_motion_pilot.common import save_arrays
from ..scalable_direction_aware_motion_pilot.physical import ObservedReconstruction
from .common import OUT
from .io import save


def run(file,engine,cold,peaks,*,exact,align_adaptive=False):
    _,subject,scene,seed,arm=file.stem.split("_",4)
    meta=dict(subject=subject,scene=scene,seed=seed,arm=arm,observation=file.stem,input="native")
    dest=OUT/"estimates"
    target=lambda method: dest/f"{file.stem}_{method}.npz"
    requested=["OSEM_NCC","Park_projected_MI","Park_MAC_Summing_Tree"]
    if exact:
        requested.append("exact_sparse")
    if align_adaptive:
        requested.append("Park_MAC_Tree_observed_anchor")
    if all(target(k).exists() for k in requested):
        return
    started=perf_counter()
    with np.load(file,allow_pickle=False) as f:
        if "indices" not in f.files:
            return
        indices,counts,offsets=(f[k] for k in ("indices","counts","offsets"))
    frames=[(indices[a:b],counts[a:b]) for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
    loading=perf_counter()-started
    def sync():
        cp.cuda.Stream.null.synchronize()
    def save_method(method,poses,ref,first,begin,**time):
        peak=cp.get_default_memory_pool().used_bytes()/2**20
        track={"Park_MAC_Summing_Tree":"original_adaptive","Park_MAC_Tree_observed_anchor":"adaptive_with_observed_anchor"}.get(method,"fixed_first1")
        fields=meta|time|dict(method=method,track=track,
                              loading_s=loading,scanner_setup_s=cold,device_pool_current_mib=peak,
                              peak_device_sampled_mib=max((m for t,m in peaks if t>=begin),default=None))
        fields["complete_s"]=loading+sum(time.get(k,0.) for k in
            ("detection_s","selection_s","reference_recon_s","moving_recon_s","registration_s"))
        save_arrays(target(method),poses=poses,anchor=ref,first=first,metadata=json.dumps(fields))
    if not target("OSEM_NCC").exists() or exact and not target("exact_sparse").exists():
        start=perf_counter()
        ref,mass,_=engine.observed_reference(frames[0])
        ref_s=perf_counter()-start
        if not target("OSEM_NCC").exists():
            phase_start=perf_counter()
            recon,reg,poses=0.,0.,[]
            cache=dict(image=ref)
            for moving in frames[1:]:
                started=perf_counter()
                image,_=engine.reconstruct(moving)
                sync()
                ready=perf_counter()
                x,_,_=engine.registration(cache,moving,image)
                sync()
                recon+=ready-started
                reg+=perf_counter()-ready
                poses.append(np.eye(4) if x is None else rigid(x,engine.center).matrix())
            save_method("OSEM_NCC",poses,0,1,phase_start,reference_recon_s=ref_s,moving_recon_s=recon,registration_s=reg)
        if exact and not target("exact_sparse").exists():
            start=perf_counter()
            poses=[]
            evaluations=0
            for moving in frames[1:]:
                result,_=engine.refine((ref,mass),moving,np.eye(4),maximum_updates=None,calls=35)
                poses.append(rigid(result["x"],engine.center).matrix() if result["finite"] else np.eye(4))
                evaluations+=len(result["trace"])
            save_method("exact_sparse",poses,0,1,start,reference_recon_s=ref_s,registration_s=perf_counter()-start,
                        objective_calls=evaluations)
    grid=engine.projected.grids[4]
    def reconstruct(obs):
        image,_,_=engine.projected.reconstruct(dict(idx=obs[0],y=cp.asarray(obs[1])),4,1,(5,),0.)[5]
        sync()
        return image
    if not target("Park_projected_MI").exists():
        started=perf_counter()
        phase_start=started
        ref=reconstruct(frames[0])
        first_second_image=ref
        ref_s=perf_counter()-started
        recon,reg,poses=0.,0.,[]
        for frame in frames[1:]:
            started=perf_counter()
            image=reconstruct(frame)
            ready=perf_counter()
            mapping,_=projected_mi(ref,image,grid)
            sync()
            poses.append(np.linalg.inv(mapping))
            recon+=ready-started
            reg+=perf_counter()-ready
        save_method("Park_projected_MI",poses,0,1,phase_start,reference_recon_s=ref_s,moving_recon_s=recon,registration_s=reg)
    if not target("Park_MAC_Summing_Tree").exists():
        start=perf_counter()
        segments,*_=clustering([(i,cp.asarray(y)) for i,y in frames],engine.scanner)
        sync()
        detected=perf_counter()
        grouped=[merge(frames[a:b]) for a,b in segments]
        selected=perf_counter()
        volumes=[reconstruct(x) for x in grouped]
        ready=perf_counter()
        transforms,_=tree(volumes,grid)
        sync()
        registration=perf_counter()-ready
        poses=np.repeat(np.eye(4)[None],60,axis=0)
        for j,(a,b) in enumerate(segments):
            poses[a:b]=np.linalg.inv(transforms[j])
        save_method("Park_MAC_Summing_Tree",poses[1:],segments[0],1,start,detection_s=detected-start,
                    selection_s=selected-detected,reference_recon_s=0.,moving_recon_s=ready-selected,
                    registration_s=registration,segments=json.dumps(segments))
    if align_adaptive and not target("Park_MAC_Tree_observed_anchor").exists():
        if "segments" not in locals():
            with np.load(target("Park_MAC_Summing_Tree")) as f:
                original=json.loads(str(f["metadata"]))
                poses=np.concatenate((np.eye(4)[None],f["poses"]))
            segments=json.loads(original["segments"])
            volumes=[reconstruct(merge(frames[slice(*segments[0])]))]
            ready=0.
            selected=-original["moving_recon_s"]
            detected=selected-original["selection_s"]
            start=detected-original["detection_s"]
            registration=original["registration_s"]
        started=perf_counter()
        begin,end=segments[0]
        if (begin,end)==(0,1):
            observed=np.eye(4)
            bridge_recon=0.
        else:
            first_image=first_second_image if "first_second_image" in locals() else reconstruct(frames[0])
            bridge_recon=perf_counter()-started
            observed,_=projected_mi(volumes[0],first_image,grid)
            sync()
        save_method("Park_MAC_Tree_observed_anchor",poses[1:]@observed,0,1,started,
                    detection_s=detected-start,selection_s=selected-detected,
                    reference_recon_s=bridge_recon,moving_recon_s=ready-selected,
                    registration_s=registration+perf_counter()-started-bridge_recon,
                    segments=json.dumps(segments),anchor_bridge="projected MI of observed first-second to first segment")
    print("Conventional",file.stem,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subjects",nargs="+",default=("04","18","20"))
    args=p.parse_args()
    while (OUT/"enrich_requested").exists() and not (OUT/"prepare_enrich.json").exists():
        sleep(3)
    cp.get_default_memory_pool().set_limit(size=7*2**30)
    dest=OUT/"estimates"
    dest.mkdir(exist_ok=True)
    cfg=json.loads((NATIVE.parents[1]/"config.json").read_text())
    allowed=set(OUT.glob("native_*.npz"))
    reads=set()
    active=[False]
    cuda_cache=Path(os.environ["CUPY_CACHE_DIR"]).resolve() if "CUPY_CACHE_DIR" in os.environ else None
    def watch(event,data):
        if active[0] and event=="open" and isinstance(data[0],str):
            path=Path(data[0]).resolve()
            if PROJECT not in path.parents or path.parent==dest or path.parent==PROJECT/"configs":
                return
            if cuda_cache is not None and path==cuda_cache:
                return
            if cuda_cache is not None and cuda_cache in path.parents:
                if path.suffix.lower() in (".cubin",".cu",".ptx",".h",".cuh",".obj",".log",".fatbin") or data[2]&os.O_CREAT:
                    return
            if path not in allowed:
                raise RuntimeError(f"Unexpected benchmark input: {path}")
            reads.add(str(path.relative_to(PROJECT)))
    sys.addaudithook(watch)
    active[0]=True
    started=perf_counter()
    engine=ObservedReconstruction(cfg)
    scanner=engine.scanner
    endpoints=scanner.d.endpoints
    xy=endpoints[0,:,:2]
    scanner.xy=((xy[scanner.d.start_in_ring_index]+xy[scanner.d.end_in_ring_index])*.5).astype(cp.float64)
    scanner.z=((endpoints[scanner.d.start_plane_index,0,2]+endpoints[scanner.d.end_plane_index,0,2])*.5).astype(cp.float64)
    engine.projected.sensitivities(4,1)
    engine.projected.sensitivities(2,cfg["osem_subsets"])
    cp.cuda.Stream.null.synchronize()
    cold=perf_counter()-started
    stop=Event()
    peaks=[]
    def monitor():
        while not stop.is_set():
            free,total=cp.cuda.runtime.memGetInfo()
            peaks.append((perf_counter(),(total-free)/2**20))
            stop.wait(.1)
    thread=Thread(target=monitor,daemon=True)
    thread.start()
    for file in sorted(allowed):
        _,subject,scene,seed,arm=file.stem.split("_",4)
        if subject not in args.subjects:
            continue
        if subject=="04" and (seed!="archived" or arm not in ("true","combined")):
            continue
        if subject!="04" and (scene not in ("stationary","complex") or arm not in ("true","combined")):
            continue
        run(file,engine,cold,peaks,exact=subject=="04" and scene=="complex")
    stop.set()
    thread.join()
    active[0]=False
    save("conventional_dependency_audit.json",dict(native_prompt_paths=sorted(reads),gt=False,
         peak_device_mib_entire_benchmark=max((m for _,m in peaks),default=0.),
         local_fisher="existing implementation needs a patient-specific proposal and Jacobian"))


if __name__=="__main__":
    main()
