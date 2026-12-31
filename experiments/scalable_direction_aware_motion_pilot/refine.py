"""Evaluate limited accepted Poisson updates, conditional on observed input only."""
import argparse
import os
import sys
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from configuration import PROJECT
from simulation_environment.common import read_json
from ..contrastive_projection_representation_pilot.prepare import NATIVE
from ..exp01_motion_modeling.run import rigid
from ..exp10_acquisition_motion_estimation.acquisition import StoredObservations, merge
from .common import OUT, P1, save, write
from .physical import ObservedReconstruction


def refine_run(scenario, policy, plan, engine, exact):
    source=StoredObservations(NATIVE/scenario)
    with np.load(OUT/f"initializers_{scenario}.npz") as initial:
        selected=initial["policy"]==policy
        poses=initial["transform"][selected]
        frames=initial["frame"][selected]
        gap=initial["distance"][selected]
    start,end=int(plan["ref_start"]),int(plan["ref_end"])
    begin=perf_counter()
    ref=merge(source[start*10:end*10])
    reference_load_s=perf_counter()-begin
    image,mass,reconstruction=engine.observed_reference(ref)
    ref_s=perf_counter()-begin
    raw_rows=[]
    for frame,initial,score in zip(frames,poses,gap,strict=True):
        time=perf_counter()
        moving=merge(source[int(frame)*10:(int(frame)+1)*10])
        load_s=perf_counter()-time
        result,steps=engine.refine((image,mass),moving,initial)
        trigger=score>float(plan["refine_threshold"])
        row=dict(scenario=scenario,policy=policy,frame=int(frame),start=start,end=end,confidence_distance=float(score),
                 trigger=bool(trigger),initial=initial,steps=steps,
                 ref_count=int(ref[1].sum()),moving_count=int(moving[1].sum()),load_s=load_s,
                 reference_image_bytes=image.nbytes,
                 reference_s=ref_s,reference_load_s=reference_load_s,reconstruct_s=reconstruction,initial_nll=result["trace"][0][1],
                 initial_objective_setup_s=result["setup_s"],optimizer_status=result["status"])
        if exact:
            initial_exact=np.eye(4)
            exact_result, _=engine.refine((image,mass),moving,initial_exact,maximum_updates=None,calls=35)
            exact_pose=rigid(exact_result["x"],engine.center).matrix() if exact_result["finite"] else initial_exact
            row["exact"]=dict(T=exact_pose,elapsed=exact_result["elapsed"]+exact_result["setup_s"],
                              objective_calls=len(exact_result["trace"]),gradient_calls=exact_result["backward_calls"],
                              updates=len(exact_result["accepted"]))
        # Same observed reference and moving LOR counts, on the same geometry-only scanner.
        if "_ncc_reference" not in plan:
            plan["_ncc_reference"]=dict(image=image)
        ncc_start=perf_counter()
        moving_image, moving_osem=engine.reconstruct(moving)
        value,ncc_s,_=engine.registration(plan["_ncc_reference"],moving,moving_image)
        cp.cuda.Stream.null.synchronize()
        ncc_pose=rigid(value,engine.center).matrix() if value is not None else np.eye(4)
        row["ncc"]=dict(T=ncc_pose,elapsed=perf_counter()-ncc_start,objective_calls=0,gradient_calls=0,updates=0,
                        moving_reconstruction_s=moving_osem,ncc_s=ncc_s,success=value is not None)
        raw_rows.append(row)
    return raw_rows


def metrics(raw):
    summaries=[]
    frame_rows=[]
    roi=np.load(P1/"brain_roi_moments.npy")
    for key,pack,plan in raw:
        scenario,policy=key
        with np.load(P1/f"observed_{scenario}.npz") as label:
            truth=label["midpoint"]
            within=label["truth"]
        first=pack[0]["start"]
        end=pack[0]["end"]
        reference=truth[(first+end)//2] if (first+end)%2 else within[(first+end)*5-1]
        # Average the two symmetric sampled times for an even-second midpoint if it moves.
        if (first+end)%2==0:
            from scipy.spatial.transform import Slerp
            mid=(first+end)*5
            a,b=within[mid-1:mid+1]
            reference=np.eye(4)
            reference[:3,:3]=Slerp([0,1],Rotation.from_matrix([a[:3,:3],b[:3,:3]]))([.5]).as_matrix()[0]
            reference[:3,3]=(a[:3,3]+b[:3,3])/2
        inv=np.linalg.inv(reference)
        points=reference@roi@reference.T
        ref_delta=within[first*10:end*10,:3]-reference[:3]
        contamination=float(np.sqrt(np.mean(np.einsum("nij,jk,nik->n",ref_delta,roi,ref_delta))))
        base=float(plan["encoding_s"])+float(plan["policy_pass_s"])
        branches=["C0","C1","C2","C3","C4_selective","OSEM_NCC"]
        if "exact" in pack[0]:
            branches.append("exact_sparse")
        initial={}
        for branch in branches:
            rows=[]
            for r in pack:
                truth_pose=truth[r["frame"]]@inv
                chosen=dict(T=r["initial"],elapsed=0.,updates=0,objective_calls=0,gradient_calls=0,objective=r["initial_nll"])
                if branch in ("C1","C2","C3"):
                    chosen=r["steps"][int(branch[-1])-1]
                if branch=="C4_selective" and r["trigger"]:
                    chosen=r["steps"][-1]
                if branch=="exact_sparse":
                    chosen=r["exact"]
                if branch=="OSEM_NCC":
                    chosen=r["ncc"]
                pred=chosen["T"]
                d=pred[:3]-truth_pose[:3]
                e=np.sqrt(max(0.,np.einsum("ij,jk,ik->",d,points,d)))
                if branch=="C0":
                    initial[r["frame"]]=e
                rows.append(dict(scenario=scenario,policy=policy,branch=branch,frame=r["frame"],brain_tre_mm=e,
                    rotation_error_deg=Rotation.from_matrix(pred[:3,:3]@truth_pose[:3,:3].T).magnitude()*180/np.pi,
                    translation_error_mm=np.linalg.norm(pred[:3,3]-truth_pose[:3,3]),refined=chosen["objective_calls"]>0,
                    objective_calls=chosen["objective_calls"],gradient_calls=chosen["gradient_calls"],accepted_updates=chosen["updates"],
                    initial_nll=r["initial_nll"],result_nll=chosen.get("objective"),trigger=r["trigger"],confidence_distance=r["confidence_distance"],
                    moving_count=r["moving_count"],confidence_s=0.,refine_s=chosen["elapsed"],sparse_loading_s=r["load_s"],
                    initial_tre_mm=initial.get(r["frame"],e),objective_setup_s=r["initial_objective_setup_s"] if chosen["objective_calls"] else 0.,
                    moving_reconstruction_s=chosen.get("moving_reconstruction_s",0.),ncc_s=chosen.get("ncc_s",0.),
                    registration_success=chosen.get("success",True)))
            errors=np.array([r["brain_tre_mm"] for r in rows])
            executed=rows if branch=="OSEM_NCC" else [r for r in rows if r["refined"]]
            setup=pack[0]["reference_s"] if executed else 0.
            dl=0 if branch in ("exact_sparse","OSEM_NCC") else base
            runtime=dl+setup+sum(r["refine_s"]+r["sparse_loading_s"] for r in executed)
            recovered=np.sum([(r["brain_tre_mm"]<=1 and r["initial_tre_mm"]>1) for r in rows])
            summaries.append(dict(scenario=scenario,policy=policy,branch=branch,frames=len(rows),median_tre_mm=np.median(errors),
                p95_tre_mm=np.quantile(errors,.95),tre_le1=np.mean(errors<=1),recovered_to_1mm=recovered,
                objective_calls=sum(r["objective_calls"] for r in rows),gradient_calls=sum(r["gradient_calls"] for r in rows),
                accepted_updates=sum(r["accepted_updates"] for r in rows),refinement_frequency=np.mean([r["refined"] for r in rows]),
                reference_count=pack[0]["ref_count"],reference_seconds=end-first,reference_contamination_mm=contamination,
                reference_loading_s=pack[0]["reference_load_s"] if executed else 0.,
                reference_reconstruction_s=pack[0]["reconstruct_s"] if executed else 0.,
                reference_image_bytes=pack[0]["reference_image_bytes"] if executed else 0,
                dl_s=dl,complete_s=runtime,
                dl_model=plan["dl_model"]))
            frame_rows.extend(rows)
    return summaries,frame_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complex-only",action="store_true")
    args=p.parse_args()
    cfg=read_json(NATIVE.parents[1]/"config.json")
    cp.get_default_memory_pool().set_limit(size=8*2**30)
    raw=[]
    import csv
    with (OUT/"observed_reference_plan.csv").open() as f:
        plans=list(csv.DictReader(f))
    # The timed physical stage may access camera configuration, the observed frame files, and the
    # already-measured ML initializers only. Truth is opened after the guarded phase.
    touched=set()
    active=[False]
    kernel_cache=Path(os.environ.get("CUPY_CACHE_DIR",Path.home()/".cupy/kernel_cache")).resolve()
    def watch(event, data):
        if not active[0] or event!="open" or not isinstance(data[0],str):
            return
        path=Path(data[0]).resolve()
        if PROJECT not in path.parents:
            return
        if kernel_cache in path.parents and path.suffix.lower() in (
                ".cubin",".ptx",".cu",".cuh",".obj",".fatbin",".dll",".lib",".log",".exe",".pdb",".h"):
            return
        allowed=(path.parent==PROJECT/"configs" or path.name in ("indices.npy","counts.npy","offsets.npy") and
                 NATIVE in path.parents or path.parent==OUT and path.name.startswith("initializers_"))
        assert allowed,f"Unexpected physical inference read: {path}"
        touched.add(str(path.relative_to(PROJECT)))
    sys.addaudithook(watch)
    active[0]=True
    scanner_start=perf_counter()
    engine=ObservedReconstruction(cfg)
    scanner_setup=perf_counter()-scanner_start
    stopped=Event()
    peak=[0.]
    def monitor():
        while not stopped.is_set():
            free,total=cp.cuda.runtime.memGetInfo()
            peak[0]=max(peak[0],(total-free)/2**20)
            stopped.wait(.1)
    watcher=Thread(target=monitor,daemon=True)
    watcher.start()
    started=perf_counter()
    engine.projected.sensitivities(2,cfg["osem_subsets"])
    cp.cuda.Stream.null.synchronize()
    subset_setup=perf_counter()-started
    for row in plans:
        scene,policy=row["scenario"],row["policy"]
        if args.complex_only and scene!="complex":
            continue
        if scene!="complex" and policy!="first1":
            continue
        pack=refine_run(scene,policy,row,engine,exact=(scene=="complex" and policy=="first1"))
        raw.append(((scene,policy),pack,row))
        print("Sparse refinement",scene,policy,flush=True)
    active[0]=False
    stopped.set()
    watcher.join()
    values,frames=metrics(raw)
    for row in values:
        scanner_required=row["branch"] in ("OSEM_NCC","exact_sparse") or row["refinement_frequency"]>0
        row["scanner_initialization_s"]=scanner_setup if scanner_required else 0.
        row["scanner_subset_sensitivity_s"]=subset_setup if scanner_required else 0.
        row["cold_complete_s"]=row["complete_s"]+row["scanner_initialization_s"]+row["scanner_subset_sensitivity_s"]
        row["physical_run_peak_device_mib_sampled"]=peak[0] if scanner_required else None
    fname="_complex" if args.complex_only else ""
    write(f"refinement_budget{fname}.csv",values)
    write(f"refinement_selection{fname}.csv",frames)
    save("physical_dependency_audit.json",dict(workspace_reads=sorted(touched),
        reads_gt=False,reads_expected_rate_cache=False,patient_proposal_bank=False,patient_jacobian=False,
        reference_input="same acquisition sparse counts",timing_separates_cached_scanner_setup=True))


if __name__=="__main__":
    main()
