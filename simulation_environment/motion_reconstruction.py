"""Static-projector MLEM of accumulated 60 s motion-contaminated Vision 600 data."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cupy as cp
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np

from configuration import PROJECT, snapshot
from experiments.exp00_detectability.followup.tof.mlem_exposure_comparison import (
    CHECKPOINTS, MODELS, OUTPUT as MATCHED_STATIC_600S, collapse_bins, sample_dense_bins,
)
from experiments.exp00_detectability.followup.tof.mlem_preview import CHUNK, ObservedOperator, verify_model
from experiments.exp00_detectability.followup.tof.run import project
from listmode import time_edges
from motion import KeyframedMotion, MotionKeyframe, motion_integration_edges, warp_volume
from phantom import common_grid
from projection import build_standard_projector
from visualization import NAMES, VIEWS, intensity_ax
from .common import CASES, ENV, read_json, write_csv, write_json

ROOT=PROJECT/"simulation_environment"/"motion"
SOURCE=ROOT/"natural"/"config.json"
OUTPUT=ROOT/"accumulated_mlem_60s"
SCENARIOS=("sudden","gradual","complex")
DURATION=60.
FRAME=1.
MOTION_STEP=.1
SEED=20261229060


def model_trajectory(keyframes,center,duration):
    ratio=duration/keyframes[-1]["time_s"]
    return KeyframedMotion([replace(MotionKeyframe(**row),time_s=row["time_s"]*ratio)
                            for row in keyframes],center_mm=center)


def integrate(activity,sensitivity,grid,trajectory,max_step,scale,duration):
    frames=time_edges(duration,FRAME)
    edges=motion_integration_edges(trajectory,frames,max_step)
    mid=(edges[:-1]+edges[1:])/2
    group={}
    for k,t in enumerate(mid):
        pose=trajectory(t)
        key=tuple(np.round(pose.matrix().ravel(),12))
        group.setdefault(key,(pose,[]))[1].append(k)
    width=np.diff(edges)
    rates=np.zeros(len(mid))
    average=cp.zeros_like(activity)
    for pose,indices in group.values():
        no_motion=np.array_equal(pose.matrix(),np.eye(4))
        moved=activity if no_motion else warp_volume(activity,pose,grid.spacing,grid.origin)
        integration_weight=float(width[indices].sum())/duration
        average+=moved*np.float32(integration_weight)
        rates[indices]=float(cp.sum(moved*sensitivity,dtype=cp.float64))*scale
    totals=np.histogram(mid,frames,weights=rates*width)[0]
    rows=[{"start_s":a,"end_s":b,"expected_trues":value}
          for a,b,value in zip(frames[:-1],frames[1:],totals,strict=True)]
    return average,rows,len(group)


def relative_l1(a,b):
    return float(cp.abs(a-b).sum(dtype=cp.float64)/cp.abs(b).sum(dtype=cp.float64))


def normalized_error(volume,truth):
    mask=truth>0
    return float(np.linalg.norm((volume-truth)[mask])/np.linalg.norm(truth[mask]))


def case_paths(output,case,scenario,model,step):
    return output/case/f"{scenario}_{model}_mlem_{step:02d}.nii.gz"


def reuse_brainweb_600s(output,grid,truth,reference_expected):
    source=read_json(MATCHED_STATIC_600S/"summary.json")
    assert source["scanner"]=="Vision 600" and source["tof_bins"]==5
    assert not source["attenuation"] and not source["background"]
    records=[]
    for row in source["runs"]:
        if row["duration_s"]!=600: continue
        source_path=MATCHED_STATIC_600S/f"brainweb_600s_{row['model']}_mlem_{row['iterations']:02d}.nii.gz"
        image=nib.load(source_path)
        np.testing.assert_allclose(image.affine,grid.affine,atol=1e-6)
        volume=image.get_fdata(dtype=np.float32)
        grid.save(case_paths(output,"brainweb","static",row["model"],row["iterations"]),volume)
        error=normalized_error(volume,truth)
        records.append({"phantom":"brainweb","scenario":"static","reference_expected_trues":reference_expected,
                        "expected_trues":reference_expected,**row,"nrmse_to_stationary":error,
                        "nrmse_to_time_average":error,"source":str(source_path.relative_to(PROJECT))})
    assert len(records)==4
    return records


def reconstruct(projector,sensitivity,grid,truth,average,scale,seed,case,scenario,output,expected,reference_expected,duration):
    print(case,scenario,"projecting accumulated activity",flush=True)
    projection=project(projector,average,[])
    np.testing.assert_allclose(projection.total*scale,expected,rtol=5e-5)
    line,label,values=sample_dense_bins(projection,projector.out_shape,scale=scale,seed=seed)
    del projection
    cp.get_default_memory_pool().free_all_blocks()
    observed=int(values.sum(dtype=cp.float64))
    collapsed,totals=collapse_bins(line,values)
    assert observed==int(totals.sum(dtype=cp.float64))
    assert abs(observed-expected)<6*np.sqrt(expected)
    verification=verify_model(projector,sensitivity>0,line,label)
    support=sensitivity>0
    denominator=cp.where(support,sensitivity,1)
    integrated=cp.asnumpy(average)
    records=[]
    for model,ids,labels,counts in (("non_tof",collapsed,None,totals),("tof_5bin",line,label,values)):
        print(case,scenario,model,len(ids),observed,flush=True)
        ops=[]
        chunk=CHUNK*4
        for begin in range(0,len(ids),chunk):
            sl=slice(begin,begin+chunk)
            ops.append((ObservedOperator(projector,ids[sl],None if labels is None else labels[sl]),counts[sl]))
        image=support.astype(cp.float32)
        start=perf_counter()
        for iteration in range(1,max(CHECKPOINTS)+1):
            numerator=cp.zeros_like(image)
            for operator,y in ops:
                estimated=cp.maximum(operator(image),np.finfo(np.float32).tiny)
                numerator+=operator.adjoint(y/estimated)
            image*=numerator/denominator
            if iteration in (1,5,10,15,20,25,30):
                cp.cuda.get_current_stream().synchronize()
                print(case,scenario,model,iteration,flush=True)
            if iteration in CHECKPOINTS:
                predicted=float(cp.sum(image*sensitivity,dtype=cp.float64))
                np.testing.assert_allclose(predicted,observed,rtol=3e-5)
                volume=cp.asnumpy(image)/scale
                assert np.isfinite(volume).all()
                grid.save(case_paths(output,case,scenario,model,iteration),volume)
                records.append({"phantom":case,"scenario":scenario,"model":model,"iterations":iteration,
                                "duration_s":duration,"seed":seed,"observed":observed,"expected_trues":expected,
                                "reference_expected_trues":reference_expected,
                                "predicted":predicted,"occupied_bins":len(ids),
                                "nrmse_to_stationary":normalized_error(volume,truth),
                                "nrmse_to_time_average":normalized_error(volume,integrated),
                                "seconds":perf_counter()-start,
                                "source":"accumulated true-only Poisson projection",
                                **verification})
        del ops
        cp.get_default_memory_pool().free_all_blocks()
    return records


def render(output,case,grid,truth,step,duration):
    matched={}
    for scenario in ("static",*SCENARIOS):
        for model in MODELS:
            path=case_paths(output,case,scenario,model,step)
            if not path.exists(): return
            matched[scenario,model]=nib.load(path).get_fdata(dtype=np.float32)
    norm=plt.Normalize(0,float(np.percentile(truth[truth>0],99)))
    for view in VIEWS:
        fig,axes=plt.subplots(3,4,figsize=(10.4,8.1),layout="constrained")
        for i,scenario in enumerate(SCENARIOS):
            for j,(m,source) in enumerate((("non_tof","static"),("non_tof",scenario),
                                          ("tof_5bin","static"),("tof_5bin",scenario))):
                title=("Non-TOF" if m=="non_tof" else "5-bin TOF")+" · "+source.capitalize()
                artist=intensity_ax(axes[i,j],matched[source,m],grid,view,title,norm=norm,limit=112,labels=False)
                if j==0: axes[i,j].set_ylabel(scenario.capitalize())
        fig.suptitle(f"{NAMES[case]} · {view[0]} · {duration:g} s accumulated data · MLEM {step} iterations")
        fig.colorbar(artist,ax=axes,label="Activity · shared scale",shrink=.7)
        fig.savefig(output/case/f"{view[0].lower()}_comparison_{step:02d}.png",dpi=165)
        plt.close(fig)


def run(output,cases,scenarios,duration):
    output.mkdir(parents=True,exist_ok=True)
    natural=read_json(SOURCE)
    env=snapshot()
    assert read_json(ENV/"reports"/"environment_validation.json")["configuration"]==env
    grid=common_grid()
    center=env["phantom"]["rotation_center_mm"]
    projector,_=build_standard_projector()
    projector.view_batch_size=4
    sensitivity_nii=nib.load(ENV/"phantoms"/"sensitivity.nii.gz")
    np.testing.assert_allclose(sensitivity_nii.affine,grid.affine,atol=1e-6)
    sensitivity=cp.asarray(sensitivity_nii.get_fdata(dtype=np.float32),order="C")
    rate=env["simulation"]["reference_true_rate_counts_per_s"]
    for case in cases:
        folder=output/case
        folder.mkdir(exist_ok=True)
        reference=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
        np.testing.assert_allclose(reference.affine,grid.affine,atol=1e-6)
        truth=reference.get_fdata(dtype=np.float32)
        activity=cp.asarray(truth,order="C")
        stationary_integral=float(cp.sum(activity*sensitivity,dtype=cp.float64))
        rate_scale=rate/stationary_integral
        exposure_scale=duration*rate_scale
        reference_expected=rate*duration
        pose_step=MOTION_STEP*duration/DURATION
        for scenario in scenarios:
            result=folder/f"{scenario}_summary.json"
            if result.exists():
                continue
            case_i=CASES.index(case)
            if scenario=="static":
                if case=="brainweb" and duration==600:
                    rows=reuse_brainweb_600s(output,grid,truth,reference_expected)
                else:
                    rows=reconstruct(projector,sensitivity,grid,truth,activity,exposure_scale,SEED+int(duration)+100+case_i,
                                     case,scenario,output,reference_expected,reference_expected,duration)
                details={"runs":rows,"expected_trues":reference_expected,"trajectory":"stationary"}
            else:
                path=model_trajectory(natural["scenarios"][scenario]["keyframes"],center,duration)
                average,frames,n=integrate(activity,sensitivity,grid,path,pose_step,rate_scale,duration)
                coarse,_,_=integrate(activity,sensitivity,grid,path,2*pose_step,rate_scale,duration)
                difference=relative_l1(coarse,average)
                assert difference<.01
                del coarse
                grid.save(folder/f"{scenario}_motion_averaged_activity.nii.gz",cp.asnumpy(average))
                write_csv(folder/f"{scenario}_frame_expected_counts.csv",frames)
                write_json(folder/f"{scenario}_keyframes_{duration:g}s.json",[asdict(f) for f in path.keyframes])
                expected=sum(f["expected_trues"] for f in frames)
                rows=reconstruct(projector,sensitivity,grid,truth,average,exposure_scale,
                                 SEED+int(duration)+1+10*case_i+SCENARIOS.index(scenario),case,scenario,output,expected,reference_expected,duration)
                details={"runs":rows,"expected_trues":expected,"poses":n,"coarse_vs_fine_quadrature_relative_l1":difference,
                         "frame_s":FRAME,"max_pose_step_s":pose_step,"stationary_reference_rate_s":rate}
                del average
            write_json(result,details)
            cp.get_default_memory_pool().free_all_blocks()
        for step in CHECKPOINTS:
            render(output,case,grid,truth,step,duration)


def summarize(output,duration):
    pose_step=MOTION_STEP*duration/DURATION
    records=[]
    volumes=[]
    for case in CASES:
        for scenario in ("static",*SCENARIOS):
            folder=output/case
            info=read_json(folder/f"{scenario}_summary.json")
            assert len(info["runs"])==4
            assert len({row["observed"] for row in info["runs"]})==1
            for m in MODELS:
                for step in CHECKPOINTS:
                    assert case_paths(output,case,scenario,m,step).is_file()
            records.extend(info["runs"])
            if scenario!="static":
                volumes.append((case,scenario,info))
    csv_rows=[{k:r[k] for k in ("phantom","scenario","model","iterations","expected_trues",
                              "observed","predicted","nrmse_to_stationary","nrmse_to_time_average",
                              "occupied_bins","seed","seconds","source")} for r in records]
    write_csv(output/"reconstruction_metrics.csv",csv_rows)
    lines=[
        f"# Accumulated {duration:g} s MLEM with head motion", "",
        f"The existing smooth Sudden, Gradual and Complex trajectories are simulated across {duration:g} s. "
        "Physical translations, rotations and rotation centers follow the existing trajectories. The Vision 600 geometry, "
        "2 mm grid, 300,000 true coincidence/s reference rate and detector-plane conventions follow the validated environment. "
        "The simulation uses true coincidences and the stationary sensitivity in both reconstruction modes.", "",
        f"The motion average is constructed in scanner coordinates with up to {pose_step:g} s midpoint quadrature during motion, "
        "holding exact stationary poses and retaining every keyframe and 1 s frame boundary. Projection linearity gives "
        r"$\sum_k \Delta t_k P x(t_k)=P\sum_k \Delta t_k x(t_k)$. Sampling the summed projection with a single "
        "Poisson draw is equivalent to summing independent frame Poisson draws. The saved frame tables contain the "
        "expected counts before accumulation. A single absolute reference scale is used per phantom.", "",
        "The TOF sample is collapsed over the five TOF categories to produce non-TOF data for the same draw. "
        "MLEM uses a stationary system matrix throughout, so the output includes motion blur. "
        "All volumes use a common scale tied to the stationary activity and a uniform initialization. "
        f"Stationary acquisitions use the same scanner and {300_000*duration:,.0f} expected events. "
        "At 600 s, the existing matched BrainWeb static reference is reused.", "",
        f"| Phantom | Motion | Expected count | Observed count | {2*pose_step:g} s vs {pose_step:g} s quadrature relative L1 |",
        "|---|---|---:|---:|---:|"]
    for case,scenario,info in volumes:
        lines.append(f"| {NAMES[case]} | {scenario.capitalize()} | {info['expected_trues']:,.0f} | "
                     f"{info['runs'][0]['observed']:,} | {info['coarse_vs_fine_quadrature_relative_l1']:.2e} |")
    lines += ["", "## Image comparison against the stationary phantom", "",
              "| Phantom | Motion | Non-TOF NRMSE at 5 | TOF NRMSE at 5 | Non-TOF NRMSE at 30 | TOF NRMSE at 30 |",
              "|---|---|---:|---:|---:|---:|"]
    for case in CASES:
        for scenario in ("static",*SCENARIOS):
            vals=[next(r["nrmse_to_stationary"] for r in records
                       if (r["phantom"],r["scenario"],r["iterations"],r["model"])==(case,scenario,i,m))
                  for i in CHECKPOINTS for m in MODELS]
            lines.append(f"| {NAMES[case]} | {scenario.capitalize()} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines += ["", "NRMSE compares voxels in the image reference's positive activity support. The CSV also includes the error "
              "against the motion-averaged activity for each condition.", "",
              "## Figures and files", "", "- [Per-condition MLEM metrics](reconstruction_metrics.csv)"]
    for case in CASES:
        for i in CHECKPOINTS:
            links=" · ".join(f"[{v[0]}]({case}/{v[0].lower()}_comparison_{i:02d}.png)" for v in VIEWS)
            lines.append(f"- {NAMES[case]} · {i} iterations · {links}")
    lines += ["", "Each phantom folder contains the reconstructed NIfTI files, time-average activity volumes, archived-duration "
              "keyframes and 1-second expected-count tables.", ""]
    (output/"motion_mlem_report.md").write_text("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--duration-s",type=float,choices=(60.,600.),default=60.)
    parser.add_argument("--phantom",nargs="+",choices=CASES,default=CASES)
    parser.add_argument("--scenario",nargs="+",choices=("static",*SCENARIOS),default=("static",*SCENARIOS))
    parser.add_argument("--summarize-only",action="store_true")
    args=parser.parse_args()
    output=args.output or ROOT/f"accumulated_mlem_{args.duration_s:g}s"
    if args.summarize_only:
        summarize(output,args.duration_s)
    else:
        run(output,args.phantom,args.scenario,args.duration_s)
        if set(args.phantom)==set(CASES) and set(args.scenario)=={"static",*SCENARIOS}:
            summarize(output,args.duration_s)
