"""Restore archived temporal trajectories and validate them on the standard Vision 600."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

from configuration import PROJECT, snapshot
from experiments.preview_detection_motion import sampled_times
from motion import (KeyframedMotion, MotionKeyframe, detection_motion, motion_intervals,
                    random_detection_motion, warp_volume)
from phantom import common_grid
from projection import build_standard_projector, to_numpy
from simulation import simulate_temporal_trues
from visualization import NAMES, _save_gif, _slice_frame
from .common import CASES, ENV, read_json, write_csv, write_json

SIM = PROJECT/"data"/"simulated"
DEST = PROJECT/"simulation_environment"/"motion"
MAIN = ("sudden","gradual","complex")
POSE_COLUMNS = ("tx_mm","ty_mm","tz_mm","rx_deg","ry_deg","rz_deg")


def load_trajectories(center):
    restored={}
    records={}
    episodes=[]
    for name in MAIN:
        archived="random" if name=="complex" else name
        folder=SIM/("shepp_motion_detection_random_preview" if name=="complex" else "shepp_motion_detection_preview")
        info=read_json(folder/"summary.json")
        path=folder/f"{archived}_keyframes.json"
        restored[name]=KeyframedMotion([MotionKeyframe(**v) for v in read_json(path)],center_mm=center)
        archived_csv=np.genfromtxt(folder/f"{archived}_motion.csv",delimiter=",",skip_header=1)
        if name=="complex":
            generated,episodes=random_detection_motion(info["duration_s"],seed=info["seed"],center_mm=center)
            assert episodes==info["random_episodes"]
        else:
            from motion import RigidPose
            generated=detection_motion(name,info["duration_s"],seed=info["seed"],final_pose=RigidPose(
                tuple(info["final_pose"]["translation_mm"]),tuple(info["final_pose"]["rotation_deg"]),center))
        def six(pose):
            return (*pose.translation_mm,*pose.rotation_deg)
        for trajectory in (restored[name],generated):
            actual=np.array([six(trajectory(t)) for t in archived_csv[:,0]])
            np.testing.assert_allclose(actual,archived_csv[:,1:],atol=1e-12,rtol=0)
        records[name]={"source":str(path.relative_to(PROJECT)),
                       "archived_csv":str((folder/f"{archived}_motion.csv").relative_to(PROJECT)),
                       "archived_gif":str((folder/f"{archived}_slices.gif").relative_to(PROJECT)),
                       "seed":info["seed"],"provenance":"restored archived keyframes"}

    for name,folder in (("sudden_step_combined","shepp_combined_step_60s_300k"),
                        ("sudden_step_rotation","shepp_rx6deg_step_60s_300k"),
                        ("gradual_translation","shepp_1d_gradual_8mm"),
                        ("gradual_rotation_6deg","shepp_rotation_6deg"),
                        ("gradual_rotation_15deg","shepp_rotation_15deg"),
                        ("complex_keyframed_6s","shepp_keyframed_v2")):
        source=SIM/folder/"metadata.json"
        data=read_json(source)
        if "motion_keyframes" in data:
            keyframes=[MotionKeyframe(**v) for v in data["motion_keyframes"]]
        else:
            final=data["poses"][-1]
            keyframes=[MotionKeyframe(0), MotionKeyframe(data["frame_times_s"][-1],
                                                       final["translation_mm"],final["rotation_deg"])]
        restored[name]=KeyframedMotion(keyframes,center_mm=center)
        if "transforms_ref_to_frame" in data:
            computed=[restored[name](t).matrix() for t in data["frame_times_s"]]
            np.testing.assert_allclose(computed,data["transforms_ref_to_frame"],atol=1e-12,rtol=0)
        records[name]={"source":str(source.relative_to(PROJECT)),"seed":data["seed"],
                       "provenance":"restored archived motion"}
    name="sudden_step_translation"
    source=restored["sudden_step_combined"]
    restored[name]=KeyframedMotion([replace(k,rotation_deg=(0.,0.,0.)) for k in source.keyframes],center_mm=center)
    records[name]={"source":records["sudden_step_combined"]["source"],"seed":42,
                   "provenance":"derived control, archived combined step with rotation removed"}
    for name,trajectory in restored.items():
        segments=list(motion_intervals(trajectory))
        states=[{"start_s":a,"stop_s":b,"state":state if state!="step" else "held_until_step"}
                for a,b,state in segments]
        onset=[b if state=="step" else a for a,b,state in segments if state!="stationary"]
        stop=[b for a,b,state in segments if state!="stationary"]
        records[name].update(duration_s=float(trajectory.times_s[-1]),
                             keyframes=[asdict(frame) for frame in trajectory.keyframes],
                             stationary_intervals=[{"start_s":a,"end_s":b} for a,b,state in segments
                                                   if state in ("stationary","step")],
                             motion_onset_s=min(onset),motion_termination_s=max(stop), intervals=states)
    return restored,records,episodes


def support_statistics(activity,grid):
    points=nib.affines.apply_affine(grid.affine,np.argwhere(activity>0))
    mean=points.mean(axis=0)
    cov=np.cov(points,rowvar=False,bias=True)
    # Reduce each (x,y) column to extrema before constructing a 3D hull.
    k=np.lexsort((points[:,2],points[:,1],points[:,0]))
    points=points[k]
    starts=np.flatnonzero(np.r_[True,np.any(points[1:,:2]!=points[:-1,:2],axis=1)])
    ends=np.r_[starts[1:]-1,len(points)-1]
    boundary=points[np.unique(np.r_[starts,ends])]
    hull=boundary[ConvexHull(boundary).vertices]
    return mean,cov,hull


def spatial_metrics(matrix,center,grid,stats):
    mean,cov,hull=stats
    rot,shift=matrix[:3,:3],matrix[:3,3]
    delta=rot-np.eye(3)
    mean_move=delta@mean+shift
    rms=np.sqrt(np.trace(delta@cov@delta.T)+mean_move@mean_move)
    moved=hull@rot.T+shift
    original_low=grid.origin-grid.spacing/2
    original_high=original_low+grid.fov
    margin=min((moved.min(axis=0)-original_low).min(),(original_high-moved.max(axis=0)).min())
    displacement=np.linalg.norm(moved-hull,axis=1).max()
    center_shift=rot@center+shift-center
    return {"rms_displacement_mm":float(rms),"max_displacement_mm":float(displacement),
            "fov_margin_mm":float(margin),"fov_clipped":bool(margin<0),
            "center_shift_mm":center_shift,
            "inverse_error":float(np.abs(np.linalg.inv(matrix)@matrix-np.eye(4)).max()),
            "orthogonality_error":float(np.abs(rot@rot.T-np.eye(3)).max())}


def render_gif(path,name,case,trajectory,activity,grid,xp,device, *, playback=4, moving_step=None):
    samples=sampled_times(trajectory,.5,transition=True)
    segments=list(motion_intervals(trajectory))
    if moving_step is not None:
        extra=[np.linspace(a,b,int(np.ceil((b-a)/moving_step))+1)
               for a,b,state in segments if state in ("linear","smooth")]
        samples=np.sort(np.concatenate([samples,*extra]))
        samples=samples[np.r_[np.diff(samples)>8*np.spacing(trajectory.times_s[-1]),True]]
    jumps=[b for a,b,state in segments if state=="step"]
    samples=np.unique(np.r_[samples,[np.nextafter(jump,0) for jump in jumps]])
    if moving_step is not None:
        # Keep one frame per playable 20 ms tick to preserve the requested speed.
        ticks=np.rint(samples*50/playback).astype(int)
        _,indices=np.unique(ticks,return_index=True)
        indices[-1]=len(samples)-1
        samples=samples[indices]
        millis=np.r_[20*np.diff(ticks[indices]),600]
    else:
        millis=np.maximum(20,(10*np.rint(np.r_[np.diff(samples)/playback,.6]*100)).astype(int))
    frames=[]
    previous=None
    low,high=np.zeros(3,int),np.asarray(grid.shape)
    vmax=float(activity.max())
    source=xp.asarray(activity,device=device)
    display_name=NAMES[case].replace("–","-")
    for t in samples:
        pose=trajectory(t)
        key=np.round(pose.matrix(),12)
        if previous is None or np.any(key!=previous):
            volume=to_numpy(warp_volume(source,pose,grid.spacing,grid.origin))
            previous=key
        text=f"{display_name}   {name.capitalize()}   t = {t:5.2f} s   |   {playback:g}x playback"
        frame=_slice_frame(volume,activity,grid.spacing,low,high,-grid.origin/grid.spacing,vmax,.03*vmax,text)
        canvas=Image.new("RGB",(frame.width,frame.height+56),"#171b23")
        canvas.paste(frame,(0,0))
        draw=ImageDraw.Draw(canvas)
        font=ImageFont.load_default(size=13)
        xyz="  ".join(f"{v:+.2f}" for v in pose.translation_mm)
        angles="  ".join(f"{v:+.2f}" for v in pose.rotation_deg)
        draw.text((12,frame.height+1),f"Translation XYZ (mm)   {xyz}      Rotation XYZ (deg)   {angles}",
                  fill="white",font=font)
        left,right,y=12,frame.width-13,frame.height+29
        duration=trajectory.times_s[-1]
        def position(time):
            return left+(right-left)*time/duration
        draw.line((left,y,right,y),fill="#aaaebc",width=3)
        for a,b,state in segments:
            if state=="step":
                draw.line((position(b),y-5,position(b),y+5),fill="#f9ca6c",width=2)
            elif state!="stationary":
                draw.line((position(a),y,position(b),y),fill="#f9ca6c",width=5)
        x=position(t)
        draw.ellipse((x-4,y-4,x+4,y+4),fill="white")
        draw.text((left,y+5),"0 s",fill="white",font=font)
        draw.text((right,y+5),f"{duration:g} s",anchor="rt",fill="white",font=font)
        frames.append(canvas)
    _save_gif(path,frames,millis.tolist())
    return len(frames),int(millis.sum())


def figure(path,trajectories,series):
    fig,axes=plt.subplots(3,3,figsize=(13,8),sharex="col",sharey="row",layout="constrained")
    for j,name in enumerate(MAIN):
        rows=series[name]
        time=[r["time_s"] for r in rows]
        for i,keys in enumerate((POSE_COLUMNS[:3],POSE_COLUMNS[3:],
                                ("rms_displacement_mm","brainweb_rms_displacement_mm"))):
            ax=axes[i,j]
            for k,label,color in zip(keys,("X","Y","Z") if i<2 else ("Shepp–Logan","BrainWeb 04"),
                                     ("#4477aa","#cc6677","#228833")):
                ax.plot(time,[r[k] for r in rows],label=label,color=color)
            for a,b,state in motion_intervals(trajectories[name]):
                if state=="stationary":
                    ax.axvspan(a,b,color=".6",alpha=.16,zorder=0)
                else:
                    ax.axvline(a if state!="step" else b,color=".55",ls=":",lw=.8)
            if j==0: ax.set_ylabel(("Translation (mm)","Rotation (°)","RMS displacement (mm)")[i])
            if i==0: ax.set_title(name.capitalize())
            if i==2: ax.set_xlabel("Time (s)")
        axes[0,j].legend(loc="upper left",ncol=3,fontsize=8)
        axes[2,j].legend(loc="upper left",fontsize=8)
    fig.suptitle("Restored trajectories · gray intervals indicate a stationary pose")
    fig.savefig(path,dpi=170)
    plt.close(fig)


def temporal_validation(projector,activities,trajectories,rate,output):
    xp,device=projector.xp,projector.device
    grid=common_grid()
    sensitivity=xp.asarray(nib.load(ENV/"phantoms"/"sensitivity.nii.gz").get_fdata(dtype=np.float32),device=device)
    metrics,subframes=[],[]
    for case_i,case in enumerate(CASES):
        reference=np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
        activity=xp.asarray(activities[case],device=device)
        reference_mass=float(xp.sum(activity*sensitivity,dtype=xp.float64))
        for test,(name,midpoint) in enumerate((("sudden_step_combined",30.),("sudden",40.11),
                                               ("gradual",31.),("complex",9.7))):
            print(case,name,"dynamic GPU check",flush=True)
            trajectory=trajectories[name]
            frame_edges=np.array([midpoint-.12,midpoint+.12])
            events,poses,offsets,edges,stats=simulate_temporal_trues(
                activities[case],projector,trajectory,frame_edges, motion_update_s=.12,
                reference_rate_per_s=rate,seed=42+10*case_i+test,reference_projection=reference)
            assert len(poses)>=2
            expected=[]
            for k,(pose,a,b) in enumerate(zip(poses,edges[:-1],edges[1:],strict=True)):
                moved=warp_volume(activity,pose,grid.spacing,grid.origin)
                independently=float(xp.sum(moved*sensitivity,dtype=xp.float64))*rate/reference_mass
                expected.append(independently*(b-a))
                observed=events[offsets[k]:offsets[k+1]]
                assert np.all((observed["time_s"]>=a)&(observed["time_s"]<b))
                subframes.append({"phantom":case,"scenario":name,"start_s":a,"end_s":b,
                                  **dict(zip(POSE_COLUMNS,(*pose.translation_mm,*pose.rotation_deg),strict=True)),
                                  "expected_rate_per_s":stats["rate_counts_per_s"][k],
                                  "expected_counts":stats["expected_counts"][k],"observed_trues":len(observed)})
            np.testing.assert_allclose(stats["expected_counts"],expected,rtol=5e-5)
            if name=="sudden_step_combined":
                np.testing.assert_array_equal(edges,[frame_edges[0],30.,frame_edges[-1]])
                np.testing.assert_allclose(poses[0].matrix(),np.eye(4),atol=1e-12)
                np.testing.assert_allclose(poses[1].translation_mm,[4,0,13],atol=1e-12)
            assert np.all(np.diff(events["time_s"])>=0) and np.isfinite(events["start_mm"]).all() and np.isfinite(events["end_mm"]).all()
            predicted=float(np.sum(stats["expected_counts"]))
            assert abs(len(events)-predicted)<6*np.sqrt(predicted)
            metrics.append({"phantom":case,"scenario":name,"start_s":frame_edges[0],"end_s":frame_edges[-1],
                            "integration_intervals":len(poses),"stationary_expected_trues":rate*np.diff(frame_edges)[0],
                            "integrated_expected_trues":predicted,"sensitivity_crosscheck_trues":sum(expected),
                            "observed_trues":len(events)})
    write_csv(output/"temporal_validation.csv",metrics)
    write_csv(output/"temporal_subframes.csv",subframes)
    return metrics


def run(output):
    env=snapshot()
    assert read_json(ENV/"reports"/"environment_validation.json")["configuration"]==env
    center=np.asarray(env["phantom"]["rotation_center_mm"])
    trajectories,records,episodes=load_trajectories(center)
    output.mkdir(parents=True,exist_ok=False)
    for name in ("trajectories","figures","animations"):
        (output/name).mkdir()
    projector,_=build_standard_projector()
    projector.view_batch_size=4
    xp,device=projector.xp,projector.device
    grid=common_grid()
    activities={}
    stats={}
    for case in CASES:
        image=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
        np.testing.assert_allclose(image.affine,grid.affine,atol=1e-6)
        activities[case]=image.get_fdata(dtype=np.float32)
        stats[case]=support_statistics(activities[case],grid)
    validation=temporal_validation(projector,activities,trajectories,
                                   env["simulation"]["reference_true_rate_counts_per_s"],output)
    series={}
    geometry_checks=[]
    for name,trajectory in trajectories.items():
        print(name,"trajectory and physical validation",flush=True)
        times=sampled_times(trajectory,.1)
        jumps=[b for a,b,state in motion_intervals(trajectory) if state=="step"]
        times=np.unique(np.r_[times,[np.nextafter(jump,0) for jump in jumps]])
        poses=[trajectory(t) for t in times]
        matrices=np.array([pose.matrix() for pose in poses])
        rows=[]
        source={case:xp.asarray(activities[case],device=device) for case in CASES}
        total={case:float(source[case].sum(dtype=xp.float64)) for case in CASES}
        cached={case:{} for case in CASES}
        segments=list(motion_intervals(trajectory))
        for t,pose,matrix in zip(times,poses,matrices,strict=True):
            interval=segments[min(np.searchsorted(trajectory.times_s,t,side="right")-1,len(segments)-1)]
            state="jump" if t in jumps else ("stationary" if interval[2] in ("step","stationary") else "moving")
            rms={}
            key=tuple(np.round(matrix.ravel(),12))
            for case in CASES:
                if key not in cached[case]:
                    measures=spatial_metrics(matrix,center,grid,stats[case])
                    np.testing.assert_allclose(measures.pop("center_shift_mm"),pose.translation_mm,atol=1e-12)
                    warped=warp_volume(source[case],pose,grid.spacing,grid.origin)
                    ratio=float(warped.sum(dtype=xp.float64))/total[case]
                    cached[case][key]={**measures,"activity_integral_ratio":ratio}
                measures=cached[case][key]
                rms[case]=measures["rms_displacement_mm"]
                geometry_checks.append({"phantom":case,"scenario":name,"time_s":t,**measures})
            rows.append({"time_s":t,**dict(zip(POSE_COLUMNS,(*pose.translation_mm,*pose.rotation_deg),strict=True)),
                         "motion_state":state,"rms_displacement_mm":rms["shepp_logan"],
                         "brainweb_rms_displacement_mm":rms["brainweb"]})
        write_csv(output/"trajectories"/f"{name}.csv",rows)
        np.savez_compressed(output/"trajectories"/f"{name}_transforms.npz",
                            time_s=times,T_ref_to_scanner=matrices)
        write_json(output/"trajectories"/f"{name}_keyframes.json",records[name]["keyframes"])
        series[name]=rows
    write_csv(output/"physical_validation.csv",geometry_checks)
    figure(output/"figures"/"trajectory_comparison.png",trajectories,series)
    animations={}
    for case in CASES:
        for name in MAIN:
            print(case,name,"GIF",flush=True)
            path=output/"animations"/f"{case}_{name}.gif"
            count,millis=render_gif(path,name,case,trajectories[name],activities[case],grid,xp,device)
            with Image.open(path) as gif:
                encoded=gif.n_frames
            animations[path.name]={"supplied_frames":count,"encoded_frames":encoded,"playback_ms":millis}
    write_json(output/"config.json",{"simulation_environment":env,"temporal_sampling_s":.1,"gif_sampling_s":.5,
                                     "gif_playback_rate":4,"gif_final_hold_s":.6,"rotation_center_ras_mm":center.tolist(),
                                     "scenarios":records,"complex_episodes":episodes,"animations":animations})
    write_report(output,records,episodes,series,geometry_checks,validation)


def write_report(output,records,episodes,series,checks,validation):
    lines=[
        "# Motion simulation restoration", "",
        "The restored workflow uses the validated non-TOF Vision 600 configuration, 160³ voxels at 2 mm isotropic "
        "spacing, RAS+ physical coordinates, parallelproj 3.0.0 and the CuPy CUDA backend. The reference phantoms are "
        "Modified Shepp–Logan and BrainWeb 04. Both receive the exact same absolute trajectory.", "",
        "## Existing implementation and artifacts", "",
        "- `motion.py` contains `RigidPose`, `KeyframedMotion`, `detection_motion`, `random_detection_motion`, "
        "`preset_trajectory` and `realistic_acquisition_motion`. The archived preview generator uses the first two "
        "detection-specific generators for the three primary scenarios. The generic realistic profiles are an independent family.",
        "- `experiments/preview_detection_motion.py` samples keyframes, writes pose CSV and JSON, and renders "
        "the ground-truth traces and fixed-slice GIFs. `archive/refactoring_previous/preview_detection_motion.py` provides "
        "the earlier copy. The original Shepp–Logan previews are linked below.",
        "- `simulation.py` contains `simulate_dynamic_events` and `save_acquisition`. Archived "
        "`archive/refactoring_previous/simulate_dynamic_listmode.py` contains the legacy implementation. "
        "`listmode.py` provides endpoint expansion, event framing and motion pose grouping.",
        "- The legacy dynamic acquisitions are under `data/simulated/shepp_detection_{sudden,gradual,random}_60s_3m/`. "
        "Each contains metadata, interval poses, window counts and timestamped events. Their original sampling updates were "
        "0.5 s for Sudden and Gradual and 0.1 s for Random. These are acquisition artifacts from the prior scanner environment.",
        "- Additional stored GIFs include `shepp_1d_gradual_8mm/motion_slices.gif`, "
        "`shepp_rotation_6deg/motion_slices.gif`, `shepp_rotation_15deg/motion_slices.gif` and "
        "`shepp_keyframed_v2/motion_slices.gif` under `data/simulated/`.", "",
        "The recreated generator and stored keyframes independently reproduce every archived primary trajectory CSV row to "
        "an absolute tolerance of $10^{-12}$ in mm and degrees.", "",
        "| Primary scenario | Original GIF | Original trajectory CSV | Restored trajectory | New Shepp–Logan GIF | New BrainWeb 04 GIF |",
        "|---|---|---|---|---|---|"]
    for name in MAIN:
        r=records[name]
        lines.append(f"| {name.capitalize()} | [GIF](../../{r['archived_gif']}) | [CSV](../../{r['archived_csv']}) | "
                     f"[CSV](trajectories/{name}.csv) | [GIF](animations/shepp_logan_{name}.gif) | "
                     f"[GIF](animations/brainweb_{name}.gif) |")
    lines += ["", "## Scenario timing and amplitude", "",
              "The restored Sudden preview uses the archived smooth 0.5 s transition with stationary poses on both sides. "
              "The archived combined and rotation-only exact-step acquisitions jump at 30 s. The translation-only exact-step "
              "control keeps the archived combined step timing and translation and sets rotation to zero. Its derived provenance is "
              "recorded in the config. Gradual has one smooth transition through the entire 60 s. The primary Complex trace has "
              "five rapid smooth transitions separated by held poses. Its archived seed is 42 and its episodes contain zero "
              "instantaneous discontinuities.", "",
              "| Scenario | Duration (s) | First motion (s) | Last motion (s) | Peak translation norm (mm) | Peak net rotation (°) | Provenance |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for name,r in records.items():
        rows=series[name]
        translation=max(np.linalg.norm([v[k] for k in POSE_COLUMNS[:3]]) for v in rows)
        transforms=np.load(output/"trajectories"/f"{name}_transforms.npz")["T_ref_to_scanner"][:,:3,:3]
        from scipy.spatial.transform import Rotation
        rotation=float(np.rad2deg(Rotation.from_matrix(transforms).magnitude().max()))
        lines.append(f"| [{name}](trajectories/{name}.csv) | {r['duration_s']:g} | {r['motion_onset_s']:.3f} | "
                     f"{r['motion_termination_s']:.3f} | {translation:.3f} | {rotation:.3f} | {r['provenance']} |")
    lines += ["", "| Complex episode | Start (s) | End (s) | Translation increment (mm) | Rotation increment (°) |",
              "|---|---:|---:|---:|---:|"]
    for e in episodes:
        lines.append(f"| {e['kind']} | {e['start_s']:.3f} | {e['stop_s']:.3f} | "
                     f"{e['translation_magnitude_mm']:.3f} | {e['rotation_magnitude_deg']:.3f} |")
    lines += ["", "## Coordinates and time", "",
              "CSV values are absolute reference-to-scanner poses. Positive translations follow right, anterior and superior "
              "in mm. Rotation is right-handed and uses extrinsic fixed-axis X, then Y, then Z Euler angles in degrees. "
              "The rotation center is (0, 0, 0) mm RAS+, applied before translation. Incremental motion between times "
              "$a$ and $b$ is $T_b T_a^{-1}$. Complex episode rotation increments are archived rotation vectors and compose "
              "multiplicatively. The CSV Euler values represent the resulting absolute pose. The inverse transform maps "
              "scanner-grid voxel centers to the reference for interpolation.", "",
              "NPZ files store explicit 4×4 matrices and their matching sample times. Keyframe JSON remains authoritative "
              "for interpolation. The export grid is 0.1 s with exact keyframes, and step exports include the last representable "
              "instant before each jump. In smooth segments translation uses quintic progress and rotation uses SLERP at that progress. "
              "Step keyframes switch exactly at their timestamp. Motion samples and acquisition framing can be chosen independently.", "",
              "## Physical validation", "",
              "RMS displacement is computed over the positive-activity voxel centers of the stationary phantom, with equal "
              "weight per center. The `rms_displacement_mm` CSV column uses Shepp–Logan and "
              "`brainweb_rms_displacement_mm` uses BrainWeb. Physical clipping checks transform the convex hull of that support "
              "and compare it to the reconstruction FOV. Relative activity is the resampled integral divided by the original "
              "integral on the common grid.", "",
              "| Phantom | Evaluated time/pose rows | Minimum FOV margin (mm) | Clipped rows | Largest activity integral change | Peak RMS (mm) |",
              "|---|---:|---:|---:|---:|---:|"]
    for case in CASES:
        group=[r for r in checks if r["phantom"]==case]
        lines.append(f"| {NAMES[case]} | {len(group)} | {min(r['fov_margin_mm'] for r in group):.2f} | "
                     f"{sum(r['fov_clipped'] for r in group)} | "
                     f"{100*max(abs(r['activity_integral_ratio']-1) for r in group):.4f}% | "
                     f"{max(r['rms_displacement_mm'] for r in group):.3f} |")
    lines += ["", f"The maximum point-transform inverse error was {max(r['inverse_error'] for r in checks):.2e}. "
              f"The maximum rotation orthogonality error was {max(r['orthogonality_error'] for r in checks):.2e}. "
              "The rotation-center mapping was also checked against physical translation at every distinct sampled pose.", "",
              "## Temporal PET readiness", "",
              "For the Vision 600 true-only Poisson path, the stationary projection fixes "
              "$\\alpha=300000/\\sum_i(Px_{ref})_i$. Each frame has mean "
              "$\\alpha\\sum_k\\Delta t_k P W_{\\phi(t_k)}x_{ref}$, using sub-frame midpoint poses. "
              "All pose boundaries and acquisition-frame boundaries are included in the partition. "
              "Each segment uses independent Poisson draws and uniform arrival times within the segment. Counts are expanded "
              "only for observed physical LORs. The legacy simulation mode is still available through the existing command. "
              "The opt-in `--reference-rate-integration` mode accepts `--frame-duration-s` independently of "
              "`--motion-update-s` and uses the shared stationary scale.", "",
              "The readiness check ran eight 0.24 s acquisition frames using the actual GPU projection and list-mode "
              "conversion. It crosses the exact 30 s step, the archived fast transition, a gradual interval and the first "
              "Complex transition on both phantoms. The independent sensitivity inner-product check reproduced the "
              "exposure-weighted predicted totals. Event timestamps were sorted and verified against the appropriate pose intervals. "
              "Counts below are sums over the full VRP for each tested frame.", "",
              "| Phantom | Scenario | Integrated expected | Observed trues |",
              "|---|---|---:|---:|"]
    for r in validation:
        lines.append(f"| {NAMES[r['phantom']]} | {r['scenario']} | {r['integrated_expected_trues']:,.1f} | {r['observed_trues']:,} |")
    lines += ["", "## Reproducibility and outputs", "",
              "- Run `python -m simulation_environment.motion_validation` from the project root in the verified Docker environment.",
              "- [Scenario configuration and timing](config.json)",
              "- [Six-component traces and RMS displacement](figures/trajectory_comparison.png)",
              "- [Physical displacement, activity and FOV checks](physical_validation.csv)",
              "- [Temporal frame checks](temporal_validation.csv)",
              "- [Temporal sub-frame timing and counts](temporal_subframes.csv)", "",
              "The GIFs preserve a fixed 320 mm FOV and constant intensity maximum per phantom. Their timeline highlights "
              "moving intervals and displays the current pose. The playback target is 4× real time, with 10 ms GIF duration "
              "rounding, a 20 ms minimum delay, and a 0.6 s terminal hold. Export playback settings do not change the pose timing.", "",
              "Changes add CUDA support to the existing physical warp, exact keyframe splitting for integration, a "
              "shared-scale true-rate mode in the existing simulation module, and a single validation entry point. "
              "The restored primary trajectory magnitudes and timing retain their archived values. The standardized "
              "grid, Vision 600 scanner, and 300,000 true coincidence/s reference rate replace the legacy preview environment. "
              "The generated list-mode samples were used for readiness validation only. This stage covers motion simulation.", ""]
    (output/"motion_simulation_report.md").write_text("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=DEST,type=Path)
    run(parser.parse_args().output)
