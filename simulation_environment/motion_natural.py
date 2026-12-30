"""Render smoother retimed trajectories and the original six single-axis controls."""

from dataclasses import asdict
from itertools import product

from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np

from configuration import PROJECT, snapshot
from phantom import common_grid
from projection import build_standard_projector
from motion import KeyframedMotion, MotionKeyframe, motion_intervals, retime_motion_transitions, warp_volume
from .common import CASES, ENV, read_json, write_csv, write_json
from .motion_validation import MAIN, POSE_COLUMNS, load_trajectories, render_gif, spatial_metrics, support_statistics

OUTPUT=PROJECT/"simulation_environment"/"motion"/"natural"
PILOT=PROJECT/"experiments"/"exp00_detectability"/"config.json"
TRANSITIONS={"sudden":2.4,"complex":2.0}
PLAYBACK=4
MOVING_STEP=.08
COLORS=("#4477aa","#228833","#cc6677")


def pose_values(path,times):
    poses=[path(t) for t in times]
    values=np.array([(*p.translation_mm,*p.rotation_deg) for p in poses])
    return poses,values


def make_controls(template,center):
    pilot=read_json(PILOT)
    start,stop=next((a,b) for a,b,state in motion_intervals(template) if state=="smooth")
    duration=template.times_s[-1]
    controls={}
    for i,axis in enumerate(POSE_COLUMNS):
        key="pilot_translation_mm" if i<3 else "pilot_rotation_deg"
        for magnitude,sign in product(pilot[key],(-1,1)):
            values=np.zeros(6)
            values[i]=sign*magnitude
            trans,rot=tuple(values[:3]),tuple(values[3:])
            controls[axis,int(values[i])]=KeyframedMotion([
                MotionKeyframe(0),MotionKeyframe(start),MotionKeyframe(stop,trans,rot),
                MotionKeyframe(duration,trans,rot)],center_mm=center)
    return controls,(start,stop)


def controls_figure(controls,limits,times):
    fig,axes=plt.subplots(2,3,figsize=(12,6.6),sharex=True,layout="constrained")
    rows=[]
    for i,axis in enumerate(POSE_COLUMNS):
        panel=axes.flat[i]
        label="Translation" if i<3 else "Rotation"
        unit="mm" if i<3 else "°"
        panel.axvspan(*limits,color=".94")
        panel.axhline(0,color=".65",lw=.8)
        for magnitude in (2,5,10):
            for sign in (-1,1):
                path=controls[axis,magnitude*sign]
                _,values=pose_values(path,times)
                assert np.count_nonzero(np.delete(values,i,axis=1))==0
                y=values[:,i]
                np.testing.assert_allclose(y[-1],magnitude*sign,atol=1e-12)
                panel.plot(times,y,color=COLORS[(2,5,10).index(magnitude)],ls="-" if sign==1 else "--",
                           label=f"±{magnitude} {unit}" if sign==1 else None)
                for t,v in zip(times,y,strict=True):
                    rows.append({"axis":axis,"signed_target":magnitude*sign,"time_s":t,"value":v,"unit":unit})
        panel.set(title=f"{label} {'XYZ'[i%3]}",ylabel=unit,ylim=(-11,11),
                  xlim=(limits[0]-1.4,limits[1]+1.4))
        if i>=3: panel.set_xlabel("Simulation time (s)")
        if i in (0,3): panel.legend(fontsize=8,loc="upper left")
    fig.suptitle("Single-axis controls · original pilot amplitudes with a smooth 2.4 s transition\n"
                 "Solid = positive · dashed = negative · gray = transition")
    fig.savefig(OUTPUT/"six_axis_controls.png",dpi=170)
    plt.close(fig)
    write_csv(OUTPUT/"six_axis_controls.csv",rows)


def trajectory_figure(old,new,times):
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),sharex=True,layout="constrained")
    for i,axis in enumerate(axes.flat):
        for color,name in zip(COLORS,MAIN,strict=True):
            _,before=pose_values(old[name],times)
            _,after=pose_values(new[name],times)
            if name!="gradual":
                axis.plot(times,before[:,i],color=color,ls="--",alpha=.45,lw=1)
            axis.plot(times,after[:,i],color=color,label=name.capitalize(),lw=1.75)
        yunit="mm" if i<3 else "°"
        axis.set(title=f"{'Translation' if i<3 else 'Rotation'} {'XYZ'[i%3]}",ylabel=yunit)
        axis.axhline(0,color=".7",lw=.6)
        if i>=3: axis.set_xlabel("Simulation time (s)")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Six pose components · updated timing in solid lines, archived timing dashed")
    fig.savefig(OUTPUT/"six_axis_trajectories.png",dpi=170)
    plt.close(fig)


def run():
    OUTPUT.mkdir()
    for sub in ("animations","trajectories"):
        (OUTPUT/sub).mkdir()
    projector,_=build_standard_projector()
    xp,device=projector.xp,projector.device
    grid=common_grid()
    center=np.asarray(snapshot()["phantom"]["rotation_center_mm"])
    original,_,_=load_trajectories(center)
    updated={name:retime_motion_transitions(original[name],TRANSITIONS[name]) if name in TRANSITIONS
             else original[name] for name in MAIN}
    times=np.linspace(0,60,601)
    controls,limits=make_controls(updated["sudden"],center)
    controls_figure(controls,limits,times)
    trajectory_figure(original,updated,times)

    cases={}
    support={}
    for case in CASES:
        image=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
        np.testing.assert_allclose(image.affine,grid.affine,atol=1e-6)
        cases[case]=image.get_fdata(dtype=np.float32)
        support[case]=support_statistics(cases[case],grid)
    stats={}
    for name,path in updated.items():
        np.testing.assert_allclose([k.translation_mm for k in path.keyframes],
                                   [k.translation_mm for k in original[name].keyframes],atol=0,rtol=0)
        np.testing.assert_allclose([k.rotation_deg for k in path.keyframes],
                                   [k.rotation_deg for k in original[name].keyframes],atol=0,rtol=0)
        samples=np.unique(np.r_[times,path.times_s])
        poses,values=pose_values(path,samples)
        transforms=np.array([pose.matrix() for pose in poses])
        np.savez_compressed(OUTPUT/"trajectories"/f"{name}_transforms.npz",time_s=samples,
                            T_ref_to_scanner=transforms)
        records=[{"time_s":t,**dict(zip(POSE_COLUMNS,row,strict=True))} for t,row in zip(samples,values,strict=True)]
        write_csv(OUTPUT/"trajectories"/f"{name}.csv",records)
        stats[name]={"keyframes":[asdict(k) for k in path.keyframes],"cases":{}}
        for case in CASES:
            print(case,name,flush=True)
            ph=cases[case]
            unique=np.unique(np.round(transforms.reshape(-1,16),12),axis=0)
            metrics=[spatial_metrics(m.reshape(4,4),center,grid,support[case]) for m in unique]
            assert all(not z["fov_clipped"] for z in metrics)
            # Check native-grid activity on every retimed keyframe.
            source=xp.asarray(ph,device=device)
            volume_sum=float(source.sum(dtype=xp.float64))
            activity_change=max(abs(float(warp_volume(source,path(t),grid.spacing,grid.origin).sum(dtype=xp.float64))
                                    /volume_sum-1) for t in path.times_s)
            n,ms=render_gif(OUTPUT/"animations"/f"{case}_{name}.gif",name,case,path,ph,grid,xp,device,
                            playback=PLAYBACK,moving_step=MOVING_STEP)
            stats[name]["cases"][case]={"minimum_fov_margin_mm":min(z["fov_margin_mm"] for z in metrics),
                                       "peak_keyframe_activity_change_fraction":activity_change,
                                       "frames":n,"playback_ms":ms}
    write_json(OUTPUT/"config.json",{"source":"restored archive; transition timing variants",
                                     "transition_minimum_s":TRANSITIONS,"playback_speed":PLAYBACK,
                                     "moving_frame_step_s":MOVING_STEP,"scenarios":stats,
                                     "controls_source":str(PILOT.relative_to(PROJECT)),
                                     "controls_transition_s":list(limits),"controls_signed_amplitudes":[-10,-5,-2,2,5,10]})


if __name__=="__main__":
    run()
