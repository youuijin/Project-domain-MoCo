"""Create capture/mixing diagnostics, independent training additions and fresh native acquisitions."""
import argparse
from dataclasses import replace
from time import perf_counter

import cupy as cp
import numpy as np

from motion import KeyframedMotion, MotionKeyframe
from ..background_robustness_comparison_pilot.prepare import sampler,prompts,write_run
from ..direction_aware_geometric_motion_pilot.pooling import Project
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner,draw,integrate,make_path
from ..motion_information_preservation_pilot.project import warp
from ..scalable_direction_aware_motion_pilot.project import activity,geometry_files
from .common import ARMS,CONFIG,OUT,RATE,SCENES,labels,pose,relative,rms,save,save_arrays


def scaled_difference(ref,axis,family,distance,roi):
    v=np.asarray(axis[:3])
    w=np.asarray(axis[3:])
    if family=="translation":
        return pose(distance*v,np.zeros(3))
    if family=="rotation":
        v=np.zeros(3)
    q=ref@roi@ref.T
    lo,hi=0.,2.
    while rms(pose(hi*v,hi*.015*w),np.eye(4),q)<distance:
        hi*=2
    for _ in range(28):
        k=(lo+hi)/2
        if rms(pose(k*v,k*.015*w),np.eye(4),q)<distance:
            lo=k
        else:
            hi=k
    return pose(hi*v,hi*.015*w)


def measures(projector,images,base):
    result=[]
    for start in range(0,len(images),8):
        values,_=projector.run(images[start:start+8],base)
        result.extend(values["coarse"])
    return np.stack(result)


def capture(scanner,projector):
    _,_,roi=labels("complex")
    rng=np.random.default_rng(CONFIG["capture_seed"])
    directions=[]
    for axis in range(3):
        for sign in (-1,1):
            v=np.eye(3)[axis]*sign
            w=np.eye(3)[(axis+1)%3]*sign
            directions.append(np.r_[v,w])
    refs=np.stack([pose([-3.2,2.1,4.6],np.deg2rad([2.5,-1.3,3.])),
                   pose([3.8,-4.1,2.2],np.deg2rad([-1.9,2.7,-2.]))])
    cases=[]
    for i,ref in enumerate(refs):
        for kind in ("translation","rotation","combined"):
            for d in CONFIG["capture_magnitudes_mm"]:
                for j,axis in enumerate(directions):
                    step=scaled_difference(ref,axis,kind,d,roi)
                    cases.append((i,kind,d,j,step@ref))
    transforms=np.stack([*refs,*[r[-1] for r in cases]])
    rates=[]
    for start in range(0,len(transforms),8):
        rates.extend(measures(projector,[warp(scanner,scanner.image,t) for t in transforms[start:start+8]],scanner.base))
    save_arrays(OUT/"capture_rates.npz",references=refs,poses=transforms[len(refs):],rates=np.stack(rates),
                reference=[r[0] for r in cases],families=[r[1] for r in cases],
                magnitude=[r[2] for r in cases],direction=[r[3] for r in cases])


def integrated(scanner,image,plan):
    poses,weights=plan
    if all(x==poses[0] for x in poses):
        return scanner.warp(image,poses[0])
    return sum(scanner.warp(image,t)*w for t,w in zip(poses,weights,strict=True))


def mixing(scanner,projector):
    for scene in ("sudden","gradual","complex"):
        out=OUT/f"mixing_rates_{scene}.npz"
        if out.exists():
            continue
        path=make_path(scene,60.,scanner.grid.center)
        rates={}
        # 0.5 s bins are integrated symmetrically around the original 1 s midpoint.
        # Endpoints stay inside the original acquisition.
        for mode,width in (("integrated1",1.),("midpoint",0.),("integrated05",.5)):
            all_rates=[]
            cached={}
            for start in range(0,60,8):
                indices=range(start,min(start+8,60))
                images=[]
                keys=[]
                for i in indices:
                    center=i+.5
                    plan=integrate(path,[center-width/2,center+width/2],.1)[0] if width else ([path(center)],[1.])
                    poses=plan[0]
                    key=tuple(poses[0].matrix().ravel()) if all(p==poses[0] for p in poses) else (i,)
                    keys.append(key)
                    if key not in cached and key not in [item[0] for item in images]:
                        images.append((key,integrated(scanner,scanner.image,plan)))
                if images:
                    result=measures(projector,[item[1] for item in images],scanner.base)
                    cached.update(zip((item[0] for item in images),result,strict=True))
                all_rates.extend(cached[key] for key in keys)
            rates[mode]=np.stack(all_rates)
        save_arrays(out,**rates)
        print("Within-frame rates",scene,flush=True)


def extension(scanner,projector):
    rng=np.random.default_rng(CONFIG["training_extension_seed"])
    _,_,roi=labels("complex")
    table=[]
    transforms=[]
    for j in range(384):
        ref=pose(rng.uniform(-7,7,3),np.deg2rad(rng.uniform(-6,6,3)))
        vec=rng.normal(size=(2,3))
        vec/=np.linalg.norm(vec,axis=1,keepdims=True)
        family=("translation","rotation","combined")[j%3]
        d=rng.uniform(5.,18.)
        step=scaled_difference(ref,vec.ravel(),family,d,roi)
        transforms.extend((ref,step@ref))
        table.append((family,d))
    rates=[]
    for start in range(0,len(transforms),8):
        images=[warp(scanner,scanner.image,t) for t in transforms[start:start+8]]
        rates.extend(measures(projector,images,scanner.base))
    save_arrays(OUT/"development_extension.npz",rates=np.stack(rates),poses=np.stack(transforms),
                family=[x[0] for x in table],targets=[x[1] for x in table])


def fresh_path(scene,subject,center):
    rng=np.random.default_rng(CONFIG["confirmation_trajectory_seed"]+int(subject)*100+SCENES.index(scene))
    signs=rng.choice([-1.,1.],size=3)
    axis=rng.permutation(3)
    def p(t,x=(0.,0.,0.),y=(0.,0.,0.)):
        return MotionKeyframe(t,tuple(np.asarray(x)[axis]*signs),tuple(np.asarray(y)[axis]*signs))
    offset=rng.uniform(-1.4,1.4)
    if scene=="stationary":
        frames=[p(0,(2.1,-1.2,3.0),(1.4,-.9,.6)),p(60,(2.1,-1.2,3.0),(1.4,-.9,.6))]
    elif scene=="sudden":
        start=26.4+offset
        frames=[p(0,(-1.2,1.3,2.0),(1.,0.,-.7)),p(start,(-1.2,1.3,2.0),(1.,0.,-.7)),
                p(start+1.25,(10.8,3.3,-4.0),(-.8,4.6,3.3)),p(60,(10.8,3.3,-4.0),(-.8,4.6,3.3))]
    elif scene=="gradual":
        frames=[p(0,(1.3,-2.2,-1.),(.3,1.4,0.)),p(17+offset,(.5,-5.,2.),(1.,2.,2.0)),
                p(46+offset,(-9.,-5.8,6.1),(4.7,-1.,4.0)),p(60,(-11.,-2.8,8.1),(4.7,-2.,4.7))]
    else:
        frames=[p(0,(1.8,-1.,1.6),(.8,-1.,.5)),p(9+offset,(1.8,-1.,1.6),(.8,-1.,.5)),
                p(12+offset,(-3.,3.,2.2),(.8,-1.,.5)),p(22,(-3.,3.,2.2),(.8,-1.,.5)),
                p(24.1,(-3.,3.,2.2),(-5.,2.,2.)),p(33,(-3.,3.,2.2),(-5.,2.,2.)),
                p(38,(-2.2,-5.8,-1.2),(-1.,-3.6,5.1)),p(60,(-2.2,-5.8,-1.2),(-1.,-3.6,5.1))]
    initial=frames[0]
    rebased=[replace(frame,translation_mm=tuple(np.asarray(frame.translation_mm)-initial.translation_mm),
                    rotation_deg=tuple(np.asarray(frame.rotation_deg)-initial.rotation_deg)) for frame in frames]
    return KeyframedMotion(rebased,center_mm=tuple(center))


def fresh(scanner):
    storage=OUT/"observations"
    storage.mkdir(exist_ok=True)
    (OUT/"truth").mkdir(exist_ok=True)
    geometry=dict(np.load(OUT/"geometry_B0_coarse.npz"))
    background=sampler(scanner,20)
    for subject in CONFIG["confirmation_subjects"]:
        image=scanner.image if subject=="04" else activity(subject,scanner)[0]
        norm=scanner.mass(image)/scanner.base
        for scene_id,scene in enumerate(SCENES):
            path=fresh_path(scene,subject,scanner.grid.center)
            seeds=[s+int(subject)*100000+scene_id*100 for s in CONFIG["confirmation_seeds"]]
            file=lambda seed,arm:storage/f"native_{subject}_{scene}_{seed}_{arm}.npz"
            if all(file(seed,arm).exists() for seed in seeds for arm in ARMS):
                continue
            save_arrays(OUT/"truth"/f"{subject}_{scene}.npz",
                        midpoint=np.stack([path(i+.5).matrix() for i in range(60)]),
                        truth=np.stack([path((i+.5)/10).matrix() for i in range(600)]))
            rng=[np.random.default_rng(s) for s in seeds]
            true=[[],[]]
            # Draw independent count outcomes for both replicates in the same streaming projector pass.
            for plan in integrate(path,np.arange(61),.1):
                arrays,_=draw(scanner,integrated(scanner,image,plan),RATE/norm,rng,lambda:None)
                for target,frame in zip(true,arrays,strict=True):
                    target.append(frame)
            for seed,frames in zip(seeds,true,strict=True):
                write_run(file(seed,"true"),frames,geometry)
                gen=np.random.default_rng(seed+60071)
                write_run(file(seed,"combined"),[prompts(frame,background,(.1,.2),gen) for frame in frames],geometry)
            print("New trajectory native draws",subject,scene,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("capture","mixing","extension","fresh"))
    stage=p.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    cp.get_default_memory_pool().set_limit(size=7*2**30)
    clock=perf_counter()
    scanner=AcquisitionScanner("brainweb",dict(view_batch_size=8))
    reverse,geom=geometry_files(scanner)
    if not (OUT/"geometry_B0_coarse.npz").exists():
        from shutil import copy2
        from .common import P4
        copy2(P4/"checkpoints"/"inference"/"geometry_B0_coarse.npz",OUT/"geometry_B0_coarse.npz")
    if stage=="fresh":
        fresh(scanner)
    else:
        projector=Project(scanner,reverse,{"coarse":geom["coarse"]})
        {"capture":capture,"mixing":mixing,"extension":extension}[stage](scanner,projector)
    save(f"simulate_{stage}.json",dict(seconds=perf_counter()-clock))


if __name__=="__main__":
    main()
