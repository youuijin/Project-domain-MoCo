"""Paired non-TOF Vision 600 accuracy–efficiency pilot."""

import argparse
import csv
from copy import copy
from itertools import product
from pathlib import Path
import os
import subprocess
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np
from scipy.optimize import minimize

from configuration import PROJECT, snapshot
from motion import KeyframedMotion, MotionKeyframe, warp_volume
from phantom import Grid
from projection import make_lor_projector
from registration import gpu_prepare_registration, gpu_rigid_registration
from simulation_environment.common import CASES, ENV, read_json, write_csv, write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.analyze import errors, estimator, FEATURE_SCALE
from ..exp01_motion_modeling.run import Scanner, clock, f9, nll, rigid, sample, vector
from ..exp02_projection_compression.run import SparseObjective, construct_poses

HERE=Path(__file__).resolve().parent
EXP1=HERE.parent/"exp01_motion_modeling"
MOTION=PROJECT/"simulation_environment/motion/natural/config.json"
COUNTS=(30_000,300_000,1_500_000)
ITERS=(1,2,5,10,20)
SEED=2027010308
REFCOUNT=9_000_000
CONTROL=.002
PARAM=("tx","ty","tz","rx","ry","rz")


class Budget(Exception):
    pass


def optimize(fun,x,budget,bounds,method="lbfgs",poll=False):
    """Keep the best finite evaluated pose and separately track optimizer exit."""
    trace=[]
    start=perf_counter()
    lo,hi=-bounds,bounds
    x=np.clip(x,lo,hi)

    def objective(q):
        if len(trace)>=budget:
            raise Budget
        value=fun(q) if np.isfinite(q).all() else np.inf
        trace.append((perf_counter()-start,float(value),q.copy()))
        return value

    converged=False
    status="budget"
    try:
        first=objective(x)
        if not np.isfinite(first) and poll:
            for h in (.4,1.5,3.):
                for k in range(6):
                    for s in (-1,1):
                        objective(np.clip(x+np.eye(6)[k]*h*s,lo,hi))
                finite=[row for row in trace if np.isfinite(row[1])]
                if finite:
                    x=min(finite,key=lambda r:r[1])[2]
                    break
        if not any(np.isfinite(r[1]) for r in trace):
            status="no finite initial candidate"
        elif method=="pattern":
            best=min(trace,key=lambda r:r[1])
            step=.8
            while step>=.1:
                previous=best
                for k in range(6):
                    for s in (-1,1):
                        objective(np.clip(previous[2]+np.eye(6)[k]*step*s,lo,hi))
                best=min(trace,key=lambda r:r[1])
                if previous[1]-best[1]<1e-9:
                    step/=2
            converged=True
            status="step tolerance"
        else:
            solver="L-BFGS-B" if method=="lbfgs" else "Powell"
            options=({"eps":.05,"ftol":1e-10,"gtol":2e-6,"maxls":7}
                     if method=="lbfgs" else {"xtol":.06,"ftol":1e-6})
            with np.errstate(invalid="ignore"):
                result=minimize(objective,x,method=solver,bounds=[(lo,hi)]*6,options=options)
            converged=bool(result.success)
            status=str(result.message)
    except Budget:
        status="evaluation budget"
    finite=[row for row in trace if np.isfinite(row[1])]
    return {"x":min(finite,key=lambda r:r[1])[2] if finite else np.full(6,np.nan),
            "trace":trace,"finite":bool(finite),"converged":converged,"status":status}


class ProjectedFrames:
    """Sparse numerators and full per-subset sensitivities on an unchanged FOV."""

    def __init__(self,scanner):
        self.s=scanner
        self.grids={2:scanner.grid}
        self.sensitivity={(2,1):[scanner.sens]}
        self.setup=[]
        for spacing in (3,4,6):
            shape=np.ceil(scanner.grid.fov/spacing).astype(int)
            real=scanner.grid.fov/shape
            affine=np.diag(np.r_[real,1.])
            affine[:3,3]=scanner.grid.center-(shape-1)*real/2
            self.grids[spacing]=Grid(tuple(shape),affine)

    def operator(self,spacing,e):
        g=self.grids[spacing]
        return make_lor_projector(*e,g.shape,g.spacing,cp.asarray(g.origin,dtype=cp.float32))

    def sensitivities(self,spacing,subsets):
        key=(spacing,subsets)
        if key in self.sensitivity:
            return self.sensitivity[key]
        start=clock()
        p=self.s.p
        output=[]
        full=None
        for subset in range(subsets):
            limited=copy(p)
            if spacing!=2:
                grid=self.grids[spacing]
                limited=type(p)(p.xp,p.device,self.scanner_config,grid.shape,grid.spacing,grid.origin)
            limited.view_batch_size=8
            limited.views=p.views[subset::subsets]
            output.append(limited.adjoint())
        if spacing==2 and subsets>1:
            full=cp.sum(cp.stack(output),axis=0)
            error=float(cp.abs(full-self.s.sens).sum(dtype=cp.float64)/self.s.sens.sum(dtype=cp.float64))
            assert error<2e-5
        self.setup.append({"kind":"sensitivity","spacing":spacing,"subsets":subsets,
                           "seconds":clock()-start,"memory_bytes":sum(x.nbytes for x in output)})
        self.sensitivity[key]=output
        return output

    def reconstruct(self,obs,spacing,subsets,checkpoints,background):
        sens=self.sensitivities(spacing,subsets)
        prep=clock()
        indices=obs["idx"]
        views=indices//(self.s.nr*self.s.np)
        counts=obs["y"].astype(cp.float32)
        ops=[]
        for subset in range(subsets):
            select=(views%subsets)==subset
            if np.any(select):
                e=self.s.endpoints(indices[select])
                ops.append((self.operator(spacing,e),counts[select]))
            else:
                ops.append((None,None))
        support=cp.any(cp.stack([s>0 for s in sens]),axis=0)
        image=support.astype(cp.float32)
        den=[cp.where(s>0,s,1) for s in sens]
        setup=clock()-prep
        start=clock()
        result={}
        for k in range(1,max(checkpoints)+1):
            for j,(op,y) in enumerate(ops):
                if op is None:
                    image=cp.where(sens[j]>0,0,image)
                    continue
                expected=op(image)+background
                numerator=op.adjoint(y/cp.maximum(expected,np.finfo(np.float32).tiny))
                image*=cp.where(sens[j]>0,numerator/den[j],1)
            if k in checkpoints:
                result[k]=(image.copy(),clock()-start,setup)
        return result

    def backproject(self,obs,background):
        t=clock()
        operator=self.s.op(self.s.endpoints(obs["idx"]))
        y=obs["y"].astype(cp.float32)
        prep=clock()-t
        t=clock()
        raw=operator.adjoint(y)
        # Uniform known background contributes b * P^T 1 in expectation.
        background_adjusted=cp.maximum(raw-background*self.s.sens,0)
        image=cp.where(self.s.sens>0,background_adjusted/cp.where(self.s.sens>0,self.s.sens,1),0)
        return image,clock()-t,prep

    def oracle_backprojection(self,cached):
        t=clock()
        out=cp.zeros(self.s.grid.shape,dtype=cp.float32)
        p=self.s.p
        for views in p.batches():
            op,v,r=p.batch_operator(views)
            y=cp.asarray(cached[views])[v,r].ravel()
            out+=op.adjoint(y)
        result=cp.where(self.s.sens>0,out/cp.where(self.s.sens>0,self.s.sens,1),0)
        return result,clock()-t


def dense_objective(scanner,image,center,base,obs):
    scale=obs["target"]*(1-obs["bg"])/base
    offset=obs["target"]*obs["bg"]/scanner.nvalid
    indices=obs["idx"]
    flat=scanner.nr*scanner.np
    batches=default_batches(scanner,indices,flat)

    def objective(x):
        warped=scanner.warp(image,rigid(x,center))
        output=cp.empty(len(indices),dtype=cp.float32)
        raw,_,_=scanner.full(warped,dense_datasets=(output,),block_groups=batches)
        return nll(raw[0]*scale+offset*scanner.nvalid,output*scale+offset,obs["y"])[0]/obs["target"]
    return objective


def default_batches(scanner,indices,flat):
    blocks={}
    for start in range(0,scanner.nv,scanner.p.view_batch_size):
        a,b=np.searchsorted(indices,[start*flat,(start+scanner.p.view_batch_size)*flat])
        blocks[start]=[(0,slice(a,b),indices[a:b]-start*flat)]
    return blocks


def make_reference(scanner,reconstruction,case,image,raw,sampler,stored,background,rng):
    base=raw[0]
    oracle_shard=EXP1/"shards"/case
    fit_oracle=read_json(oracle_shard/"calibration.json")
    with (oracle_shard/"runtime_memory.csv").open() as stream:
        prior=[r for r in csv.DictReader(stream) if r["section"]=="C H0 covariance precompute"
               or (r["section"]=="C finite difference" and abs(float(r["pose"].split("_")[-1]))==.5)]
    oracle_feature_cost=sum(float(r["total_s"]) for r in prior)
    t=clock()
    idx,y=sample(scanner,sampler,REFCOUNT*(1-background),rng,REFCOUNT*background)
    sim=clock()-t
    ref={"idx":idx,"y":y}
    b=REFCOUNT*background/scanner.nvalid
    boot=reconstruction.reconstruct(ref,2,1,(20,),b)
    im,ts,prep=boot[20]
    ref_mass=scanner.mass(im)
    ref_bp,bpt,bprep=reconstruction.backproject(ref,b)
    oracle_bp,oracle_bpt=reconstruction.oracle_backprojection(stored)
    raw_ref,_,time=scanner.full(im)
    np.testing.assert_allclose(raw_ref[0],ref_mass,rtol=4e-5)
    assert abs((ref_mass+REFCOUNT*background)/int(y.sum())-1)<.003
    jac=[]
    t=clock()
    for delta in np.eye(6)*.5:
        values=[]
        for sign in (-1,1):
            m,_,_=scanner.full(scanner.warp(im,rigid(delta*sign,snapshot()["phantom"]["rotation_center_mm"])))
            values.append(f9(m))
        jac.append(values[1]-values[0])
    jacobian_cost=clock()-t
    # Independent resampling calibration from the reconstructed reference model.
    _,cdf,cdf_s=scanner.full(im,distribution=True)
    fit={"jacobian":np.stack(jac,axis=1).tolist(),"h0_scaled_covariance":{}}
    t=clock()
    for count in COUNTS:
        stats=[]
        for _ in range(32):
            a,n=sample(scanner,cdf,count*(1-background),rng,count*background)
            stats.append(scanner.feature_sample(a,n))
        cov=np.cov((np.asarray(stats)/FEATURE_SCALE).T)
        fit["h0_scaled_covariance"][str(count)]={"noise_free":cov.tolist(),"independent_noisy":(2*cov).tolist()}
    feature_setup=jacobian_cost+(clock()-t)+cdf_s+time
    del cdf
    cp.get_default_memory_pool().free_all_blocks()
    refs={
        "R0":{"image":image,"bproj":oracle_bp,"feature":f9(raw),"fit":fit_oracle,"alpha_base":base,
              "common_s":0.,"feature_setup_s":oracle_feature_cost,"bp_setup_s":oracle_bpt},
        "R1":{"image":im,"bproj":ref_bp,"feature":f9(raw_ref),"fit":fit,
              "alpha_base":REFCOUNT*(1-background),"common_s":ts+prep,
              "feature_setup_s":feature_setup,"bp_setup_s":bpt+bprep},
    }
    metadata={"reference_observed":int(y.sum()),"reference_expected":REFCOUNT,"background_fraction":background,
              "sensitivity_mass":ref_mass,"sum_lambda":ref_mass+REFCOUNT*background,
              "measurement_scale_per_nominal_true":ref_mass/(REFCOUNT*(1-background)),
              "reference_simulation_s":sim,"reference_reconstruction_s":ts+prep,"reference_jacobian_s":jacobian_cost,
              "reference_feature_precomputation_s":feature_setup,"reference_bp_s":bpt+bprep,"oracle_bp_s":oracle_bpt,
              "reused_oracle_feature_precomputation_s":oracle_feature_cost}
    return refs,metadata


def pose_table(center,points):
    poses=construct_poses(center,points)
    named=[("stationary","stationary",np.zeros(6))]
    for key,axis in (("tx",0),("tz",2),("rx",3),("rz",5)):
        v=np.zeros(6)
        v[axis]=5
        named.append((key+"_plus5","translation" if axis<3 else "rotation",v))
    named.extend((n,g,v) for n,g,v in poses if g=="independent_combined")
    assert len(named)==8
    # Archived trajectory endpoints are used as a separate small development stress case.
    return named


def trajectory_appendix(center):
    configs=read_json(MOTION)["scenarios"]
    choices={"sudden":40.11241774801468,"gradual":30.,"complex":9.681479392607638}
    return [(name,"trajectory",vector(KeyframedMotion(
                [MotionKeyframe(**frame) for frame in configs[name]["keyframes"]],center_mm=center)(time)))
            for name,time in choices.items()]


def make_observation(scanner,sampler,expect,count,bg,rng):
    started=clock()
    seed=int(rng.integers(0,2**32))
    idx,y=sample(scanner,sampler,count*(1-bg)*expect,np.random.default_rng(seed),count*bg)
    return {"idx":idx,"y":y,"target":count,"bg":bg,"observed":int(y.sum()),
            "seed":seed,"simulation_s":clock()-started}


def grid_match(image,source,target):
    matrix=np.linalg.solve(source.affine,target.affine)
    from cupyx.scipy.ndimage import affine_transform
    return affine_transform(image,cp.asarray(matrix),output_shape=target.shape,order=1,mode="constant",cval=0.)


def reg_result(ref,moving,grid,center,settings,prepared=None):
    return gpu_rigid_registration(ref,moving,grid.spacing,grid.origin,center,
                                  lambda f,x,n,b: optimize(f,x,n,b,settings["reg_method"]),
                                  metric=settings["metric"],initialization=settings["reg_init"],
                                  levels=(2,1),budgets=(settings["coarse_budget"],settings["fine_budget"]),prepared=prepared)


def choose(settings):
    return {"reg_method":"lbfgs","metric":"ncc","reg_init":"centroid","coarse_budget":43,
            "fine_budget":57,"projection_optimizer":"lbfgs","projection_budget":100,
            "subsets":4,"osem_iterations":2,"lowres_iterations":5,"dense_budget":22,**settings}


def residuals(outcome,gt,points):
    if not outcome["finite"]:
        return {**{k:np.nan for k in ("translation_error_mm","rotation_geodesic_deg","tre_mm")},
                **{f"error_{k}":np.nan for k in PARAM}}
    return errors(gt,outcome["x"],points)


def degree_forward_trace(outcome,gt,points,case,pose,count,ref,method):
    return [{"phantom":case,"pose":pose,"target":count,"reference":ref,"method":method,"evaluation":i,
             "elapsed_s":t,"objective":f,"evaluation_tre_mm":errors(gt,x,points)["tre_mm"] if np.isfinite(f) else np.nan,
             "termination":outcome["status"]}
            for i,(t,f,x) in enumerate(outcome["trace"])]


def development(scanner,reconstruction,case,image,raw,sampler,base,stored,points,out):
    rng=np.random.default_rng(SEED+500)
    center=reconstruction.s.grid.center
    refs,meta=make_reference(scanner,reconstruction,case,image,raw,sampler,stored,CONTROL,rng)
    ref=refs["R1"]
    image_grid=scanner.grid
    rows=[]
    # These mixed-axis poses are disjoint from the requested test cases.
    candidates=(((1.7,-2.3,2.6,1.4,-2.7,1.8),30_000),((-2.1,1.8,-3.1,2.7,1.3,-2.2),300_000))
    best_choices={}
    for index,(pose,counts) in enumerate(candidates):
        gt=np.asarray(pose)
        shape=rigid(gt,center)
        passed,dist,_=scanner.full(scanner.warp(image,shape),distribution=True)
        obs=make_observation(scanner,dist,passed[0]/base,counts,CONTROL,rng)
        del dist
        bg=counts*CONTROL/scanner.nvalid
        mlem=reconstruction.reconstruct(obs,2,1,ITERS,bg)
        for metric,init in product(("ncc","mi"),("identity","centroid")):
            settings=choose({"metric":metric,"reg_init":init})
            for k in (2,5,10):
                t=clock()
                result=reg_result(ref["image"],mlem[k][0],image_grid,center,settings)
                rows.append({"stage":"registration","sample":index,"count":counts,"method":metric,"init":init,
                             "iterations":k,"subsets":1,"spacing":2,"tre_mm":residuals(result,gt,points)["tre_mm"],
                             "seconds":clock()-t,"success":result["converged"],"status":result["status"]})
        for subs in (2,4):
            stack=reconstruction.reconstruct(obs,2,subs,(1,2,5),bg)
            for step in (1,2,5):
                t=clock()
                result=reg_result(ref["image"],stack[step][0],image_grid,center,choose({}))
                rows.append({"stage":"osem","sample":index,"count":counts,"method":"ncc","init":"centroid",
                             "iterations":step,"subsets":subs,"spacing":2,"tre_mm":residuals(result,gt,points)["tre_mm"],
                             "seconds":clock()-t+stack[step][1],"success":result["converged"],"status":result["status"]})
        for nominal in (3,4,6):
            source=reconstruction.grids[nominal]
            reference=grid_match(ref["image"],image_grid,source)
            stack=reconstruction.reconstruct(obs,nominal,1,(2,5,10),bg)
            for step,(im,secs,_) in stack.items():
                t=clock()
                result=reg_result(reference,im,source,center,choose({}))
                rows.append({"stage":"lowres","sample":index,"count":counts,"method":"ncc","init":"centroid",
                             "iterations":step,"subsets":1,"spacing":nominal,"tre_mm":residuals(result,gt,points)["tre_mm"],
                             "seconds":clock()-t+secs,"success":result["converged"],"status":result["status"]})
        bp,t,_=reconstruction.backproject(obs,bg)
        for sigma in (0.,2.,4.):
            from cupyx.scipy.ndimage import gaussian_filter
            began=clock()
            pair=[gaussian_filter(im,sigma/image_grid.spacing) if sigma else im for im in (ref["bproj"],bp)]
            result=reg_result(*pair,image_grid,center,choose({}))
            rows.append({"stage":"bp","sample":index,"count":counts,"method":"ncc","init":"centroid",
                         "iterations":sigma,"subsets":1,"spacing":2,"tre_mm":residuals(result,gt,points)["tre_mm"],
                         "seconds":clock()-began+t,"success":result["converged"],"status":result["status"]})
        for method in ("lbfgs","powell","pattern"):
            fun=SparseObjective(scanner,ref["image"],center,ref["alpha_base"],obs)
            for init,x in (("identity",np.zeros(6)),):
                t=clock()
                result=optimize(fun,x,100,18,method,poll=True)
                rows.append({"stage":"projection","sample":index,"count":counts,"method":method,"init":init,
                             "iterations":0,"subsets":1,"spacing":2,"tre_mm":residuals(result,gt,points)["tre_mm"],
                             "seconds":clock()-t,"success":result["converged"],"status":result["status"]})
        print("Development case",index,"complete",flush=True)
    def ranked(stage,keys):
        groups={}
        for row in rows:
            if row["stage"]==stage:
                key=tuple(row[k] for k in keys)
                groups.setdefault(key,[]).append(row)
        def metric(group):
            d=[float(r["tre_mm"]) for r in group]
            return (np.mean([x if np.isfinite(x) else 50 for x in d]),np.mean([r["seconds"] for r in group]))
        return min(groups,key=lambda key:metric(groups[key]))
    metric,reg_init=ranked("registration",("method","init"))
    it,sub=ranked("osem",("iterations","subsets"))
    low,=ranked("lowres",("iterations",))
    bp,=ranked("bp",("iterations",))
    proj,=ranked("projection",("method",))
    settings=choose({"metric":metric,"reg_init":reg_init,"osem_iterations":int(it),"subsets":int(sub),
                     "lowres_iterations":int(low),"bp_prefilter_mm":float(bp),"projection_optimizer":proj})
    write_csv(out/"development.csv",rows)
    write_json(out/"settings.json",settings)
    write_json(out/"development_reference.json",meta)
    write_csv(out/"development_sensitivity_setup.csv",reconstruction.setup)


def add_record(rows,case,name,family,gt,points,obs,ref,method,variant,result,
               *,prep=0.,recon=0.,reg=0.,feature=0.,init=0.,optimization=0.,fw=0,bw=0,
               transfer=0.,evaluations=0,method_setup=0.,common_setup=0.,reference_setup=0.):
    trace=result["trace"]
    if trace and not result["finite"]:
        assert not np.any([np.isfinite(r[1]) for r in trace])
    memory=cp.get_default_memory_pool()
    rows.append({"phantom":case,"pose":name,"family":family,"target":obs["target"],"background_fraction":obs["bg"],
                 "repeat":obs["repeat"],"seed":obs["seed"],"observed":obs["observed"],"reference":ref,
                 "method":method,"configuration":variant,"finite":result["finite"],"converged":result["converged"],
                 "status":result["status"],"preprocess_s":prep,"reconstruction_s":recon,
                 "registration_s":reg,"feature_s":feature,"initialization_s":init,"optimization_s":optimization,
                 "transfer_s":transfer,"end_to_end_s":prep+recon+reg+feature+init+optimization+transfer,
                 "reference_common_s":reference_setup,"scanner_setup_s":common_setup,"method_setup_s":method_setup,
                 "forward_projection_calls":fw,"backprojection_calls":bw,"objective_evaluations":evaluations or len(trace),
                 "nonfinite_objective_evaluations":sum(not np.isfinite(v[1]) for v in trace),
                 "pool_reserved_checkpoint_bytes":memory.total_bytes(),"pool_active_checkpoint_bytes":memory.used_bytes(),
                 "simulation_s":obs["simulation_s"],**{f"gt_{k}":x for k,x in zip(PARAM,gt,strict=True)},
                 **{f"est_{k}":x for k,x in zip(PARAM,result["x"],strict=True)},**residuals(result,gt,points)})


def prepare_registration_refs(refs,reconstruction,settings):
    from cupyx.scipy.ndimage import gaussian_filter

    full=reconstruction.s.grid
    for ref in refs.values():
        cache={}
        for slot in (2,3,4,6,"bp"):
            started=clock()
            if slot=="bp":
                target=full
                sigma=settings["bp_prefilter_mm"]
                image=gaussian_filter(ref["bproj"],sigma/full.spacing) if sigma else ref["bproj"]
            else:
                target=reconstruction.grids[slot]
                image=ref["image"] if slot==2 else grid_match(ref["image"],full,target)
            prepared=gpu_prepare_registration(image,target.spacing,target.origin,metric=settings["metric"])
            cache[slot]=(image,prepared,clock()-started)
        ref["registration_cache"]=cache


def trial(scanner,reconstruction,refs,case,points,name,family,gt,obs,settings,output,preview=False,dense=False,common_s=0.):
    from cupyx.scipy.ndimage import gaussian_filter
    center=scanner.grid.center
    grid=scanner.grid
    b=obs["target"]*obs["bg"]/scanner.nvalid
    rows, recon_stats, traces=[],[],[]
    mlem=reconstruction.reconstruct(obs,2,1,ITERS,b)
    subset=reconstruction.reconstruct(obs,2,settings["subsets"],(settings["osem_iterations"],),b)
    lowres={k:reconstruction.reconstruct(obs,k,1,(settings["lowres_iterations"],),b) for k in (3,4,6)}
    bp=reconstruction.backproject(obs,b)
    images=[("B1_MLEM",f"i{k}",2,k,1,*mlem[k]) for k in ITERS]
    images.extend([("B2_OSEM",f"s{settings['subsets']}_i{k}",2,k,settings["subsets"],*tr)
                   for k,tr in subset.items()])
    images.extend([("B3_LowRes",f"{s}mm_i{k}",s,k,1,*tr)
                   for s,stack in lowres.items() for k,tr in stack.items()])
    images.append(("B4_Backprojection","normalized",2,0,1,*bp))
    previous={}
    for ref_name,ref in refs.items():
        fit=ref["fit"]
        # The feature covariance is interpolated by Poisson 1/N scaling using the nearest calibrated count.
        key=min(COUNTS,key=lambda count:abs(np.log(obs["target"]/count)))
        tic=clock()
        delta=(scanner.feature_sample(obs["idx"],obs["y"])-ref["feature"])/FEATURE_SCALE
        ftime=clock()-tic
        tic=clock()
        w=estimator(fit,key,"noise_free")
        estimates={k:w[k]@delta for k in ("cod","regularized_ls")}
        itime=clock()-tic
        add=lambda *a,**k: add_record(rows,case,name,family,gt,points,obs,ref_name,*a,**k,
                                        common_setup=common_s,reference_setup=ref["common_s"])
        add("B5_Feature","regularized_ls",{"x":estimates["regularized_ls"],"finite":True,
            "converged":True,"status":"closed form","trace":[]},feature=ftime,init=itime,
            method_setup=ref["feature_setup_s"])
        for method,config,spacing,iteration,ss,moving,secs,prep in images:
            tic=clock()
            local_grid=reconstruction.grids[spacing]
            cached_key="bp" if method=="B4_Backprojection" else spacing
            reference,prepared,prep_static=ref["registration_cache"][cached_key]
            if method=="B4_Backprojection" and settings["bp_prefilter_mm"]:
                moving=gaussian_filter(moving,settings["bp_prefilter_mm"]/grid.spacing)
            prep_ref=clock()-tic
            tic=clock()
            result=reg_result(reference,moving,local_grid,center,settings,prepared=prepared)
            reg=clock()-tic
            ids=(obs["idx"]//(scanner.nr*scanner.np))%ss
            active=len(np.unique(ids))
            fw,bw=(0,1) if not iteration else (iteration*active,iteration*active)
            method_setup=prep_static+sum(r["seconds"] for r in reconstruction.setup if r["spacing"]==spacing and r["subsets"]==ss)
            if method=="B4_Backprojection":
                method_setup+=ref["bp_setup_s"]
            add(method,config,result,prep=prep+prep_ref,recon=secs,reg=reg,fw=fw,bw=bw,method_setup=method_setup)
            if ref_name=="R1" and preview:
                if (method=="B1_MLEM" and iteration==5) or method=="B2_OSEM" or (method=="B3_LowRes" and spacing==4) or method=="B4_Backprojection":
                    v=moving if spacing==2 else grid_match(moving,local_grid,grid)
                    previous[method]=cp.asnumpy(v)
                if method=="B1_MLEM" and iteration==5:
                    from motion import warp_volume_transform
                    T=np.linalg.inv(rigid(result["x"],center).matrix())
                    previous["registered"]=cp.asnumpy(warp_volume_transform(moving,T,grid.spacing,grid.origin))
                    previous["reference"]=cp.asnumpy(reference)
            if ref_name=="R1":
                recon_stats.append({"phantom":case,"pose":name,"target":obs["target"],"background_fraction":obs["bg"],
                                    "repeat":obs["repeat"],"method":method,"configuration":config,
                                    "iterations":iteration,"subsets":ss,"nominal_spacing_mm":spacing,
                                    "actual_spacing_mm":float(local_grid.spacing[0]),"preprocessing_s":prep,
                                    "reconstruction_s":secs,"forward_calls":fw,"back_calls":bw})
        for initial,x in (("identity",np.zeros(6)),("cod",estimates["cod"]),("jacobian",estimates["regularized_ls"])):
            tic=clock()
            fun=SparseObjective(scanner,ref["image"],center,ref["alpha_base"],obs)
            prep=clock()-tic
            tic=clock()
            result=optimize(fun,x,settings["projection_budget"],18,settings["projection_optimizer"],poll=True)
            secs=clock()-tic
            method="B7_Sparse" if initial=="identity" else "B8_FeatureSparse"
            add(method,initial,result,prep=prep,optimization=secs,feature=ftime if initial!="identity" else 0,
                init=itime if initial!="identity" else 0,fw=len(result["trace"]),
                method_setup=ref["feature_setup_s"] if initial!="identity" else 0)
            if preview:
                traces.extend(degree_forward_trace(result,gt,points,case,name,obs["target"],ref_name,method+"_"+initial))
        if dense:
            for method,creator in (("B6_Dense",dense_objective),("B7_MatchedDenseBudget",SparseObjective)):
                tic=clock()
                fun=creator(scanner,ref["image"],center,ref["alpha_base"],obs)
                prep=clock()-tic
                tic=clock()
                result=optimize(fun,np.zeros(6),settings["dense_budget"],18,
                                settings["projection_optimizer"],poll=True)
                secs=clock()-tic
                add(method,"identity_same_budget",result,prep=prep,optimization=secs,fw=len(result["trace"]))
                traces.extend(degree_forward_trace(result,gt,points,case,name,obs["target"],ref_name,method))
    append_rows(output/"motion_estimation.csv",rows)
    append_rows(output/"reconstruction_statistics.csv",recon_stats)
    if traces:
        append_rows(output/"convergence.csv",traces)
    if preview:
        previous["truth"]=cp.asnumpy(scanner.warp(refs["R0"]["image"],rigid(gt,center)))
        np.savez_compressed(output/f"preview_{obs['target']}.npz",**previous)
    return rows


def run(case,stage,out):
    env=snapshot()
    assert read_json(ENV/"reports/environment_validation.json")["configuration"]==env
    out.mkdir(exist_ok=False,parents=True)
    tic=clock()
    scanner=Scanner()
    reconstruction=ProjectedFrames(scanner)
    from projection import configured_scanner
    reconstruction.scanner_config=configured_scanner()
    source=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
    np.testing.assert_allclose(source.affine,scanner.grid.affine,atol=1e-6)
    native=source.get_fdata(dtype=np.float32)
    image=cp.asarray(native,order="C")
    points=np.load(EXP1/"shards"/case/"tre_points.npy")
    stored=np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
    init_s=clock()-tic
    t=clock()
    raw,sampler,_=scanner.full(cached=stored,distribution=True)
    sample_setup=clock()-t
    base=raw[0]
    tic=clock()
    warm=scanner.warp(image,rigid(np.zeros(6),scanner.grid.center))
    _=scanner.mass(warm)
    warm_s=clock()-tic
    status=subprocess.run(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"],
                          capture_output=True,text=True,check=False)
    write_json(out/"environment.json",{"case":case,"gpu":cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                                     "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
                                     "gpu_snapshot_index_utilization_pct_used_total_mib":status.stdout.splitlines(),
                                     "backend":"CuPy CUDA","dtype":"float32 volume; float64 count totals",
                                     "em_state_in_preprocessing_timing":True,
                                     "scanner_setup_s":init_s,"simulation_cache_setup_s":sample_setup,
                                     "warmup_s":warm_s,"thread_limit":2})
    if stage=="development":
        development(scanner,reconstruction,case,image,raw,sampler,base,stored,points,out)
        write_json(out/"complete.json",{"stage":stage,"case":case,"status":"PASS"})
        return
    settings=read_json(HERE/"development"/"settings.json")
    rng=np.random.default_rng(SEED+CASES.index(case)*31+(5000 if stage=="smoke" else 0))
    definitions=pose_table(scanner.grid.center,points)
    if stage=="smoke":
        definitions=[(n,k,v) for n,k,v in definitions if n in ("tz_plus5","rx_plus5","combined_1")]
    else:
        definitions.extend(trajectory_appendix(scanner.grid.center))
    for fraction in ((CONTROL,) if stage=="smoke" else (0.,CONTROL)):
        refs,metadata=make_reference(scanner,reconstruction,case,image,raw,sampler,stored,fraction,rng)
        prepare_registration_refs(refs,reconstruction,settings)
        write_json(out/f"reference_{fraction:g}.json",metadata)
        scanner_cache=init_s+warm_s
        for name,family,gt in definitions:
            if stage=="pilot" and fraction and name not in ("tz_plus5","rx_plus5","combined_1"):
                continue
            print(case,stage,fraction,name,flush=True)
            if name=="stationary":
                sample_dist=sampler
                mass=base
            else:
                p,sample_dist,_=scanner.full(scanner.warp(image,rigid(gt,scanner.grid.center)),distribution=True)
                mass=p[0]
            for count in ((300_000,) if stage=="smoke" or family=="trajectory" else COUNTS):
                for repeat in range(1 if stage=="smoke" or family=="trajectory" else 5):
                    obs=make_observation(scanner,sample_dist,mass/base,count,fraction,rng)
                    obs["repeat"]=repeat
                    visual=(name=="combined_1" and repeat==0 and (fraction==0 or stage=="smoke"))
                    dense=(stage=="smoke" or (name=="combined_1" and count==300_000 and repeat==0 and fraction==CONTROL))
                    rows=trial(scanner,reconstruction,refs,case,points,name,family,gt,obs,settings,out,
                               preview=visual,dense=dense,common_s=scanner_cache)
                    if stage=="smoke":
                        assert {r["method"].split("_")[0] for r in rows}=={f"B{k}" for k in range(1,9)}
            if name!="stationary":
                del sample_dist
            cp.get_default_memory_pool().free_all_blocks()
        del refs
    write_csv(out/"sensitivity_setup.csv",reconstruction.setup)
    write_json(out/"complete.json",{"stage":stage,"case":case,"status":"PASS"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom",choices=CASES,required=True)
    parser.add_argument("--stage",choices=("development","smoke","pilot"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.phantom,args.stage,args.output)
