"""Staged Exp. 4 pilot on the existing Vision 600 geometry."""
import argparse
import csv
import os
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import cupy as cp
import nibabel as nib
import numpy as np

from configuration import snapshot
from projection import configured_scanner, make_lor_projector
from simulation_environment.common import CASES, ENV, read_json, write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.analyze import FEATURE_SCALE, estimator
from ..exp01_motion_modeling.run import Scanner, clock, rigid, sample
from ..exp03_conventional_comparison import run as exp3
from .gradient import AdjointObjective, fit, pull_transform

HERE = Path(__file__).resolve().parent
COUNTS = exp3.COUNTS
BUDGETS = (7,14,21,35,50,75,100,200)
DEADLINES = (.010,.030,.060,.100,.200)
METHODS = ("numerical","image_fd","analytic")
RULES = {"relative":2e-6,"update":.08,"gradient":3e-5,"patience":2}
SEED = 2027010404


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def metric(x, truth, points):
    return exp3.residuals({"x":x,"finite":bool(np.isfinite(x).all())},truth,points)


def identities(obs):
    return {k:obs[k] for k in ("phantom","pose","family","target","bg","repeat","seed","observed","split","reference")}


class Case:
    def __init__(self, case):
        start=clock()
        self.case=case
        self.scanner=Scanner()
        self.recon=exp3.ProjectedFrames(self.scanner)
        self.recon.scanner_config=configured_scanner()
        self.image=cp.asarray(nib.load(ENV/"phantoms"/case/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
        self.points=np.load(exp3.EXP1/"shards"/case/"tre_points.npy")
        self.center=self.scanner.grid.center
        self.stored=np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
        self.scanner.warp(self.image,rigid(np.zeros(6),self.center))
        self.setup=clock()-start
        self.raw,self.still,_=self.scanner.full(cached=self.stored,distribution=True)
        self.base=self.raw[0]
        self.previous={}
        for r in rows(exp3.HERE/"results"/"shards"/case/"motion_estimation.csv"):
            self.previous[r["pose"],int(r["target"]),float(r["background_fraction"]),int(r["repeat"])]=r
        self.poses={n:(family,p) for n,family,p in exp3.pose_table(self.center,self.points)+exp3.trajectory_appendix(self.center)}
        # Development poses are separate from every Exp. 3 evaluation pose.
        self.poses.update({
            "dev_translation":("translation",np.array([2.3,-2.,3.8,0,0,0])),
            "dev_rotation":("rotation",np.array([0,0,0,-3.2,2.4,1.7])),
            "dev_combined":("independent_combined",np.array([2.2,-2.4,3.,2.3,-2.7,2.])),
        })

    def refs(self,bg):
        rng=np.random.default_rng(exp3.SEED+CASES.index(self.case)*31)
        if bg:
            exp3.make_reference(self.scanner,self.recon,self.case,self.image,self.raw,self.still,self.stored,0.,rng)
            # Exp. 3 drew one seed for each of the 120 static + 3 trajectory observations.
            rng.integers(0,2**32,size=123)
        refs,meta=exp3.make_reference(self.scanner,self.recon,self.case,self.image,self.raw,self.still,self.stored,bg,rng)
        expected=read_json(exp3.HERE/"results"/"shards"/self.case/f"reference_{bg:g}.json")
        assert meta["reference_observed"]==expected["reference_observed"]
        np.testing.assert_allclose(meta["sum_lambda"],expected["sum_lambda"],rtol=5e-5)
        return refs,meta

    def observations(self,name,counts_repeats,bg,split,ref="R1"):
        family,truth=self.poses[name]
        if name=="stationary":
            mass,distribution=self.base,self.still
        else:
            raw,distribution,_=self.scanner.full(self.scanner.warp(self.image,rigid(truth,self.center)),distribution=True)
            mass=raw[0]
        for target,repeat in counts_repeats:
            old=self.previous.get((name,target,bg,repeat))
            if old is None and split=="test":
                raise KeyError((name,target,bg,repeat))
            seed=int(old["seed"]) if old else SEED+10000*CASES.index(self.case)+1000*list(self.poses).index(name)+91*COUNTS.index(target)+repeat
            idx,y=sample(self.scanner,distribution,target*(1-bg)*mass/self.base,np.random.default_rng(seed),target*bg)
            total=int(y.sum())
            if old:
                assert total==int(old["observed"]), (name,target,repeat,total,old["observed"])
            yield dict(phantom=self.case,pose=name,family=family,gt=truth,target=target,bg=bg,repeat=repeat,seed=seed,
                       observed=total,split=split,reference=ref,idx=idx,y=y,replayed=bool(old))


def original_initial(case,ref,obs):
    delta=(case.scanner.feature_sample(obs["idx"],obs["y"])-ref["feature"])/FEATURE_SCALE
    w=estimator(ref["fit"],obs["target"],"noise_free")
    return {"identity":np.zeros(6),"cod":w["cod"]@delta,"jacobian":w["regularized_ls"]@delta}


def objective(case,ref,obs):
    return AdjointObjective(case.scanner,ref["image"],case.center,ref["alpha_base"],obs)


def summarize_prefix(data, obs, points, initializer, group, limit, mode):
    trace=data["trace"]
    if mode=="evaluations":
        size=min(int(limit),len(trace))
    elif mode=="time_prefix":
        size=next((k+1 for k,r in enumerate(trace) if r[0]>=limit),len(trace))
    else:
        size=len(trace)
    steps=trace[:size]
    count=sum(r[0]<=size for r in data["accepted"])
    finite=[r for r in steps if np.isfinite(r[1])]
    best=min(finite,key=lambda r:r[1]) if finite else (np.nan,np.inf,np.full(6,np.nan),None)
    sec=steps[-1][0] if size<len(trace) else data["elapsed"]
    return dict(**identities(obs),initializer=initializer,group=group,criterion=mode,limit=limit,
                evaluations=size,optimizer_iterations=count,finite=bool(finite),runtime_s=sec,
                overshoot_s=max(0.,sec-limit) if mode.startswith("time") else 0.,
                termination=data["status"] if size==len(trace) else mode,
                **metric(best[2],obs["gt"],points))


def record_trace(path,data,obs,points,label):
    best=np.inf
    best_tre=np.nan
    output=[]
    for i,(elapsed,value,x,_) in enumerate(data["trace"],1):
        if value<best:
            best=value
            best_tre=metric(x,obs["gt"],points)["tre_mm"]
        output.append(dict(**identities(obs),method=label,evaluation=i,runtime_s=elapsed,objective=value,
                           best_objective=best,best_tre_mm=best_tre,termination=data["status"]))
    append_rows(path,output)


def exp3_trace(out):
    grouped={}
    for r in rows(exp3.HERE/"results"/"optimization_traces.csv"):
        key=tuple(r[k] for k in ("phantom","pose","target","reference","method","background_fraction"))
        grouped.setdefault(key,[]).append(r)
    result=[]
    for key,trace in grouped.items():
        values=np.array([float(r["objective"]) for r in trace])
        best=int(np.argmin(values))
        tre=float(trace[best]["evaluation_tre_mm"])
        for tol in (.5,1.,2.):
            hits=[i for i,r in enumerate(trace) if float(r["evaluation_tre_mm"])<=tol]
            first=hits[0] if hits else None
            result.append(dict(zip(("phantom","pose","target","reference","method","bg"),key,strict=True),
                               tolerance_mm=tol,evaluations=len(trace),final_best_tre_mm=tre,termination=trace[0]["termination"],
                               first_hit_evaluation=first+1 if first is not None else "",
                               first_hit_s=trace[first]["elapsed_s"] if first is not None else "",
                               later_evaluations=len(trace)-first-1 if first is not None else ""))
    append_rows(out/"exp03_trace_audit.csv",result)


def run_a(case,ref,out):
    # Eight development frames and nine paired representative held-out frames per phantom.
    plan=[(name,[(300_000,0),(300_000,1)],"development") for name in case.poses if name.startswith("dev_")]
    plan += [(name,[(n,0) for n in COUNTS],"test") for name in ("tz_plus5","rx_plus5","combined_1")]
    for name,design,split in plan:
        for obs in case.observations(name,design,0.,split):
            estimates=original_initial(case,ref,obs)
            records=[]
            for label,x in estimates.items():
                data=fit(objective(case,ref,obs),x)
                record_trace(out/"optimization_traces.csv",data,obs,case.points,"numerical_"+label)
                records.extend(summarize_prefix(data,obs,case.points,label,"numerical",n,"evaluations") for n in BUDGETS)
                records.extend(summarize_prefix(data,obs,case.points,label,"numerical",s,"time_prefix") for s in DEADLINES)
                if split=="development":
                    for criterion in ("relative","update","gradient","consecutive","combined"):
                        decisions=[]
                        consecutive=0
                        for n,_,update,_,_,rel,grad in data["accepted"]:
                            consecutive=consecutive+1 if rel<RULES["relative"] else 0
                            if {"relative":rel<RULES["relative"],"update":update<RULES["update"],
                                "gradient":grad<RULES["gradient"],"consecutive":consecutive>=RULES["patience"],
                                "combined":consecutive>=RULES["patience"] and
                                (update<RULES["update"] or grad<RULES["gradient"])}[criterion]:
                                decisions.append(n)
                                break
                        event=decisions[0] if decisions else len(data["trace"])
                        records.append(summarize_prefix(data,obs,case.points,label,criterion,event,"evaluations"))
                elif obs["target"]==300_000 and label=="jacobian":
                    data=fit(objective(case,ref,obs),x,rules=RULES,deadline=.060)
                    records.append(summarize_prefix(data,obs,case.points,label,"combined",.060,"time_actual"))
            append_rows(out/"budget_analysis.csv",records)
        print(case.case,"A",name,flush=True)


class Toy:
    def __init__(self):
        self.grid=SimpleNamespace(spacing=np.array([1.6,2.,2.4]),origin=np.array([-16.,-20.,-24.]))
        q=cp.indices((21,21,21),dtype=cp.float32)-10
        self.image=cp.exp(-((q[0]-1.3)/3)**2-((q[1]+.7)/4)**2-((q[2]-.5)/3)**2)
        self.image[cp.sum(q*q,axis=0)>72]=0
        rng=np.random.default_rng(94)
        direction=rng.normal(size=(1800,3))
        direction/=np.linalg.norm(direction,axis=1)[:,None]
        mid=rng.uniform(-11,11,(1800,3))
        self.ends=tuple(cp.asarray(mid+s*65*direction,dtype=cp.float32) for s in (-1,1))
        self.nvalid=len(mid)
        self.operator=make_lor_projector(*self.ends,self.image.shape,self.grid.spacing,cp.asarray(self.grid.origin,dtype=cp.float32))
        self.sens=self.operator.adjoint(cp.ones(self.nvalid,dtype=cp.float32))

    def endpoints(self,idx):
        return tuple(e[idx] for e in self.ends)

    def op(self,ends):
        return make_lor_projector(*ends,self.image.shape,self.grid.spacing,cp.asarray(self.grid.origin,dtype=cp.float32))

    def warp(self,image,pose):
        from motion import warp_volume
        return cp.ascontiguousarray(warp_volume(image,pose,self.grid.spacing,self.grid.origin))

    def mass(self,image):
        return float(cp.sum(self.sens*image,dtype=cp.float64))


def validate(fun, label, pose, out, steps=(.02,.05,.10)):
    value,analytic=fun.calculate(pose,"analytic")
    _,image_fd=fun.calculate(pose,"image_fd")
    if not np.isfinite(value):
        assert analytic is None and image_fd is None
        append_rows(out/"gradient_validation.csv",[dict(case=label,step=0,design="zero_support",finite=False,
                    analytic_rel_error="",image_fd_rel_error="",numeric_norm="",affine_error="")])
        return
    grid=fun.scanner.grid
    _,jac=pull_transform(pose,fun.center,grid.spacing,grid.origin)
    delta=np.eye(6)*1e-3
    affine_fd=np.array([(pull_transform(pose+d,fun.center,grid.spacing,grid.origin)[0]-
                         pull_transform(pose-d,fun.center,grid.spacing,grid.origin)[0])/.002 for d in delta])
    affine_error=np.max(np.abs(affine_fd-jac))
    assert affine_error<2e-6
    result=[]
    for step in steps:
        for design,directions in (("components",np.eye(6)),("directional",np.array([[.3,-.4,.2,.5,-.5,.4]]))):
            reference=np.array([(fun.calculate(pose+step*d)[0]-fun.calculate(pose-step*d)[0])/(2*step) for d in directions])
            if not np.isfinite(reference).all():
                continue
            denom=max(np.linalg.norm(reference),1e-8)
            result.append(dict(case=label,step=step,design=design,finite=True,
                               analytic_rel_error=np.linalg.norm(directions@analytic-reference)/denom,
                               image_fd_rel_error=np.linalg.norm(directions@image_fd-reference)/denom,
                               numeric_norm=denom,affine_error=affine_error))
    append_rows(out/"gradient_validation.csv",result)
    tolerance=.18 if "identity" in label else .10
    assert result and min(r["analytic_rel_error"] for r in result if r["design"]=="components")<tolerance, (label,result)
    assert min(r["image_fd_rel_error"] for r in result if r["design"]=="components")<tolerance, (label,result)


def toy_validation(out):
    toy=Toy()
    center=np.array([1.3,-.6,2.1])
    base=toy.mass(toy.image)
    expectation=toy.operator(toy.warp(toy.image,rigid(np.array([.6,-.4,.7,.5,-.6,.8]),center)))*30000/base
    for bg in (.002,0.):
        sampled=np.random.default_rng(41).poisson(cp.asnumpy(expectation)*(1-bg)+30000*bg/toy.nvalid)
        idx=np.flatnonzero(sampled)
        obs=dict(idx=idx,y=cp.asarray(sampled[idx]),target=30000,bg=bg)
        fun=AdjointObjective(toy,toy.image,center,base,obs)
        for label,pose in (("identity",np.zeros(6)),("translation",np.array([.53,-.47,.67,0,0,0])),
                           ("rotation",np.array([0,0,0,1.7,-.7,2.2])),
                           ("combined",np.array([.43,-.33,.73,-.8,1.1,-1.7]))):
            validate(fun,f"toy_{bg:g}_{label}",pose,out)
        if bg==0:
            assert not np.isfinite(fun.calculate(np.array([17.,16.,-16.,0,0,0]),"analytic")[0])
    print("B toy validation PASS",flush=True)


def run_b(case,refs,out,bg):
    ref=refs["R1"]
    for name in ("tz_plus5","rx_plus5","combined_1"):
        for obs in case.observations(name,[(300_000,0),(300_000,1)],bg,"test"):
            estimates=original_initial(case,ref,obs)
            x=np.clip(estimates["jacobian"],-18,18)
            if obs["repeat"]==0:
                validate(objective(case,ref,obs),f"{case.case}_{bg:g}_{name}",x,out)
            batch=[]
            for method in METHODS:
                for limit in (.030,.060,.100,.200,None):
                    t=clock()
                    fun=objective(case,ref,obs)
                    prep=clock()-t
                    data=fit(fun,x,method,deadline=limit)
                    runtime=data["elapsed"]
                    times=fun.gradient_times
                    batch.append(dict(**identities(obs),method=method,limit_s=limit or "",preprocess_s=prep,
                                      runtime_s=runtime,end_to_end_s=runtime+prep,evaluations=len(data["trace"]),
                                      optimizer_iterations=len(data["accepted"]),forward_calls=sum(np.isfinite(r[2]).all() for r in data["trace"]),
                                      backward_calls=fun.backward_calls,warp_calls=fun.warp_calls,
                                      overshoot_s=data["overshoot"],termination=data["status"],finite=data["finite"],
                                      **times,gradient_s=times["backward_s"]+times["derivative_s"],
                                      optimizer_s=max(0.,runtime-sum(times.values())),
                                      **metric(data["x"],obs["gt"],case.points)))
                    if limit is None:
                        record_trace(out/"gradient_traces.csv",data,obs,case.points,method)
            append_rows(out/"gradient_runtime.csv",batch)
    print(case.case,"B",bg,"PASS",flush=True)


def measure_native_sensitivity(out):
    scanner=Scanner()
    warmup=copy(scanner.p)
    warmup.views=scanner.p.views[:8]
    warmup.adjoint()
    start=clock()
    recomputed=scanner.p.adjoint()
    elapsed=clock()-start
    relative=float(cp.abs(recomputed-scanner.sens).sum(dtype=cp.float64)/
                   scanner.sens.sum(dtype=cp.float64))
    assert relative<3e-5,relative
    properties=cp.cuda.runtime.getDeviceProperties(0)
    write_json(out/"native_sensitivity.json",dict(seconds=elapsed,relative_l1_cache_error=relative,
               hardware=dict(gpu=properties["name"].decode(),cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                             omp_threads=os.environ.get("OMP_NUM_THREADS"),dtype="float32 volume and float64 reductions")))


def main(stage,out):
    out.mkdir(parents=True,exist_ok=True)
    assert read_json(ENV/"reports/environment_validation.json")["configuration"]==snapshot()
    if stage=="ab":
        exp3_trace(out)
        for name in ("brainweb","shepp_logan"):
            case=Case(name)
            refs,meta=case.refs(0.)
            run_a(case,refs["R1"],out)
            del refs,case
            cp.get_default_memory_pool().free_all_blocks()
        toy_validation(out)
        for name in ("brainweb","shepp_logan"):
            case=Case(name)
            for bg in (.002,0.):
                refs,meta=case.refs(bg)
                run_b(case,refs,out,bg)
                del refs
            del case
            cp.get_default_memory_pool().free_all_blocks()
        write_json(out/"ab_complete.json",{"status":"PASS"})
    elif stage=="toy":
        toy_validation(out)
    elif stage=="sensitivity":
        measure_native_sensitivity(out)
    else:
        from .features import pilot
        assert read_json(out/"ab_complete.json")["status"]=="PASS"
        pilot(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,choices=("ab","toy","pilot","sensitivity"))
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    main(args.stage,args.output)
