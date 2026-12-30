"""Matched projection compression, exact sparse optimization and a local-rate model."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np
from scipy.optimize import minimize

from configuration import snapshot
from simulation_environment.common import CASES, ENV, read_json, write_csv, write_json
from ..exp01_motion_modeling import analyze as previous_fit
from ..exp01_motion_modeling.run import (COUNTS, SOURCE, Scanner, clock, inspect_trajectory, memory, nll, rigid,
                                         sample, support_points, vector)
from .compression import (BG, PARAMETER_SCALE, REFERENCE_COUNT, STEP, Aggregator, compressed_image, fisher, slabs,
                          table, toy_validation)

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"exp01_motion_modeling"
SEED=2027010202
PARAM=("tx","ty","tz","rx","ry","rz")


def construct_poses(center,points):
    poses=[]
    for i,p in enumerate(PARAM):
        v=np.zeros(6)
        v[i]=2. if i%2==0 else -3.
        poses.append((p,"single_axis",v))
    rng=np.random.default_rng(SEED+8)
    for i in range(3):
        v=rng.uniform(-1,1,6)*([1.3]*6 if i==0 else [4,4,5,4,4,4])
        poses.append((f"combined_{i+1}","independent_combined",v))
    timelines=inspect_trajectory(center,points)
    for name,(path,_,time) in timelines.items():
        poses.append((name,"trajectory",vector(path(time))))
    return poses


def observations(scanner,image,ref,base,fit,center,poses,rng,include_pure,pilot=False):
    prepared=[]
    scale={n:previous_fit.estimator(fit,n,"noise_free") for n in COUNTS}
    from ..exp01_motion_modeling.run import f9
    reference=f9(ref[0])
    for name,family,gt in poses:
        a=clock()
        raw,sampler,_=scanner.full(scanner.warp(image,rigid(gt,center)),distribution=True)
        prep=clock()-a
        for count in ((30_000,) if pilot else COUNTS):
            for bg in ((0.,BG) if name in include_pure else (BG,)):
                sd=int(rng.integers(0,2**32))
                idx,y=sample(scanner,sampler,count*(1-bg)*raw[0]/base,np.random.default_rng(sd),count*bg)
                a=clock()
                feat=scanner.feature_sample(idx,y)
                d=(feat-reference)/previous_fit.FEATURE_SCALE
                initial={"identity":np.zeros(6),"cod":scale[count]["cod"]@d,
                         "jacobian":scale[count]["regularized_ls"]@d}
                ini=clock()-a
                prepared.append({"pose":name,"family":family,"gt":gt,"target":count,"bg":bg,"seed":sd,
                                 "idx":idx,"y":y,"initial":initial,"initialization_s":ini,
                                 "simulation_s":prep,"observed":int(y.sum())})
        del sampler
        cp.get_default_memory_pool().free_all_blocks()
    return prepared


class SparseObjective:
    def __init__(self,scanner,image,center,base,obs):
        self.scanner,self.image,self.center=scanner,image,center
        self.target=obs["target"]
        self.scale=self.target*(1-obs["bg"])/base
        self.bg=self.target*obs["bg"]/scanner.nvalid
        self.y=obs["y"]
        self.op=scanner.op(scanner.endpoints(obs["idx"]))
        self.time_transform=0.
        self.time_projection=0.
        self.time_total=0.

    def __call__(self,x):
        t=clock()
        moved=self.scanner.warp(self.image,rigid(x,self.center))
        t1=clock()
        rates=self.op(moved)*self.scale+self.bg
        mass=self.scanner.mass(moved)*self.scale+self.bg*self.scanner.nvalid
        t2=clock()
        value,_,_=nll(mass,rates,self.y)
        self.time_transform+=t1-t
        self.time_projection+=t2-t1
        self.time_total+=clock()-t
        return value/self.target


def solve(fun,x0, *, max_evals, radius=16., derivative=True):
    """Bounded continuous minimization; retain an actual evaluated best candidate."""
    trace=[]
    def evaluate(x):
        value=float(fun(x)) if np.isfinite(x).all() else np.inf
        trace.append((np.array(x),value))
        return value
    x=np.clip(np.asarray(x0)*PARAMETER_SCALE,-radius,radius)
    bounds=[(-radius,radius)]*6
    began=perf_counter()
    initial=evaluate(x)
    if not np.isfinite(initial):
        # Restore a feasible point with a deterministic local directional poll.
        for h in (.25,1.,3.):
            for d in np.eye(6):
                for s in (-1,1):
                    evaluate(np.clip(x+s*h*d,-radius,radius))
            if any(np.isfinite(v) for _,v in trace): break
        good=[(q,v) for q,v in trace if np.isfinite(v)]
        if good:
            x=min(good,key=lambda pair:pair[1])[0]
        else:
            return x,trace,False,"initial neighborhood has zero support",perf_counter()-began
    if derivative:
        result=minimize(evaluate,x,method="L-BFGS-B",bounds=bounds,
                        options={"eps":.04,"maxfun":max_evals,"maxiter":20,"ftol":1e-10,
                                 "gtol":1e-6,"maxls":8})
        status=str(result.message)
        success=bool(result.success)
    else:
        # Pattern search uses exact compressed projections and a hard evaluation budget.
        best=min(trace,key=lambda pair:pair[1])
        distance=.65
        while len(trace)+12<=max_evals and distance>=.12:
            x=best[0]
            for d in np.eye(6):
                for s in (-1,1):
                    evaluate(np.clip(x+s*distance*d,-radius,radius))
            current=min(trace,key=lambda pair:pair[1])
            if current[1]>=best[1]-1e-10:
                distance/=2
            best=current
        success=distance<.12
        status="step tolerance" if success else "evaluation budget"
    finite=[(q,v) for q,v in trace if np.isfinite(v)]
    return min(finite,key=lambda pair:pair[1])[0]/PARAMETER_SCALE,trace,success,status,perf_counter()-began


def record(case,obs,points,representation,method,initializer,estimate,trace,success,status,seconds,prep,
           runtime=None):
    truth=obs["gt"]
    errors=previous_fit.errors(truth,estimate,points)
    raw={"phantom":case,"pose":obs["pose"],"family":obs["family"],"target":obs["target"],
         "background_fraction":obs["bg"],"representation":representation,"method":method,
         "initialization":initializer,"seed":obs["seed"],"observed":obs["observed"],
         "converged":success,"status":status,"n_evaluations":len(trace),
         "finite_evaluations":sum(np.isfinite(v) for _,v in trace),
         "total_s":seconds,"initialization_s":obs["initialization_s"] if initializer!="identity" else 0.,
         "precomputation_s":prep,"best_nll_per_target":min((v for _,v in trace),default=np.nan),
         **{f"gt_{p}":v for p,v in zip(PARAM,truth,strict=True)},
         **{f"estimated_{p}":v for p,v in zip(PARAM,estimate,strict=True)},**errors}
    clocking={k:raw[k] for k in ("phantom","pose","target","background_fraction","representation","method","initialization",
                                 "n_evaluations","total_s","initialization_s","precomputation_s")}
    clocking.update({"warp_s":"","projection_and_sensitivity_s":"","objective_total_s":"",**memory()})
    if runtime is not None:
        clocking.update(warp_s=runtime.time_transform,projection_and_sensitivity_s=runtime.time_projection,
                        objective_total_s=runtime.time_total)
    return raw,clocking


def run_sparse(scanner,image,center,base,case,points,observed,out,pilot):
    rows,runtime,curves=[],[],[]
    wide={"tz","rx","combined_1","combined_2"}
    for obs in observed:
        if obs["bg"]==0 or obs["pose"] in wide or pilot:
            starts=obs["initial"]
        else:
            starts={"jacobian":obs["initial"]["jacobian"]}
        for name,x in starts.items():
            t=clock()
            fun=SparseObjective(scanner,image,center,base,obs)
            prep=clock()-t
            estimate,trace,success,status,seconds=solve(fun,x,max_evals=64 if pilot else 105)
            a,b=record(case,obs,points,"original","exact_sparse",name,estimate,trace,success,status,seconds,prep,fun)
            rows.append(a);runtime.append(b)
            if obs["pose"]=="combined_1" and obs["target"]==(30_000 if pilot else 300_000) and obs["bg"]>0:
                curves.extend({"phantom":case,"pose":obs["pose"],"method":"exact_sparse","initialization":name,
                               "evaluation":i,"nll":v} for i,(_,v) in enumerate(trace))
    write_csv(out/"a_estimates.csv",rows)
    write_csv(out/"a_runtime.csv",runtime)
    write_csv(out/"convergence.csv",curves)
    assert any(r["finite_evaluations"]>1 and np.isfinite(r["tre_mm"]) for r in rows if r["background_fraction"]>0)
    return rows,runtime


def fisher_rows(case,geometries,stats,fit):
    original=stats["original"]["gram"]
    compression,information=[],[]
    for g in geometries:
        row=stats[g.name]
        for count,density in zip(COUNTS,row["density"],strict=True):
            compression.append({"phantom":case,"representation":g.name,"count":count,
                                "valid_bins":row["valid_bins"],"native_bins":stats["original"]["valid_bins"],
                                "compression_ratio":stats["original"]["valid_bins"]/row["valid_bins"],
                                "expected_occupancy":density,"occupied_fraction":density/row["valid_bins"],
                                "pure_zero_bins":row["pure_zero_bins"],
                                "pure_zero_sensitive_bins":row["pure_zero_sensitive_bins"],
                                "stored_dimensions":"VRP physical bins"})
        information.append(information_row(case,g.name,row["gram"],original))
    for kind in ("noise_free","independent_noisy"):
        j=np.asarray(fit["jacobian"])/previous_fit.FEATURE_SCALE[:,None]
        cov=np.asarray(fit["h0_scaled_covariance"][str(REFERENCE_COUNT)][kind])
        inv=np.linalg.inv(.95*cov+.05*np.diag(np.diag(cov))+1.e-12*np.eye(9))
        name="features_"+kind
        information.append(information_row(case,name,j.T@inv@j,original))
        compression.append({"phantom":case,"representation":name,"count":REFERENCE_COUNT,"valid_bins":9,
                            "native_bins":stats["original"]["valid_bins"],
                            "compression_ratio":stats["original"]["valid_bins"]/9,"expected_occupancy":"",
                            "occupied_fraction":"","pure_zero_bins":"","pure_zero_sensitive_bins":"",
                            "stored_dimensions":"9 feature scalars; reference is not a Poisson partition"})
    return compression,information


def information_row(case,name,matrix,native):
    eigen,vec=np.linalg.eigh(matrix)
    rank=int(np.count_nonzero(eigen>max(eigen[-1],0)*1.e-8))
    effective=int(np.count_nonzero(eigen>max(eigen[-1],0)*1.e-3))
    crlb=np.sqrt(np.maximum(0,np.diag(np.linalg.inv(matrix)))) if rank==6 else np.full(6,np.nan)
    return {"phantom":case,"representation":name,"count":REFERENCE_COUNT,"numerical_rank":rank,"effective_rank":effective,
            "condition_number":eigen[-1]/eigen[0] if rank==6 else np.inf,
            **{f"eigen_{k+1}":v for k,v in enumerate(eigen[::-1])},
            **{f"retention_{k}":v for k,v in zip(PARAM,np.diag(matrix)/np.diag(native),strict=True)},
            **{f"crlb_sd_{k}":v for k,v in zip(PARAM,crlb,strict=True)},
            **{f"worst_{k}":v for k,v in zip(PARAM,vec[:,0],strict=True)},
            **{f"I_{k}_{l}":matrix[i,j] for i,k in enumerate(PARAM) for j,l in enumerate(PARAM)}}


def run_case(case,out,pilot):
    env=snapshot()
    assert read_json(ENV/"reports/environment_validation.json")["configuration"]==env
    out.mkdir(exist_ok=False,parents=True)
    scanner=Scanner()
    center=env["phantom"]["rotation_center_mm"]
    image_nii=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
    np.testing.assert_allclose(image_nii.affine,scanner.grid.affine,atol=1e-6)
    native=image_nii.get_fdata(dtype=np.float32)
    image=cp.asarray(native,order="C")
    points=support_points(native,scanner.grid)
    cached=np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
    fit=read_json(PREVIOUS/"shards"/case/"calibration.json")
    raw,sampler,_=scanner.full(cached=cached,distribution=True)
    base=raw[0]
    np.testing.assert_allclose(base,scanner.mass(image),rtol=3.e-5)
    poses=construct_poses(center,points)
    if pilot:
        poses=[p for p in poses if p[0] in ("tz","combined_1")]
    rng=np.random.default_rng(SEED+CASES.index(case))
    prepared=observations(scanner,image,(raw,sampler),base,fit,center,poses,rng,{"tz","rx","combined_1","combined_2"},pilot=pilot)
    del sampler
    print(case,"A exact sparse",flush=True)
    a,ar=run_sparse(scanner,image,center,base,case,points,prepared,out,pilot)
    geometries=table(scanner)
    if pilot:
        validation=toy_validation()
        v=np.random.default_rng(SEED).integers(0,scanner.nvalid,20_000)
        trans,z=np.divmod(v,scanner.np)
        idx=cp.asarray(((scanner.v[trans]*scanner.nr+scanner.r[trans])*scanner.np+z).astype(np.int32))
        y=cp.ones(len(v))
        for g in geometries:
            ids=g.ids(idx,scanner)
            assert int(cp.unique(ids,return_counts=True)[1].sum())==len(v)
        write_json(out/"pilot_validation.json",{**validation,"valid_Vision_count_conservation":True,
                   "finite_positive_background_trials":int(sum(x["finite_evaluations"]>0 for x in a if x["background_fraction"]>0)),
                   "status":"PASS"})
        return
    print(case,"B/C streaming Fisher",flush=True)
    agg=[Aggregator(g,scanner) for g in geometries]
    stats,local,maps,precompute=fisher(scanner,image,center,base,agg,cached,("combined","combined_strong","midpoint_ssrb"))
    compression,information=fisher_rows(case,geometries,stats,fit)
    write_csv(out/"compression_statistics.csv",compression)
    write_csv(out/"information_analysis.csv",information)
    np.save(out/"motion_derivative_direct.npy",maps)
    print(case,"D/E compression and local projection",flush=True)
    decisions,bench,aux=compressed_experiments(scanner,image,center,base,case,points,prepared,agg,stats,local,precompute,out)
    write_csv(out/"motion_estimation.csv",a+decisions)
    write_csv(out/"optimization_runtime.csv",ar+bench)
    write_json(out/"complete.json",{"case":case,"status":"PASS","precompute_s":precompute,**aux})

def group_observed(aggregation,scanner,obs):
    indices,inverse=cp.unique(aggregation.g.ids(cp.asarray(obs["idx"]),scanner),return_inverse=True)
    y=cp.bincount(inverse,weights=obs["y"]).astype(cp.float32)
    assert int(y.sum(dtype=cp.float64))==obs["observed"]
    return indices,y


class CandidateObjectiveBank:
    """Evaluate exact forward+compression for a fixed shared candidate bank."""

    def __init__(self,scanner,aggregators,observed):
        self.scanner=scanner
        self.aggregators=aggregators
        starts=np.r_[np.arange(0,scanner.nv,scanner.p.view_batch_size),scanner.nv]
        self.data={}
        for agg in aggregators:
            g=agg.g
            obs=[group_observed(agg,scanner,d) for d in observed]
            all_idx=cp.concatenate([idx for idx,_ in obs])
            all_y=cp.concatenate([y for _,y in obs])
            case=cp.repeat(cp.arange(len(obs),dtype=cp.int32),cp.asarray([len(idx) for idx,_ in obs]))
            order=cp.argsort(all_idx)
            ids=all_idx[order]
            nrad=g.vrp_shape(scanner)[1]
            angular=(starts+g.view_factor-1)//g.view_factor
            group_origin=angular*nrad*g.planes
            edges=cp.asnumpy(cp.searchsorted(ids,cp.asarray(group_origin)))
            self.data[g.name]=(ids,all_y[order],case[order],edges,group_origin)
        self.count=cp.asarray([o["target"] for o in observed],dtype=cp.float64)

    def evaluate(self,image,scale):
        scores={agg.g.name:cp.zeros(len(self.count),dtype=cp.float64) for agg in self.aggregators}
        for n,(section,values) in enumerate(slabs(self.scanner,[image])):
            block=values[0][...,None]
            for agg in self.aggregators:
                name=agg.g.name
                ids,y,case,edges,origin=self.data[name]
                window=slice(edges[n],edges[n+1])
                if window.start==window.stop:
                    continue
                projected=agg.reduce(block)[...,0].ravel()
                valid=agg.valid(section).ravel()
                idx=ids[window]-origin[n]
                rate=projected[idx]*np.float32(scale)+valid[idx]*np.float32(BG*REFERENCE_COUNT/self.scanner.nvalid)
                scores[name]-=cp.bincount(case[window],weights=y[window]*cp.log(rate),minlength=len(self.count))
        total=self.scanner.mass(image)*scale+BG*REFERENCE_COUNT
        return {k:cp.asnumpy(v/self.count+total/REFERENCE_COUNT) for k,v in scores.items()}


class LocalRate:
    """Positive asinh link with the same derivative as the linear bin model at zero."""
    def __init__(self,matrix,indices,y,count):
        self.anchor=matrix[:,0]
        self.jac=matrix[:,1:].copy()
        self.mask=self.anchor>0
        self.safe=cp.where(self.mask,self.anchor,1.)
        self.indices=indices
        self.y=y
        self.gain=count/REFERENCE_COUNT
        self.count=count

    def __call__(self,p):
        rate=self.predict(p)
        return nll(float(rate.sum(dtype=cp.float64))*self.gain,
                   rate[self.indices]*self.gain,self.y)[0]/self.count

    def predict(self,p):
        d=self.jac@cp.asarray(p,dtype=cp.float32)
        return self.anchor*cp.exp(cp.arcsinh(d/self.safe))


def compressed_experiments(scanner,image,center,base,case,points,prepared,agg,stats,local,precompute,out):
    positive=[o for o in prepared if o["bg"]==BG]
    scale=REFERENCE_COUNT*(1-BG)/base
    decisions,bench=[],[]
    # Counts and every valid model bin are shared across all representations.
    bank_geometries=[a for a in agg if a.g.name!="original"]
    start=clock()
    bank=CandidateObjectiveBank(scanner,bank_geometries,positive)
    bank_setup=clock()-start
    rng=np.random.default_rng(SEED+77)
    # Independent candidates; no trajectory pose or GT point is injected.
    candidates=np.r_[np.zeros((1,6)),np.eye(6)*1.5,-np.eye(6)*1.5,
                     np.eye(6)*4,-np.eye(6)*4,rng.uniform(-3,3,(8,6))]
    all_scores=defaultdict(list)
    start=clock()
    for i,x in enumerate(candidates):
        if i%8==0: print(case,"exact compressed bank",i,"/",len(candidates),flush=True)
        result=bank.evaluate(scanner.warp(image,rigid(x,center)),scale)
        for k,val in result.items():
            all_scores[k].append(val)
    bank_s=clock()-start
    del bank
    cp.get_default_memory_pool().free_all_blocks()
    for name,matrix in all_scores.items():
        for j,obs in enumerate(positive):
            trace=list(zip(candidates,[float(m[j]) for m in matrix],strict=True))
            p=min(trace,key=lambda item:item[1])[0]
            a,b=record(case,obs,points,name,"exact_compressed_bank","identity",p,trace,False,
                       "fixed independent bank; no continuous convergence claim",
                       bank_s,bank_setup)
            decisions.append(a);bench.append(b)
    for obs in positive:
        a,b=record(case,obs,points,"features","feature_jacobian","jacobian",obs["initial"]["jacobian"],[],True,
                   "direct estimate",0.,0.)
        decisions.append(a);bench.append(b)
    native_diag=np.diag(stats["original"]["gram"])
    selectable=[a for a in agg if a.g.name in local and stats["original"]["valid_bins"]/stats[a.g.name]["valid_bins"]>=160]
    selected=max(selectable,key=lambda a: np.min(np.diag(stats[a.g.name]["gram"])/native_diag))
    name=selected.g.name
    matrix=local[name]
    target_obs=next(o for o in positive if o["pose"]=="combined_1" and o["target"]==REFERENCE_COUNT)
    idx,y=group_observed(selected,scanner,target_obs)
    local_rate=LocalRate(matrix,idx,y,REFERENCE_COUNT)
    print(case,"E local and exact compressed",name,flush=True)
    # Approximation probes are deterministic and never supply a pose to the optimizer.
    approx=[]
    for j,p in enumerate(PARAM):
        for magnitude in (.5,1.,2.,5.):
            for sign in (-1,1):
                x=np.eye(6)[j]*sign*magnitude
                true=compressed_image(scanner,scanner.warp(image,rigid(x,center)),selected,scale)
                positive_rate=local_rate.predict(x)
                linear=matrix[:,0]+matrix[:,1:]@cp.asarray(x,dtype=cp.float32)
                total=float(true.sum(dtype=cp.float64))
                norm=float(cp.linalg.norm(true))
                approx.append({"phantom":case,"representation":name,"parameter":p,"perturbation":magnitude*sign,
                               "positive_relative_l2":float(cp.linalg.norm(positive_rate-true))/norm,
                               "linear_relative_l2":float(cp.linalg.norm(linear-true))/norm,
                               "positive_relative_l1":float(cp.abs(positive_rate-true).sum(dtype=cp.float64))/total,
                               "linear_negative_fraction":float(cp.mean((linear<0)[local_rate.mask])),
                               "positive_mass_error":float(positive_rate.sum(dtype=cp.float64))/total-1.})
    write_csv(out/"jacobian_approximation.csv",approx)
    def exact(p):
        rates=compressed_image(scanner,scanner.warp(image,rigid(p,center)),selected,scale)
        return nll(float(rates.sum(dtype=cp.float64)),rates[idx],y)[0]/REFERENCE_COUNT
    sparse=SparseObjective(scanner,image,center,base,target_obs)
    for method,rep,fun,prep in (
        ("local_positive_jacobian",name,local_rate,precompute),
        ("exact_compressed_continuous",name,exact,0.),
        ("exact_sparse_trust_region","original",sparse,0.),
    ):
        p,trace,success,status,time=solve(fun,target_obs["initial"]["jacobian"],max_evals=39,radius=2.,derivative=False)
        a,b=record(case,target_obs,points,rep,method,"jacobian",p,trace,success,status,time,prep)
        decisions.append(a);bench.append(b)
        from ..exp00_detectability.run import append_rows
        append_rows(out/"convergence.csv",[{"phantom":case,"pose":target_obs["pose"],"method":method,
                                           "initialization":"jacobian","evaluation":i,"nll":value}
                                          for i,(_,value) in enumerate(trace)])
    return decisions,bench,{"selected_local_representation":name,"local_persistent_bytes":matrix.nbytes,
                            "shared_bank_elapsed_s":bank_s,"shared_bank_precompute_s":bank_setup,
                            "shared_bank_candidates":len(candidates)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom",choices=CASES,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run_case(args.phantom,args.output,args.pilot)
