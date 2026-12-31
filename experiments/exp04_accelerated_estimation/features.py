"""Reference-specific moment features and development-calibrated refinement."""
from itertools import product
from time import perf_counter

import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import gaussian_filter

from simulation_environment.common import read_json, write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid, sample
from ..exp03_conventional_comparison import run as exp3
from .gradient import fit
from .run import COUNTS, DEADLINES, RULES, SEED, Case, identities, metric, objective, original_initial, rows, summarize_prefix
from simulation_environment.common import CASES

# Midpoints are in scanner physical coordinates. View sectors preserve
# angular information found in Exp. 2. Axial bands keep midpoint and polar
# motion information, and radial regions use actual line-to-isocenter distance.
POWERS = ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,0,0),(1,1,0),(1,0,1),(0,2,0),(0,1,1),(0,0,2),
          (3,0,0),(2,1,0),(2,0,1),(1,2,0),(1,1,1),(1,0,2),(0,3,0),(0,2,1),(0,1,2),(0,0,3))
AXIAL_EDGES = (-40.,40.)
RADIAL_SPLIT = 35.
GROUP_NAMES=("angular","axial","regional","obliquity")
SIZES=(4,3,2,3)
VARIANTS={
    "cod":("cod",),
    "covariance":("covariance",),
    "third_order":("third_order",),
    "angular":("covariance","angular"),
    "axial":("covariance","axial"),
    "regional":("covariance","regional","obliquity"),
    "angular_axial":("covariance","angular","axial"),
    "all":("third_order","angular","axial","regional","obliquity"),
}
RIDGE=(.005,.025,.100)
ESTIMATORS=("weighted_ls","ridge_005","ridge_025","ridge_100","quadratic")
DEADLINE=.060
ADAPTIVE_CAPS=(.060,.100,.200)


def normalized(raw, third=False, regional=False, total=None):
    """Centralize raw moments with the binomial identity after normalization."""
    raw=np.asarray(raw,dtype=np.float64)
    basis=POWERS[:len(raw)]
    if raw[0]<=0:
        raise ValueError("empty region")
    moments=dict(zip(basis,raw/raw[0],strict=True))
    mu=raw[1:4]/raw[0]
    from math import comb
    features=list(mu)
    for powers in basis[4:20 if third else 10]:
        value=0.
        for sub in product(*(range(i+1) for i in powers)):
            coef=np.prod([comb(a,b)*(-m)**(a-b) for a,b,m in zip(powers,sub,mu,strict=True)])
            value+=coef*moments[sub]
        features.append(value)
    if regional:
        features.append(raw[0]/total)
    return features


def represent(raw, *, allow_empty=False):
    base=np.array(normalized(raw["global"],third=True))
    result={"cod":base[:3],"covariance":base[:9],"third_order":base}
    for key in GROUP_NAMES:
        if key in raw:
            result[key]=np.concatenate([
                np.zeros(10) if allow_empty and r[0] == 0
                else normalized(r,regional=True,total=raw["global"][0]) for r in raw[key]])
    return result


def variant(parts,name):
    return np.concatenate([parts[k] for k in VARIANTS[name]])


class GeometryMoments:
    def __init__(self,scanner):
        self.scanner=scanner
        self.xy=cp.asarray(scanner.xy/100,dtype=cp.float32)
        self.z=cp.asarray(scanner.z/100,dtype=cp.float32)
        self.ax=cp.digitize(self.z*100,cp.asarray(AXIAL_EDGES,dtype=cp.float32))
        signed=cp.asarray(scanner.d.end_plane_index)-cp.asarray(scanner.d.start_plane_index)
        self.oblique=cp.digitize(signed,cp.asarray((-8,9)))
        self.r=cp.asarray(scanner.line_radius>=RADIAL_SPLIT)
        self.angular=cp.arange(scanner.nv)*4//scanner.nv
        self.zbasis=cp.stack([self.z**i for i in range(4)],axis=1)
        self.axbasis=cp.concatenate([self.zbasis[:,:3]*(labels==i)[:,None]
                                    for labels in (self.ax,self.oblique) for i in range(3)],axis=1)

    def for_sample(self,idx,counts,groups=GROUP_NAMES,order=3,*,allow_empty=False):
        scanner=self.scanner
        v,rem=cp.divmod(cp.asarray(idx),scanner.nr*scanner.np)
        r,p=cp.divmod(rem,scanner.np)
        x,y=self.xy[v,r].T
        z=self.z[p]
        c=counts.astype(cp.float32)
        xyz=[[u**power for power in range(order+1)] for u in (x,y,z)]
        # Spatial terms are reused across all requested feature blocks.
        basis=cp.stack([xyz[0][i]*xyz[1][j]*xyz[2][k] for i,j,k in POWERS if i+j+k<=order])
        result={"global":cp.asnumpy(basis@c)}
        labels={"angular":lambda:self.angular[v],"axial":lambda:self.ax[p],
                "regional":lambda:self.r[v,r],"obliquity":lambda:self.oblique[p]}
        for key,n in zip(GROUP_NAMES,SIZES,strict=True):
            if key in groups:
                masks=(labels[key]()[None,:]==cp.arange(n)[:,None])*c
                result[key]=cp.asnumpy(masks@basis[:10].T)
                np.testing.assert_allclose(result[key][:,0].sum(),result["global"][0],rtol=2e-5)
        return represent(result, allow_empty=allow_empty)

    def for_image(self,image,distribution=False):
        result={"global":np.zeros(20)}
        result.update({key:np.zeros((n,10)) for key,n in zip(GROUP_NAMES,SIZES,strict=True)})
        def collect(section,block):
            x,y=cp.moveaxis(self.xy[section],-1,0)
            zterms=(block.reshape(-1,self.scanner.np)@self.zbasis).reshape(x.shape+(4,))
            xy=[[cp.ones_like(x),u,u*u,u*u*u] for u in (x,y)]
            global_terms=cp.stack([xy[0][i]*xy[1][j]*zterms[...,k] for i,j,k in POWERS])
            result["global"]+=cp.asnumpy(global_terms.sum(axis=(1,2),dtype=cp.float64))
            views=section.start+cp.arange(section.stop-section.start)
            angular_masks=views[None,:,None]*4//self.scanner.nv==cp.arange(4)[:,None,None]
            regional_masks=self.r[section][None,:,:]==cp.arange(2)[:,None,None]
            for key,masks in (("angular",angular_masks),("regional",regional_masks)):
                result[key]+=cp.asnumpy(cp.sum(masks[:,None]*global_terms[None,:10],axis=(2,3),dtype=cp.float64))
            terms=(block.reshape(-1,self.scanner.np)@self.axbasis).reshape(x.shape+(6,3))
            axial=cp.stack([(xy[0][i]*xy[1][j])[...,None]*terms[...,k] for i,j,k in POWERS[:10]])
            reduced=cp.asnumpy(axial.sum(axis=(1,2),dtype=cp.float64)).T
            result["axial"]+=reduced[:3]
            result["obliquity"]+=reduced[3:]

        raw,cdf,_=self.scanner.full(image,distribution=distribution,on_block=collect)
        np.testing.assert_allclose(result["global"][0],raw[0],rtol=2e-6)
        for group in GROUP_NAMES:
            np.testing.assert_allclose(result[group].sum(axis=0),result["global"][:10],rtol=2e-4,atol=.05)
        # Independent cross-check against the original scanner moment path.
        from ..exp01_motion_modeling.run import f9
        order=(0,1,2,3,6,8,4,5,7)
        np.testing.assert_allclose(np.array(normalized(result["global"]))[list(order)]*np.r_[[100.]*3,[10000.]*6],
                                   f9(raw),atol=.01,rtol=5e-4)
        return represent(result),cdf

    def verify_sample(self,idx,counts):
        """Compare GPU moments with an independent endpoint-based CPU sum."""
        scanner=self.scanner
        indices=idx[np.linspace(0,len(idx)-1,min(len(idx),12_000),dtype=int)]
        take=np.linspace(0,len(idx)-1,len(indices),dtype=int)
        y=cp.asnumpy(counts[take]).astype(np.float64)
        a,b=map(cp.asnumpy,scanner.endpoints(indices))
        xyz=((a+b)*.005).astype(np.float64)
        direction=b[:,:2]-a[:,:2]
        radius=np.abs(a[:,0]*direction[:,1]-a[:,1]*direction[:,0])/np.linalg.norm(direction,axis=1)
        view,rem=np.divmod(indices,scanner.nr*scanner.np)
        axial=rem%scanner.np
        signed=np.asarray(scanner.d.end_plane_index)-np.asarray(scanner.d.start_plane_index)
        labels=(view*4//scanner.nv,np.digitize(xyz[:,2]*100,AXIAL_EDGES),
                radius>=RADIAL_SPLIT,np.digitize(signed[axial],(-8,9)))
        # Stored midpoint coordinates and GPU coordinates use the same boundary convention.
        labels=(labels[0],cp.asnumpy(self.ax[axial]),labels[2],labels[3])
        basis=np.stack([np.prod(xyz**p,axis=1) for p in POWERS],axis=1)
        raw={"global":y@basis}
        for name,k,assignment in zip(GROUP_NAMES,SIZES,labels,strict=True):
            raw[name]=np.stack([y[assignment==i]@basis[assignment==i,:10] for i in range(k)])
        expected=represent(raw)
        found=self.for_sample(indices,counts[take])
        error=max(np.max(np.abs(found[k]-expected[k])) for k in expected)
        assert error<2e-5,error
        return float(error),len(indices)


def prepare(case,ref,background):
    began=clock()
    geometry=GeometryMoments(case.scanner)
    center=case.center
    nominal,cdf=geometry.for_image(ref["image"],distribution=True)
    steps=np.eye(6)*.65
    reference=[]
    for direction in steps:
        reference.append([geometry.for_image(case.scanner.warp(ref["image"],rigid(sign*direction,center)))[0]
                          for sign in (-1,1)])
    deterministic_s=clock()-began
    rng=np.random.default_rng(SEED+601+CASES.index(case.case))
    realizations=[]
    for _ in range(64):
        idx,y=sample(case.scanner,cdf,300_000*(1-background),rng,300_000*background)
        realizations.append(geometry.for_sample(idx,y))
    calibration_s=clock()-began-deterministic_s
    models={}
    for name in VARIANTS:
        mean=variant(nominal,name)
        jac=np.stack([(variant(b,name)-variant(a,name))/1.3 for a,b in reference],axis=1)
        curvature=np.stack([(variant(a,name)+variant(b,name)-2*mean)/.65**2 for a,b in reference],axis=1)
        sample_matrix=np.stack([variant(item,name) for item in realizations])
        covariance=np.cov(sample_matrix,rowvar=False)
        # Shrink the sampled covariance because regional moments are redundant.
        std=np.sqrt(np.maximum(np.diag(covariance),1e-14))
        correlation=covariance/std[:,None]/std[None,:]
        w=np.linalg.solve(np.linalg.cholesky(.85*correlation+.15*np.eye(len(mean))),np.diag(1/std))
        jac=w@jac
        curvature=w@curvature
        singular=np.linalg.svd(jac,compute_uv=False)
        rank=int(np.linalg.matrix_rank(jac))
        condition=float(singular[0]/singular[-1]) if rank==6 else np.inf
        gram=jac.T@jac
        penalties={f"ridge_{round(r*1000):03d}":r*float(singular[0]**2) for r in RIDGE}
        inverses={k:np.linalg.inv(gram+p*np.eye(6)) for k,p in penalties.items()}
        models[name]=dict(mean=mean,whiten=w,jac=jac,curvature=curvature,sv=singular,rank=rank,
                          condition=condition,penalties=penalties,inverses=inverses,weighted=np.linalg.pinv(jac),
                          ridge={k:a@jac.T for k,a in inverses.items()})
    return geometry,models,deterministic_s,calibration_s


def estimate(features,model,kind,target):
    delta=model["whiten"]@(features-model["mean"])
    jac=model["jac"]
    curvature=model["curvature"]
    ridge_key=kind if kind.startswith("ridge") else "ridge_025"
    penalty=model["penalties"][ridge_key]
    if kind=="weighted_ls":
        x=model["weighted"]@delta
    else:
        x=model["ridge"][ridge_key]@delta
    x=np.clip(x,-18,18)
    curved=kind=="quadratic"
    if curved:
        for _ in range(3):
            local=jac+curvature*x
            residual=delta-jac@x-.5*curvature@(x*x)
            cand=np.clip(x+np.linalg.solve(local.T@local+penalty*np.eye(6),
                         local.T@residual-penalty*x),-18,18)
            if np.linalg.norm(delta-jac@cand-.5*curvature@(cand*cand))>np.linalg.norm(residual):
                break
            x=cand
    residual=delta-jac@x-(.5*curvature@(x*x) if curved else 0)
    relative_noise=np.sqrt(target/300_000)
    score=np.linalg.norm(residual)*relative_noise/np.sqrt(max(1,len(delta)-model["rank"]))
    uncertainty=np.sqrt(np.trace(model["inverses"][ridge_key]))/relative_noise*max(1.,score)
    return x,score,uncertainty


def compute(obs,case,geo,models,calibration,out,save=True):
    estimates={}
    result=[]
    for name,model in models.items():
        began=clock()
        groups=[key for key in VARIANTS[name] if key in GROUP_NAMES]
        order=1 if name=="cod" else (3 if "third_order" in VARIANTS[name] else 2)
        parts=geo.for_sample(obs["idx"],obs["y"],groups,order)
        feature=variant(parts,name)
        compute_s=clock()-began
        for kind in ESTIMATORS:
            start=perf_counter()
            x,res,unc=estimate(feature,model,kind,obs["target"])
            duration=compute_s+perf_counter()-start
            record=dict(**identities(obs),variant=name,estimator=kind,dimension=len(feature),feature_s=compute_s,
                        runtime_s=duration,feature_setup_s=calibration,rank=model["rank"],condition=model["condition"],
                        whitened_singular_values=" ".join(f"{s:.6g}" for s in model["sv"]),
                        translation_sensitivity=float(np.linalg.norm(model["jac"][:,:3])),
                        rotation_sensitivity=float(np.linalg.norm(model["jac"][:,3:])),
                        residual=res,uncertainty=unc,finite=True,**metric(x,obs["gt"],case.points))
            result.append(record)
            estimates[name,kind]=(x,record)
    if save:
        append_rows(out/"feature_ablation.csv",result)
    return estimates


def refined(case,ref,obs,x,record,method,deadline=DEADLINE):
    start=clock()
    fun=objective(case,ref,obs)
    prep=clock()-start
    available=deadline-record["runtime_s"]-prep
    if available<=0:
        return x,dict(preprocess_s=prep,refinement_s=0.,evaluations=0,optimizer_iterations=0,likelihood_improvement=np.nan,
                      last_update=np.nan,refinement_termination="feature exhausted deadline",likelihood_finite=False)
    result=fit(fun,x,method,budget=100,deadline=available,rules=RULES,reuse_initial=True)
    finite=[r[1] for r in result["trace"] if np.isfinite(r[1])]
    improvement=(finite[0]-min(finite))/max(1.,abs(finite[0])) if finite else np.nan
    update=result["accepted"][-1][2] if result["accepted"] else np.nan
    return result["x"] if result["finite"] else x,dict(preprocess_s=prep,refinement_s=result["elapsed"],
              evaluations=len(result["trace"]),optimizer_iterations=len(result["accepted"]),likelihood_improvement=improvement,
              last_update=update,refinement_termination=result["status"],likelihood_finite=result["finite"])


def policy_score(row,indicator):
    if indicator=="residual":
        return row["residual"]
    if indicator=="uncertainty":
        return row["uncertainty"]
    if indicator=="combined":
        return row["residual"]*row["uncertainty"]
    return row["condition"]


def select_policy(dev):
    """Choose the trigger on development TRE only, using input-derived indicators."""
    grid=[]
    for cap,items in dev.items():
        for indicator in ("residual","uncertainty","condition","combined"):
            scores=np.array([policy_score(item[0],indicator) for item in items])
            finite=scores[np.isfinite(scores)]
            candidates=np.unique(np.quantile(finite,np.linspace(0,1,11))) if len(finite) else []
            for cut in np.r_[-np.inf,candidates,np.inf]:
                use=scores>cut
                error=np.array([metrics["tre_mm"] if flag else rec["tre_mm"]
                                for flag,(rec,metrics,_) in zip(use,items,strict=True)])
                time=np.array([rec["runtime_s"]+(extra if flag else 0)
                               for flag,(rec,_,extra) in zip(use,items,strict=True)])
                success=np.mean(error<=1.)
                key=(np.median(time)>DEADLINE,np.median(error)>.5,-success,np.median(error),np.mean(time))
                grid.append((key,indicator,float(cut),float(use.mean()),float(success),cap))
    _,indicator,cut,fraction,success,cap=min(grid)
    return indicator,cut,fraction,success,cap


def benchmark_conventional(case,ref,obs,settings,out):
    center=case.center
    recon=case.recon
    grid=case.scanner.grid
    b=obs["target"]*obs["bg"]/case.scanner.nvalid
    work=[("MLEM",2,1,(settings["mlem_iterations"],)),("OSEM",2,settings["subsets"],(settings["osem_iterations"],)),
          ("low_resolution",settings["lowres_primary_spacing"],1,(settings["lowres_iterations"],)),
          ("backprojection",2,1,())]
    results=[]
    for name,spacing,subsets,checkpoints in work:
        moving,seconds,prep=(recon.reconstruct(obs,spacing,subsets,checkpoints,b)[checkpoints[0]] if checkpoints
                             else recon.backproject(obs,b))
        t=clock()
        key="bp" if name=="backprojection" else spacing
        reference,prepared,setup=ref["registration_cache"][key]
        if name=="backprojection" and settings["bp_prefilter_mm"]:
            moving=gaussian_filter(moving,settings["bp_prefilter_mm"]/grid.spacing)
        prep+=clock()-t
        started=clock()
        data=exp3.reg_result(reference,moving,recon.grids[spacing],center,settings,prepared=prepared)
        registration=clock()-started
        setup+=sum(r["seconds"] for r in recon.setup if r["spacing"]==spacing and r["subsets"]==subsets)
        if name=="backprojection":
            setup+=ref["bp_setup_s"]
        results.append(dict(**identities(obs),method=name,preprocess_s=prep,reconstruction_s=seconds,
                      registration_s=registration,runtime_s=prep+seconds+registration+0.,
                      scanner_setup_s=case.setup,reference_s=ref["common_s"],method_setup_s=setup,
                      finite=data["finite"],**metric(data["x"],obs["gt"],case.points)))
    append_rows(out/"conventional_remeasurement.csv",results)


def test_cases():
    cases={}
    for name in ("stationary","tx_plus5","tz_plus5","rx_plus5","rz_plus5","combined_1","combined_2","combined_3"):
        cases[name]=[(300_000,r) for r in (2,3,4)]
        if name in ("stationary","tz_plus5","rx_plus5","combined_2"):
            cases[name]+=[(n,r) for n in (30_000,1_500_000) for r in (2,3)]
    for name in ("sudden","gradual","complex"):
        cases[name]=[(300_000,0)]
    return cases


def pilot(out):
    timing=[r for r in rows(out/"gradient_runtime.csv") if r["bg"]=="0.0" and r["limit_s"]=="0.06"]
    def ranking(method):
        v=[r for r in timing if r["method"]==method]
        return (-np.mean([float(r["tre_mm"])<=1 for r in v]),np.nanmedian([float(r["tre_mm"]) for r in v]),
                np.median([float(r["end_to_end_s"]) for r in v]))
    optimizer=min({r["method"] for r in timing},key=ranking)
    settings=read_json(exp3.HERE/"config.json")["primary_settings"]
    applied={}
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        refs,metadata=case.refs(0.)
        ref=refs["R1"]
        for pose in ("tz_plus5","rx_plus5","combined_1"):
            for obs in case.observations(pose,[(300_000,0)],0.,"test"):
                init=original_initial(case,ref,obs)
                actual=[]
                for label,x in init.items():
                    for deadline in DEADLINES:
                        data=fit(objective(case,ref,obs),x,deadline=deadline)
                        actual.append(summarize_prefix(data,obs,case.points,label,"numerical",deadline,"time_actual"))
                append_rows(out/"deadline_replay.csv",actual)
        exp3.prepare_registration_refs(refs,case.recon,settings)
        geo,models,deterministic,calibration=prepare(case,ref,0.)
        model_cost=deterministic+calibration
        print(name,"C model validated",flush=True)
        development_data=[]
        for pose in ("dev_translation","dev_rotation","dev_combined"):
            for obs in case.observations(pose,[(n,r) for n in COUNTS for r in (4,5)],0.,"development"):
                if not development_data:
                    difference,bins=geo.verify_sample(obs["idx"],obs["y"])
                    append_rows(out/"feature_validation.csv",[dict(**identities(obs),checked_bins=bins,
                                max_absolute_moment_error=difference,tolerance=2e-5)])
                development_data.append((obs,compute(obs,case,geo,models,model_cost,out)))
        def rank_model(key):
            data=[est[key][1] for obs,est in development_data if obs["target"]==300_000]
            return (np.median([r["tre_mm"] for r in data]),np.median([r["runtime_s"] for r in data]))
        choice=min(development_data[0][1],key=rank_model)
        dev={cap:[] for cap in ADAPTIVE_CAPS}
        for obs,est in development_data:
            x,record=est[choice]
            caps=ADAPTIVE_CAPS if obs["target"]==300_000 else (DEADLINE,)
            for cap in caps:
                guess,detail=refined(case,ref,obs,x,record,optimizer,cap)
                quality=metric(guess,obs["gt"],case.points)
                if obs["target"]==300_000:
                    dev[cap].append((record,quality,detail["preprocess_s"]+detail["refinement_s"]))
                append_rows(out/"decision_calibration.csv",[dict(**identities(obs),cap_s=cap,residual=record["residual"],
                           uncertainty=record["uncertainty"],condition=record["condition"],feature_tre_mm=record["tre_mm"],
                           refined_tre_mm=quality["tre_mm"],**detail)])
        indicator,cut,fraction,success,adaptive_cap=select_policy(dev)
        applied[name]=dict(variant=choice[0],estimator=choice[1],indicator=indicator,
                           threshold=cut if np.isfinite(cut) else ("always" if cut<0 else "never"),
                           development_fraction=fraction,development_success=success,optimizer=optimizer,
                           adaptive_cap_s=adaptive_cap,
                           deterministic_feature_s=deterministic,noise_calibration_s=calibration,
                           scanner_s=case.setup,reference_s=ref["common_s"],reference_metadata=metadata)
        write_json(out/f"policy_{name}.json",applied[name])
        print(name,"D policy frozen",applied[name]["threshold"],optimizer,choice,flush=True)
        for pose,design in test_cases().items():
            for obs in case.observations(pose,design,0.,"test"):
                estimates=compute(obs,case,geo,models,model_cost,out)
                initial,record=estimates[choice]
                timer=perf_counter()
                decision_value=policy_score(record,indicator)
                decision=decision_value>cut
                decision_s=perf_counter()-timer
                fixed,detail=refined(case,ref,obs,initial,record,optimizer)
                empty=dict(preprocess_s=0.,refinement_s=0.,evaluations=0,optimizer_iterations=0,
                           likelihood_improvement=np.nan,last_update=np.nan,refinement_termination="skipped",likelihood_finite=False)
                if decision and adaptive_cap!=DEADLINE:
                    adaptive,chosen_detail=refined(case,ref,obs,initial,record,optimizer,adaptive_cap)
                else:
                    adaptive,chosen_detail=(fixed,detail) if decision else (initial,empty)
                outputs=[]
                for label,trigger,x,d,cap in (("feature_only",False,initial,empty,0.),
                                              ("fixed_refinement",True,fixed,detail,DEADLINE),
                                              ("adaptive_refinement",decision,adaptive,chosen_detail,adaptive_cap)):
                    gate_s=decision_s if label=="adaptive_refinement" else 0.
                    runtime=record["runtime_s"]+d["refinement_s"]+d["preprocess_s"]+gate_s
                    outputs.append(dict(**identities(obs),method=label,variant=choice[0],estimator=choice[1],
                                     trigger=trigger,indicator=indicator,score=decision_value,decision_s=gate_s,
                                     runtime_s=runtime,cap_s=cap,overshoot_s=max(0.,runtime-cap) if trigger else 0.,
                                     scanner_setup_s=case.setup,reference_s=ref["common_s"],method_setup_s=model_cost,
                                     finite=bool(np.isfinite(x).all()),**d,**metric(x,obs["gt"],case.points)))
                append_rows(out/"selective_refinement.csv",outputs)
                if obs["target"]==300_000 or obs["repeat"]==2:
                    benchmark_conventional(case,ref,obs,settings,out)
            print(name,"test",pose,flush=True)
        # Oracle is a separate diagnostic, using its own feature Jacobian and observations.
        for pose in ("tz_plus5","rx_plus5","combined_2"):
            for obs in case.observations(pose,[(300_000,2)],0.,"test",ref="R0"):
                r0=refs["R0"]
                t=clock()
                x=original_initial(case,r0,obs)["jacobian"]
                feature_s=clock()-t
                fit0=fit(objective(case,r0,obs),x,optimizer,budget=100,deadline=.060)
                append_rows(out/"oracle_comparison.csv",[dict(**identities(obs),method="original_feature",runtime_s=feature_s,
                    finite=True,**metric(x,obs["gt"],case.points)),dict(**identities(obs),method="original_feature_refine",
                    runtime_s=feature_s+fit0["elapsed"],finite=fit0["finite"],**metric(fit0["x"],obs["gt"],case.points))])
        del case,refs,geo,models,development_data
        cp.get_default_memory_pool().free_all_blocks()
    write_json(out/"pilot_complete.json",{"status":"PASS","policies":applied})
