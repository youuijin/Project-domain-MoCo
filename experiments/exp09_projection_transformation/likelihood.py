"""Pure projection-domain Poisson likelihood, mass and matched pose pilot."""
import csv
import json

import cupy as cp
import numpy as np
from scipy.optimize import minimize

from simulation_environment.common import write_json
from ..exp01_motion_modeling.run import clock, memory, rigid, sample, vector
from ..exp03_conventional_comparison import run as exp3
from ..exp04_accelerated_estimation.gradient import fit
from ..exp04_accelerated_estimation.run import Case, identities, metric, objective, original_initial
from ..exp06_learned_motion_update.run import proposal, step
from motion import KeyframedMotion, MotionKeyframe, motion_integration_edges
from .geometry import inverse, line_coordinates
from .validate import FINE_STEPS, HERE, SEED, Table, draw, save, support_box

COUNTS=(30000,300000,1500000)
BACKGROUND=.002
STATIC=("rx_plus5","combined_1")
FIT_LIMIT=35


def design(pose):
    p=np.asarray(pose)/9.
    i,j=np.triu_indices(6)
    return np.concatenate((p,p[...,i]*p[...,j]),axis=-1)


def rows(name):
    with (HERE/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def gate():
    data=rows("interpolation_accuracy")
    deriv=rows("derivative_validation")
    a=[r for r in data if r["stage"]=="Vision600_fine" and r["band"]=="all" and r["method"]=="linear"]
    d=[float(r["relative_l2"]) for r in deriv if r["stage"]=="Vision600_fine" and
       r["pose"]!="identity" and r["method"]=="linear"]
    passed=len(a)==6 and len(d)==24 and max(float(r["relative_l2"]) for r in a)<=.035 and         np.median(d)<=.27 and sum(int(r["positive_to_zero"]) for r in a)==0
    write_json(HERE/"sparse_gate.json",dict(passed=bool(passed),criterion="fine linear: max value L2 <= .035, median held-out derivative L2 <= .27, zero teacher-positive losses",
         max_l2=max(float(r["relative_l2"]) for r in a),derivative_median=float(np.median(d))))
    return passed


def query(table, end, x, center):
    return table.query(line_coordinates(*inverse(end,x,center)),"linear")[0]


def reference_table(case,ref,extended):
    s=case.scanner
    image=ref["image"]
    support=support_box(image,s.grid.spacing,s.grid.origin)
    table=Table(s.op,image,(170,180,.70),FINE_STEPS,support)
    if extended:
        table.outer=Table(s.op,image,(250,480,1.50),(144,3.,4.,.04),support)
    return table


def sample_sum(table, end, x, center):
    total=0.
    for start in range(0,len(end[0]),220000):
        rates=query(table,tuple(a[start:start+220000] for a in end),x,center)
        total+=float(rates.sum(dtype=cp.float64))
    return total


def stream_mass(case, ref, table, x):
    """Sum all native interpolated rates. A separately certified bound prunes zero LORs."""
    s=case.scanner
    support=cp.argwhere(ref["image"]>0)
    physical=support*cp.asarray(s.grid.spacing)+cp.asarray(s.grid.origin)-cp.asarray(case.center)
    radius=float(cp.linalg.norm(physical,axis=1).max())+2*np.linalg.norm(s.grid.spacing)
    pose=rigid(x,case.center).matrix()
    center=pose[:3,:3]@case.center+pose[:3,3]
    limit=radius+np.linalg.norm(center[:2])
    keep=s.line_radius[s.v,s.r] < limit
    vr=(s.v[keep]*s.nr+s.r[keep])*s.np
    total=0.
    group=max(1,215000//s.np)
    planes=np.arange(s.np)
    for start in range(0,len(vr),group):
        idx=(vr[start:start+group,None]+planes).ravel()
        rates=query(table,s.endpoints(idx),x,case.center)
        total+=float(rates.sum(dtype=cp.float64))
    return total,int(keep.sum()*s.np)


class MassModel:
    def __init__(self,case,ref,table,rng):
        self.case=case
        self.table=table
        self.ref=ref
        self.nominal=case.scanner.mass(ref["image"])
        self.end=case.scanner.endpoints(draw(case.scanner,262144,rng))
        self.large=case.scanner.endpoints(draw(case.scanner,1048576,rng))
        self.steady=self.raw(np.zeros(6),False)
        self.large_steady=self.raw(np.zeros(6),True)
        self.large_teacher_zero=self.exact_inverse(np.zeros(6))
        axes=np.eye(6)*7
        training=np.concatenate((axes,-axes,rng.uniform(-9,9,(32,6))))
        targets=np.array([self.raw(x,False)/self.steady-1 for x in training])
        design_matrix=design(training)
        self.coef=np.linalg.solve(design_matrix.T@design_matrix+2e-5*np.eye(27),design_matrix.T@targets)

    def raw(self,x,large=False):
        return sample_sum(self.table,self.large if large else self.end,x,self.case.center)

    def monte_carlo(self,x,large=False):
        return self.nominal*self.raw(x,large)/(self.large_steady if large else self.steady)

    def exact_inverse(self,x):
        end=inverse(self.large,x,self.case.center)
        return float(self.case.scanner.op(end)(self.ref["image"]).sum(dtype=cp.float64))

    def __call__(self,x):
        return self.nominal*(1+design(x)@self.coef)


def save_likelihood(case, **items):
    defaults=dict(phantom=case.case,section="",pose="",method="",background="",count="",seed="",sampled_lors="",
         total_mass="",reference_mass="",relative_mass_error="",relative_B_sample_error="",derivative_mass_ratio_error="",
         nll_change_per_count="",nll_error_per_count="",uncovered_occupied="",zero_occupied="",zero_counts_fraction="",
         end_to_end_s="",setup_s="")
    defaults.update(items)
    save("likelihood_comparison",[defaults])


def mass_checks(case,ref,table,mass):
    poses={key:case.poses[key][1] for key in ("rz_plus5","combined_2","combined_3")}
    poses["edge_probe"]=np.array([-8.,7,-10,8,-8,9])
    poses["stationary"]=np.zeros(6)
    derivatives={}
    for name,x in poses.items():
        s=case.scanner
        t=clock()
        exact=s.mass(s.warp(ref["image"],rigid(x,case.center)))
        t_exact=clock()-t
        match_B=mass.nominal*mass.exact_inverse(x)/mass.large_teacher_zero
        d=np.array([.2,-.25,.35,-.4,.4,.35])
        exact_gradient=(s.mass(s.warp(ref["image"],rigid(x+d,case.center)))-
                        s.mass(s.warp(ref["image"],rigid(x-d,case.center))))/2
        variants=[("quadratic_mass",mass,0),("sampled_262144",mass.monte_carlo,len(mass.end[0])),
                  ("sampled_1048576",lambda q:mass.monte_carlo(q,True),len(mass.large[0]))]
        if case.case=="brainweb" and name in ("stationary","combined_2"):
            t=clock()
            total,n=stream_mass(case,ref,table,x)
            save_likelihood(case,section="mass",pose=name,method="full_interpolated_native_sum",sampled_lors=n,
                 total_mass=total,reference_mass=exact,relative_mass_error=total/exact-1,
                 relative_B_sample_error=total/match_B-1,end_to_end_s=clock()-t)
        save_likelihood(case,section="mass",pose=name,method="A_sensitivity_warp",total_mass=exact,
                        reference_mass=exact,relative_mass_error=0.,end_to_end_s=t_exact)
        for method,fun,n in variants:
            t=clock()
            total=fun(x)
            elapsed=clock()-t
            gradient=(fun(x+d)-fun(x-d))/2
            error=(gradient-exact_gradient)/exact
            save_likelihood(case,section="mass",pose=name,method=method,sampled_lors=n,total_mass=total,
                 reference_mass=exact,relative_mass_error=total/exact-1,relative_B_sample_error=total/match_B-1,
                 derivative_mass_ratio_error=error,end_to_end_s=elapsed)
            if method=="quadratic_mass":
                derivatives[name]=(abs(total/exact-1),abs(error))
    return all(a<=.002 and b<=.00075 for a,b in derivatives.values())


class Likelihood:
    def __init__(self,case,ref,table,mass,obs):
        self.case=case
        self.end=case.scanner.endpoints(obs["idx"])
        self.table=table
        self.mass=mass
        self.y=obs["y"].astype(cp.float64)
        self.scale=obs["target"]*(1-obs["bg"])/ref["alpha_base"]
        self.bg=obs["target"]*obs["bg"]/case.scanner.nvalid
        self.target=obs["target"]
        self.calls=0

    def rates(self,x):
        self.calls+=1
        return query(self.table,self.end,x,self.case.center)*self.scale+self.bg

    def total(self,x):
        return self.mass(x)*self.scale+self.bg*self.case.scanner.nvalid

    def value(self,x):
        rates=self.rates(x)
        if bool(cp.any(~cp.isfinite(rates)|(rates<=0))):
            return np.inf
        return float((self.total(x)-cp.dot(self.y,cp.log(rates)))/self.target)

    def differential(self,x,with_hessian=False):
        base=self.rates(x)
        if bool(cp.any(~cp.isfinite(base)|(base<=0))):
            return np.inf,None,None
        h=.25
        directions=np.eye(6)*h
        rates=[]
        masses=[]
        for direction in directions:
            plus,minus=x+direction,x-direction
            rp,rm=self.rates(plus),self.rates(minus)
            rates.append((rp-rm)/(2*h))
            masses.append((self.total(plus)-self.total(minus))/(2*h))
        j=cp.stack(rates,axis=1)
        if not bool(cp.all(cp.isfinite(j))):
            return np.inf,None,None
        value=float((self.total(x)-cp.dot(self.y,cp.log(base)))/self.target)
        grad=(np.asarray(masses)-cp.asnumpy((self.y/base)@j))/self.target
        curvature=None
        if with_hessian:
            weighted=j*(cp.sqrt(self.y)/base)[:,None]
            curvature=cp.asnumpy(weighted.T@weighted)/self.target
            curvature+=np.eye(6)*max(1e-9,.025*np.trace(curvature)/6)
        return value,grad,curvature


def nll_diagnostics(case,table,ref,mass,obs,x,pure_only=False):
    ob=Likelihood(case,ref,table,mass,obs)
    exact_obj=objective(case,ref,obs)
    end=ob.end
    base=np.zeros(6)
    exact_base=exact_obj.calculate(base)[0]
    exact_at=exact_obj.calculate(x)[0]
    x_label=obs.get("pose","")
    methods=("C_pure",) if pure_only else ("A_exact","B_exact_occupied_hybrid_mass","C_interpolated_occupied_hybrid_mass","C_pure")
    for method in methods:
        t=clock()
        def eval_pose(q):
            if method=="A_exact":
                return exact_obj.calculate(q)[0],0,0,0.
            rates=(case.scanner.op(inverse(end,q,case.center))(ref["image"])*ob.scale+ob.bg
                   if method.startswith("B") else ob.rates(q))
            total=(ob.total(q) if method=="C_pure" else
                   case.scanner.mass(case.scanner.warp(ref["image"],rigid(q,case.center)))*ob.scale+
                   ob.bg*case.scanner.nvalid)
            missing=~cp.isfinite(rates)
            zero=(rates<=0)&~missing
            n_missing,n_zero=int(missing.sum()),int(zero.sum())
            loss=float(ob.y[zero|missing].sum())/float(ob.y.sum())
            val=np.inf if n_missing+n_zero else float((total-cp.dot(ob.y,cp.log(rates)))/ob.target)
            return val,n_missing,n_zero,loss
        value,missing,zero,loss=eval_pose(x)
        offset,*_=eval_pose(base)
        change=value-offset if np.isfinite(value) and np.isfinite(offset) else np.nan
        report_method="C_pure_quartic_mass" if pure_only else method
        save_likelihood(case,section="occupied",pose=x_label,method=report_method,background=obs["bg"],count=obs["target"],
             seed=obs["seed"],nll_change_per_count=change,nll_error_per_count=value-exact_at,
             uncovered_occupied=missing,zero_occupied=zero,zero_counts_fraction=loss,end_to_end_s=(clock()-t)/2)
    exact_change=exact_at-exact_base
    pure_change=ob.value(x)-ob.value(base)
    return np.isfinite(pure_change) and abs(pure_change-exact_change)<=max(.0004,.30*abs(exact_change))


def interp_optimize(ob,x,few):
    bound=getattr(ob.mass,"bound",15.)
    x=np.clip(x,-bound,bound)
    if few:
        for _ in range(3):
            value,g,h=ob.differential(x,True)
            if g is None:
                return x,False
            update=np.linalg.solve(h,g)
            for scale in (.8,.4,.2):
                candidate=np.clip(x-scale*update,-bound,bound)
                if ob.value(candidate)<=value:
                    x=candidate
                    break
        return x,np.isfinite(ob.value(x))
    best=[ob.value(x),x.copy()]
    if not np.isfinite(best[0]):
        return x,False
    def fun(candidate):
        val,g,_=ob.differential(candidate)
        if g is None:
            return 1e6,np.zeros(6)
        if val<best[0]:
            best[:]=val,candidate.copy()
        return val,g
    minimize(fun,x,jac=True,method="L-BFGS-B",bounds=[(-bound,bound)]*6,
             options={"maxfun":FIT_LIMIT,"maxiter":FIT_LIMIT,"ftol":2e-8,"gtol":2e-6})
    return best[1],True


def estimate(case,ref,table,mass,prop,obs,allow,setup,previous=None):
    t=clock()
    feature=original_initial(case,ref,obs)["jacobian"]
    feature_s=clock()-t
    for init,x in (("identity",np.zeros(6)),("feature",feature),*([("previous_estimate",previous)] if previous is not None else [])):
        for method in ("exact_sparse","local_fisher_3","interpolated","interpolated_few_step"):
            if method.startswith("interpolated") and not allow:
                continue
            t=clock()
            calls=0
            if method.startswith("interpolated"):
                ob=Likelihood(case,ref,table,mass,obs)
                final,finite=interp_optimize(ob,x,method.endswith("few_step"))
                calls=ob.calls
            else:
                ob=objective(case,ref,obs)
                if method=="exact_sparse":
                    out=fit(ob,x,"analytic",budget=85,reuse_initial=True)
                    final,finite=out["x"],out["finite"]
                    calls=ob.warp_calls
                else:
                    final=np.clip(x,-18,18)
                    finite=True
                    for _ in range(3):
                        _,g,h,*_=step(case,ref,ob,final,prop)
                        if g is None:
                            finite=False
                            break
                        final=np.clip(final-.75*np.linalg.solve(h,g),-18,18)
                    calls=ob.warp_calls
            elapsed=clock()-t+(feature_s if init=="feature" else 0.)
            save("motion_estimation",[dict(**identities(obs),method=method,initializer=init,finite=finite,
                 **metric(final if finite else np.full(6,np.nan),obs["gt"],case.points),
                 initial_tre_mm=metric(x,obs["gt"],case.points)["tre_mm"],runtime_s=elapsed,
                 reference_setup_s=setup[method],calls=calls)])
    prior=case.previous.get((obs["pose"],obs["target"],obs["bg"],obs["repeat"]))
    if prior:
        choices=case.archive_rows.get((obs["pose"],obs["target"],obs["bg"],obs["repeat"]))
        if choices:
            row=choices
            keys=("tre_mm","translation_error_mm","rotation_geodesic_deg","error_tx","error_ty","error_tz","error_rx","error_ry","error_rz")
            save("motion_estimation",[dict(**identities(obs),method="archived_osem_registration",initializer="archive",finite=row["finite"],
                 **{k:row[k] for k in keys},initial_tre_mm="",runtime_s=row["end_to_end_s"],
                 reference_setup_s=row["reference_common_s"],calls=row["forward_projection_calls"])])


def temporal_pair(case,ref):
    s=case.scanner
    frames=json.loads(exp3.MOTION.read_text())["scenarios"]["gradual"]["keyframes"]
    path=KeyframedMotion([MotionKeyframe(**f) for f in frames],center_mm=case.center)
    out=[]
    for frame in (29,30):
        edges=motion_integration_edges(path,[frame,frame+1.],.25)
        mixed=cp.zeros_like(case.image)
        for a,b in zip(edges[:-1],edges[1:]):
            mixed+=s.warp(case.image,path((a+b)/2))*(b-a)
        raw,dist,_=s.full(mixed,distribution=True)
        seed=SEED+300+frame
        idx,y=sample(s,dist,300000*raw[0]/case.base,np.random.default_rng(seed))
        out.append(dict(phantom=case.case,pose=f"gradual_{frame}",family="trajectory",gt=vector(path(frame+.5)),
             target=300000,bg=0.,repeat=0,seed=seed,observed=int(y.sum()),split="causal_pilot",reference="R1",idx=idx,y=y))
    prev,moving=out
    x=original_initial(case,ref,prev)["jacobian"]
    previous=fit(objective(case,ref,prev),x,"analytic",budget=85,reuse_initial=True)["x"]
    return moving,previous


def main():
    allowed_by_geometry=gate()
    all_status={}
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        archive=exp3.HERE/"results"/"shards"/name/"motion_estimation.csv"
        with archive.open() as f:
            case.archive_rows={(r["pose"],int(r["target"]),float(r["background_fraction"]),int(r["repeat"])):r
                               for r in csv.DictReader(f) if r["reference"]=="R1" and r["method"]=="B2_OSEM"}
        ref=case.refs(0.)[0]["R1"]
        s=case.scanner
        t=clock()
        _,cdf,_=s.full(ref["image"],distribution=True)
        prop=proposal(case,ref,cdf,16000)
        fisher_setup=clock()-t
        del cdf
        t=clock()
        table=reference_table(case,ref,True)
        table_setup=clock()-t
        save("runtime_memory",[dict(stage="R1",phantom=name,method="fine_linear_two_level_reference_table",seconds=table_setup,
                                    table_bytes=table.data.nbytes+table.outer.data.nbytes,**memory())])
        t=clock()
        mass=MassModel(case,ref,table,np.random.default_rng(SEED+22))
        mass_setup=clock()-t
        save_likelihood(case,section="setup",method="quadratic_mass_fitting",setup_s=mass_setup)
        allowed_by_mass=mass_checks(case,ref,table,mass)
        # The likelihood gate uses one independent development observation per condition.
        likelihood_pass={}
        for bg in (0.,BACKGROUND):
            dev=next(case.observations("dev_combined",[(300000,0)],bg,"development"))
            likelihood_pass[bg]=bool(nll_diagnostics(case,table,ref,mass,dev,dev["gt"]))
        all_status[name]=dict(geometry=bool(allowed_by_geometry),mass=bool(allowed_by_mass),
                              true_only_likelihood=likelihood_pass[0.],controlled_background_likelihood=likelihood_pass[BACKGROUND])
        write_json(HERE/"estimation_gate.json",all_status)
        setup=dict(exact_sparse=ref["common_s"],local_fisher_3=ref["common_s"]+fisher_setup,
                   interpolated=ref["common_s"]+table_setup+mass_setup,
                   interpolated_few_step=ref["common_s"]+table_setup+mass_setup)
        for name_pose in STATIC:
            for bg in (0.,BACKGROUND):
                for obs in case.observations(name_pose,[(n,0) for n in COUNTS],bg,"test"):
                    nll_diagnostics(case,table,ref,mass,obs,obs["gt"])
                    allow=allowed_by_geometry and allowed_by_mass and likelihood_pass[bg]
                    estimate(case,ref,table,mass,prop,obs,allow,setup)
        if name=="brainweb":
            moving,previous=temporal_pair(case,ref)
            estimate(case,ref,table,mass,prop,moving,allowed_by_geometry and allowed_by_mass and likelihood_pass[0.],setup,previous)
        print(name,"likelihood and matched estimation complete",flush=True)
        del table,mass,case
        cp.get_default_memory_pool().free_all_blocks()
    write_json(HERE/"likelihood_complete.json",all_status)


if __name__=="__main__":
    main()
