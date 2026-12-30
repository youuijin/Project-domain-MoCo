"""Validate a fused implementation and test the pilot's capture sensitivity."""
import json
import argparse
from itertools import combinations_with_replacement
import numpy as np
import cupy as cp

from simulation_environment.common import write_json
from ..exp01_motion_modeling.run import clock, rigid
from ..exp04_accelerated_estimation.gradient import fit
from ..exp04_accelerated_estimation.run import Case, identities, metric, objective, original_initial
from .fast_lookup import FusedLikelihood, TiledFusedLikelihood
from .likelihood import (BACKGROUND, COUNTS, MassModel, Likelihood, interp_optimize, nll_diagnostics,
                         reference_table, save_likelihood, temporal_pair)
from .validate import HERE, SEED, save


TERMS=[np.array(list(combinations_with_replacement(range(6),degree))) for degree in range(1,5)]


def basis(x):
    normalized=np.asarray(x)/14.
    return np.concatenate([np.prod(normalized[...,indices],axis=-1) for indices in TERMS],axis=-1)


class WideMass:
    def __init__(self,sampled,case,ref,record=True):
        self.bound=14.
        self.sampled=sampled
        rng=np.random.default_rng(SEED+91)
        train=np.concatenate((rng.uniform(-14,14,(220,6)),rng.uniform(-7,7,(110,6)), 
                              np.eye(6)*12,-np.eye(6)*12,np.eye(6)*6,-np.eye(6)*6))
        x=basis(train)
        y=np.array([sampled.monte_carlo(p,True)/sampled.nominal-1 for p in train])
        self.coeff=np.linalg.solve(x.T@x+1e-4*np.eye(x.shape[1]),x.T@y)
        probes={"novel_tilt":np.array([9.2,-10.4,8.3,-8.1,7.7,-7.2]),
                "novel_axial":np.array([0.,0,-12,0,0,0]),
                "novel_small":np.array([-4.1,3.3,4.6,4.3,-4.7,-4.]),
                "novel_small_edge":np.array([6.2,-6.4,6.6,6.8,-6.7,6.5]),
                "novel_rot_y":np.array([0.,0,0,0,-6.,0]),
                "novel_z":np.array([0.,0,5.3,0,0,0])}
        s=case.scanner
        errors={}
        for name,pose in probes.items():
            def warp_mass(q):
                return s.mass(s.warp(ref["image"],rigid(q,case.center)))
            exact=warp_mass(pose)
            delta=np.array([.21,-.24,.36,-.41,.38,.3])
            exact_derivative=(warp_mass(pose+delta)-warp_mass(pose-delta))/2
            t=clock()
            total=self(pose)
            runtime=clock()-t
            err=total/exact-1.
            derr=((self(pose+delta)-self(pose-delta))/2-exact_derivative)/exact
            errors[name]=bool(abs(err)<=.002 and abs(derr)<=.00075)
            if record:
                save_likelihood(case,section="mass",pose=name,method="wide_quartic_mass",sampled_lors=len(sampled.large[0]),
                     total_mass=total,reference_mass=exact,relative_mass_error=err,derivative_mass_ratio_error=derr,end_to_end_s=runtime)
        self.passed=all(errors.values())
        if not self.passed:
            self.bound=7.
            self.passed=all(passed for name,passed in errors.items() if np.max(np.abs(probes[name]))<=self.bound)
        self.errors=errors

    def __call__(self,x):
        return self.sampled.nominal*(1+basis(x)@self.coeff)


def verify(fast, standard, x, case, obs, tiled):
    slope=np.array([.3,-.2,.4,.45,-.5,.35],dtype=np.float32)
    slope/=np.linalg.norm(slope)
    base=standard.rates(x)
    value,jac=fast.launch(x,True)
    dx=.0125
    left,right=[standard.rates(x+sign*dx*slope) for sign in (-1,1)]
    derivative=(right-left)/(2*dx)
    active=cp.isfinite(base)&cp.isfinite(value)
    rate_error=float(cp.linalg.norm((value-base)[active])/cp.linalg.norm(base[active]))
    valid=active&cp.isfinite(derivative)&cp.all(cp.isfinite(jac),axis=1)
    measured=jac@cp.asarray(slope)
    deriv_error=float(cp.linalg.norm((measured-derivative)[valid])/cp.linalg.norm(derivative[valid]))
    t=clock()
    for _ in range(8):
        fast.launch(x,True)
    fast_s=(clock()-t)/8
    t=clock()
    for _ in range(8):
        standard.rates(x)
    standard_s=(clock()-t)/8
    save("tiled_validation" if tiled else "fused_validation",[dict(phantom=case.case,seed=obs["seed"],n=len(base),finite_joint=int(active.sum()),
         relative_rate_error=rate_error,small_step_relative_derivative_error=deriv_error,
         fused_value_and_gradient_s=fast_s,standard_value_s=standard_s)])
    return rate_error<=.0005 and deriv_error<=.16


def capture(case,ref,fast,obs,feature):
    rng=np.random.default_rng(SEED+711)
    for shift in (0.,3.,6.,9.):
        for k in range(2 if shift else 1):
            offset=rng.normal(size=6)
            offset/=np.linalg.norm(offset)
            init=feature+shift*offset
            for method in ("fused_few_step","exact_sparse"):
                t=clock()
                actual_init=np.clip(init,-fast.mass.bound,fast.mass.bound) if method=="fused_few_step" else init
                if method=="exact_sparse":
                    result=fit(objective(case,ref,obs),actual_init,"analytic",budget=85,reuse_initial=True)
                    out,ok=result["x"],result["finite"]
                else:
                    out,ok=interp_optimize(fast,actual_init,True)
                elapsed=clock()-t
                save("capture_range",[dict(phantom=case.case,seed=obs["seed"],method=method,
                     imposed_offset_native_units=shift,trial=k,initial_tre_mm=metric(actual_init,obs["gt"],case.points)["tre_mm"],
                     finite=ok,tre_mm=metric(out if ok else np.full(6,np.nan),obs["gt"],case.points)["tre_mm"],runtime_s=elapsed)])


def main(tiled=False):
    gates=json.loads((HERE/"estimation_gate.json").read_text())
    status={}
    likelihood_type=TiledFusedLikelihood if tiled else FusedLikelihood
    prefix="tiled_fused" if tiled else "fused"
    for name,items in gates.items():
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        t=clock()
        table=reference_table(case,ref,True)
        sampled=MassModel(case,ref,table,np.random.default_rng(SEED+22))
        mass=WideMass(sampled,case,ref,record=not tiled)
        setup=clock()-t+ref["common_s"]
        probe=next(case.observations("dev_combined",[(300000,0)],BACKGROUND if tiled else 0.,"development"))
        active=verify(likelihood_type(case,ref,table,mass,probe),Likelihood(case,ref,table,mass,probe),
                        np.array([2.2,-1.,2.,1.1,-1.7,2.8]),case,probe,tiled)
        status[name]=dict(kernel_pass=bool(active),quartic_mass_pass=bool(mass.passed),pose_box=mass.bound,
                          mass_checks=mass.errors)
        if active and items["geometry"] and mass.passed:
            for bg,label in ((0.,"true_only_likelihood"),(BACKGROUND,"controlled_background_likelihood")):
                if not items[label]:
                    continue
                calibration=next(case.observations("dev_combined",[(300000,0)],bg,"development"))
                passed=True if tiled else bool(nll_diagnostics(case,table,ref,mass,calibration,calibration["gt"],pure_only=True))
                status[name][label]=passed
                if not passed:
                    continue
                for name_pose in ("rx_plus5","combined_1"):
                    for obs in case.observations(name_pose,[(n,0) for n in COUNTS],bg,"test"):
                        if not tiled:
                            nll_diagnostics(case,table,ref,mass,obs,obs["gt"],pure_only=True)
                        t=clock()
                        x=original_initial(case,ref,obs)["jacobian"]
                        initialization=clock()-t
                        for method in (prefix+"_interpolated",prefix+"_few_step"):
                            t=clock()
                            ob=likelihood_type(case,ref,table,mass,obs)
                            result,ok=interp_optimize(ob,x,method.endswith("_few_step"))
                            elapsed=clock()-t+initialization
                            save("motion_estimation",[dict(**identities(obs),method=method,initializer="feature",finite=ok,
                                 **metric(result if ok else np.full(6,np.nan),obs["gt"],case.points),
                                 initial_tre_mm=metric(x,obs["gt"],case.points)["tre_mm"],runtime_s=elapsed,
                                 reference_setup_s=setup,calls=ob.calls)])
                        if not tiled and bg==0 and name_pose=="combined_1" and obs["target"]==300000:
                            capture(case,ref,FusedLikelihood(case,ref,table,mass,obs),obs,x)
            if name=="brainweb" and status[name].get("true_only_likelihood"):
                obs,previous=temporal_pair(case,ref)
                t=clock()
                feature=original_initial(case,ref,obs)["jacobian"]
                feature_s=clock()-t
                for initializer,x in (("previous_estimate",previous),("identity",np.zeros(6)),("feature",feature)):
                    for method in (prefix+"_interpolated",prefix+"_few_step"):
                        t=clock()
                        ob=likelihood_type(case,ref,table,mass,obs)
                        result,ok=interp_optimize(ob,x,method.endswith("_few_step"))
                        elapsed=clock()-t+(feature_s if initializer=="feature" else 0.)
                        save("motion_estimation",[dict(**identities(obs),method=method,initializer=initializer,finite=ok,
                             **metric(result if ok else np.full(6,np.nan),obs["gt"],case.points),
                             initial_tre_mm=metric(x,obs["gt"],case.points)["tre_mm"],runtime_s=elapsed,
                             reference_setup_s=setup,calls=ob.calls)])
        del case,ref,table,mass,sampled
        cp.get_default_memory_pool().free_all_blocks()
    write_json(HERE/(prefix+"_complete.json"),status)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tiled",action="store_true")
    main(parser.parse_args().tiled)
