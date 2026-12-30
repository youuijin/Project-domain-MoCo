"""Compact methodology pilot using the archived Vision 600 replay."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from simulation_environment.common import write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid, sample
from ..exp04_accelerated_estimation.gradient import fit
from ..exp04_accelerated_estimation.run import Case, identities, metric, objective, original_initial

HERE=Path(__file__).resolve().parent
BUDGETS=(1,2,3,5)
SEED=5102027


def fisher(case,ref,bg,rng):
    """Importance-sampled native Poisson information using Exp. 2's J.T/J rule."""
    from ..exp02_projection_compression.compression import STEP
    start=clock()
    scanner=case.scanner
    image=ref["image"]
    _,cdf,_=scanner.full(image,distribution=True)
    idx,w=sample(scanner,cdf,160_000,rng,80_000)
    op=scanner.op(scanner.endpoints(idx))
    moved=[(scanner.warp(image,rigid(d*STEP,case.center))-
            scanner.warp(image,rigid(-d*STEP,case.center)))/(2*STEP) for d in np.eye(6)]
    alpha=300000*(1-bg)/ref["alpha_base"]
    raw=op(image)
    rates=alpha*raw+300000*bg/scanner.nvalid
    j=cp.stack([alpha*op(x) for x in moved],axis=1)
    weights=w/(160000*raw/ref["alpha_base"]+80000/scanner.nvalid)
    q=cp.sqrt(cp.where(rates>0,weights/cp.maximum(rates,1e-25),0))
    weighted=j*q[:,None]
    information=cp.asnumpy(weighted.T@weighted)
    c=np.array([scanner.mass(x) for x in moved])*alpha
    return moved,information,c,clock()-start


def physical(out):
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        for bg in (0.,.002):
            refs,_=case.refs(bg)
            ref=refs["R1"]
            derivatives,info,c,setup=fisher(case,ref,bg,np.random.default_rng(SEED))
            damping=.025*np.trace(info)/6
            inverse=np.linalg.inv(info+damping*np.eye(6))
            lr=1/(np.trace(info)/6+damping)
            for pose in (("tz_plus5","rx_plus5","combined_1") if bg else ("tz_plus5","rx_plus5","combined_1","combined_3")):
                for obs in case.observations(pose,[(300000,2),(300000,3)],bg,"test"):
                    starts=original_initial(case,ref,obs)
                    result=[]
                    def add(method,init,n,x,t,fw,bw,reason):
                        result.append(dict(**identities(obs),method=method,initialization=init,updates=n,runtime_s=t,
                                           fisher_setup_s=setup if "fisher" in method or method=="score" else 0.,
                                           forward_calls=fw,backward_calls=bw,status=reason,
                                           initial_tre_mm=metric(starts[init],obs["gt"],case.points)["tre_mm"] if init in starts else "",
                                           **metric(x,obs["gt"],case.points)))
                    start=clock()
                    ob=objective(case,ref,obs)
                    rates=ob.op(ref["image"])*ob.scale+ob.bg
                    if bool(cp.all(rates>0)):
                        score=cp.asnumpy(cp.stack([cp.sum(ob.op(d)*ob.scale*ob.y/rates,dtype=cp.float64) for d in derivatives]))-c
                        x=np.clip(inverse@score,-18,18)
                    else:
                        x=np.full(6,np.nan)
                    add("score","identity",1,x,clock()-start,7,0,"finite" if np.isfinite(x).all() else "zero support")
                    for label,initial in starts.items():
                        for method in ("gradient_descent","fixed_fisher","damped_fisher","lbfgs"):
                            if method=="lbfgs":
                                for n in BUDGETS:
                                    start=clock()
                                    ob=objective(case,ref,obs)
                                    data=fit(ob,initial,"analytic",budget=60,reuse_initial=True,max_updates=n)
                                    add(method,label,len(data["accepted"]),data["x"],clock()-start,len(data["trace"]),
                                        ob.backward_calls,data["status"])
                                continue
                            start=clock()
                            ob=objective(case,ref,obs)
                            x=np.clip(initial,-18,18)
                            for n in range(1,6):
                                value,g=ob.calculate(x,"analytic")
                                if g is None:
                                    x=np.full(6,np.nan)
                                else:
                                    direction=lr*g if method=="gradient_descent" else inverse@g
                                    x=np.clip(x-(.5 if method=="damped_fisher" else 1.)*direction*ob.target,-18,18)
                                if n in BUDGETS:
                                    add(method,label,n,x,clock()-start,n,ob.backward_calls,
                                        "finite" if np.isfinite(x).all() else "zero support")
                                if not np.isfinite(x).all():
                                    for remaining in BUDGETS:
                                        if remaining>n:
                                            add(method,label,remaining,x,clock()-start,n,ob.backward_calls,"zero support")
                                    break
                    append_rows(out/"physical_optimizer_results.csv",result)
            print(name,bg,"physical complete",flush=True)
            del refs,derivatives
        del case
        cp.get_default_memory_pool().free_all_blocks()


def local_fisher(out,robustness=False):
    """A bounded current-pose Fisher pilot on a fixed importance sample."""
    from ..exp02_projection_compression.compression import STEP
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        scanner=case.scanner
        start=clock()
        _,cdf,_=scanner.full(ref["image"],distribution=True)
        idx,w=sample(scanner,cdf,9000,np.random.default_rng(SEED+1),7000)
        sparse=scanner.op(scanner.endpoints(idx))
        weights=w/(9000*sparse(ref["image"])/ref["alpha_base"]+7000/scanner.nvalid)
        setup=clock()-start
        for pose in ("tz_plus5","rx_plus5","combined_1"):
            counts=(30000,1500000) if robustness else (300000,)
            design=[(n,i) for n in counts for i in (2,3)]
            for obs in case.observations(pose,design,0.,"test"):
                start=clock()
                x=original_initial(case,ref,obs)["jacobian"]
                x=np.clip(x,-18,18)
                initial=metric(x,obs["gt"],case.points)["tre_mm"]
                ob=objective(case,ref,obs)
                result=[]
                calls=0
                budgets=(3,) if robustness else BUDGETS
                for n in range(1,max(budgets)+1):
                    _,g=ob.calculate(x,"analytic")
                    calls+=1
                    if g is None:
                        x=np.full(6,np.nan)
                    else:
                        raw=sparse(scanner.warp(ref["image"],rigid(x,case.center)))*ob.scale
                        j=[]
                        for d in np.eye(6)*STEP:
                            a=scanner.warp(ref["image"],rigid(x+d,case.center))
                            b=scanner.warp(ref["image"],rigid(x-d,case.center))
                            j.append(sparse(a-b)*ob.scale/(2*STEP))
                        calls+=7
                        # The floor regularizes the metric only. Objective and
                        # gradient are evaluated with the original pure model.
                        floor=.002*obs["target"]/scanner.nvalid
                        j=cp.stack(j,axis=1)*cp.sqrt(weights/cp.maximum(raw,floor))[:,None]
                        info=cp.asnumpy(j.T@j)
                        beta=.025*np.trace(info)/6
                        delta=np.linalg.solve(info+beta*np.eye(6),g*ob.target)
                        x=np.clip(x-.75*delta,-18,18)
                    remaining=(n,) if np.isfinite(x).all() and n in budgets else ()
                    if not np.isfinite(x).all():
                        remaining=tuple(budget for budget in budgets if budget>=n)
                    for budget in remaining:
                        result.append(dict(**identities(obs),method="local_fisher",initialization="jacobian",updates=budget,
                                           runtime_s=clock()-start,fisher_setup_s=setup,forward_calls=calls,
                                           backward_calls=ob.backward_calls,status="finite" if np.isfinite(x).all() else "zero support",
                                           initial_tre_mm=initial,**metric(x,obs["gt"],case.points)))
                    if not np.isfinite(x).all():
                        break
                append_rows(out/("count_robustness.csv" if robustness else "physical_optimizer_results.csv"),result)
        del case,ref,scanner,sparse
        cp.get_default_memory_pool().free_all_blocks()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("physical","network","field","local_fisher","robustness","report"))
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    marker=a.output/"progress.json"
    current=json.loads(marker.read_text()) if marker.exists() else {}
    try:
        if a.stage=="physical":
            physical(a.output)
        elif a.stage=="local_fisher":
            local_fisher(a.output)
        elif a.stage=="robustness":
            local_fisher(a.output,robustness=True)
        else:
            from . import compact
            getattr(compact,a.stage)(a.output)
    except Exception as exc:
        current[a.stage]=f"{type(exc).__name__}: {exc}"
        write_json(marker,current)
        raise
    current[a.stage]="complete"
    write_json(marker,current)


if __name__=="__main__":
    main()
