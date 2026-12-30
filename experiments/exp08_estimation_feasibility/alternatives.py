"""Held-out nonlinear projection and exact-ordering matching diagnostics."""
import argparse
import csv
from pathlib import Path

import cupy as cp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from simulation_environment.common import write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock,rigid
from ..exp04_accelerated_estimation.run import Case,metric,original_initial,identities,objective
from ..exp04_accelerated_estimation.gradient import fit
from ..exp07_recurrent_projection_registration.spatial import Grid
from .physics import HERE,LAYOUTS

SEED=82811
COUNT=300000


def choose_layout():
    with (HERE/"representation_ceiling.csv").open() as f:
        measured=list(csv.DictReader(f))
    expected=4
    candidates=[]
    for layout in LAYOUTS:
        label="x".join(map(str,layout))
        rows=[r for r in measured if r["layout"]==label]
        scores=np.array([float(r["tre_mm"]) for r in rows])
        if len(rows)==expected and np.mean(scores<=1.)>=.75 and np.nanmedian(scores)<=.6:
            candidates.append((int(rows[0]["cells"]),layout))
    return min(candidates)[1] if candidates else None


def project(case,ref,grid,p):
    image=case.scanner.warp(ref["image"],rigid(p,case.center))
    return grid.exact(image).ravel().astype(np.float32)*(COUNT/ref["alpha_base"])


def poly(p):
    p=np.atleast_2d(p)/5
    i,j=np.triu_indices(6)
    return np.c_[p,p[:,i]*p[:,j]].astype(np.float32)


def ridge(x,y,penalty):
    return cp.linalg.solve(x.T@x+penalty*cp.eye(x.shape[1],dtype=x.dtype),x.T@y)


def kernel(p,q):
    return cp.exp(-cp.sum((p[:,None,:]-q[None,:,:])**2,axis=2)/18)


def poisson(rates,y):
    use=y>0
    restricted=rates[:,use]
    bad=cp.any(restricted<=0,axis=1)
    value=rates.sum(axis=1,dtype=cp.float64)-cp.log(cp.maximum(restricted,1e-30)).astype(cp.float64)@y[use]
    return cp.asnumpy(cp.where(bad,cp.inf,value/COUNT))


def relative(true,pred):
    return float(cp.linalg.norm(pred-true)/cp.maximum(cp.linalg.norm(true),1e-12))


def ordering(a,b):
    keep=np.isfinite(a)&np.isfinite(b)
    if np.count_nonzero(keep)<3:
        return np.nan
    v=rankdata(a[keep])
    w=rankdata(b[keep])
    return float(np.corrcoef(v,w)[0,1]) if np.std(v)>0 and np.std(w)>0 else np.nan


def run_nonlinear(layout):
    rng=np.random.default_rng(SEED)
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        grid=Grid(case.scanner,layout)
        t=clock()
        base=cp.asarray(project(case,ref,grid,np.zeros(6)))
        linear=[]
        for d in np.eye(6)*.5:
            linear.append(cp.asarray(project(case,ref,grid,d)-project(case,ref,grid,-d)))
        linear=cp.stack(linear)
        poses=rng.uniform(-5,5,(52,6)).astype(np.float32)
        train=cp.asarray(np.stack([project(case,ref,grid,x) for x in poses]))
        setup=clock()-t
        t=clock()
        delta=train-base
        design=cp.asarray(poly(poses))
        quadratic=ridge(design,delta,.01)
        ev,u=cp.linalg.eigh(delta@delta.T)
        n=16
        u=u[:,-n:]
        basis=(u.T@delta)/cp.sqrt(cp.maximum(ev[-n:],1e-10))[:,None]
        coeff=delta@basis.T
        ptrain=cp.asarray(poses)
        pc=ridge(design,coeff,.01)
        rbf=cp.linalg.solve(kernel(ptrain,ptrain)+.015*cp.eye(len(poses),dtype=cp.float32),coeff)
        fitting=clock()-t
        def predict(method,q):
            qp=cp.asarray(np.atleast_2d(q),dtype=cp.float32)
            if method=="linear":
                raw=base+qp@linear
            elif method=="quadratic":
                raw=base+cp.asarray(poly(q))@quadratic
            elif method=="pca_quadratic":
                raw=base+(cp.asarray(poly(q))@pc)@basis
            else:
                raw=base+(kernel(qp,ptrain)@rbf)@basis
            return cp.maximum(raw,0)
        for pose in ("combined_2","combined_3"):
            for obs in case.observations(pose,[(COUNT,4)],0.,"test"):
                y=grid.sample(obs["idx"],obs["y"]).ravel()
                x0=original_initial(case,ref,obs)["jacobian"]
                directions=rng.normal(size=(10,6))
                directions/=np.linalg.norm(directions,axis=1)[:,None]
                bank=np.clip(np.vstack([x0,x0+2.5*directions]),-18,18)
                assert not np.any(np.all(np.isclose(bank,obs["gt"]),axis=1))
                d=rng.normal(size=6); d/=np.linalg.norm(d)
                t=clock()
                exact=cp.asarray(project(case,ref,grid,obs["gt"]))
                exact_s=clock()-t
                a,b=[cp.asarray(project(case,ref,grid,obs["gt"]+h*d)) for h in (.1,-.1)]
                exact_derivative=(a-b)/.2
                t=clock()
                candidates=cp.asarray(np.stack([project(case,ref,grid,q) for q in bank]))
                bank_setup=clock()-t
                nll=poisson(candidates,y)
                for method in ("linear","quadratic","pca_quadratic","pca_rbf"):
                    t=clock()
                    pred=predict(method,obs["gt"])[0]
                    runtime=clock()-t
                    a,b=predict(method,np.stack([obs["gt"]+.1*d,obs["gt"]-.1*d]))
                    derivative=(a-b)/.2
                    values=poisson(predict(method,bank),y)
                    append_rows(HERE/"nonlinear_projection.csv",[dict(**identities(obs),layout="x".join(map(str,layout)),
                      method=method,fitting_s=fitting,teacher_setup_s=setup,reference_reconstruction_s=ref["common_s"],
                      exact_s=exact_s,predict_s=runtime,
                      projection_rel_l2=relative(exact,pred),derivative_rel_l2=relative(exact_derivative,derivative),
                      expected_count_rel_error=float((pred.sum()-exact.sum())/exact.sum()),
                      rank_correlation=ordering(nll,values),finite_candidates=int(np.isfinite(values).sum()),
                      exact_finite=int(np.isfinite(nll).sum()),candidate_count=len(bank))])
                # Cache only the small grouped bank for the separate matching pilot.
                np.savez_compressed(HERE/f"{name}_{pose}_bank.npz",rates=cp.asnumpy(candidates),
                                    candidates=bank,y=cp.asnumpy(y),truth=obs["gt"],seed=obs["seed"],
                                    bank_setup=bank_setup,layout=layout)
        np.savez_compressed(HERE/f"{name}_matching_train.npz",rates=cp.asnumpy(train),poses=poses,base=cp.asnumpy(base))
        print(name,"nonlinear complete",flush=True)
        del case,ref,grid,train,delta,basis,quadratic,linear,predict
        cp.get_default_memory_pool().free_all_blocks()
    write_json(HERE/"nonlinear_complete.json",dict(status="PASS",layout=layout,training_poses=52))


def compare_features(rates,y,shape):
    # Fixed physically interpretable marginals. Matching does not receive an
    # already-evaluated exact score or a pose label as predictor input.
    a=rates.reshape((-1,*shape))
    b=y.reshape(shape)
    annual=[]
    for keep in ((0,1),(0,2),(1,2),(2,3),(0,3)):
        axes=tuple(i for i in range(4) if i not in keep)
        u=a.sum(axis=tuple(i+1 for i in axes)).reshape(len(a),-1)
        v=b.sum(axis=axes).ravel()
        u=u/cp.maximum(u.sum(axis=1,keepdims=True),1)
        v=v/cp.maximum(v.sum(),1)
        annual.extend((cp.sum(cp.sqrt(u*v[None]),axis=1),cp.sum(cp.abs(u-v[None]),axis=1)))
    annual.append((rates.sum(axis=1)-y.sum())/COUNT)
    return cp.stack(annual,axis=1)


def matching(layout):
    for name in ("brainweb","shepp_logan"):
        rng=np.random.default_rng(SEED+311)
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        grid=Grid(case.scanner,layout)
        with np.load(HERE/f"{name}_matching_train.npz") as bank:
            rates=cp.asarray(bank["rates"])
            poses=bank["poses"]
        z=[]
        value=[]
        truth=[]
        z_pair=[]
        t=clock()
        for i in range(len(poses)):
            observation=cp.asarray(rng.poisson(cp.asnumpy(rates[i])),dtype=cp.float64)
            features=cp.asnumpy(compare_features(rates,observation,grid.shape))
            objective_value=poisson(rates,observation)
            good=np.flatnonzero(np.isfinite(objective_value))
            if len(good)<8:
                continue
            y=objective_value[good]-np.median(objective_value[good])
            z.extend(features[good])
            value.extend(y)
            # Only the training bank includes the known generating candidate.
            truth.extend(good==i)
            order=np.argsort(y)
            m=len(order)//3
            z_pair.extend(features[good[order[:m]]]-features[good[order[-m:]]])
        z=np.asarray(z,dtype=np.float64)
        assert len(z)>=100
        mu,sd=z.mean(0),np.maximum(z.std(0),1e-6)
        normalized=(z-mu)/sd
        matrix=np.c_[normalized,np.ones(len(normalized))]
        coeff=np.linalg.solve(matrix.T@matrix+np.eye(matrix.shape[1]),matrix.T@np.asarray(value))
        def logistic(x,y,balanced=False):
            weights=np.where(y>0,.5/y.mean(),.5/(1-y.mean())) if balanced else np.ones(len(y))
            def fun(w):
                z=x@w
                v=weights@(np.logaddexp(0,z)-y*z)+.5*np.sum(w*w)
                q=1/(1+np.exp(-np.clip(z,-40,40)))
                return v,x.T@(weights*(q-y))+w
            return minimize(fun,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B").x
        pair=np.asarray(z_pair)/sd
        rank=logistic(np.r_[pair,-pair],np.r_[np.ones(len(pair)),np.zeros(len(pair))])
        classifier=logistic(matrix,np.asarray(truth,dtype=float),balanced=True)
        training=clock()-t
        fitted=np.stack([coeff,np.r_[-rank,0.],-classifier],axis=1)
        np.savez(HERE/f"{name}_matching_cost_model.npz",weights=fitted,mean=mu,scale=sd)
        weights=cp.asarray(fitted)
        for pose in ("combined_2","combined_3"):
            with np.load(HERE/f"{name}_{pose}_bank.npz") as state:
                bank=cp.asarray(state["rates"])
                y=cp.asarray(state["y"])
                poses=state["candidates"]
                gt=state["truth"]
                seed=int(state["seed"])
                bank_setup=float(state["bank_setup"])
            t=clock()
            exact=poisson(bank,y)
            exact_s=clock()-t
            t=clock()
            z=(compare_features(bank,y,grid.shape)-cp.asarray(mu))/cp.asarray(sd)
            fast=cp.asnumpy(cp.column_stack((z,cp.ones(len(z))))@weights)
            elapsed=clock()-t
            assert not np.any(np.all(np.isclose(poses,gt),axis=1))
            for m,vals in [("exact_bank",exact),*zip(("relative_nll","pairwise_ranking","compatibility_classifier"),fast.T)]:
                best=int(np.argmin(vals))
                append_rows(HERE/"matching_cost.csv",[dict(phantom=name,pose=pose,seed=seed,target=COUNT,method=m,
                    candidates=len(poses),training_s=training,bank_setup_s=bank_setup,cached_bank_scoring_s=exact_s if m=="exact_bank" else elapsed,
                    rank_correlation=ordering(exact,vals),selected_exact_rank=int(np.sum(exact<exact[best])+1),
                    selected_has_finite_exact_score=bool(np.isfinite(exact[best])),**metric(poses[best],gt,case.points))])
            obs=next(case.observations(pose,[(COUNT,4)],0.,"test"))
            assert seed==obs["seed"]
            x=original_initial(case,ref,obs)["jacobian"]
            t=clock()
            result=fit(objective(case,ref,obs),x,"analytic",budget=85,reuse_initial=True)
            elapsed=clock()-t
            append_rows(HERE/"matching_cost.csv",[dict(phantom=name,pose=pose,seed=seed,target=COUNT,
                        method="native_sparse_continuous",candidates=len(result["trace"]),training_s=0.,
                        bank_setup_s=0.,cached_bank_scoring_s=elapsed,rank_correlation="",selected_exact_rank="",
                        selected_has_finite_exact_score=result["finite"],**metric(result["x"],gt,case.points))])
    write_json(HERE/"matching_complete.json",dict(status="PASS",bank="exact grouped template cache, excludes GT"))


def main(mode):
    layout=choose_layout()
    if layout is None:
        write_json(HERE/"alternatives_gate.json",dict(passed=False,reason="No complete 300k layout reached 0.6 mm median and 75% success"))
        return
    write_json(HERE/"alternatives_gate.json",dict(passed=True,layout=layout))
    (run_nonlinear if mode=="nonlinear" else matching)(layout)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("nonlinear","matching"))
    main(p.parse_args().stage)
