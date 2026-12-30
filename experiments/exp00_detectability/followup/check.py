"""Numerical preflight using a tiny dense fixture and real Vision 600 subset."""

import csv
from itertools import product
from math import comb

import cupy as cp
import numpy as np
from scipy.special import xlogy

from simulation_environment.common import CASES, read_json, write_json
from ..run import HERE as PILOT, Projection
from .run import HERE, conditional_score, evaluate, kernels, LOG2


def fixture():
    # 4 views, one pooling group, two planes. Intentional structural zeros
    # in the known reference and equal input totals for the H0 fixture.
    a = np.resize([0.,1.,3.,0.],(4,4,2)).astype(np.float32)
    b = np.resize([2.,1.,2.,0.],(4,4,2)).astype(np.float32)
    p,q = Projection(a.shape, [0]), Projection(a.shape, [0])
    p[:4],q[:4]=a,b
    p.finish(),q.finish()
    coords = (cp.zeros((1,16,3),dtype=cp.float32),cp.zeros((1,1,3),dtype=cp.float32),
              cp.asarray([-2.,2.],dtype=cp.float32))
    ks=kernels()
    plane=cp.RawKernel((PILOT/"pairwise.cu").read_text(),"diagnostic_plane", options=("--std=c++17",))
    seeds=np.array([123,917_012,365_001],dtype=np.uint64)

    def sample(values, seed, scale, member):
        cdf=cp.cumsum(cp.asarray(values.reshape(16,2).T),axis=1,dtype=cp.float64)
        out=cp.zeros((2,16),dtype=cp.int32)
        for i in range(2):
            plane((1,),(1,),(cdf[i],np.int32(16),np.int32(2),np.int32(i),np.int32(1),np.float64(scale),
                            np.uint64(seed),np.int32(member),out[i]))
        return cp.asnumpy(out)

    sa=.9
    ab,cells,_=evaluate(ks["ab"],"ab",p,q,seeds,sa,coords)
    for ratio in (1,5,10,30):
        arr,_,_=evaluate(ks["exposure"],"exposure",p,q,seeds,sa,coords,ratio)
        for j,seed in enumerate(seeds):
            x,y=sample(a,seed,sa*ratio,0),sample(b,seed,sa,1)
            np.testing.assert_array_equal(arr[j,:2],[x.sum(),y.sum()])
            if ratio==1:
                np.testing.assert_array_equal(cells[j].sum(axis=1),[x.sum(),y.sum()])
                np.testing.assert_array_equal(ab[j,20:23],[(x>0).sum(),(y>0).sum(),((x>0)&(y>0)).sum()])
            for k,(u,v) in enumerate(((x,y),(x.sum(axis=1),y.sum(axis=1)))):
                nonempty=u+v>0
                pooled=(u+v)[nonempty]/(ratio+1)
                u,v=u[nonempty],v[nonempty]
                truth=2*np.sum(xlogy(u,u/(ratio*pooled))+xlogy(v,v/pooled))
                got=2*(x.sum()*np.log((ratio+1)/ratio)+y.sum()*np.log(ratio+1))-arr[j,2+k]
                np.testing.assert_allclose(got,truth,atol=1e-10)
                if ratio==1:
                    np.testing.assert_allclose(2*LOG2*(x.sum()+y.sum())-ab[j,23+k*24],truth,atol=1e-10)
    known,_,_=evaluate(ks["known"],"known",p,q,seeds,sa,coords)
    for j,seed in enumerate(seeds):
        y=sample(b,seed,sa,1)
        np.testing.assert_equal(y.sum(),known[j,0])
        weights = a.reshape(16,2).T.astype(np.float64)
        for k,(expect,obs) in enumerate(((weights*sa,y),
                 (weights.sum(axis=1)*sa,y.sum(axis=1)))):
            valid=(expect>0)&(obs>0)
            np.testing.assert_equal(obs[expect==0].sum(),known[j,3+k])
            np.testing.assert_allclose(xlogy(obs[valid],obs[valid]/expect[valid]).sum(),known[j,1+k],atol=1e-6)

    cells=np.array([[2,0,1],[0,2,1]])
    score, prob=conditional_score(cells,194,repeats=10_000)
    assert score>0
    weights=[np.prod([comb(2,x) for x in v])/comb(6,3) for v in product(range(3),repeat=3)
             if sum(v)==3 and sum(xlogy(v,v)+xlogy(2-np.array(v),2-np.array(v)))*2>=score-1e-10]
    assert abs(sum(weights)-prob)<.025
    return {"dense_fixture":True,"conditional_exact_probability":float(sum(weights)),
            "conditional_monte_carlo_probability":prob}


def main():
    result=fixture()
    results={}
    for case in CASES:
        subset=HERE/"subset"/case
        assert read_json(subset/"complete.json")["mode"]=="subset"
        with (PILOT/"results"/"shards"/case/"motion_scores.csv").open() as handle:
            baseline={(r["pair_seed"],r["representation"],r["metric"]):float(r["score"]) for r in csv.DictReader(handle)
                      if r["metric"] in {"poisson_deviance","cod_mm","covariance_mm2"}}
        checks={}
        for file,metric,field in (("lrt_analysis.csv","poisson_deviance","deviance"),
                                  ("feature_analysis.csv","cod_mm","cod_distance"),
                                  ("feature_analysis.csv","covariance_mm2","covariance_distance")):
            with (subset/file).open() as handle:
                rows=[r for r in csv.DictReader(handle) if r["split"]!="noise_free"]
            actual=[float(row[field]) for row in rows]
            reference=[baseline[row["seed"],row["representation"],metric] for row in rows]
            np.testing.assert_allclose(actual,reference,atol=2e-9,rtol=1e-8)
            checks[metric]=float(np.max(np.abs(np.array(actual)-reference)))
        with (subset/"timing.csv").open() as handle:
            times=list(csv.DictReader(handle))
        results[case]={"pilot_max_absolute_difference":checks,"subset_wall_seconds":sum(float(r["wall_seconds"]) for r in times),
                       "gpu_pool_reserved_max_bytes":max(int(r["gpu_pool_reserved_bytes"]) for r in times)}
    write_json(HERE/"subset_validation.json",{"status":"PASS",**result,"cases":results})
    print("PASS",results,flush=True)


if __name__=="__main__":
    main()
