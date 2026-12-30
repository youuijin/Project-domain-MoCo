"""Check CUDA Poisson sampling and the eight scores against a small dense fixture."""

from pathlib import Path

import cupy as cp
import numpy as np
from scipy.special import xlogy

from simulation_environment.common import write_json
from .run import HERE, METHODS, Projection, timed_pairs
from .diagnostics import diagnostic_plane


def evaluate(a, b, xy, z, radial, pooled=False):
    def moments(counts):
        if pooled:
            counts = counts.sum(axis=(0,1), keepdims=True)
            points = np.broadcast_to(xy.mean(axis=(0,1)), (1,1,len(z),2))
            radial_grid = np.full((1,1),radial.mean())
        else:
            points = np.broadcast_to(xy[:,:,None], (*counts.shape, 2))
            radial_grid = radial
        points = np.concatenate((points, np.broadcast_to(z,counts.shape)[...,None]),axis=-1)
        flat = counts.ravel()
        weights = flat / flat.sum()
        center = weights @ points.reshape(-1,3)
        covariance = np.cov(points.reshape(-1,3), rowvar=False, aweights=weights, ddof=0)
        count = counts.sum(axis=1)
        center_r = (counts*radial_grid[...,None]).sum(axis=1)/count
        var_r = (counts*radial_grid[...,None]**2).sum(axis=1)/count-center_r**2
        return flat, weights, center, covariance, count, center_r, var_r

    y,p,ca,va,na,ra,vra = moments(a)
    q,r,cb,vb,nb,rb,vrb = moments(b)
    eligible=(na>=2)&(nb>=2)
    weight=np.minimum(na,nb)[eligible]
    return np.array([
        np.linalg.norm(p-r), 1-np.corrcoef(y,q)[0,1], np.linalg.norm(ca-cb), np.linalg.norm(va-vb),
        np.sqrt(np.average((ra-rb)[eligible]**2,weights=weight)),
        np.sqrt(np.average((vra-vrb)[eligible]**2,weights=weight)),
        2*np.sum(xlogy(y,2*y/(y+q))+xlogy(q,2*q/(y+q))), abs(y.sum()-q.sum()),
    ])


def main(path):
    rng = np.random.default_rng(58891)
    shape = 4,4,3
    a = rng.uniform(.5, 4, shape).astype(np.float32)
    b = rng.uniform(.5, 5, shape).astype(np.float32)
    xy = rng.normal(0, 5, (4,4,2)).astype(np.float32)
    z = np.array([-3,1,5], dtype=np.float32)
    rho = np.broadcast_to(np.arange(-2,2,dtype=np.float32),(4,4))
    native = np.concatenate((xy,rho[...,None]),axis=2).reshape(1,16,3)
    pooled = native.mean(axis=1,keepdims=True)
    coordinates = tuple(map(cp.asarray,(native,pooled,z)))
    prepared=[]
    for array in (a,b):
        result=Projection(shape,[0,1])
        result[:4]=array
        prepared.append(result.finish())
    kernel=cp.RawKernel((HERE/"pairwise.cu").read_text(),"score",options=("--std=c++17",))
    values,_,_=timed_pairs(kernel,*prepared,coordinates,np.array([147], dtype=np.uint64),0,1)
    expected=np.stack([evaluate(a,b,xy,z,rho,pool) for pool in (False,True)])
    np.testing.assert_allclose(values[:,0,:],expected,rtol=5e-6,atol=3e-5)
    seeds=rng.integers(1,np.iinfo(np.uint64).max,size=2400,dtype=np.uint64)
    _, totals, _=timed_pairs(kernel,*prepared,coordinates,seeds,5,32)
    np.testing.assert_array_equal(totals[0,:,[0,11]],totals[1,:,[0,11]])
    display_kernel = cp.RawKernel((HERE/"pairwise.cu").read_text(), "diagnostic_plane", options=("--std=c++17",))
    replay = [sum(diagnostic_plane(display_kernel, array[..., plane], plane, shape, int(seeds[0]), member, 5).sum()
                  for plane in range(shape[-1])) for member, array in enumerate((a,b))]
    np.testing.assert_array_equal(replay, totals[0,0,[0,11]])
    x,y=totals[0,:,[0,11]]
    expectation=5*np.array([a.sum(dtype=np.float64),b.sum(dtype=np.float64)])
    mean=np.array([x.mean(),y.mean()])
    var=np.array([x.var(ddof=1),y.var(ddof=1)])
    zscore=(mean-expectation)/np.sqrt(expectation/len(seeds))
    correlation=float(np.corrcoef(x,y)[0,1])
    assert np.max(abs(zscore))<5 and abs(correlation)<.075
    np.testing.assert_allclose(expectation,var,rtol=.12)
    write_json(path,{"status":"PASS","metrics":list(METHODS),
                     "max_absolute_error_vs_dense_by_metric":dict(zip(METHODS,np.max(abs(values[:,0,:]-expected),axis=0).tolist())),
                     "poisson_pairs":len(seeds),"expected_means_and_variances":expectation.tolist(),
                     "sample_means":mean.tolist(),"sample_variances":var.tolist(),
                     "mean_z_scores":zscore.tolist(),"member_count_correlation":correlation,
                     "same_counts_after_pooling":True,"exact_representative_plane_replay":True})
    print(f"Metric and sampling checks passed: {path}",flush=True)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results"/"metric_check.json")
    main(parser.parse_args().output)
