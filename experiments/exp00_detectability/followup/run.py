"""Run the Vision 600 Exp. 0 follow-up, preserving pilot data and seeds."""

import argparse
import csv
from pathlib import Path
import resource
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np
from scipy.special import xlogy

from configuration import snapshot
from motion import warp_volume
from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import CASES, ENV, read_json, write_json
from ..run import HERE as PILOT, Projection, append_rows, geometry_coordinates, pose_list, seed_batch, sync

HERE = Path(__file__).resolve().parent
REP = ("original", "pooling")
COUNTS = (30_000, 300_000, 1_500_000, 9_000_000)
EXPOSURES = (1, 5, 10, 30, "known")
C_NULL = 120
MC = 399
LOG2 = np.log(2.0)
FEATURES = ("x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz")
ROT_COLS = tuple(f"v{i}_{a}" for i in range(1, 4) for a in "xyz")
TRI = np.triu_indices(3)


def kernels():
    source = (PILOT / "pairwise.cu").read_text() + "\n" + (HERE / "kernel.cu").read_text()
    result = {name: cp.RawKernel(source, "follow_" + name, options=("--std=c++17",))
              for name in ("ab", "exposure", "known")}
    for kernel in result.values():
        kernel.compile()
    return result


def evaluate(kernel, kind, a, b, seeds, scale, geom, ratio=1):
    active = cp.flatnonzero(a.present | b.present).astype(cp.int32)
    sizes = {"ab": 48, "exposure": 4, "known": 5}
    stats, partitions = [], []
    sync()
    start = perf_counter()
    for offset in range(0, len(seeds), 4):
        batch = cp.asarray(seeds[offset:offset+4], dtype=cp.uint64)
        n = len(active)*len(batch)
        out = cp.empty((sizes[kind], len(batch), len(active)), dtype=cp.float64)
        args = (a.cdf,a.slots,a.offsets,b.cdf,b.slots,b.offsets,active,np.int32(len(active)),
                np.int32(a.planes),np.int32(a.width))
        if kind == "ab":
            cells = cp.zeros((len(batch), 2, 27), dtype=cp.uint64)
            args += (*geom, np.float64(scale), batch, np.int32(len(batch)), out, cells)
        elif kind == "exposure":
            args += (np.float64(scale*ratio), np.float64(scale), batch, np.int32(len(batch)), out)
        else:
            args += (np.float64(scale), batch, np.int32(len(batch)), out)
        kernel(((n+127)//128,), (128,), args)
        stats.append(cp.asnumpy(out.sum(axis=2)).T)
        if kind == "ab":
            partitions.append(cp.asnumpy(cells).astype(np.int64))
        del out
    sync()
    return np.concatenate(stats), np.concatenate(partitions) if partitions else None, perf_counter()-start


def feature(raw):
    n = raw[:,0]
    mu = raw[:,1:4]/n[:,None]
    upper = raw[:,4:10]/n[:,None] - mu[:,TRI[0]]*mu[:,TRI[1]]
    cov = np.empty((len(n),3,3))
    cov[:,TRI[0],TRI[1]] = cov[:,TRI[1],TRI[0]] = upper
    vals, vectors = np.linalg.eigh(cov)
    vals, vectors = vals[:,::-1], vectors[:,:,::-1]
    # Use a reproducible sign for outputs. Angular analysis compares |dot|.
    anchor = np.argmax(np.abs(vectors),axis=1)
    canonical = np.take_along_axis(vectors,anchor[:,None,:],axis=1)
    vectors *= np.where(canonical<0,-1,1)
    gap = np.min(np.diff(vals,axis=1)*-1/np.maximum(vals[:,:-1],1e-12),axis=1)
    return np.concatenate((mu,upper),axis=1), vals, vectors, gap


def feature_values(prefix, i, f, values, vectors, gap):
    return {**{f"{prefix}_{name}":value for name,value in zip(FEATURES,f[i],strict=True)},
            **{f"{prefix}_lambda{j}":values[i,j-1] for j in (1,2,3)},
            **{f"{prefix}_{name}":value for name,value in zip(ROT_COLS,vectors[i].T.ravel(),strict=True)},
            f"{prefix}_min_relative_eigengap":gap[i]}


def conditional_score(cells, seed, repeats=MC):
    # Conditional on both totals and the pooled counts, allocation of
    # the first frame follows the multivariate hypergeometric law.
    first, second = cells
    counts = first + second
    keep = counts > 0
    counts = counts[keep]
    first = first[keep]
    n = int(first.sum())
    fraction = n / int(counts.sum())
    ma, mb = fraction * counts, (1 - fraction) * counts

    def statistic(sample):
        other = counts - sample
        return 2 * np.sum(xlogy(sample, sample/ma) + xlogy(other, other/mb), axis=-1)

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 61307]))
    perm = rng.multivariate_hypergeometric(counts, n, size=repeats, method="marginals")
    observed = float(statistic(first))
    exceeds = int(np.count_nonzero(statistic(perm) >= observed - 1e-10))
    probability = (exceeds+1)/(repeats+1)
    return observed, probability


def ab_rows(stats, cells, seeds, common, expected_change, rotation):
    rows_a, rows_b = [], []
    samples = cells is not None
    if samples:
        conditionals = [conditional_score(cell, seed) for cell,seed in zip(cells,seeds,strict=True)]
    for j, rep in enumerate(REP):
        block = stats[:,j*24:j*24+24]
        a, b = block[:,:10],block[:,10:20]
        fa,ea,va,ga = feature(a)
        fb,eb,vb,gb = feature(b)
        n, m = a[:,0], b[:,0]
        total = n + m
        if samples:
            np.testing.assert_array_equal(cells.sum(axis=2).T, (n,m))
        upper = 2*LOG2*total
        loss = block[:,23]
        dev = np.maximum(0,upper-loss)
        cond = np.maximum(0,dev - 2*(xlogy(n,2*n/total)+xlogy(m,2*m/total)))
        union = block[:,20] + block[:,21] - block[:,22]
        for i,seed in enumerate(seeds):
            key = {**common,"representation":rep,"seed":int(seed),"expected_relative_total_change":expected_change}
            if samples:
                obs,p = conditionals[i]
                rows_a.append({**key,"count_a":int(n[i]),"count_b":int(m[i]),"occupied_a":int(block[i,20]),
                               "occupied_b":int(block[i,21]),"joint_occupied":int(block[i,22]),
                               "occupied_union":int(union[i]),"jaccard":block[i,22]/union[i],
                               "deviance":dev[i],"count_approximation":upper[i],"deviance_minus_approximation":-loss[i],
                               "normalized_deviance":dev[i]/total[i],"absolute_count_difference":abs(n[i]-m[i]),
                               "one_minus_jaccard":1-block[i,22]/union[i],"conditional_native_deviance":cond[i],
                               "conditional_partition_deviance":obs,"conditional_mc_p":p,"conditional_score":-np.log(p)})
            delta = fb[i]-fa[i]
            angles = np.rad2deg(np.arccos(np.clip(np.abs(np.sum(vb[i]*(rotation@va[i]),axis=0)),0,1)))
            raw_angles = np.rad2deg(np.arccos(np.clip(np.abs(np.sum(vb[i]*va[i],axis=0)),0,1)))
            rows_b.append({**key,"count_a":n[i],"count_b":m[i],
                           **feature_values("a",i,fa,ea,va,ga),**feature_values("b",i,fb,eb,vb,gb),
                           **{f"delta_{k}":v for k,v in zip(FEATURES,delta,strict=True)},
                           "cod_distance":np.linalg.norm(delta[:3]),
                           "covariance_distance":np.linalg.norm(delta[3:]*np.where(TRI[0]==TRI[1],1,np.sqrt(2))),
                           **{f"axis_change_deg_{j+1}":v for j,v in enumerate(raw_angles)},
                           **{f"axis_residual_to_gt_deg_{j+1}":v for j,v in enumerate(angles)},
                           "eigenvectors_flagged":bool(min(ga[i],gb[i])<.05)})
    return rows_a, rows_b


def c_rows(stats, seeds, common, ratio, known_mean):
    output = []
    for j, rep in enumerate(REP):
        if ratio=="known":
            observed = stats[:,0]
            zero_hits = stats[:,3+j]
            score = np.where(zero_hits>0,np.inf,np.maximum(0,2*(stats[:,1+j]+known_mean-observed)))
            a = np.full(len(seeds),known_mean)
            b = observed
        else:
            a,b = stats[:,0],stats[:,1]
            fraction = ratio/(ratio+1)
            score = np.maximum(0,2*(a*np.log(1/fraction)+b*np.log(1/(1-fraction)))-stats[:,j+2])
            zero_hits = np.zeros(len(seeds))
        for i,seed in enumerate(seeds):
            output.append({**common,"representation":rep,"reference_exposure_ratio":ratio,
                           "seed":int(seed),"count_a":a[i],"count_b":b[i],"deviance":score[i],
                           "zero_reference_observed_counts":int(zero_hits[i])})
    return output


def save_planes(output, name, projection):
    np.savez_compressed(output/f"{name}_planes.npz", planes=projection.display, total=projection.total)


def run(case, mode, output):
    cfg = read_json(PILOT/"config.json")
    env = snapshot()
    validation = read_json(ENV/"reports"/"environment_validation.json")
    assert validation["status"]=="PASS" and validation["configuration"]==env
    geometry = read_json(ENV/"reports"/"geometry.json")
    p, _ = build_standard_projector()
    assert geometry["model"]=="vision600" and tuple(geometry["sinogram_shape"])==p.out_shape
    p.view_batch_size = 4
    grid = common_grid()
    activity = nib.load(ENV/"phantoms"/case/"activity.nii.gz")
    np.testing.assert_array_equal(activity.affine,grid.affine)
    activity = activity.get_fdata(dtype=np.float32)
    positions = [geometry["example_plane_by_signed_rd"][str(rd)] for rd in (0,8)]
    geom = geometry_coordinates(geometry,np.load(ENV/"reports"/"detector_and_vrp_coordinates.npz"))
    saved = np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
    rate = env["simulation"]["reference_true_rate_counts_per_s"]
    ks = kernels()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"run_config.json",{"phantom":case,"mode":mode,"pilot":cfg,"environment":env,
                                         "reference_H0_per_split":C_NULL,"conditional_resamples":MC,
                                         "geometry":geometry,"device":cp.cuda.runtime.getDeviceProperties(0)["name"].decode()})
    allowed = {"static","translation_Z_+5","rotation_X_+5"} if mode=="subset" else None
    for j,(pose, rigid) in enumerate(pose_list(cfg,tuple(env["phantom"]["rotation_center_mm"]))):
        if allowed and pose["pose"] not in allowed:
            continue
        print(case,mode,pose["pose"],flush=True)
        started=perf_counter()
        pr=Projection(p.out_shape,positions)
        if not j:
            for view in p.batches():
                pr[view]=saved[view]
            reference=pr.finish()
        else:
            p.forward_into(warp_volume(activity,rigid,grid.spacing,grid.origin),pr)
            pr.finish()
        common={"phantom":case,**pose}
        expected_change=pr.total/reference.total-1
        if pose["pose"] in {"static","translation_Z_+5","rotation_X_+5","translation_Z_+10"}:
            save_planes(output,pose["pose"],pr)
        append_rows(output/"projection.csv",[{**common,"projection_total":pr.total,"positive_bins":pr.positive,
                                              "expected_relative_total_change":expected_change}])
        seed=seed_batch(cfg,case,0,3,j,1)
        raw,_,elapsed=evaluate(ks["ab"],"ab",reference,pr,seed,0,geom)
        _, rows=ab_rows(raw,None,seed,{**common,"split":"noise_free","target":0},expected_change,rigid.matrix()[:3,:3])
        append_rows(output/"feature_analysis.csv",rows)
        for level,target in enumerate(COUNTS):
            if mode=="subset" and target not in (30_000,1_500_000):
                continue
            partitions=[(2,"motion",20)] if j else [(0,"calibration",200),(1,"static_test",200)]
            for split_id,split,n in partitions:
                if mode=="subset": n=4
                ids=seed_batch(cfg,case,level,split_id,j,n)
                raw,cells,_=evaluate(ks["ab"],"ab",reference,pr,ids,target/reference.total,geom)
                a,b=ab_rows(raw,cells,ids,{**common,"split":split,"target":target},expected_change,rigid.matrix()[:3,:3])
                append_rows(output/"lrt_analysis.csv",a)
                append_rows(output/"feature_analysis.csv",b)
        for level,target in enumerate(COUNTS[:3]):
            if mode=="subset" and target!=30_000:
                continue
            for ri,ratio in enumerate(EXPOSURES):
                kind="known" if ratio=="known" else "exposure"
                if mode=="subset" and ratio not in {1,5,"known"}:
                    continue
                partitions=[(2,"motion",20)] if j else [(0,"calibration",C_NULL),(1,"static_test",C_NULL)]
                for split_id,split,n in partitions:
                    if mode=="subset": n=4
                    ids=seed_batch(cfg,case,level,100+ri*3+split_id,j,n)
                    raw,_,_=evaluate(ks[kind],kind,reference,pr,ids,target/reference.total,geom,ratio)
                    append_rows(output/"reference_count_analysis.csv",c_rows(
                        raw,ids,{**common,"target":target,"split":split},ratio,target))
        sync()
        append_rows(output/"timing.csv",[{**common,"wall_seconds":perf_counter()-started,
                  "gpu_pool_reserved_bytes":cp.get_default_memory_pool().total_bytes(),
                  "peak_host_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}])
        del pr
        cp.get_default_memory_pool().free_all_blocks()
    write_json(output/"complete.json",{"phantom":case,"mode":mode})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom",choices=CASES,required=True)
    parser.add_argument("--mode",choices=("subset","full"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.phantom,args.mode,args.output)
