"""Independent subject-holdout continuous Poisson data on the coarse grid."""
import json
import numpy as np
import cupy as cp

from ..contrastive_projection_representation_pilot.prepare import NATIVE, grouped_sparse
from ..direction_aware_geometric_motion_pilot.pooling import Project
from ..exp10_acquisition_motion_estimation.acquisition import StoredObservations, integrate, make_path
from ..exp10_acquisition_motion_estimation.background_pilot import PromptWindows, RANDOM_FRACTION, SCATTER_FRACTION
from ..motion_information_preservation_pilot.project import axial_pair, warp
from .common import CACHE, CKPT, OUT, P1, P3, save, save_arrays


def backgrounds(scanner):
    stationary=StoredObservations(NATIVE/"stationary")
    stop=stationary.offsets[200]
    template=stationary.indices[:stop],np.cumsum(stationary.counts[:stop],dtype=np.int64)
    means=np.array([RANDOM_FRACTION,SCATTER_FRACTION])*300000/(1-RANDOM_FRACTION-SCATTER_FRACTION)
    sampler=PromptWindows(None,scanner,0,1,{},template,0,("random","scatter"))
    geometry=dict(np.load(CKPT/"geometry_coarse.npz"))
    summary=[]
    for seed in (192911,192913):
        bg_seed=seed+2025
        with np.load(P3/f"observed_complex_{seed}.npz") as f:
            y,midpoint,truth=(f[k].copy() for k in ("coarse","midpoint","truth"))
        counts=[]
        rng=np.random.default_rng(bg_seed)
        for row in y:
            size=rng.poisson(means)
            counts.append(size.tolist())
            for count,generate in zip(size,(sampler.randoms,sampler.scatter),strict=True):
                source=generate(rng,count)
                ids,weights=np.unique(source,return_counts=True)
                row+=grouped_sparse(ids,weights,geometry,0)
        save_arrays(OUT/f"background_complex_{seed}.npz",coarse=y,midpoint=midpoint,truth=truth)
        summary.append(dict(true_seed=seed,background_seed=bg_seed,random_scatter_counts=np.sum(counts,axis=0).tolist()))
    save("background_replication.json",dict(cohorts=summary,scatter_template="first 20 seconds archived stationary",
        scatter_fraction=SCATTER_FRACTION,random_fraction=RANDOM_FRACTION,independent_true_realizations=True))


def run(scanner, reverse, geometry, activity):
    if not (OUT/"background_replication.json").exists():
        backgrounds(scanner)
    projector=Project(scanner,reverse,{"coarse":geometry})
    split=json.loads((P1/"data_split_audit.json").read_text())["splits"]["test"]
    transforms=np.load(P1/"training_cache/transforms.npy")
    for subject in ("18","20"):
        image,_=activity(subject,scanner)
        base=scanner.mass(image)
        for i in split[::40]:
            out=CACHE/f"diagnostic_subject_{subject}_{i}.npz"
            if out.exists():
                continue
            poses=[transforms[i],*axial_pair(transforms[i],.5)]
            rates,_=projector.run([warp(scanner,image,t) for t in poses],base)
            save_arrays(out,coarse=rates["coarse"])
        for scene in ("stationary","sudden","gradual","complex"):
            file=OUT/f"subject_acq_{subject}_{scene}.npz"
            if file.exists():
                continue
            path=make_path(scene,60.,(0.,0.,0.))
            plans=integrate(path,np.arange(61),.1)
            generators=[np.random.default_rng(s+int(subject)*10000) for s in (200711,200713)]
            observations=[[],[]]
            last=None
            for i,(poses,weights) in enumerate(plans):
                key=poses[0] if all(t==poses[0] for t in poses) else i
                if key!=last:
                    image_sum=cp.zeros_like(image)
                    for pose,w in zip(poses,weights,strict=True):
                        image_sum+=scanner.warp(image,pose)*w
                    expected=projector.run([image_sum],base)[0]["coarse"][0]
                    last=key
                for seq,rng in zip(observations,generators,strict=True):
                    seq.append(rng.poisson(expected).astype(np.float32))
            poses=np.stack([path((i+.5)/10).matrix() for i in range(600)])
            midpoint=np.stack([path(i+.5).matrix() for i in range(60)])
            save_arrays(file,coarse=np.stack(observations),midpoint=midpoint,truth=poses,
                        seed=np.array([200711,200713])+int(subject)*10000)
            print("Held-out subject acquisition",subject,scene,flush=True)
    return projector.peak
