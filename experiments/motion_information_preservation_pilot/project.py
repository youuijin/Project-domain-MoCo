"""Stream native finite differences and cache only compact Poisson rates."""

from threading import Event, Thread
from time import perf_counter
import json

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from motion import RigidPose
from simulation_environment.common import write_json
from ..contrastive_projection_representation_pilot.poses import matrix
from ..contrastive_projection_representation_pilot.prepare import POOL, RateProjector, modified_shepp_logan
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner
from .common import AXES, CACHE, CFG, OUT, PILOT, SCALE, audit_split, full_matrix, spectrum, write


def warp(scanner, image, t):
    angles = Rotation.from_matrix(t[:3, :3]).as_euler("xyz", degrees=True)
    return scanner.warp(image, RigidPose(tuple(t[:3, 3]), tuple(angles)))


def axial_pair(reference, displacement):
    step = np.eye(6) * displacement / SCALE
    step[3:] = np.eye(6)[3:] * (2 * np.arcsin(displacement/(2*SCALE[3])))
    return [t for d in step for t in (matrix(-d) @ reference, matrix(d) @ reference)]


def fisher(y, derivative, floor, extended=None):
    mask = y > 0 if floor == 0 else extended
    y = y[mask]
    jac = derivative[mask] / np.sqrt(np.maximum(y, floor))[:, None]
    return jac.T @ jac


def native_project(projector, image, reference, denom):
    """Accumulate full Fisher and grouped rates with one tile resident at a time."""
    scanner = projector.scanner
    h = CFG["information_steps_mm"][0]
    frames = [warp(scanner, image, t) for t in [reference, *axial_pair(reference, h)]]
    support = cp.any(cp.stack([cp.any(v > 0, axis=2) for v in frames]), axis=0)
    coords = np.argwhere(cp.asnumpy(support))*scanner.grid.spacing[:2]+scanner.grid.origin[:2]
    radius = np.linalg.norm(coords, axis=1).max()+np.linalg.norm(scanner.grid.spacing)
    accepted = scanner.d.valid & (scanner.line_radius <= radius)
    rates = [cp.zeros((len(frames), int(np.prod(shape))), dtype=cp.float32) for shape in projector.shape]
    planes = cp.arange(scanner.np)
    infos = np.zeros((len(CFG["native_support_floors"]), 6, 6))
    count = np.zeros(3, dtype=np.int64)
    derivative_at_zero = np.zeros(6, dtype=np.float64)
    for section in scanner.p.batches():
        view, rad = np.nonzero(accepted[section])
        if not len(view):
            continue
        view += section.start
        ends = scanner.d.coordinates(view[:, None], rad[:, None], planes)
        op = scanner.op(tuple(x.reshape(-1, 3) for x in ends))
        block = cp.stack([op(v) for v in frames], axis=-1) * (CFG["nominal_rate"] / denom)
        mean = block[:, 0]
        derivative = (block[:, 2::2] - block[:, 1::2])/(2*h)
        union = cp.any(block > 0, axis=1)
        zero = union & (mean == 0)
        count += np.asarray([len(mean), int(cp.count_nonzero(mean)), int(cp.count_nonzero(zero))])
        derivative_at_zero += cp.asnumpy(cp.sum(cp.abs(derivative[zero]), axis=0, dtype=cp.float64))
        for i, floor in enumerate(CFG["native_support_floors"]):
            mask = (mean > 0) if floor == 0 else union
            d = derivative[mask] / cp.sqrt(cp.maximum(mean[mask], floor))[:, None]
            infos[i] += cp.asnumpy(d.T @ d)
        index = cp.asarray(view * scanner.nr + rad, dtype=cp.int32)
        for i in range(len(frames)):
            values = cp.ascontiguousarray(block[:, i])
            POOL(((values.size+255)//256,), (256,),
                 (values, index, *projector.vr, projector.reverse, *projector.ap, rates[0][i], rates[1][i],
                  np.int32(scanner.np), *map(np.int32, projector.nz), np.int32(values.size)))
    grouped = [cp.asnumpy(v) for v in rates]
    for g in grouped:
        np.testing.assert_allclose(g.sum(1), [scanner.mass(v)*CFG["nominal_rate"]/denom for v in frames], rtol=1e-4)
    return infos, grouped, count, derivative_at_zero


def grouped_rates(projector, image, transforms, denom):
    coarse, fine = [], []
    for t in transforms:
        a,b = projector.projection(warp(projector.scanner, image, t))
        coarse.append(a * (CFG["nominal_rate"]/denom))
        fine.append(b * (CFG["nominal_rate"]/denom))
    return np.stack(coarse), np.stack(fine)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    audit_split()
    start = perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    poses = np.load(PILOT / "training_cache/transforms.npy")
    geometry = dict(np.load(PILOT / "checkpoints/scanner_geometry.npz"))
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    scanner = AcquisitionScanner("brainweb", {"view_batch_size": CFG["view_batch_size"]})
    projector = RateProjector(scanner, geometry)
    done = Event()
    peak = [0.]

    def monitor():
        while not done.is_set():
            free,total = cp.cuda.runtime.memGetInfo()
            peak[0] = max(peak[0], (total-free)/2**20)
            done.wait(.1)

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        if args.development:
            bank = []
            group = []
            eigen = []
            for pose_id in CFG["development_pose_ids"]:
                ref = poses[pose_id]
                target = CACHE / f"dev_{pose_id}.npz"
                if target.exists():
                    with np.load(target) as old:
                        bank.append(old["rates"])
                        group.append(old["labels"])
                        eigen.append(old["weak"])
                    continue
                a, _ = grouped_rates(projector, scanner.image, [ref, *axial_pair(ref,.5)], scanner.base)
                jac = (a[2::2] - a[1::2]).T
                values, vectors = spectrum(fisher(a[0], jac, 0))
                weak = vectors[:, :2].T
                steps = [.5, 2.]
                targets = [v for h in steps for direction in weak for v in (-h*direction, h*direction)]
                b, _ = grouped_rates(projector, scanner.image, [matrix(v/SCALE)@ref for v in targets], scanner.base)
                labels = np.vstack([np.zeros(6), np.reshape(np.stack((-np.eye(6)*.5, np.eye(6)*.5), axis=1), (12,6)), targets])
                rate = np.concatenate((a,b))
                np.savez(target, rates=rate, labels=labels, weak=weak, eigenvalues=values)
                bank.append(rate)
                group.append(labels)
                eigen.append(weak)
                print("Development",pose_id,"s",round(perf_counter()-start,1),flush=True)
            np.savez(CACHE/"development.npz", rates=bank, labels=group, weak=eigen)
            return
        cases = [("brainweb04",i,scanner.image) for i in CFG["diagnostic_pose_ids"]]
        cases.append(("shepp_logan",CFG["diagnostic_pose_ids"][0],modified_shepp_logan(scanner.grid)))
        rows = []
        for phantom,i,image in cases:
            target = CACHE / f"diagnostic_{phantom}_{i}.npz"
            if not target.exists():
                denom = scanner.mass(image)
                native, group, count, zero = native_project(projector,image,poses[i],denom)
                a,b = [g[None] for g in group]
                for h in CFG["information_steps_mm"][1:]:
                    c,d = grouped_rates(projector,image,axial_pair(poses[i],h),denom)
                    a = np.concatenate((a,np.concatenate((a[0,:1],c))[None]))
                    b = np.concatenate((b,np.concatenate((b[0,:1],d))[None]))
                np.savez(target,native=native,coarse=a,fine=b,support=count,zero_derivative=zero)
            with np.load(target) as data:
                native, count, zero = [data[k] for k in ("native","support","zero_derivative")]
                for n,floor in enumerate(CFG["native_support_floors"]):
                    tag=dict(phantom=phantom,pose_id=i,displacement_mm=.25,floor=floor,
                        native_tiled_bins=count[0],native_positive_bins=count[1],native_zero_union_bins=count[2])
                    tag |= {f"zero_support_deriv_{k}": v for k,v in zip(AXES,zero)}
                    rows.append(full_matrix(tag|dict(stage="native"),native[n],native[n]))
                    for key in ("coarse","fine"):
                        r=data[key][0].astype(float)
                        jac=(r[2::2]-r[1::2]).T/.5
                        info=fisher(r[0],jac,floor,np.any(r>0,axis=0))
                        rows.append(full_matrix(tag|dict(stage=key),info,native[n]))
                for j,h in enumerate(CFG["information_steps_mm"][1:],1):
                    for key in ("coarse","fine"):
                        r=data[key][j].astype(float)
                        info=fisher(r[0],(r[2::2]-r[1::2]).T/(2*h),0)
                        rows.append(full_matrix(dict(phantom=phantom,pose_id=i,stage=key,displacement_mm=h,floor=0),info))
            print("Diagnostic",phantom,i,"s",round(perf_counter()-start,1),flush=True)
            write("fisher_matrix_analysis.csv",rows)
    finally:
        done.set()
        thread.join()
        phase="development" if args.development else "diagnostic"
        write_json(OUT / f"project_{phase}_resources.json",dict(wall_s=perf_counter()-start,peak_device_mib=peak[0]))


if __name__ == "__main__":
    main()
