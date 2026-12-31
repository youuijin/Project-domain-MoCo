"""Stream native Vision projection slabs into training-only disjoint rate tables."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from configuration import PROJECT
from motion import RigidPose
from phantom import load_ras
from simulation_environment.common import ENV, write_json
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, StoredObservations, make_path, merge
from ..exp15_reference_dependency.evaluation import roi_moments
from .poses import split

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = RESULTS / "training_cache"
NATIVE = PROJECT / "experiments/exp10_acquisition_motion_estimation/results/native/acquisitions/brainweb"

POOL = cp.RawKernel(r"""
extern "C" __global__ void pool(const float* values, const int* vr_index,
        const int* vr0, const int* vr1, const unsigned char* reverse,
        const int* ap0, const int* ap1, float* coarse, float* fine,
        int planes, int nz0, int nz1, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size || values[i] <= 0.f) return;
    const int index = vr_index[i / planes];
    const int p = (int)reverse[index] * planes + i % planes;
    atomicAdd(coarse + vr0[index] * nz0 + ap0[p], values[i]);
    atomicAdd(fine + vr1[index] * nz1 + ap1[p], values[i]);
}
""", "pool")


def tables(scanner, layouts):
    endpoints = cp.asnumpy(scanner.d.endpoints)
    xy = endpoints[0, :, :2]
    start = xy[scanner.d.start_in_ring_index]
    end = xy[scanner.d.end_in_ring_index]
    midpoint = (start + end) * .5
    direction = end - start
    center_radial = np.argmin(np.where(scanner.d.valid, np.linalg.norm(midpoint, axis=-1), np.inf), axis=1)
    central = direction[np.arange(scanner.nv), center_radial]
    angle = np.mod(np.arctan2(central[:, 0], -central[:, 1]), np.pi)
    canonical = np.stack((np.sin(angle), -np.cos(angle)), axis=1)
    reverse = np.sum(direction * canonical[:, None, :], axis=-1) < 0
    normal_angle = np.arctan2(direction[..., 0], -direction[..., 1])
    normal = np.stack((np.cos(normal_angle), np.sin(normal_angle)), axis=-1)
    signed_radius = np.sum(midpoint * normal, axis=-1) * np.where(reverse, -1, 1)
    ring_delta = scanner.d.end_plane_index - scanner.d.start_plane_index
    result = dict(reverse=reverse.ravel(), nr=scanner.nr, np=scanner.np)
    for i, (views, radial_mm, axial_mm, oblique) in enumerate(layouts):
        r_breaks = np.arange(-120, 121, radial_mm)
        z_breaks = np.arange(-128, 129, axial_mm)
        radial = np.digitize(signed_radius, r_breaks)
        axial = np.digitize(cp.asnumpy(scanner.z), z_breaks)
        cuts = (-8, 9) if oblique == 3 else (-24, -8, 9, 25)
        ob = np.stack([np.digitize(sign * ring_delta, cuts) for sign in (1, -1)])
        shape = (views, len(r_breaks) + 1, len(z_breaks) + 1, oblique)
        result[f"vr{i}"] = ((angle[:, None] * views / np.pi).astype(int) * shape[1] + radial).astype(np.int32).ravel()
        result[f"ap{i}"] = (axial[None] * oblique + ob).astype(np.int32)
        result[f"shape{i}"] = np.array(shape)
        result[f"radial{i}"] = np.r_[r_breaks, r_breaks[-1] + radial_mm] - radial_mm / 2
        result[f"axial{i}"] = np.r_[z_breaks, z_breaks[-1] + axial_mm] - axial_mm / 2
        result[f"oblique{i}"] = np.array([-17, 0, 17] if oblique == 3 else [-34, -16, 0, 16, 34])
    assert [np.prod(result[f"shape{i}"]) for i in range(2)] == [13824, 114240]
    return result


class RateProjector:
    def __init__(self, scanner, lookup):
        self.scanner = scanner
        self.shape = [tuple(lookup[f"shape{i}"]) for i in range(2)]
        self.nz = [s[2] * s[3] for s in self.shape]
        self.vr = [cp.asarray(lookup[f"vr{i}"]) for i in range(2)]
        self.ap = [cp.asarray(lookup[f"ap{i}"]) for i in range(2)]
        self.reverse = cp.asarray(lookup["reverse"], dtype=cp.uint8)

    def projection(self, image):
        s = self.scanner
        support = np.argwhere(cp.asnumpy(cp.any(image > 0, axis=2)))
        xy = support * s.grid.spacing[:2] + s.grid.origin[:2]
        bound = np.linalg.norm(xy, axis=1).max() + np.linalg.norm(s.grid.spacing) + .01
        selected = s.d.valid & (s.line_radius <= bound)
        rates = [cp.zeros(int(np.prod(shape)), dtype=cp.float32) for shape in self.shape]
        planes = cp.arange(s.np)
        for section in s.p.batches():
            views, radial = np.nonzero(selected[section])
            if not len(views):
                continue
            views += section.start
            ends = s.d.coordinates(views[:, None], radial[:, None], planes)
            block = s.op(tuple(item.reshape(-1, 3) for item in ends))(image)
            index = cp.asarray(views * s.nr + radial, dtype=cp.int32)
            POOL(((block.size + 255) // 256,), (256,),
                 (block, index, *self.vr, self.reverse, *self.ap, *rates, np.int32(s.np),
                  *map(np.int32, self.nz), np.int32(block.size)))
        return [cp.asnumpy(rate) for rate in rates]


def modified_shepp_logan(grid):
    """Analytic modified Shepp–Logan phantom on the common physical grid."""
    ellipsoids = [
        (1, .6900, .920, .900, 0, 0, 0, 0), (-.8, .6624, .874, .880, 0, -.0184, 0, 0),
        (-.2, .1100, .310, .220, .22, 0, -.25, -18), (-.2, .1600, .410, .280, -.22, 0, -.25, 18),
        (.1, .2100, .250, .420, 0, .35, -.25, 0), (.1, .0460, .046, .050, 0, .10, -.25, 0),
        (.1, .0460, .046, .050, 0, -.10, -.25, 0), (.1, .0460, .023, .050, -.08, -.605, -.25, 0),
        (.1, .0230, .023, .020, 0, -.606, -.25, 0), (.1, .0230, .046, .020, .06, -.605, -.25, 0),
    ]
    coords = np.ogrid[tuple(slice(o, o + n * d, d) for n, o, d in zip(grid.shape, grid.origin, grid.spacing))]
    x, y, z = (axis / 100 for axis in coords)
    image = np.zeros(grid.shape, np.float32)
    for value, a, b, c, dx, dy, dz, degrees in ellipsoids:
        angle = np.deg2rad(degrees)
        u = np.cos(angle) * (x - dx) + np.sin(angle) * (y - dy)
        v = -np.sin(angle) * (x - dx) + np.cos(angle) * (y - dy)
        image += value * ((u / a)**2 + (v / b)**2 + ((z - dz) / c)**2 <= 1)
    return cp.asarray(np.maximum(image, 0))


def grouped_sparse(ids, counts, lookup, i):
    vr, p = np.divmod(ids, int(lookup["np"]))
    shape = lookup[f"shape{i}"]
    ap = lookup[f"ap{i}"][lookup["reverse"][vr].astype(np.intp), p]
    index = lookup[f"vr{i}"][vr] * (shape[2] * shape[3]) + ap
    return np.bincount(index, weights=counts, minlength=int(np.prod(shape))).astype(np.float32)


def temporal(lookup):
    labels, grid = load_ras(ENV / "phantoms/brainweb/tissue_labels.nii.gz")
    points = np.argwhere((labels == 2) | (labels == 3)) * grid.spacing + grid.origin
    np.save(RESULTS / "brain_roi_moments.npy", roi_moments(points))
    for name in ("stationary", "sudden", "gradual", "complex"):
        obs = StoredObservations(NATIVE / name)
        path = make_path(name, 60., (0., 0., 0.))
        fine_time = (np.arange(600) + .5) / 10
        truth = np.stack([path(t).matrix() for t in fine_time])
        midpoint = np.stack([path(t).matrix() for t in np.arange(60) + .5])
        fine, coarse = [], []
        for i in range(60):
            ids, counts = merge(obs[i * 10:i * 10 + 10])
            a, b = [grouped_sparse(ids, counts, lookup, j) for j in range(2)]
            assert a.sum() == b.sum() == counts.sum()
            coarse.append(a)
            fine.append(b)
        np.savez(RESULTS / f"observed_{name}.npz", coarse=coarse, fine=fine, truth=truth, midpoint=midpoint)
        if name == "complex":
            arrays = {}
            for milliseconds, frames in ((500, 5), (1000, 10), (5000, 50)):
                for rep, first in enumerate((20, 210, 470)):
                    ids, counts = merge(obs[first:first+frames])
                    arrays[f"ids_{milliseconds}_{rep}"] = ids
                    arrays[f"counts_{milliseconds}_{rep}"] = counts
            np.savez(RESULTS / "runtime_observations.npz", **arrays)


def background_check(scanner, lookup):
    from ..exp10_acquisition_motion_estimation.background_pilot import (
        PromptWindows, RANDOM_FRACTION, SCATTER_FRACTION,
    )

    stationary = StoredObservations(NATIVE / "stationary")
    stop = stationary.offsets[200]
    template = stationary.indices[:stop], np.cumsum(stationary.counts[:stop], dtype=np.int64)
    total = 30000 / (1 - RANDOM_FRACTION - SCATTER_FRACTION)
    source = StoredObservations(NATIVE / "complex")
    seed = 141007
    windows = PromptWindows(source, scanner, 0, 1, dict(random=total*RANDOM_FRACTION,
        scatter=total*SCATTER_FRACTION), template, seed, ("random", "scatter"))
    features = ([], [])
    for i in range(60):
        ids, weights = merge(windows[i*10:i*10+10])
        for layout, cells in enumerate(features):
            cells.append(grouped_sparse(ids, weights, lookup, layout))
            assert cells[-1].sum() == weights.sum()
    with np.load(RESULTS / "observed_complex.npz") as clean:
        assert windows.totals["true"] == int(clean["coarse"].sum())
        np.savez(RESULTS / "observed_complex_random_scatter.npz", coarse=features[0], fine=features[1],
                 truth=clean["truth"], midpoint=clean["midpoint"])
    write_json(RESULTS / "background_audit.json", dict(seed=seed, nominal_true_rate=300000,
        fractions=dict(random=RANDOM_FRACTION, scatter=SCATTER_FRACTION), totals=windows.totals,
        true_events_shared=True, training_domain="true_only"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temporal-only", action="store_true")
    p.add_argument("--background-only", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    config = json.loads((HERE / "config.json").read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    cp.get_default_memory_pool().set_limit(size=9 * 2**30)
    start = perf_counter()
    scanner = AcquisitionScanner("brainweb", {"view_batch_size": config["projection_view_batch"]})
    lookup = tables(scanner, config["layouts"])
    (RESULTS / "checkpoints").mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / "checkpoints" / "scanner_geometry.npz", **lookup)
    if args.background_only:
        background_check(scanner, lookup)
        return
    if args.temporal_only:
        temporal(lookup)
        return
    transforms, pairs, local, sets = split(config)
    np.save(CACHE / "transforms.npy", transforms)
    write_json(RESULTS / "data_split_audit.json", dict(pairs=pairs, axes=local, splits=sets,
        overlap=0, train_phantoms=["brainweb04"], held_out_phantoms=["modified_shepp_logan"],
        train_absolute_pose_count=len(sets["train"]), independent_noise="fresh per grouped view",
        geometry_cells=[13824, 114240], native_dense_volume_allocated=False))
    projector = RateProjector(scanner, lookup)
    peak = 0.
    for phantom, image, indices in (("brainweb04", scanner.image, range(len(transforms))),
                                     ("modified_shepp_logan", modified_shepp_logan(scanner.grid), sets["test"])):
        mass = scanner.mass(image)
        for count, i in enumerate(indices):
            if args.limit is not None and count >= args.limit:
                break
            target = CACHE / f"{phantom}_{i:03d}.npz"
            if target.exists():
                continue
            transform = transforms[i]
            angles = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)
            pose = RigidPose(tuple(transform[:3, 3]), tuple(angles))
            moved = scanner.warp(image, pose)
            rates = projector.projection(moved)
            exact = scanner.mass(moved)
            np.testing.assert_allclose([v.sum(dtype=np.float64) for v in rates], exact, rtol=1e-4)
            np.savez(target, coarse=rates[0] / mass, fine=rates[1] / mass)
            free, total = cp.cuda.runtime.memGetInfo()
            peak = max(peak, (total - free) / 2**20)
            if count % 8 == 0:
                print(phantom, i, round(perf_counter() - start, 1), flush=True)
                write_json(RESULTS / "progress.json", dict(stage="rate generation", phantom=phantom,
                    index=int(i), elapsed_s=perf_counter() - start, sampled_device_mib=peak))
    if args.limit is None:
        temporal(lookup)
    resource = RESULTS / "projection_resources.json"
    previous = json.loads(resource.read_text()) if resource.exists() else {}
    write_json(resource, dict(wall_s=previous.get("wall_s", 0) + perf_counter() - start,
        sampled_device_mib=max(peak, previous.get("sampled_device_mib", 0))))


if __name__ == "__main__":
    main()
