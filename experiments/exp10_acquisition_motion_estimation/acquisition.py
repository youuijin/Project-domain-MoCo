"""Draw one sparse Poisson realization on native LORs per 0.1 s interval."""

from dataclasses import replace
from itertools import groupby
from pathlib import Path

import cupy as cp
import numpy as np

from configuration import PROJECT
from motion import KeyframedMotion, MotionKeyframe, motion_integration_edges
from phantom import Grid, common_grid, load_ras
from projection import compute_backend, configured_scanner
from simulation_environment.common import ENV, read_json
from vision import VisionProjector
from ..exp01_motion_modeling.run import Scanner, clock, vector

MOTION = PROJECT / "simulation_environment/motion/natural/config.json"


def make_path(name, duration, center):
    if name == "stationary":
        frames = [MotionKeyframe(0.0), MotionKeyframe(duration)]
    elif name == "development":
        frames = [MotionKeyframe(0.0), MotionKeyframe(duration * .35),
                  MotionKeyframe(duration * .45, (3., -2., 4.), (1., 2., -1.)),
                  MotionKeyframe(duration, (3., -2., 4.), (1., 2., -1.))]
    else:
        source = read_json(MOTION)["scenarios"][name]["keyframes"]
        frames = [MotionKeyframe(**(key | {"time_s": key["time_s"] * duration / 60})) for key in source]
    return KeyframedMotion(frames, center_mm=tuple(center))


class AcquisitionScanner(Scanner):
    """The Exp. 1 operators with geometry and sensitivity derived locally."""

    def __init__(self, case, cfg, smoke=False):
        self.case = case
        xp, device, _ = compute_backend()
        if device == "cpu" or device.id != 0 or cp.cuda.runtime.getDeviceCount() != 1:
            raise RuntimeError("Select GPU 0 with CUDA_VISIBLE_DEVICES=0 before starting Python.")
        self.config = configured_scanner()
        if smoke:
            self.config = replace(self.config, num_sides=16, endpoints_per_side=4,
                                  num_rings=8, rings_per_row=4, max_ring_difference=7,
                                  radial_bins=36, axial_center_extent_mm=140)
            affine = np.diag([5., 5., 5., 1.])
            affine[:3, 3] = -87.5
            self.grid = Grid((36, 36, 36), affine)
            x, y, z = np.ogrid[-87.5:92.5:5, -87.5:92.5:5, -87.5:92.5:5]
            q = ((x-4)/58)**2 + ((y+3)/46)**2 + (z/64)**2
            hot = ((x+17)/20)**2 + ((y-13)/17)**2 + ((z-17)/22)**2
            image = ((q <= 1) * (.4 + .5 * np.exp(-hot))).astype(np.float32)
        else:
            path = ENV / "phantoms" / case / "activity.nii.gz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing standardized activity: {path}")
            image, self.grid = load_ras(path)
            standard = common_grid()
            if self.grid.shape != standard.shape or not np.allclose(self.grid.affine, standard.affine):
                raise ValueError(f"Activity must use the common 2 mm grid: {path}")
        self.image = cp.asarray(image, dtype=cp.float32, order="C")
        self.p = VisionProjector(xp, device, self.config, self.grid.shape, self.grid.spacing, self.grid.origin)
        self.p.view_batch_size = cfg["view_batch_size"]
        self.d = self.p.lor_descriptor
        self.nv, self.nr, self.np = self.p.out_shape
        self.v, self.r = np.nonzero(self.d.valid)
        self.nvalid = len(self.v) * self.np
        endpoints = cp.asnumpy(self.d.endpoints)
        xy = endpoints[0, :, :2]
        start = xy[self.d.start_in_ring_index]
        end = xy[self.d.end_in_ring_index]
        self.xy = cp.asarray((start + end) * .5, dtype=cp.float64)
        self.z = cp.asarray((endpoints[self.d.start_plane_index, 0, 2] +
                            endpoints[self.d.end_plane_index, 0, 2]) * .5, dtype=cp.float64)
        dx, dy = np.moveaxis(end - start, -1, 0)
        self.line_radius = np.abs(start[..., 0]*dy-start[..., 1]*dx)/np.maximum(np.hypot(dx, dy), 1)
        self.sens = self.p.adjoint()
        self.base = self.mass(self.image)

    def distribution_blocks(self, image):
        occupied = np.argwhere(cp.asnumpy(cp.any(image > 0, axis=2)))
        support = occupied * self.grid.spacing[:2] + self.grid.origin[:2]
        radial_bound = np.linalg.norm(support, axis=1).max() + np.linalg.norm(self.grid.spacing[:2]) + .01
        accepted = self.d.valid & (self.line_radius <= radial_bound)
        planes = cp.arange(self.np)
        for section in self.p.batches():
            view, radial = np.nonzero(accepted[section])
            view += section.start
            if not len(view):
                continue
            start, end = self.d.coordinates(view[:, None], radial[:, None], planes)
            values = self.op((start.reshape(-1, 3), end.reshape(-1, 3)))(image)
            cdf = cp.cumsum(cp.maximum(values, 0), dtype=cp.float64)
            block_mass = float(cdf[-1])
            if block_mass > 0:
                yield (view * self.nr + radial) * self.np, cdf, block_mass


def merge(observations):
    indices = np.concatenate([obs[0] for obs in observations])
    weights = np.concatenate([obs[1] for obs in observations])
    if not len(indices):
        return indices, weights
    order = np.argsort(indices, kind="stable")
    indices = indices[order]
    first = np.flatnonzero(np.r_[True, indices[1:] != indices[:-1]])
    return indices[first], np.add.reduceat(weights[order], first, dtype=np.int32)


def draw(scanner, image, nominal_counts, generators, check):
    """Poisson block counts and conditional categorical positions give exact bin Poisson draws."""
    result = [[] for _ in generators]
    mass = 0.
    for lines, cdf, block_mass in scanner.distribution_blocks(image):
        check()
        mass += block_mass
        mean = nominal_counts * block_mass / scanner.base
        counts = [rng.poisson(mean) for rng in generators]
        if not sum(counts):
            continue
        uniforms = np.concatenate([rng.random(n) for rng, n in zip(generators, counts, strict=True)])
        positions = cp.asarray(np.minimum(uniforms * block_mass, np.nextafter(block_mass, 0.)))
        selected = cp.asnumpy(cp.searchsorted(cdf, positions, side="right"))
        native = lines[selected // scanner.np] + selected % scanner.np
        for picks, items in zip(np.split(native, np.cumsum(counts)[:-1]), result, strict=True):
            if picks.size:
                ids, multiplicity = np.unique(picks, return_counts=True)
                items.append((ids.astype(np.int32), multiplicity.astype(np.int32)))
    np.testing.assert_allclose(mass, scanner.mass(image), rtol=5e-5)
    empty = (np.empty(0, np.int32), np.empty(0, np.int32))
    return [merge(items) if items else empty for items in result], nominal_counts * mass / scanner.base


def integrate(path, edges, dt):
    plans = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        subedges = motion_integration_edges(path, [a, b], dt)
        weights = np.diff(subedges) / (b-a)
        poses = [path(t) for t in (subedges[1:] + subedges[:-1]) * .5]
        plans.append((poses, weights))
    return plans


def simulate(scanner, path, duration, dt, rate, seed, check, on_progress=None):
    edges = np.arange(round(duration / dt) + 1) * dt
    plans = integrate(path, edges, dt)
    keys = [tuple(vector(poses[0])) if all(p == poses[0] for p in poses) else i
            for i, (poses, _) in enumerate(plans)]
    generators = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(plans))]
    observations, expected = [], []
    started = clock()
    next_update = 50
    for _, frames in groupby(range(len(keys)), key=keys.__getitem__):
        frames = list(frames)
        check()
        poses, weights = plans[frames[0]]
        if len(poses) == 1:
            image = scanner.warp(scanner.image, poses[0]) if np.any(vector(poses[0])) else scanner.image
        else:
            image = cp.zeros_like(scanner.image)
            for pose, weight in zip(poses, weights, strict=True):
                image += scanner.warp(scanner.image, pose) * weight
        draws, mean = draw(scanner, image, dt * rate, [generators[i] for i in frames], check)
        observations.extend(draws)
        expected.extend([mean] * len(frames))
        if on_progress and (len(observations) >= next_update or len(observations) == len(plans)):
            on_progress(len(observations), len(plans), clock()-started)
            next_update = len(observations) + 50
    return observations, expected, clock()-started


def save_observations(path: Path, observations):
    offsets = np.r_[0, np.cumsum([len(obs[0]) for obs in observations], dtype=np.int64)]
    np.save(path / "offsets.npy", offsets)
    for column, name in enumerate(("indices", "counts")):
        output = np.lib.format.open_memmap(path / f"{name}.npy", mode="w+", dtype=np.int32,
                                          shape=(int(offsets[-1]),))
        for a, b, observation in zip(offsets[:-1], offsets[1:], observations, strict=True):
            output[a:b] = observation[column]
        del output


class StoredObservations:
    """View the sparse acquisition without loading all LOR indices into RAM."""

    def __init__(self, path):
        self.offsets = np.load(path/"offsets.npy", mmap_mode="r")
        self.indices = np.load(path/"indices.npy", mmap_mode="r")
        self.counts = np.load(path/"counts.npy", mmap_mode="r")

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, selection):
        if isinstance(selection, slice):
            return [self[i] for i in range(*selection.indices(len(self)))]
        a, b = self.offsets[selection:selection+2]
        return self.indices[a:b], self.counts[a:b]
