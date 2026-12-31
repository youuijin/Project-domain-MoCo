"""Matched sparse PET estimators and relative motion evaluation."""

from types import SimpleNamespace

import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation

from ..exp01_motion_modeling.run import clock, rigid, support_points
from ..exp03_conventional_comparison.run import ProjectedFrames, reg_result
from ..exp04_accelerated_estimation.gradient import AdjointObjective, fit
from registration import gpu_prepare_registration
from .acquisition import draw, integrate, merge


def parameters(matrix, center):
    rotation = matrix[:3, :3]
    return np.r_[matrix[:3, 3]-center+rotation@center,
                 Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)]


def point_rms(points, difference):
    return float(np.sqrt(np.mean(np.sum((points @ difference[:3, :3].T +
                                        difference[:3, 3])**2, axis=1))))


def validate_relative_convention():
    center = np.array([9., 1., -4.])
    reference = rigid(np.array([4., -2., 3., 17., 3., -8.]), center).matrix()
    scanner = rigid(np.array([-3., 5., 2., -13., 24., 3.]), center).matrix()
    relative = scanner @ np.linalg.inv(reference)
    point = np.array([2., -4., 9., 1.])
    np.testing.assert_allclose(relative @ (reference @ point), scanner @ point)
    if np.allclose(np.linalg.inv(reference) @ scanner @ (reference @ point), scanner @ point):
        raise AssertionError("The validation transforms must not commute.")
    np.testing.assert_allclose(rigid(parameters(relative, center), center).matrix(), relative)


def evaluate(path, interval, reference, estimate, points, dt):
    a, b = np.asarray(interval) * dt
    ref_matrix = np.eye(4) if reference is None else path(sum(reference)*dt/2).matrix()
    inverse = np.linalg.inv(ref_matrix)
    middle = path((a+b)/2).matrix() @ inverse
    truth = parameters(middle, np.asarray(path(0.).center_mm))
    fields = {f"gt{i}": value for i, value in enumerate(truth)}
    if estimate is None:
        return fields | dict(finite=False, success_1mm=False)
    mid_ref_points = points@ref_matrix[:3, :3].T + ref_matrix[:3, 3]
    tre = point_rms(mid_ref_points, estimate-middle)
    interval_error = 0.
    times = np.arange(interval[0], interval[1]+1)*dt
    for poses, weights in integrate(path, times, dt):
        interval_error += sum(w * point_rms(mid_ref_points, estimate-p.matrix()@inverse)**2
                              for p, w in zip(poses, weights, strict=True))
    delta = estimate[:3, :3] @ middle[:3, :3].T
    return fields | dict(finite=True, success_1mm=tre<=1, tre_mm=tre,
                         translation_error_mm=float(np.linalg.norm(estimate[:3, 3]-middle[:3, 3])),
                         rotation_geodesic_deg=float(Rotation.from_matrix(delta).magnitude()*180/np.pi),
                         residual_interval_mm=float(np.sqrt(interval_error/(interval[1]-interval[0]))))


def variation(path, interval, points, dt):
    midpoint = path(sum(interval)*dt/2).matrix()
    times = np.arange(interval[0], interval[1]+1)*dt
    return max(point_rms(points, path(t).matrix()-midpoint) for t in times)


def frame_indices(frames, limit):
    return frames if len(frames) <= limit else [frames[i] for i in np.linspace(0, len(frames)-1, limit).astype(int)]


class Estimation:
    def __init__(self, scanner, cfg, check, remaining):
        self.scanner, self.cfg, self.check, self.remaining = scanner, cfg, check, remaining
        self.center = scanner.grid.center
        self.projected = ProjectedFrames(scanner)
        self.projected.scanner_config = scanner.config
        self.points = support_points(cp.asnumpy(scanner.image), scanner.grid)
        self.sensitivity_elapsed = 0.

    def reconstruct(self, observation):
        """Exp. 3 OSEM updates with the sparse numerator streamed in chunks."""
        self.check()
        t = clock()
        s = self.scanner
        subsets = self.cfg["osem_subsets"]
        setup_start = clock()
        sensitivities = self.projected.sensitivities(2, subsets)
        setup = clock()-setup_start
        if not self.sensitivity_elapsed:
            self.sensitivity_elapsed = setup
        image = cp.any(cp.stack([x>0 for x in sensitivities]), axis=0).astype(cp.float32)
        index, counts = observation
        choices = index//(s.nr*s.np) % subsets
        for _ in range(self.cfg["osem_iterations"]):
            for subset, sensitivity in enumerate(sensitivities):
                select = np.flatnonzero(choices == subset)
                numerator = cp.zeros_like(image)
                for start in range(0, len(select), 300000):
                    self.check()
                    chosen = select[start:start+300000]
                    op = s.op(s.endpoints(index[chosen]))
                    rates = op(image)
                    numerator += op.adjoint(cp.asarray(counts[chosen], dtype=cp.float32) /
                                            cp.maximum(rates, np.finfo(np.float32).tiny))
                image *= cp.where(sensitivity>0, numerator/cp.where(sensitivity>0, sensitivity, 1), 1)
        return image, clock()-t

    def reference(self, observations, interval, oracle=None):
        if oracle is not None:
            obs = oracle
        elif interval is None:
            return dict(image=self.scanner.image, alpha_base=self.scanner.base, seconds=0., count=None)
        else:
            obs = merge(observations[interval[0]:interval[1]])
        image, elapsed = self.reconstruct(obs)
        return dict(image=image, alpha_base=self.scanner.mass(image), seconds=elapsed, count=int(obs[1].sum()))

    def make_observation(self, observation):
        idx, count = observation
        return dict(idx=idx, y=cp.asarray(count, dtype=cp.float32),
                    target=int(count.sum(dtype=np.int64)), bg=0.)

    def exact(self, ref, obs, initial):
        self.check()
        t = clock()
        objective = AdjointObjective(self.scanner, ref["image"], self.center, ref["alpha_base"], obs)
        result = fit(objective, initial, "analytic", budget=self.cfg["exact_evaluations"],
                     reuse_initial=True, deadline=self.remaining())
        return result["x"] if result["finite"] else None, clock()-t, result["status"]

    def registration(self, ref, observation, moving=None):
        self.check()
        t = clock()
        s = self.scanner
        if "registration" not in ref:
            started = clock()
            ref["registration"] = gpu_prepare_registration(ref["image"], s.grid.spacing, s.grid.origin)
            ref["registration_setup_s"] = clock()-started
        if moving is None:
            moving, _ = self.reconstruct(observation)
        settings = dict(reg_method="lbfgs", metric="ncc", reg_init="centroid", coarse_budget=43, fine_budget=57)
        fitted = reg_result(ref["image"], moving, s.grid, self.center, settings, ref["registration"])
        return fitted["x"] if fitted["finite"] else None, clock()-t, "registration"

    def fisher_setup(self, ref):
        t = clock()
        s = self.scanner
        rng = np.random.default_rng(self.cfg["seed"]+89)
        observations, _ = draw(s, ref["image"], 9000*s.base/ref["alpha_base"], [rng], self.check)
        v = rng.integers(len(s.v), size=7000)
        uniform = ((s.v[v]*s.nr+s.r[v])*s.np+rng.integers(s.np, size=7000)).astype(np.int32)
        idx, w = merge([observations[0], (uniform, np.ones(len(v), dtype=np.int32))])
        op = s.op(s.endpoints(idx))
        weights = cp.asarray(w)/(9000*op(ref["image"])/ref["alpha_base"]+7000/s.nvalid)
        return (op, weights), clock()-t

    def local_fisher(self, ref, obs, initial, proposal):
        from ..exp06_learned_motion_update.run import step

        t = clock()
        case = SimpleNamespace(scanner=self.scanner, center=self.center)
        objective = AdjointObjective(self.scanner, ref["image"], self.center, ref["alpha_base"], obs)
        x = initial.copy()
        for _ in range(3):
            self.check()
            _, gradient, info, *_ = step(case, ref, objective, x, proposal)
            if gradient is None:
                return None, clock()-t, "zero occupied-bin support"
            try:
                x = np.clip(x-.75*np.linalg.solve(info, gradient), -18, 18)
            except np.linalg.LinAlgError:
                return None, clock()-t, "singular Fisher matrix"
        return x, clock()-t, "three updates"
