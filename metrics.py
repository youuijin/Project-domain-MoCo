"""Reconstruction-free scores for changes in PET measurements."""

from dataclasses import dataclass

import numpy as np
from array_api_compat import device as array_device
from scipy.special import xlogy
from scipy.stats import rankdata

from listmode import lor_midpoints
from projection import to_numpy

# Flipping two eigenvectors preserves a right-handed frame and the covariance.
PROPER_SIGNS = np.array(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))

METHOD_LABELS = {
    "normalized_l2": "Normalized L2",
    "ncc_distance": "1 − NCC",
    "cod_mm": "COD",
    "moments_mm": "Moments",
    "poisson_lrt": "Poisson LRT",
}


def listmode_cod(events):
    """Return the mean LOR midpoint in scanner coordinates (mm) for non-TOF events."""
    if len(events) == 0:
        raise ValueError("COD requires at least one event")
    return 0.5 * (events["start_mm"].mean(axis=0, dtype=np.float64)
                  + events["end_mm"].mean(axis=0, dtype=np.float64))


@dataclass(frozen=True)
class DistributionGeometry:
    shape: tuple[int, int, int]
    support: np.ndarray
    view: np.ndarray
    midpoint_mm: np.ndarray
    moment_coordinates_mm: np.ndarray

    @classmethod
    def from_projector(cls, projector, width, support):
        """Get the representative LOR of each grouped VRP bin."""
        n_views, n_radial, _ = projector.out_shape
        view_starts = np.arange(0, n_views, width)
        radial_starts = np.arange(0, n_radial, width)
        views = (view_starts + np.minimum(view_starts + width, n_views)) // 2
        radials = (radial_starts + np.minimum(radial_starts + width, n_radial)) // 2
        xp = projector.xp
        device = array_device(projector.img_origin)
        start, end = projector.lor_descriptor.get_lor_coordinates(views=xp.asarray(views, device=device))
        radials = xp.asarray(radials, device=device)
        midpoint = to_numpy(0.5 * (start[:, radials] + end[:, radials]))
        central_lor = to_numpy(end[:, n_radial // 2, 0, :2] - start[:, n_radial // 2, 0, :2])
        normal = np.stack((-central_lor[:, 1], central_lor[:, 0]), axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        radial_mm = np.einsum("vrpi,vi->vrp", midpoint[..., :2], normal)[support]
        view = np.nonzero(support)[0]
        midpoint = midpoint[support].astype(np.float64)
        radial_mm = radial_mm.astype(np.float64)
        axial_mm = midpoint[:, 2]
        coordinates = np.stack((radial_mm, radial_mm**2, axial_mm, axial_mm**2))
        return cls(support.shape, support, view, midpoint, coordinates)

    def moments(self, counts):
        """Calculate radial and axial mean and standard deviation in each view."""
        n_views = self.shape[0]
        totals = np.bincount(self.view, weights=counts, minlength=n_views)
        sums = np.stack([
            np.bincount(self.view, weights=counts * coord, minlength=n_views)
            for coord in self.moment_coordinates_mm
        ])
        means = sums / np.maximum(totals, 1)
        means[1::2] = np.sqrt(np.maximum(means[1::2] - means[::2] ** 2, 0))
        return totals, means


def compare_distributions(a, b, geometry, *, cod_a=None, cod_b=None):
    """Compare aligned, nonnegative counts on the geometry's shared support."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    n_a, n_b = a.sum(), b.sum()
    if not (n_a > 0 and n_b > 0):
        raise ValueError("Each comparison window must contain events")
    p, q = a / n_a, b / n_b
    p2, q2, pq = np.dot(p, p), np.dot(q, q), np.dot(p, q)
    uniform = 1 / np.prod(geometry.shape)
    centered_norm = np.sqrt(max(p2 - uniform, 0) * max(q2 - uniform, 0))
    ncc = np.clip((pq - uniform) / centered_norm, -1, 1) if centered_norm > 0 else float(np.array_equal(p, q))
    if cod_a is None:
        cod_a = p @ geometry.midpoint_mm
    if cod_b is None:
        cod_b = q @ geometry.midpoint_mm

    view_a, moments_a = geometry.moments(a)
    view_b, moments_b = geometry.moments(b)
    view_weight = np.minimum(view_a / n_a, view_b / n_b)
    moments_mm = np.nan
    if view_weight.sum() > 0:
        moments_mm = np.sqrt(np.average(np.mean((moments_a - moments_b)**2, axis=0), weights=view_weight))

    occupied = (a + b) > 0
    observed_a, observed_b = a[occupied], b[occupied]
    pooled = (observed_a + observed_b) / (n_a + n_b)
    deviance = 2 * np.sum(xlogy(observed_a, observed_a / (n_a * pooled))
                          + xlogy(observed_b, observed_b / (n_b * pooled)))
    return {
        "normalized_l2": float(np.linalg.norm(p - q) / np.sqrt(p2)),
        "ncc_distance": float(1 - ncc),
        "cod_mm": float(np.linalg.norm(cod_a - cod_b)),
        "moments_mm": float(moments_mm),
        "poisson_lrt": float(max(deviance, 0)),
    }


def difference_score(a, b):
    """Standardized energy of count differences under an equal-rate Poisson null."""
    total = a + b
    occupied = total > 0
    if not occupied.any():
        return 0.0
    total = total[occupied].astype(np.float64)
    difference = (b[occupied] - a[occupied]).astype(np.float64)
    # Under the null B given A+B is Binomial(total, 1/2).
    energy_variance = 2 * np.sum(1 - 1 / total)
    if energy_variance <= 0:
        return 0.0
    return float(np.sum(difference**2 / total - 1) / np.sqrt(energy_variance))


def midpoint_covariance(events):
    points = lor_midpoints(events)
    if len(points) < 3:
        raise ValueError("Each PCA window needs at least three events")
    points -= points.mean(axis=0)
    return points.T @ points / len(points)


def principal_axes(covariance):
    values, axes = np.linalg.eigh(covariance)
    axes[..., :, -1] *= np.where(np.linalg.det(axes) < 0, -1, 1)[..., None]
    relative_gap = np.diff(values, axis=-1).min(axis=-1) / values[..., -1]
    return axes, relative_gap

def orientation_change_deg(a, b):
    """Return the smallest relative rotation over equivalent PCA axis sign choices."""
    aligned = np.sum(a * b, axis=-2)
    trace = np.max(aligned @ PROPER_SIGNS.T, axis=-1)
    return np.rad2deg(np.arccos(np.clip((trace - 1) * 0.5, -1, 1)))

def axis_change_deg(a, b, index):
    cosine = np.abs(np.sum(a[..., :, index] * b[..., :, index], axis=-1))
    return np.rad2deg(np.arccos(np.clip(cosine, 0, 1)))


def summarize_scores(calibration, static_scores, moved_scores):
    methods = {}
    for i, method in enumerate(METHOD_LABELS):
        null = calibration[:, i]
        static, moving = static_scores[:, i], moved_scores[:, i]
        null, static, moving = (
            sample[np.isfinite(sample)] for sample in (null, static, moving)
        )
        result = {"valid_calibration": len(null), "valid_static": len(static), "valid_motion": len(moving)}
        if len(null) and len(static) and len(moving):
            cutoff = np.percentile(null, 95)
            ranks = rankdata(np.concatenate((static, moving)))[len(static):]
            u = ranks.sum() - len(moving) * (len(moving) + 1) / 2
            result.update({
                "cutoff": float(cutoff),
                "false_positive_rate": float(np.mean(static > cutoff)),
                "detection_rate": float(np.mean(moving > cutoff)),
                "auc": float(u / (len(static) * len(moving))),
            })
        methods[method] = result
    return methods


def pairwise_scores_from_totals(totals, bins):
    """Calculate pairwise count scores from raw midpoint and count moments.

    The two 11-element moment vectors store sum, squared sum, three first
    moments and six distinct second moments. The last six elements hold the
    cross-product, Poisson deviance and the pooled profile comparisons.
    """
    a, b = totals[..., :11], totals[..., 11:22]
    n, m = a[..., 0], b[..., 0]
    if np.any(n <= 0) or np.any(m <= 0):
        raise ValueError("Pairwise scores require two positive totals")
    p2, q2 = a[..., 1] / n**2, b[..., 1] / m**2
    cross = totals[..., 22] / (n * m)
    l2 = np.sqrt(np.maximum(0, p2 + q2 - 2 * cross))
    base = 1 / np.asarray(bins)
    norm = np.sqrt(np.maximum(0, p2 - base) * np.maximum(0, q2 - base))
    ncc = np.divide(cross - base, norm, out=np.where(l2 < 1e-12, 1., 0.), where=norm > 0)
    mean_a, mean_b = a[..., 2:5] / n[..., None], b[..., 2:5] / m[..., None]
    covariance = (a[..., 5:11] / n[..., None] - b[..., 5:11] / m[..., None])
    i, j = np.triu_indices(3)
    covariance -= mean_a[..., i] * mean_a[..., j] - mean_b[..., i] * mean_b[..., j]
    cov_distance = np.sqrt(np.sum(covariance**2 * np.where(i == j, 1, 2), axis=-1))
    weight = totals[..., 26]
    profiles = np.sqrt(np.divide(totals[..., 24:26], weight[..., None],
                                 out=np.zeros_like(totals[..., 24:26]), where=weight[..., None] > 0))
    return np.stack((l2, 1 - np.clip(ncc, -1, 1), np.linalg.norm(mean_a - mean_b, axis=-1),
                     cov_distance, profiles[..., 0], profiles[..., 1], np.maximum(0, totals[..., 23]),
                     np.abs(n - m)), axis=-1)
