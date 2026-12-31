"""Reference-gauge alignment and image/pose diagnostics used only in evaluation."""

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.spatial.transform import Rotation

from ..exp14_segmentation_free.temporal import inverse, transforms


def roi_moments(points):
    homogeneous = np.c_[points, np.ones(len(points))]
    return (homogeneous.T @ homogeneous) / len(points)


def align(estimated, truth, moments):
    """Find a common reference-space transform A minimizing ROI TRE of E[t] A."""
    relative = inverse(estimated) @ truth
    mean = moments[:3, 3]
    centered = moments[:3, :3] - np.outer(mean, mean)
    mean_rotation = relative[:, :3, :3].mean(axis=0)
    u, _, vt = np.linalg.svd(mean_rotation @ centered)
    fix = np.diag([1., 1., np.linalg.det(u @ vt)])
    rotation = u @ fix @ vt
    correction = np.eye(4)
    correction[:3, :3] = rotation
    correction[:3, 3] = relative[:, :3, 3].mean(axis=0) + (mean_rotation-rotation) @ mean
    return estimated @ correction, correction


def frame_errors(estimated, truth, moments):
    delta = estimated[:, :3, :] - truth[:, :3, :]
    translation = np.linalg.norm(delta[:, :, 3], axis=1)
    relative_rotation = estimated[:, :3, :3] @ truth[:, :3, :3].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(relative_rotation).magnitude() * 180 / np.pi
    roi = np.sqrt(np.maximum(0, np.einsum("nij,jk,nik->n", delta, moments, delta)))
    return translation, rotation, roi


def rms(series):
    return float(np.sqrt(np.mean(series**2))) if len(series) else None


def jitter(estimated, truth, transition):
    values = []
    breaks = np.flatnonzero(np.diff(np.r_[False, ~transition, False]))
    for a, b in zip(breaks[::2], breaks[1::2], strict=True):
        residual = inverse(truth[a:b]) @ estimated[a:b]
        translation = residual[:, :3, 3]
        rotations = Rotation.from_matrix(residual[:, :3, :3])
        values.append(np.c_[np.linalg.norm(translation-translation.mean(axis=0), axis=1),
                            (rotations.mean().inv()*rotations).magnitude()*180/np.pi])
    total = np.concatenate(values) if values else np.empty((0, 2))
    return rms(total[:, 0]), rms(total[:, 1])


def evaluate(pose, truth, moments, transition):
    estimated = transforms(pose)
    aligned, correction = align(estimated, truth, moments)
    details = {}
    metrics = {}
    for label, estimate in (("absolute", estimated), ("aligned", aligned)):
        errors = frame_errors(estimate, truth, moments)
        for axis, series in zip(("translation_mm", "rotation_deg", "roi_mm"), errors, strict=True):
            details[f"{label}_{axis}"] = series
            metrics[f"{label}_{axis}_rmse"] = rms(series)
            metrics[f"{label}_transition_{axis}_rmse"] = rms(series[transition])
            metrics[f"{label}_max_{axis}"] = float(series.max())
    t, r = jitter(aligned, truth, transition)
    metrics.update(stationary_translation_jitter_mm=t, stationary_rotation_jitter_deg=r,
                   alignment_translation_mm=float(np.linalg.norm(correction[:3, 3])),
                   alignment_rotation_deg=float(Rotation.from_matrix(correction[:3, :3]).magnitude()*180/np.pi))
    return metrics, details, correction


def image_quality(image, oracle, labels, sigma):
    gm, wm = (binary_erosion(labels == i) for i in (2, 3))
    roi = (labels == 2) | (labels == 3)
    level = float(np.mean(image[roi]))
    image = image / level
    oracle = oracle / np.mean(oracle[roi])
    smooth = gaussian_filter(image, sigma)
    gm_mean, wm_mean = float(image[gm].mean()), float(image[wm].mean())
    # Gradient over the anatomical interface is a sharpness proxy, not a PSF measurement.
    edges = roi & ~(gm | wm)
    gradient = np.sqrt(sum(g*g for g in np.gradient(smooth)))
    return dict(wm_highpass_relative_rms=rms((image-smooth)[wm])/wm_mean,
                gm_to_wm_contrast=gm_mean/wm_mean,
                anatomical_edge_gradient_per_voxel=float(np.mean(gradient[edges])),
                scale_normalized_oracle_roi_rmse=rms((image-oracle)[roi]))
