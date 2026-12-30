"""Sinogram MLEM/OSEM, known-motion list-mode MLEM, and cumulative 2D FBP."""

import argparse
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
from array_api_compat import device as array_device, get_namespace
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

from configuration import run_command
from listmode import bin_listmode_frames, pose_event_groups
from motion import read_motion_samples, transform_endpoints
from nifti_io import activity_affine, save_activity_nifti
from physics import load_prompt_correction
from preprocessing import rebin_axial_events
from projection import (
    compute_backend, compute_backend_name, make_lor_projector, projector_from_metadata, sensitivity_fov, to_numpy,
)
from simulation import reference_truth
from visualization import save_coronal_residuals, save_progress_gif
from vision import VisionProjector

if TYPE_CHECKING:
    from parallelproj import Array


def _nonnegative_array(value, shape, name, xp, device, *, broadcast=False):
    array = xp.asarray(value, dtype=xp.float32, device=device)
    if broadcast:
        result = xp.broadcast_to(array, shape)
    else:
        result = array
    if result.shape != shape or not xp.isfinite(array).all() or xp.any(array < 0):
        raise ValueError(f"{name} must be finite and nonnegative with shape {shape}")
    return result

def _em(projector, data, iterations, initial, background, weights, subsets):
    if iterations < 1:
        raise ValueError("iterations must be at least one")
    if subsets > 1 and projector.lor_descriptor.view_axis_num != 0:
        raise ValueError("OSEM requires views on the first sinogram axis")
    view_count = projector.out_shape[0]
    if not 1 <= subsets <= view_count:
        raise ValueError("subsets must be between one and the number of views")

    xp = projector.xp
    device = array_device(projector.img_origin)
    data = _nonnegative_array(data, projector.out_shape, "data", xp, device)
    background = _nonnegative_array(background, projector.out_shape, "background", xp, device, broadcast=True)
    weights = _nonnegative_array(weights, projector.out_shape, "weights", xp, device, broadcast=True)
    image = (
        xp.ones(projector.in_shape, dtype=xp.float32, device=device)
        if initial is None
        else _nonnegative_array(initial, projector.in_shape, "initial", xp, device).copy()
    )

    updates = []
    supported = xp.zeros(projector.in_shape, dtype=xp.bool, device=device)
    for index in range(subsets):
        views = slice(index, None, subsets)
        operator = projector
        if subsets > 1:
            operator = copy(projector)
            operator.views = projector.views[views]
        sensitivity = operator.adjoint(xp.ascontiguousarray(weights[views]))
        visible = sensitivity > 0
        supported |= visible
        updates.append((operator, views, visible, xp.where(visible, sensitivity, 1)))

    for _ in range(iterations):
        for operator, views, visible, sensitivity in updates:
            expected = weights[views] * operator(image) + background[views]
            ratio = data[views] / xp.maximum(expected, np.finfo(np.float32).eps)
            backprojection = operator.adjoint(weights[views] * ratio)
            # Retain the current value when this subset cannot see a voxel.
            image *= xp.where(visible, backprojection / sensitivity, 1)

    image[~supported] = 0
    return to_numpy(image)

def vision_mlem(projector, data, iterations, initial=None, sensitivity=None):
    """Full-data MLEM for true-only VRP counts with batched positive-bin numerators."""
    if iterations < 1 or data.shape != projector.out_shape:
        raise ValueError("Use a positive iteration count and the projector's VRP shape")
    xp, device = projector.xp, projector.device
    sensitivity = projector.adjoint() if sensitivity is None else xp.asarray(sensitivity, device=device)
    sensitivity = _nonnegative_array(sensitivity, projector.in_shape, "sensitivity", xp, device)
    support = sensitivity > 0
    denominator = xp.where(support, sensitivity, 1)
    image = xp.astype(support, xp.float32) if initial is None else (
        _nonnegative_array(initial, projector.in_shape, "initial", xp, device) * support
    )
    batches = []
    for section in projector.batches():
        valid = projector.lor_descriptor.valid[projector.views[section]]
        values = to_numpy(data[section])
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values[~valid] != 0):
            raise ValueError("Counts must be finite, nonnegative and zero in virtual-slot bins")
        physical = values[valid].ravel()
        indices = np.flatnonzero(physical).astype(np.int32)
        if len(indices):
            batches.append((section, indices, physical[indices].astype(np.float32)))
    for _ in range(iterations):
        numerator = xp.zeros_like(image)
        for section, indices, counts in batches:
            operator, _, _ = projector.batch_operator(section, selected=indices)
            expected = xp.maximum(operator(image), np.finfo(np.float32).eps)
            numerator += operator.adjoint(xp.asarray(counts, device=device) / expected)
        image *= numerator / denominator
    return to_numpy(image)


def mlem(projector, data, iterations=10, *, initial=None, background=0.0, weights=1.0):
    """Run full-data EM with multiplicative LOR weights and additive background counts."""
    if isinstance(projector, VisionProjector) and np.isscalar(background) and np.isscalar(weights):
        if background == 0 and weights == 1:
            return vision_mlem(projector, data, iterations, initial)
    return _em(projector, data, iterations, initial, background, weights, subsets=1)

def osem(projector, data, iterations=4, *, subsets=4, initial=None, background=0.0, weights=1.0):
    """Run one sweep through interleaved view subsets per iteration (VRP order)."""
    return _em(projector, data, iterations, initial, background, weights, subsets)


@dataclass
class PoseProjection:
    operator: object
    counts: "Array"
    sensitivity: "Array"
    num_events: int
    weights: "Array"
    background_rate: "Array"
    total_background_rate: float
    exposure_s: float


def prepare_pose_projection(projector, counts, scanner_to_ref, *, correction=None, exposure_s=1.0):
    """Build the observed LOR projector and the full scanner sensitivity for a pose."""
    xp = projector.xp
    device = array_device(projector.img_origin)
    spacing = tuple(to_numpy(projector.voxel_size))

    def operator(start, end):
        return make_lor_projector(start, end, projector.in_shape, spacing, projector.img_origin)

    sensitivity = xp.zeros(projector.in_shape, dtype=xp.float32, device=device)
    occupied_starts, occupied_ends, observed = [], [], []
    observed_weights, observed_background = [], []
    total_background = 0.0
    # Enumerate native detector pairs in blocks, including the LORs with zero events.
    views = projector.views
    view_batch = projector.view_batch_size if isinstance(projector, VisionProjector) else 32
    for offset in range(0, len(views), view_batch):
        selected = views[offset:offset + view_batch]
        start, end = projector.lor_descriptor.get_lor_coordinates(views=selected)
        start = transform_endpoints(start.reshape(-1, 3), scanner_to_ref)
        end = transform_endpoints(end.reshape(-1, 3), scanner_to_ref)
        full = operator(start, end)
        view_slice = slice(offset, offset + len(selected))
        if correction is None:
            weights = xp.ones(full.out_shape, dtype=xp.float32, device=device)
            background = xp.zeros_like(weights)
        else:
            weights = xp.asarray(correction.weights[view_slice].ravel(), device=device)
            background = xp.asarray(correction.background_rate[view_slice].ravel(), device=device)
        sensitivity += full.adjoint(weights)
        if correction is not None:
            total_background += background.sum(dtype=xp.float64)
        if isinstance(projector, VisionProjector):
            valid = xp.asarray(projector.lor_descriptor.valid[selected, :, None], device=device)
            valid = xp.broadcast_to(valid, counts[view_slice].shape).ravel()
            # Structural entries contribute neither sensitivity nor background.
            if correction is not None:
                total_background -= background[~valid].sum(dtype=xp.float64)
        block = xp.asarray(counts[view_slice].ravel(), device=device)
        keep = block > 0
        occupied_starts.append(start[keep])
        occupied_ends.append(end[keep])
        observed.append(block[keep])
        observed_weights.append(weights[keep])
        observed_background.append(background[keep])
    values = xp.concat(observed).astype(xp.float32)
    return PoseProjection(operator(xp.concat(occupied_starts), xp.concat(occupied_ends)),
                          values, sensitivity, int(counts.sum(dtype=np.int64)),
                          xp.concat(observed_weights), xp.concat(observed_background),
                          float(total_background), exposure_s)


def conditional_mlem(poses, reference_sensitivity, count_rate, iterations, *, field_of_view=None):
    """Profile out the per-pose event rate, matching count-normalized simulation."""
    xp = get_namespace(reference_sensitivity)
    image = xp.ones_like(reference_sensitivity)
    support = xp.zeros_like(image, dtype=xp.bool)
    for pose in poses:
        support |= pose.sensitivity > 0
    if field_of_view is not None:
        support &= field_of_view
    image[~support] = 0
    eps = np.finfo(np.float32).eps
    objectives = []
    for _ in range(iterations):
        hit_backprojection = xp.zeros_like(image)
        expected_backprojection = xp.zeros_like(image)
        log_likelihood = 0.0
        for pose in poses:
            rate = xp.sum(pose.sensitivity * image, dtype=xp.float64)
            if not bool(xp.isfinite(rate) & (rate > 0)):
                raise ValueError("A motion pose has no positive predicted event rate")
            prediction = pose.operator(image)
            prediction = xp.maximum(prediction, eps)
            log_likelihood += xp.sum(pose.counts * xp.astype(xp.log(prediction), xp.float64))
            log_likelihood -= pose.num_events * xp.log(rate)
            hit_backprojection += pose.operator.adjoint(pose.counts / prediction)
            expected_backprojection += (pose.num_events / rate) * pose.sensitivity
        visible = expected_backprojection > 0
        image *= xp.where(visible, hit_backprojection / xp.where(visible, expected_backprojection, 1), 0)
        objectives.append(float(log_likelihood))
    intensity = xp.sum(reference_sensitivity * image, dtype=xp.float64)
    if not bool(xp.isfinite(intensity) & (intensity > 0)):
        raise ValueError("Reconstruction has no positive predicted rate in the reference scanner geometry")
    return image * (count_rate / intensity), objectives

def calibrated_mlem(poses, iterations, *, field_of_view=None):
    """Reconstruct prompts using known gains, transmission, and background rates."""
    sensitivity = sum(pose.exposure_s * pose.sensitivity for pose in poses)
    xp = get_namespace(sensitivity)
    prompt_count = sum(pose.num_events for pose in poses)
    background_count = sum(pose.exposure_s * pose.total_background_rate for pose in poses)
    support = sensitivity > 0
    if field_of_view is not None:
        support &= field_of_view
    if not support.any():
        raise ValueError("The reconstruction FOV has no positive scanner sensitivity")
    initial = max(prompt_count - background_count, 1.0) / sensitivity[support].sum(dtype=xp.float64)
    image = support.astype(xp.float32) * initial
    visible = sensitivity > 0
    denominator = xp.where(visible, sensitivity, 1)
    eps = np.finfo(np.float32).eps
    objectives = []
    for _ in range(iterations):
        numerator = xp.zeros_like(image)
        log_likelihood = -xp.sum(sensitivity * image, dtype=xp.float64) - background_count
        for pose in poses:
            if not pose.num_events:
                continue
            rate = xp.maximum(pose.weights * pose.operator(image) + pose.background_rate, eps)
            log_likelihood += xp.sum(pose.counts * xp.astype(xp.log(rate), xp.float64))
            numerator += pose.operator.adjoint(pose.weights * (pose.counts / rate))
        image *= xp.where(visible, numerator / denominator, 0)
        objectives.append(float(log_likelihood))
    return image, objectives

def run_reconstruction(
    run, output, *, iterations, baseline=None, static_baseline=None, corrections="matched", sensitivity_floor=None,
):
    if output.exists() or iterations < 1:
        raise ValueError("Use a new output directory and a positive iteration count")
    start = perf_counter()
    metadata = json.loads((run / "metadata.json").read_text())
    if metadata.get("tof", False):
        raise ValueError("This known-motion implementation expects non-TOF list-mode")
    projector = projector_from_metadata(metadata)
    backend = compute_backend_name()
    print(f"Reconstruction backend: {backend}", flush=True)
    field_of_view = sensitivity_fov(projector, sensitivity_floor)
    if metadata["sinogram_axis_order"] != "VRP":
        raise ValueError("Expected native sinogram axes in view, radial, plane order")
    events = np.load(run / "events.npy", allow_pickle=False, mmap_mode="r")
    calibrated = "prompt_model" in metadata
    apply_corrections = calibrated and corrections != "none"
    if corrections == "fixed-attenuation" and not calibrated:
        raise ValueError("Fixed attenuation requires a simulated prompt model")
    starts, stops, matrices = read_motion_samples(run, metadata)
    poses, records = [], []
    reference_sensitivity = None
    groups = pose_event_groups(events, starts, stops, matrices, include_empty=calibrated)
    for index, (matrix, selected, edges, exposure) in enumerate(groups):
        scanner_to_ref = np.linalg.inv(matrix)
        # Count identical detector pairs before transforming their continuous coordinates.
        counts, = bin_listmode_frames(selected, edges, projector, allow_empty=calibrated)
        correction = None
        if apply_corrections:
            fixed_pose = matrices[0] if corrections == "fixed-attenuation" else None
            correction = load_prompt_correction(run, metadata, matrix, attenuation_pose=fixed_pose)
        pose = prepare_pose_projection(projector, counts, scanner_to_ref, correction=correction, exposure_s=exposure)
        poses.append(pose)
        if np.allclose(scanner_to_ref, np.eye(4), atol=1e-9):
            reference_sensitivity = pose.sensitivity
        records.append({
            "events": pose.num_events,
            "exposure_s": exposure,
            "occupied_detector_pairs": len(pose.counts),
            "scanner_to_reference": scanner_to_ref.tolist(),
        })
        print(f"Pose {index + 1}: {pose.num_events:,} events", flush=True)
    if not poses or sum(pose.num_events for pose in poses) != len(events):
        raise ValueError("The pose groups did not preserve all input events")
    if not calibrated and reference_sensitivity is None:
        reference_sensitivity = projector.adjoint(
            projector.xp.ones(projector.out_shape, dtype=projector.xp.float32,
                              device=array_device(projector.img_origin))
        )

    prepared = perf_counter()
    if calibrated:
        image, objectives = calibrated_mlem(poses, iterations, field_of_view=field_of_view)
    else:
        image, objectives = conditional_mlem(
            poses, reference_sensitivity, len(events) / metadata["duration_s"], iterations, field_of_view=field_of_view,
        )
    brainweb = metadata.get("brainweb_y_reversed", False)
    image = to_numpy(image)
    spacing, origin = to_numpy(projector.voxel_size), to_numpy(projector.img_origin)
    affine = activity_affine(spacing, origin, brainweb=brainweb)
    summary = {
        "source_listmode": str(run.resolve()),
        "events": len(events),
        "duration_s": metadata["duration_s"],
        "mlem_iterations": iterations,
        "compute_backend": backend,
        "sensitivity_floor_fraction": sensitivity_floor,
        "motion_model": "true inverse rigid transform of continuous non-TOF LOR endpoints",
        "rate_model": (
            "known pose gain, attenuation, and additive background rates"
            if apply_corrections else "unit gain with zero background" if calibrated
            else "conditional on each pose's total count"
        ),
        "prompt_corrections": corrections if apply_corrections else "none",
        "poses": records,
        "log_likelihood_before_each_update": objectives,
        "prepare_seconds": prepared - start,
        "mlem_seconds": perf_counter() - prepared,
    }
    truth = reference_truth(metadata, projector, np.eye(4), metadata["duration_s"], len(events))
    if truth is not None:
        summary["nrmse_to_reference_phantom"] = float(
            np.linalg.norm((image - truth).ravel()) / np.linalg.norm(truth.ravel())
        )
    comparisons = {}
    if static_baseline is not None:
        comparisons["Static MLEM"] = static_baseline / "static_mlem.nii.gz"
    if baseline is not None:
        comparisons.update({
            "Moving pooled": baseline / "pooled_mlem.nii.gz",
            "Moving + registration": baseline / "registered_mlem.nii.gz",
            "Image-space true motion": baseline / "true_motion_mlem.nii.gz",
        })
    volumes = {}
    for label, path in comparisons.items():
        reconstruction = nib.load(path)
        if reconstruction.shape != image.shape or not np.allclose(reconstruction.affine, affine):
            raise ValueError(f"Comparison image grid differs from the reference grid: {path}")
        volumes[label] = np.asarray(reconstruction.dataobj)
    volumes["LOR-space true motion"] = image
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "reconstruction"
        staged.mkdir()
        save_activity_nifti(staged / "true_lor_mlem.nii.gz", image, affine)
        if truth is not None:
            save_coronal_residuals(staged / "coronal_gt_comparison.png", truth, volumes, spacing)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output)


def cumulative_fbp(events, metadata, *, slice_mm=0.0, slab_mm=16.0, frames=24):
    """Reconstruct cumulative coincidence prefixes and return images with their checkpoints."""
    from parallelproj.projectors import ParallelViewProjector2D

    if not np.isfinite([slice_mm, slab_mm]).all() or slab_mm <= 0:
        raise ValueError("Slice position must be finite and slab thickness must be positive")
    if frames < 2:
        raise ValueError("At least two FBP checkpoints are required")
    if not len(events) or not np.isfinite(events["time_s"]).all() or np.any(np.diff(events["time_s"]) < 0):
        raise ValueError("Expected a nonempty time-ordered list-mode acquisition")

    shape = tuple(metadata["image_shape"][:2])
    spacing = tuple(metadata["voxel_size_mm"][:2])
    origin = tuple(metadata["image_origin_mm"][:2])
    radial_step = 4.0
    num_views = 112
    selected, radial, views = rebin_axial_events(events, slice_mm, slab_mm, radial_step, num_views)
    if not len(selected):
        raise ValueError("The requested axial slab contains no coincidences")
    corner = np.maximum(np.abs(origin), np.abs(np.asarray(origin) + (np.asarray(shape) - 1) * spacing))
    radius = float(np.linalg.norm(corner))
    half_bins = max(int(np.ceil(radius / radial_step)), int(np.max(np.abs(radial))))
    xp, device, _ = compute_backend()
    radial_positions = radial_step * xp.arange(-half_bins, half_bins + 1, dtype=xp.float32, device=device)
    view_angles = (xp.arange(num_views, dtype=xp.float32, device=device) + 0.5) * (np.pi / num_views)
    # This projector uses normals (cos(phi), -sin(phi)) for its two image axes.
    projector = ParallelViewProjector2D(
        shape, radial_positions, -view_angles, radius + radial_step, origin, spacing
    )

    histogram = xp.zeros(projector.out_shape, dtype=xp.uint64, device=device)
    radial = xp.asarray(radial + half_bins, device=device)
    views = xp.asarray(views, device=device)
    fft_size = next_fast_len(2 * len(radial_positions))
    frequency = rfftfreq(fft_size, d=radial_step)
    ramp_hann = xp.asarray(frequency * (0.5 + 0.5 * np.cos(2 * np.pi * radial_step * frequency)), device=device)
    fft_forward, fft_inverse = (rfft, irfft) if device == "cpu" else (xp.fft.rfft, xp.fft.irfft)
    checkpoints = np.unique(np.r_[0, np.rint(np.geomspace(1, len(selected), frames)).astype(int)])
    images, progress = [], []
    previous = 0
    for count in checkpoints:
        xp.add.at(histogram, (radial[previous:count], views[previous:count]), 1)
        filtered = fft_inverse(
            fft_forward(histogram, n=fft_size, axis=0) * ramp_hann[:, None], n=fft_size, axis=0
        )[:len(radial_positions)]
        image = projector.adjoint(xp.ascontiguousarray(filtered, dtype=xp.float32))
        # Equalize exposure so the GIF shows image convergence as well as count accumulation.
        if count:
            image *= len(selected) / count
        images.append(to_numpy(image))
        if count == 0:
            received, time_s = 0, 0.0
        else:
            received = len(events) if count == len(selected) else int(selected[count - 1]) + 1
            time_s = float(events["time_s"][received - 1])
        progress.append({"events_in_slab": int(count), "events_received": received, "time_s": time_s})
        previous = count
    return images, progress


def fbp_command(argv=None):
    parser = argparse.ArgumentParser(description='Preview cumulative axial-slab 2D FBP.')
    parser.add_argument("run_dir", type=Path, help="Static list-mode simulation directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slice-mm", type=float, default=0)
    parser.add_argument("--slab-mm", type=float, default=16)
    parser.add_argument("--frames", type=int, default=24, help="Number of nonzero count checkpoints")
    args = parser.parse_args(argv)
    output = args.output or args.run_dir / "progressive_fbp"
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    try:
        metadata = json.loads((args.run_dir / "metadata.json").read_text())
        events = np.load(args.run_dir / "events.npy", allow_pickle=False, mmap_mode="r")
        images, progress = cumulative_fbp(
            events, metadata, slice_mm=args.slice_mm, slab_mm=args.slab_mm, frames=args.frames,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output.parent.mkdir(parents=True, exist_ok=True)
    brainweb = metadata.get("brainweb_y_reversed", Path(metadata["phantom"]).parent.name == "brainweb")
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "fbp"
        staged.mkdir()
        affine = activity_affine(
            metadata["voxel_size_mm"], [*metadata["image_origin_mm"][:2], args.slice_mm], brainweb=brainweb
        )
        save_activity_nifti(staged / "fbp_final_axial.nii.gz", images[-1][..., None], affine)
        save_progress_gif(staged / "reconstruction_progress.gif", images, progress, args.slice_mm, brainweb=brainweb)
        summary = {
            "method": "2D FBP with axial midpoint rebinning and a Hann-windowed ramp",
            "compute_backend": compute_backend_name(),
            "slice_mm": args.slice_mm,
            "slab_thickness_mm": args.slab_mm,
            "checkpoints": progress,
        }
        (staged / "reconstruction.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output)
    print(f"{output} ({progress[-1]['events_in_slab']:,} slab events)")


def known_motion_command(argv=None):
    parser = argparse.ArgumentParser(description='Reconstruct with specified motion and continuous LORs.')
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--sensitivity-floor", type=float, help="Restrict initialization to a fraction of peak stationary sensitivity")
    parser.add_argument("--baseline", type=Path, help="Existing frame-based comparison directory")
    parser.add_argument("--static-baseline", type=Path, help="Existing static MLEM directory")
    parser.add_argument("--corrections", choices=("matched", "fixed-attenuation", "none"), default="matched",
                        help="Model to use when the acquisition includes attenuation and background prompts")
    args = parser.parse_args(argv)
    try:
        run_reconstruction(
            args.run, args.output, iterations=args.iterations, baseline=args.baseline,
            static_baseline=args.static_baseline, corrections=args.corrections,
            sensitivity_floor=args.sensitivity_floor,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    run_command(__doc__, {
        'fbp': fbp_command,
        'known-motion': known_motion_command,
    })
