"""Compare Phase 1 with a public-specification Vision 600 geometry."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from configuration import config
from visualization import NAMES, VIEWS, intensity_ax
from .common import CASES, PHASE1, read_json, write_json
from vision import VisionConfig, detector_centers, detector_pairs, detector_tables

COUNT_RATE = 300_000
def vision_layout():
    xy, z, first, second, valid = detector_tables(VisionConfig())
    return xy, z, first[valid], second[valid], valid


def direct_plane_matrix(start, end, grid):
    """Joseph-style 2D line integrals on the common image grid."""
    height, width = grid.shape[:2]
    origin = grid.origin[:2]
    spacing = grid.spacing[:2]
    start = (start - origin) / spacing
    delta = (end - origin) / spacing - start
    matrices = []
    for axis in range(2):
        cross = 1 - axis
        ray = np.flatnonzero((np.abs(delta[:, 0]) >= np.abs(delta[:, 1])) == (axis == 0))
        major = np.arange(grid.shape[axis])
        t = (major - start[ray, axis, None]) / delta[ray, axis, None]
        minor = start[ray, cross, None] + t * delta[ray, cross, None]
        lower = np.floor(minor).astype(np.int32)
        segment = np.linalg.norm(delta[ray] * spacing, axis=1) / np.abs(delta[ray, axis])
        row, col, value = [], [], []
        for shift, weight in ((0, 1 - (minor - lower)), (1, minor - lower)):
            sample = lower + shift
            keep = (sample >= 0) & (sample < grid.shape[cross]) & (t >= 0) & (t <= 1) & (weight > 0)
            sampled_ray, sampled_major = np.nonzero(keep)
            sampled_minor = sample[keep]
            x, y = (sampled_major, sampled_minor) if axis == 0 else (sampled_minor, sampled_major)
            row.append(ray[sampled_ray])
            col.append(x * width + y)
            value.append((weight[keep] * segment[sampled_ray]).astype(np.float32))
        matrices.append(csr_matrix((np.concatenate(value), (np.concatenate(row), np.concatenate(col))),
                                   shape=(len(start), height * width)))
    return matrices[0] + matrices[1]


def relative_l2(image, truth):
    return float(np.linalg.norm((image - truth).ravel()) / np.linalg.norm(truth.ravel()))


def direct_comparison(root, output, iterations):
    reference = nib.load(root / "phantoms" / CASES[0] / "activity.nii.gz")
    spacing = nib.affines.voxel_sizes(reference.affine)
    grid = SimpleNamespace(shape=reference.shape, origin=reference.affine[:3, 3],
                           spacing=spacing, fov=np.asarray(reference.shape) * spacing)
    np.testing.assert_allclose(reference.affine[:3, :3], np.diag(spacing))
    cfg = config("scanner_phase1")
    sides, crystals, radius = cfg["num_sides"], cfg["endpoints_per_side"], cfg["radius_mm"]
    baseline = detector_centers(sides, crystals, 2 * radius * np.tan(np.pi / sides) / crystals, radius)
    a, b = detector_pairs(len(baseline), len(baseline) - 1)
    vision, _, c, d, valid = vision_layout()
    results = {case: {} for case in CASES}
    summaries = {}
    for label, start, end in (("Phase 1", baseline[a.ravel()], baseline[b.ravel()]),
                              ("Vision 600 model", vision[c], vision[d])):
        operator = direct_plane_matrix(start, end, grid)
        adjoint = operator.T.tocsr()
        sensitivity = np.asarray(operator.sum(axis=0)).ravel()
        summaries[label] = {"direct_plane_physical_lors": len(start)}
        for case in CASES:
            phantom = nib.load(root / "phantoms" / case / "activity.nii.gz")
            np.testing.assert_allclose(phantom.affine, reference.affine)
            np.testing.assert_equal(phantom.shape, grid.shape)
            volume = phantom.get_fdata(dtype=np.float32)
            plane = int(np.rint(-grid.origin[2] / grid.spacing[2]))
            truth = volume[..., plane]
            observed = operator @ truth.ravel()
            image = np.ones(truth.size, dtype=np.float32)
            denominator = np.where(sensitivity > 0, sensitivity, 1)
            for _ in range(iterations):
                prediction = operator @ image
                ratio = observed / np.maximum(prediction, np.finfo(np.float32).tiny)
                image *= (adjoint @ ratio) / denominator
            np.testing.assert_allclose(sensitivity @ image, observed.sum(dtype=np.float64), rtol=3e-5)
            reconstructed = image.reshape(truth.shape)
            coverage = sensitivity.reshape(truth.shape)
            coverage = coverage / coverage[truth > 0].mean()
            high_pass = coverage - gaussian_filter(coverage, sigma=2)
            results[case][label] = (reconstructed, coverage)
            summaries[label][case] = {
                "relative_l2": relative_l2(reconstructed, truth),
                "sensitivity_high_pass_std_inside_support": float(high_pass[truth > 0].std()),
                "unobserved_support_voxels": int(np.count_nonzero((coverage == 0) & (truth > 0))),
            }
            results[case]["truth"] = truth
        print(f"{label}: {len(start):,} physical LORs per direct plane", flush=True)

    fig, axes = plt.subplots(len(CASES), 5, figsize=(14, 5.8), layout="constrained")
    activity_norm = plt.Normalize(0, 1)
    sensitivity_norm = plt.Normalize(0.8, 1.2)
    for row, case in zip(axes, CASES, strict=True):
        values = results[case]
        phase, phase_sensitivity = values["Phase 1"]
        vision_image, vision_sensitivity = values["Vision 600 model"]
        for ax, image, title in zip(row[:3], (values["truth"], phase, vision_image),
                                    (f"{NAMES[case]}\nReference", "Phase 1 · MLEM", "Vision 600 · MLEM"),
                                    strict=True):
            activity = intensity_ax(ax, image, grid, VIEWS[0], title, norm=activity_norm, limit=112)
        for ax, image, title in zip(row[3:], (phase_sensitivity, vision_sensitivity),
                                    ("Phase 1 · sensitivity", "Vision 600 · sensitivity"), strict=True):
            coverage = intensity_ax(ax, image, grid, VIEWS[0], title, cmap="viridis", norm=sensitivity_norm, limit=112)
    fig.suptitle(f"Matched axial slice · 2D noise-free direct-plane comparison · {iterations} MLEM updates")
    fig.colorbar(activity, ax=axes[:, :3], shrink=.7, label="Reference activity units")
    fig.colorbar(coverage, ax=axes[:, 3:], shrink=.7, label="Sensitivity / mean inside phantom")
    fig.savefig(output / "direct_plane_comparison.png", dpi=180)
    plt.close(fig)
    write_json(output / "direct_plane_summary.json", {
        "method": "CPU 2D Joseph-style matched central slice, noisefree",
        "iterations": iterations,
        "slice_z_mm": float(grid.origin[2] + grid.spacing[2] * plane),
        "vision_unmashed_vrp_shape": [*valid.shape, VISION_AXIAL_RINGS ** 2],
        "vision_3d_structural_zero_bins": int((~valid).sum()) * VISION_AXIAL_RINGS ** 2,
        "vision_geometry": {
            "crystals_per_ring": VISION_BLOCKS * VISION_REAL_PER_BLOCK,
            "crystal_rings": VISION_AXIAL_RINGS,
            "physical_blocks_transaxial": VISION_BLOCKS,
            "physical_block_rows_axial": 8,
            "inner_radius_mm": 410,
            "effective_endpoint_radius_mm": 417,
            "crystal_pitch_within_block_mm": 3.2,
            "axial_endpoint_extent_mm": 260,
            "axial_ring_pitch_mean_mm": 260 / 79,
            "max_ring_difference": 79,
            "approximation": "flat blocks; 7 mm mean depth from STIR; distribute excess axial spacing at block interfaces",
            "scanner_reference": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12664451/",
            "sinogram_reference": "https://github.com/UCL/STIR/blob/master/src/buildblock/Scanner.cxx",
        },
        "results": summaries,
    })


def vision_operators(xp, device, grid, batch_size):
    from projection import make_lor_projector

    xy, z, first, second, _ = vision_layout()
    start_xy = xp.asarray(xy[first], device=device)
    end_xy = xp.asarray(xy[second], device=device)
    z = xp.asarray(z, device=device)
    origin = xp.asarray(grid.origin, dtype=xp.float32, device=device)
    planes = len(z) ** 2
    size = len(first) * planes

    def operator(indices):
        pair = indices // planes
        start = xp.concat((start_xy[pair], z[(indices // len(z)) % len(z), None]), axis=1)
        end = xp.concat((end_xy[pair], z[indices % len(z), None]), axis=1)
        return make_lor_projector(start, end, grid.shape, grid.spacing, origin)

    def batch_indices():
        for start in range(0, size, batch_size):
            yield xp.arange(start, min(start + batch_size, size), dtype=xp.int32, device=device)

    return operator, batch_indices


def stream_em(xp, device, operator, observations, sensitivity, iterations):
    """Full-data updates with zero bins omitted from the numerator only."""
    supported = sensitivity > 0
    denominator = xp.where(supported, sensitivity, 1)
    image = xp.astype(supported, xp.float32)
    for iteration in range(iterations):
        numerator = xp.zeros_like(image)
        for index, values in observations:
            block = operator(xp.asarray(index, device=device))
            predicted = xp.maximum(block(image), np.finfo(np.float32).tiny)
            numerator += block.adjoint(xp.asarray(values, device=device) / predicted)
        image *= numerator / denominator
        print(f"  MLEM {iteration + 1}/{iterations}", flush=True)
    return image


def render_volume_comparison(output, case, grid, images, duration):
    fig, axes = plt.subplots(len(images), 3, figsize=(9.8, 2.7 * len(images)), layout="constrained")
    norm = plt.Normalize(0, 1)
    for row, (label, volume) in zip(axes, images, strict=True):
        for column, (ax, view) in enumerate(zip(row, VIEWS, strict=True)):
            title = f"{label}\n{view[0]}" if column == 0 else view[0]
            artist = intensity_ax(ax, volume, grid, view, title, norm=norm, limit=112)
    fig.suptitle(f"{NAMES[case]} · fully 3D geometry validation · {duration:g} s Poisson exposure")
    fig.colorbar(artist, ax=axes, label="Reference activity units", shrink=.65)
    fig.savefig(output / f"{case}_3d_comparison.png", dpi=180)
    plt.close(fig)


def gpu_comparison(root, output, iterations, duration, batch_size, seed):
    from cupy.random import default_rng
    from phantom import common_grid
    from projection import build_standard_projector, compute_backend, compute_backend_name, to_numpy
    from reconstruction import mlem

    baseline_dir = root / "reconstruction_preview" / "10min"
    baseline_report = read_json(baseline_dir / "summary.json")
    if (baseline_report["frame_duration_s"], baseline_report["iterations"],
            baseline_report["expected_total_counts"]) != (duration, iterations, duration * COUNT_RATE):
        raise ValueError("GPU comparison requires the saved Phase 1 600 s / 15 iteration baseline")

    phase, _ = build_standard_projector(profile="scanner_phase1")
    xp, device, _ = compute_backend()
    grid = common_grid()
    operator, batch_indices = vision_operators(xp, device, grid, batch_size)
    sensitivity = xp.zeros(grid.shape, dtype=xp.float32, device=device)
    for indices in batch_indices():
        sensitivity += operator(indices).adjoint(xp.ones(len(indices), dtype=xp.float32, device=device))
    grid.save(output / "vision_sensitivity.nii.gz", to_numpy(sensitivity))
    print("Vision 600 sensitivity ready", flush=True)

    report = {"backend": compute_backend_name(), "duration_s": duration, "seed": seed,
              "expected_total_counts": duration * COUNT_RATE, "iterations": iterations,
              "model": "public-specification Vision 600, span 1, unmashed, non-TOF, ideal true-only", "cases": {}}
    for case_index, case in enumerate(CASES):
        phantom = nib.load(root / "phantoms" / case / "activity.nii.gz")
        np.testing.assert_allclose(phantom.affine, grid.affine)
        np.testing.assert_equal(phantom.shape, grid.shape)
        truth = phantom.get_fdata(dtype=np.float32)
        phase_projection = np.load(root / "projections" / case / "reference_vrp.npy", mmap_mode="r")
        phase_expected = mlem(phase, phase_projection, iterations=iterations)
        baseline = nib.load(baseline_dir / f"{case}_mlem.nii.gz")
        np.testing.assert_allclose(baseline.affine, grid.affine)
        phase_noisy = baseline.get_fdata(dtype=np.float32)

        source = xp.asarray(truth, device=device)
        rate = float(xp.sum(source * sensitivity, dtype=xp.float64))
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"{case}: expected a positive finite projection total")
        alpha = COUNT_RATE * duration / rate
        generator = default_rng(seed + case_index)
        reference, noisy = [], []
        projected_total = 0.0
        for indices in batch_indices():
            projection = operator(indices)(source)
            projected_total += float(xp.sum(projection, dtype=xp.float64))
            support = projection > 0
            physical_index = indices[support]
            means = projection[support]
            counts = generator.poisson(xp.astype(means, xp.float64) * alpha)
            hits = counts > 0
            reference.append((to_numpy(physical_index), to_numpy(means)))
            noisy.append((to_numpy(physical_index[hits]), to_numpy(xp.astype(counts[hits], xp.float32))))
        np.testing.assert_allclose(projected_total, rate, rtol=3e-4)
        print(f"{case}: adjoint mass check passed; MLEM starts", flush=True)

        recovered = {}
        records = {}
        for label, observations, scale in (("expected", reference, 1), ("poisson", noisy, alpha)):
            batches = [(index, values) for index, values in observations if len(index)]
            measured = sum(values.sum(dtype=np.float64) for _, values in batches)
            image = stream_em(xp, device, operator, batches, sensitivity, iterations)
            predicted = float(xp.sum(sensitivity * image, dtype=xp.float64))
            np.testing.assert_allclose(predicted, measured, rtol=3e-4)
            recovered[label] = to_numpy(image) / scale
            grid.save(output / f"{case}_{label}_mlem.nii.gz", recovered[label])
            records[label] = {"positive_bins": sum(len(index) for index, _ in batches),
                              "data_total_in_counts": float(measured * alpha / scale),
                              "predicted_total_in_counts": float(predicted * alpha / scale),
                              "relative_l2": relative_l2(recovered[label], truth)}
        report["cases"][case] = {"vision_scale": alpha, "vision": records,
                                 "phase1_expected_relative_l2": relative_l2(phase_expected, truth),
                                 "phase1_poisson_relative_l2": relative_l2(phase_noisy, truth)}
        render_volume_comparison(output, case, grid, [
            ("Reference", truth), ("Phase 1 · noise-free", phase_expected),
            ("Vision 600 model · noise-free", recovered["expected"]), ("Phase 1 · Poisson", phase_noisy),
            ("Vision 600 model · Poisson", recovered["poisson"]),
        ], duration)
        write_json(output / "gpu_summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PHASE1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--direct-only", action="store_true", help="Run the CPU direct-plane diagnostic only")
    parser.add_argument("--batch-size", type=int, default=2_000_000, help="Maximum LORs per GPU batch")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 2_000_000_000:
        parser.error("--batch-size must be between 1 and 2,000,000,000")
    output = args.output or args.root / "reconstruction_preview" / "vision600"
    output.mkdir(parents=True, exist_ok=True)
    if args.direct_only:
        direct_comparison(args.root, output, 15)
    else:
        gpu_comparison(args.root, output, 15, 600, args.batch_size, 600)
