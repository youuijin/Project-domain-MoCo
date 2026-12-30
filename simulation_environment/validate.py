"""Validate standard detector geometry, sensitivity, motion and Poisson projections."""

import argparse
from dataclasses import asdict
from pathlib import Path
import platform
import resource
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np
import parallelproj
import parallelproj_core
import scipy
from scipy.ndimage import center_of_mass

from configuration import config, snapshot
from motion import RigidPose, warp_volume_transform
from phantom import common_grid
from projection import build_standard_projector, compute_backend_name, forward_project, to_numpy
from simulation import poisson_view_blocks
from vision import VisionProjector
from .common import CASES, ENV, read_json, write_csv, write_json


def measure_geometry(projector, scanner, output):
    desc = projector.lor_descriptor
    raw = desc.scanner
    n_det = scanner.num_sides * scanner.endpoints_per_side
    endpoints = to_numpy(raw.all_lor_endpoints).reshape(scanner.num_rings, n_det, 3)
    rings = to_numpy(raw.ring_positions)
    np.testing.assert_allclose(endpoints[..., 2], np.broadcast_to(rings[:, None], endpoints.shape[:2]), atol=1e-6)
    np.testing.assert_allclose(np.diff(rings).mean(), scanner.ring_spacing_mm, atol=1e-6)
    det = endpoints[0, :, :2]
    pitch = np.linalg.norm(np.roll(det, -1, axis=0) - det, axis=1)
    endpoint_radii = np.linalg.norm(det, axis=1)
    seam = (np.arange(n_det) + 1) % scanner.endpoints_per_side == 0

    s, e = (to_numpy(v) for v in (desc.start_in_ring_index, desc.end_in_ring_index))
    nz = desc.valid if isinstance(projector, VisionProjector) else s != e
    first, last = det[s], det[e]
    directions = last - first
    normals = np.stack((-directions[..., 1], directions[..., 0]), axis=-1)
    lengths = np.linalg.norm(normals, axis=-1)
    normals /= np.where(nz, lengths, 1)[..., None]
    central_indices = np.argmin(np.where(nz, np.abs(np.sum(first * normals, axis=-1)), np.inf), axis=1)
    center_normals = normals[np.arange(len(s)), central_indices]
    normals *= np.where(np.sum(normals * center_normals[:, None], axis=-1) < 0, -1, 1)[..., None]
    rho = np.where(nz, np.sum(normals * first, axis=-1), np.nan)
    theta = np.where(nz, np.rad2deg(np.arctan2(normals[..., 1], normals[..., 0])), np.nan)
    view_angle = np.mod(np.rad2deg(np.arctan2(center_normals[:, 1], center_normals[:, 0])), 180)
    angles = np.sort(view_angle)
    angular_gaps = np.diff(np.r_[angles, angles[0] + 180])
    rs, re = (to_numpy(v) for v in (desc.start_plane_index, desc.end_plane_index))
    assert len(rs) == len(re)
    dr = re - rs
    assert np.max(np.abs(dr)) == scanner.max_ring_difference
    midz = (rings[rs] + rings[re]) / 2
    assert tuple(projector.out_shape) == (*s.shape, len(rs))
    display_planes = {str(rd): int(np.flatnonzero(dr == rd)[np.argmin(np.abs(midz[dr == rd]))])
                      for rd in (0, 1, -1, 8, 15, 31, scanner.max_ring_difference) if np.any(dr == rd)}
    plane_table = [{"plane": i, "start_ring": int(r1), "end_ring": int(r2), "signed_ring_difference": int(delta),
                    "start_z_mm": float(rings[r1]), "end_z_mm": float(rings[r2]), "axial_midpoint_mm": float(z)}
                   for i, (r1, r2, delta, z) in enumerate(zip(rs, re, dr, midz))]
    write_csv(output / "reports" / "ring_pair_planes.csv", plane_table)
    np.savez_compressed(output / "reports" / "detector_and_vrp_coordinates.npz",
                        endpoints_mm=endpoints, geometry_valid_vr=nz, start_crystal=s, end_crystal=e,
                        signed_radial_mm=rho, oriented_normal_deg=theta, central_view_angle_mod_180_deg=view_angle,
                        ring_z_mm=rings, signed_ring_difference=dr, axial_midpoint_mm=midz,
                        start_ring=rs, end_ring=re)
    counts = int(np.prod(projector.out_shape))
    valid = int(nz.sum()) * len(rs)
    result = {
        **asdict(scanner), "radius_mm": scanner.radius_mm, "ring_spacing_mm": scanner.ring_spacing_mm,
        "detectors_per_ring": n_det, "ring_center_coverage_mm": float(np.ptp(rings)),
        "ring_center_limits_mm": [float(rings[0]), float(rings[-1])],
        "detector_pitch_within_side_mean_mm": float(pitch[~seam].mean()),
        "detector_pitch_seam_mean_mm": float(pitch[seam].mean()),
        "detector_neighbor_pitch_range_mm": [float(pitch.min()), float(pitch.max())],
        "detector_endpoint_radius_range_mm": [float(endpoint_radii.min()), float(endpoint_radii.max())],
        "transaxial_polygon_across_flats_mm": 2 * scanner.radius_mm,
        "radial_signed_range_mm": [float(np.nanmin(rho)), float(np.nanmax(rho))],
        "min_over_views_two_sided_radial_half_range_mm": float(np.min(np.minimum(-np.nanmin(rho, axis=1),
                                                                                   np.nanmax(rho, axis=1)))),
        "central_view_gap_deg_min_mean_max": [float(angular_gaps.min()), float(angular_gaps.mean()), float(angular_gaps.max())],
        "sinogram_axis_order": "VRP", "sinogram_shape": list(projector.out_shape),
        "n_view": len(s), "n_radial": s.shape[1], "n_plane": len(rs), "n_tof": None,
        "n_bin": counts, "n_valid": valid, "n_geometrically_invalid": counts - valid,
        "n_direct": int((dr == 0).sum()), "n_oblique": int((dr != 0).sum()),
        "span": 1, "angular_mashing": 1, "max_accepted_ring_difference": int(np.max(np.abs(dr))),
        "dtype": "float32", "bytes_per_sinogram": counts * 4, "example_plane_by_signed_rd": display_planes,
        "radial_convention": "signed perpendicular distance from scanner origin to the transaxial chord; normals aligned to central view normal",
        "angular_convention": "central-view normal modulo 180 degrees; individual oriented normal angle is in coordinates NPZ",
        "invalid_definition": ("a virtual transaxial detector slot" if isinstance(projector, VisionProjector)
                               else "equal transaxial crystal pair"),
    }
    for name, field in (("scanner_parameters", "scanner"), ("sinogram_parameters", "sinogram")):
        select = (("model", "inner", "interaction", "axial", "radius", "detector", "num", "ring", "max_", "radial", "lor_", "endpoints", "transaxial", "central")
                  if field == "scanner" else ("n_", "sinogram", "span", "angular", "radial", "dtype", "bytes", "invalid"))
        write_csv(output / "reports" / f"{name}.csv",
                  [{"parameter": k, "actual": v} for k, v in result.items() if k.startswith(select)])
    write_json(output / "reports" / "geometry.json", result)
    return nz, result


def motion_and_sensitivity(output, sensitivity):
    grid, scfg = common_grid(), config("simulation")
    center = np.asarray(config("phantom")["rotation_center_mm"])
    def mass_center(activity):
        return nib.affines.apply_affine(grid.affine, center_of_mass(activity))

    rows, stress_rows = [], []
    for name in CASES:
        folder = output / "phantoms" / name
        x = nib.load(folder / "activity.nii.gz").get_fdata(dtype=np.float32)
        meta = read_json(folder / "metadata.json")
        reference = mass_center(x)
        validation = {"reference": np.eye(4)}
        for tag, axis in zip("XYZ", np.eye(3)):
            validation[f"translation_{tag}"] = RigidPose(
                translation_mm=tuple(axis * scfg["validation_translation_mm"]), center_mm=tuple(center)
            ).matrix()
            validation[f"rotation_{tag}"] = RigidPose(
                rotation_deg=tuple(axis * scfg["validation_rotation_deg"]), center_mm=tuple(center)
            ).matrix()
        stress = {f"envelope_{key}": np.asarray(matrix) for key, matrix in meta["envelope_witness_transforms"].items()}
        slices = {}
        origin = grid.origin
        for sign in (-1., 1.):
            for axis, unit in zip("XYZ", np.eye(3)):
                stress[f"limit_translation_{axis}{sign:+.0f}"] = RigidPose(
                    translation_mm=tuple(unit * sign * scfg["maximum_translation_norm_mm"]), center_mm=tuple(center)
                ).matrix()
                stress[f"limit_rotation_{axis}{sign:+.0f}"] = RigidPose(
                    rotation_deg=tuple(unit * sign * scfg["maximum_net_rotation_deg"]), center_mm=tuple(center)
                ).matrix()
        for label, transform in (validation | stress).items():
            moved = x if label == "reference" else warp_volume_transform(x, transform, grid.spacing, origin)
            mask = moved > 0
            coordinates = np.nonzero(mask)
            boundary = min(min(int(coord.min()), int(grid.shape[i] - 1 - coord.max())) for i, coord in enumerate(coordinates))
            coverage = sensitivity[mask]
            assert boundary > 0
            if label.startswith("translation"):
                axis = "XYZ".index(label[-1])
                shift = int(scfg["validation_translation_mm"] / grid.spacing[axis])
                np.testing.assert_array_equal(moved, np.roll(x, shift, axis=axis))
            actual = mass_center(moved)
            expected = nib.affines.apply_affine(transform, reference)
            error = float(np.linalg.norm(actual - expected))
            if label.startswith("rotation"):
                axis = np.eye(3)["XYZ".index(label[-1])]
                theta = np.deg2rad(scfg["validation_rotation_deg"])
                relative = reference - center
                right_hand = (center + np.cos(theta) * relative + np.sin(theta) * np.cross(axis, relative)
                              + (1 - np.cos(theta)) * (relative @ axis) * axis)
                np.testing.assert_allclose(expected, right_hand, atol=1e-10)
            measured = {"phantom": name, "pose": label, "centroid_mm": actual.tolist(),
                        "expected_centroid_mm": expected.tolist(), "centroid_error_mm": error,
                        "minimum_boundary_voxels": boundary, "activity_support_voxels": int(mask.sum()),
                        "positive_sensitivity_fraction": float(np.mean(coverage > 0)),
                        "sensitivity_min": float(coverage.min()), "sensitivity_p01": float(np.percentile(coverage, 1)),
                        "sensitivity_median": float(np.median(coverage)), "sensitivity_max": float(coverage.max()),
                        "integrated_activity_ratio": float(moved.sum(dtype=np.float64) / x.sum(dtype=np.float64)),
                        "z_voxel_center_range_mm": [float(origin[2] + coordinates[2].min() * grid.spacing[2]),
                                                    float(origin[2] + coordinates[2].max() * grid.spacing[2])]}
            if label in validation:
                assert error < 0.2
                rows.append(measured)
                for axis in range(3):
                    slices[f"{label}_{axis}"] = np.take(moved, grid.shape[axis] // 2, axis=axis)
            else:
                stress_rows.append(measured)
        np.savez_compressed(folder / "motion_convention_slices.npz", **slices)
    write_csv(output / "reports" / "motion_convention.csv", rows)
    write_csv(output / "reports" / "motion_stress_coverage.csv", stress_rows)
    return rows, stress_rows


def validate_geometry(output):
    started = perf_counter()
    projector, scanner = build_standard_projector()
    valid, geometry = measure_geometry(projector, scanner, output)
    cp.cuda.get_current_stream().synchronize()
    before = perf_counter()
    if isinstance(projector, VisionProjector):
        sensitivity = to_numpy(projector.adjoint())
    else:
        weights = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(valid[:, :, None], dtype=cp.float32), projector.out_shape))
        sensitivity = to_numpy(projector.adjoint(weights))
    assert sensitivity.min() >= 0 and np.isfinite(sensitivity).all() and sensitivity.max() > 0
    elapsed = perf_counter() - before
    common_grid().save(output / "phantoms" / "sensitivity.nii.gz", sensitivity)
    pool_reserved = cp.get_default_memory_pool().total_bytes()
    rows, stress = motion_and_sensitivity(output, sensitivity)
    result = {
        "status": "PASS", "backend": compute_backend_name(), "seconds": perf_counter() - started,
        "adjoint_and_copy_s": elapsed, "pool_reserved_bytes_after_adjoint": pool_reserved,
        "validation_pose_count": len(rows), "stress_pose_count": len(stress),
        "max_validation_centroid_error_mm": max(r["centroid_error_mm"] for r in rows),
        "minimum_reference_positive_sensitivity_fraction": min(r["positive_sensitivity_fraction"] for r in rows if r["pose"] == "reference"),
        "minimum_stress_positive_sensitivity_fraction": min(r["positive_sensitivity_fraction"] for r in stress),
        "minimum_stress_boundary_voxels": min(r["minimum_boundary_voxels"] for r in stress),
        "geometry": geometry,
    }
    if result["minimum_reference_positive_sensitivity_fraction"] != 1 or result["minimum_stress_positive_sensitivity_fraction"] != 1:
        result["status"] = "PARTIAL"
    write_json(output / "reports" / "geometry_validation.json", result)
    print("Geometry:", result["status"], geometry["sinogram_shape"], "sensitivity coverage",
          result["minimum_stress_positive_sensitivity_fraction"], flush=True)


def profiles(by_plane, radial_view, coordinates):
    z = coordinates["axial_midpoint_mm"]
    positions, axial_index = np.unique(z, return_inverse=True)
    radial = coordinates["signed_radial_mm"]
    valid = coordinates["geometry_valid_vr"]
    step = 4.0
    edge = np.ceil(np.nanmax(np.abs(radial)) / step) * step
    edges = np.arange(-edge, edge + step, step)
    physical_radial, _ = np.histogram(radial[valid], bins=edges, weights=radial_view[valid])
    return {
        "axial_midpoint_mm": positions,
        "axial_counts": np.bincount(axial_index, weights=by_plane),
        "physical_radial_bin_centers_mm": (edges[:-1] + edges[1:]) / 2,
        "physical_radial_counts": physical_radial,
        "radial_bin_counts": radial_view.sum(axis=0),
        "angular_view_counts": radial_view.sum(axis=1),
        "angular_view_deg": coordinates["central_view_angle_mod_180_deg"],
    }


def sample_counts(p, valid, plane, alpha, seed):
    """Generate one independent Poisson draw in view blocks without retaining the dense sample."""
    shape = p.shape
    plane_display = np.empty(shape[:2], dtype=np.int32)
    plane_sum = np.zeros(shape[2], dtype=np.int64)
    radial_view = np.zeros(shape[:2], dtype=np.int64)
    histogram = np.zeros(1, dtype=np.int64)
    expected = 0.
    invalid_observed = no_signal_occupied = zero_signal_bins = poisson_zeros = 0
    for view, mean, counts in poisson_view_blocks(p, alpha, seed):
        allowed = valid[view, :, None]
        expected += mean.sum()
        invalid_observed += int(np.count_nonzero((counts > 0) & ~allowed))
        no_signal_occupied += int(np.count_nonzero((counts > 0) & (mean == 0)))
        zero_signal_bins += int(np.count_nonzero(allowed & (mean == 0)))
        poisson_zeros += int(np.count_nonzero(allowed & (mean > 0) & (counts == 0)))
        plane_display[view] = counts[..., plane]
        plane_sum += counts.sum(axis=(0, 1), dtype=np.int64)
        radial_view[view] = counts.sum(axis=2, dtype=np.int64)
        local = np.bincount(counts.ravel())
        histogram = np.pad(histogram, (0, max(0, len(local) - len(histogram))))
        histogram[:len(local)] += local
    total = int(plane_sum.sum())
    occupied = int(histogram[1:].sum())
    n_bin = int(histogram.sum())
    n_valid = int(valid.sum()) * shape[2]
    n_invalid = n_bin - n_valid
    assert invalid_observed == no_signal_occupied == 0
    assert n_invalid + zero_signal_bins + poisson_zeros + occupied == n_bin
    np.testing.assert_equal(radial_view.sum(), total)
    np.testing.assert_equal(np.dot(np.arange(len(histogram)), histogram), total)
    return {
        "seed": seed, "scale_alpha": alpha, "expected_total": float(expected),
        "observed_total": total, "poisson_z_score": float((total - expected) / np.sqrt(expected)),
        "mean_per_total_bin": total / n_bin, "mean_per_valid_bin": total / n_valid,
        "mean_per_occupied_bin": total / occupied, "expected_per_total_bin": float(expected / n_bin),
        "expected_per_valid_bin": float(expected / n_valid),
        "occupied_bins": occupied, "occupied_fraction": occupied / n_bin, "zero_count_fraction": 1 - occupied / n_bin,
        "geometrically_invalid_bins": n_invalid, "valid_noise_free_zero_bins": zero_signal_bins,
        "poisson_zero_bins_given_positive_mean": poisson_zeros,
    }, histogram, plane_display, radial_view, plane_sum


def validate_projections(output):
    started = perf_counter()
    projector, _ = build_standard_projector()
    geom = read_json(output / "reports" / "geometry.json")
    if geom["sinogram_shape"] != list(projector.out_shape):
        raise ValueError("The stored geometry does not match the configured projector")
    coordinates = np.load(output / "reports" / "detector_and_vrp_coordinates.npz", allow_pickle=False)
    valid = coordinates["geometry_valid_vr"]
    central = geom["example_plane_by_signed_rd"]["0"]
    dr = coordinates["signed_ring_difference"]
    cfg = config("simulation")
    count_rows, projection_rows, checks = [], [], []
    pool_peak = 0
    for index, name in enumerate(CASES):
        path = output / "projections" / name
        path.mkdir(parents=True, exist_ok=True)
        activity = nib.load(output / "phantoms" / name / "activity.nii.gz").get_fdata(dtype=np.float32)
        cp.cuda.get_current_stream().synchronize()
        before = perf_counter()
        destination = path / "reference_vrp.npy"
        staging = destination.with_suffix(".partial.npy")
        p = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32, shape=projector.out_shape)
        forward_project(activity, projector, output=p)
        p.flush()
        runtime = perf_counter() - before
        pool_peak = max(pool_peak, cp.get_default_memory_pool().total_bytes())
        assert list(p.shape) == geom["sinogram_shape"] and p.dtype == np.float32
        by_plane = np.zeros(p.shape[-1], dtype=np.float64)
        positive = 0
        for offset in range(0, p.shape[0], 4):
            section = slice(offset, offset + 4)
            block = p[section]
            assert np.isfinite(block).all() and block.min() >= 0
            assert not np.any(block[~valid[section]] != 0)
            positive += int(np.count_nonzero(block))
            by_plane += block.sum(axis=(0, 1), dtype=np.float64)
        total = float(by_plane.sum())
        assert by_plane[dr == 0].sum() > 0 and by_plane[dr != 0].sum() > 0
        staging.replace(destination)
        noisy_planes = {}
        summary = {"phantom": name, "projection_sum_au": total, "dtype": str(p.dtype), "shape": list(p.shape),
                   "positive_bins": positive, "zero_bins": p.size - positive,
                   "oblique_projection_fraction": float(by_plane[dr != 0].sum() / total),
                   "projection_including_transfers_seconds": runtime, "display_plane": central}
        write_json(path / "metadata.json", summary)
        projection_rows.append(summary)
        for level, duration in enumerate(cfg["frame_durations_s"]):
            target = round(duration * cfg["reference_true_rate_counts_per_s"])
            seed = int(np.random.SeedSequence([cfg["seed"], index, level]).generate_state(1, dtype=np.uint64)[0])
            alpha = target / total
            before = perf_counter()
            stats, hist, plane, radial_view, plane_sum = sample_counts(p, valid, central, alpha, seed)
            sample_time = perf_counter() - before
            np.testing.assert_allclose(stats["expected_total"], target, rtol=1e-12)
            assert abs(stats["poisson_z_score"]) < 6
            profile = profiles(plane_sum, radial_view, coordinates)
            for field in ("axial_counts", "physical_radial_counts", "radial_bin_counts", "angular_view_counts"):
                np.testing.assert_allclose(profile[field].sum(), stats["observed_total"])
            np.savez_compressed(path / f"count_{target}_profiles.npz", count_histogram=hist,
                                count_histogram_bin=np.arange(len(hist)), **profile)
            count_rows.append({"phantom": name, "frame_duration_s": duration, "target_count": target,
                               **stats, "sample_and_statistics_seconds": sample_time})
            noisy_planes[f"count_{target}"] = plane
            checks.append(seed)
        np.savez_compressed(path / "display_planes.npz", **noisy_planes)
        print(name, "forward", round(runtime, 3), "s; count draws validated", flush=True)
    assert len(checks) == len(set(checks))
    write_csv(output / "reports" / "count_statistics.csv", count_rows)
    write_csv(output / "reports" / "reference_projections.csv", projection_rows)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    raw_gpu_name = props["name"]
    result = {
        "status": "PASS", "configuration": snapshot(), "geometry": read_json(output / "reports" / "geometry_validation.json")["status"],
        "phantoms": read_json(output / "reports" / "phantom_validation.json")["status"],
        "environment": {
            "backend": compute_backend_name(), "gpu": raw_gpu_name.decode() if isinstance(raw_gpu_name, bytes) else raw_gpu_name,
            "gpu_vram_bytes": props["totalGlobalMem"], "python": platform.python_version(), "platform": platform.platform(),
            "parallelproj": parallelproj.__version__, "parallelproj_core": parallelproj_core.__version__,
            "cupy": cp.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "nibabel": nib.__version__,
            "cuda_runtime_int": cp.cuda.runtime.runtimeGetVersion(), "cuda_driver_int": cp.cuda.runtime.driverGetVersion(),
        },
        "total_projection_validation_seconds": perf_counter() - started,
        "sampled_reserved_gpu_pool_max_bytes": pool_peak,
        "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "reference_projections": projection_rows, "count_draw_count": len(count_rows),
        "max_absolute_poisson_z_score": max(abs(r["poisson_z_score"]) for r in count_rows),
    }
    if result["geometry"] != "PASS":
        result["status"] = "PARTIAL"
    write_json(output / "reports" / "environment_validation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "geometry", "projections"), nargs="?", default="all")
    parser.add_argument("--output", type=Path, default=ENV)
    args = parser.parse_args()
    if args.stage in ("all", "geometry"):
        validate_geometry(args.output)
    if args.stage in ("all", "projections"):
        validate_projections(args.output)
