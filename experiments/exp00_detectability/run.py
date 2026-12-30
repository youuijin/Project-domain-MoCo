"""Run one phantom of the Vision 600 Experiment 0 pilot on a CUDA device."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import resource
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np

from configuration import snapshot
from metrics import pairwise_scores_from_totals
from motion import RigidPose, warp_volume
from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import CASES, ENV, read_json, write_json
from vision import VisionProjector

HERE = Path(__file__).resolve().parent
METHODS = ("normalized_l2", "ncc_distance", "cod_mm", "covariance_mm2",
           "radial_mean_mm", "radial_variance_mm2", "poisson_deviance", "total_count_difference")
REPRESENTATIONS = ("original", "pooling")


def sync():
    cp.cuda.get_current_stream().synchronize()


def append_rows(path, rows):
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


class Projection:
    """Positive noise-free bins and prefix intensity for each grouped profile."""

    def __init__(self, shape, display_planes):
        nv, nr, planes = shape
        self.planes, self.nr = planes, nr
        self.groups = (nv + 3) // 4
        self.width = ((nr + 3) // 4) * 16
        self.shape = shape
        self.cdf, self.slots, self.length = [], [], []
        self.display_planes = display_planes
        self.display = np.zeros((len(display_planes), nv, nr), dtype=np.float32)
        self.elapsed = 0.0
        self.total = 0.0
        self.positive = 0

    def __setitem__(self, section, block):
        sync()
        started = perf_counter()
        block = cp.asarray(block)
        planes = self.planes
        self.display[:, section, :] = cp.asnumpy(block[..., self.display_planes]).transpose(2, 0, 1)
        pad = (4 - len(block), (-self.nr) % 4)
        if any(pad):
            block = cp.pad(block, ((0, pad[0]), (0, pad[1]), (0, 0)))
        grouped = block.reshape(4, self.width // 16, 4, planes).transpose(3, 1, 0, 2).reshape(planes, self.width)
        positive = grouped > 0
        self.length.append(cp.count_nonzero(positive, axis=1).astype(cp.int32))
        cdf = cp.cumsum(grouped, axis=1, dtype=cp.float64)
        self.cdf.append(cdf[positive])
        self.slots.append(cp.nonzero(positive)[1].astype(cp.int16))
        self.total += float(cdf[:, -1].sum())
        self.positive += len(self.slots[-1])
        sync()
        self.elapsed += perf_counter() - started

    def finish(self):
        self.cdf = cp.concatenate(self.cdf)
        self.slots = cp.concatenate(self.slots)
        lengths = cp.concatenate(self.length)
        self.offsets = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.cumsum(lengths, dtype=cp.int64)))
        self.present = lengths != 0
        del self.length
        return self


def geometry_coordinates(geometry, coordinates):
    nv, nr, _ = geometry["sinogram_shape"]
    valid = coordinates["geometry_valid_vr"]
    endpoints = coordinates["endpoints_mm"][0, :, :2]
    midpoints = (endpoints[coordinates["start_crystal"]] + endpoints[coordinates["end_crystal"]]) / 2
    native = np.concatenate((midpoints, coordinates["signed_radial_mm"][..., None]), axis=-1)
    native[~valid] = 0
    pad = ((0, (-nv) % 4), (0, (-nr) % 4))
    shape = ((nv + 3) // 4, 4, (nr + 3) // 4, 4)
    native = np.pad(native, (*pad, (0, 0))).reshape(*shape, 3)
    valid = np.pad(valid, pad).reshape(shape)
    pooled = native.sum(axis=(1, 3)) / np.maximum(1, valid.sum(axis=(1, 3)))[..., None]
    return (cp.asarray(native.transpose(0, 2, 1, 3, 4).reshape(shape[0], -1, 3), dtype=cp.float32),
            cp.asarray(pooled, dtype=cp.float32), cp.asarray(coordinates["axial_midpoint_mm"], dtype=cp.float32))


def timed_pairs(kernel, reference, comparison, geometry_data, seeds, scale, batch_size):
    output = []
    sync()
    started = perf_counter()
    active = cp.flatnonzero(reference.present | comparison.present).astype(cp.int32)
    bins = np.array([np.prod(reference.shape), reference.groups * (reference.width // 16) * reference.planes])[:, None]
    for i in range(0, len(seeds), batch_size):
        batch = cp.asarray(seeds[i:i + batch_size], dtype=cp.uint64)
        n = len(active) * len(batch)
        if not n:
            raise ValueError("Projection is empty")
        result = cp.empty((2, 28, len(batch), len(active)), dtype=cp.float64)
        kernel(((n + 127) // 128,), (128,),
               (reference.cdf, reference.slots, reference.offsets,
                comparison.cdf, comparison.slots, comparison.offsets,
                active, np.int32(len(active)), np.int32(reference.planes), np.int32(reference.width),
                *geometry_data, np.float64(scale), batch, np.int32(len(batch)), result))
        aggregate = cp.asnumpy(result.sum(axis=3)).transpose(0, 2, 1)
        del result
        output.append((pairwise_scores_from_totals(aggregate, bins), aggregate))
    sync()
    elapsed = perf_counter() - started
    return (np.concatenate([item[0] for item in output], axis=1),
            np.concatenate([item[1] for item in output], axis=1), elapsed)


def seed_batch(cfg, phantom, level, split, pose, count):
    state = np.random.SeedSequence([cfg["seed"], CASES.index(phantom), level, split, pose])
    return state.generate_state(count, dtype=np.uint64)


def pose_list(cfg, center):
    yield {"family": "static", "axis": "", "amplitude": 0, "pose": "static"}, RigidPose(center_mm=center)
    for family, key in (("translation", "pilot_translation_mm"), ("rotation", "pilot_rotation_deg")):
        for axis, size, sign in product(range(3), cfg[key], (-1, 1)):
            vector = np.zeros(3)
            vector[axis] = sign * size
            kw = {"translation_mm" if family == "translation" else "rotation_deg": tuple(vector)}
            name = f"{family}_{'XYZ'[axis]}_{sign * size:+d}"
            yield {"family": family, "axis": "XYZ"[axis], "amplitude": sign * size, "pose": name}, RigidPose(center_mm=center, **kw)


def displacement(activity, moved, pose, grid, support_world):
    transform = pose.matrix()
    delta = support_world @ (transform[:3, :3] - np.eye(3)).T + transform[:3, 3]
    norms = np.linalg.norm(delta, axis=1)
    physical = support_world + delta
    lo, hi = grid.origin - grid.spacing / 2, grid.origin + grid.fov - grid.spacing / 2
    occupied = np.nonzero(moved > 0)
    boundary = min(min(idx.min(), n - 1 - idx.max()) for idx, n in zip(occupied, grid.shape))
    return {"mean_mm": float(norms.mean()), "rms_mm": float(np.sqrt(np.mean(norms**2))),
            "max_mm": float(norms.max()), "relative_integrated_activity_change":
                float(moved.sum(dtype=np.float64) / activity.sum(dtype=np.float64) - 1),
            "fov_clipped": bool(np.any((physical < lo) | (physical > hi)) or boundary == 0),
            "minimum_boundary_voxels": int(boundary)}


def score_rows(phantom, pose, split, seconds, target, seeds, scores, totals, elapsed):
    for j, rep in enumerate(REPRESENTATIONS):
        for i, seed in enumerate(seeds):
            for k, method in enumerate(METHODS):
                yield {"phantom": phantom, **pose, "split": split, "duration_s": seconds,
                       "expected_reference_count": target, "representation": rep, "metric": method,
                       "replicate": i, "pair_seed": int(seed), "score": float(scores[j, i, k]),
                       "count_a": float(totals[j, i, 0]), "count_b": float(totals[j, i, 11]),
                       "eligible_profiles": int(totals[j, i, 27]),
                       "shared_pair_and_aggregation_seconds": elapsed / len(seeds)}


def run(phantom, output):
    cfg = read_json(HERE / "config.json")
    environment = snapshot()
    validation = read_json(ENV / "reports" / "environment_validation.json")
    geom = read_json(ENV / "reports" / "geometry.json")
    assert validation["status"] == "PASS" and validation["configuration"] == environment
    assert geom["model"] == "vision600" and geom["sinogram_axis_order"] == "VRP"
    assert cfg["mode"] == "pilot" and cfg["pool_width"] == 4 and cfg["minimum_profile_counts"] == 2
    projector, _ = build_standard_projector()
    assert isinstance(projector, VisionProjector) and tuple(geom["sinogram_shape"]) == projector.out_shape
    projector.view_batch_size = 4
    coordinates = np.load(ENV / "reports" / "detector_and_vrp_coordinates.npz", allow_pickle=False)
    geometry_data = geometry_coordinates(geom, coordinates)
    plane_indices = [geom["example_plane_by_signed_rd"][str(rd)] for rd in (0, 8)]
    grid = common_grid()
    path = ENV / "phantoms" / phantom
    image = nib.load(path / "activity.nii.gz")
    activity = image.get_fdata(dtype=np.float32)
    np.testing.assert_array_equal(image.affine, grid.affine)
    support_world = nib.affines.apply_affine(grid.affine, np.argwhere(activity > 0))
    center = tuple(environment["phantom"]["rotation_center_mm"])
    rate = environment["simulation"]["reference_true_rate_counts_per_s"]
    kernel = cp.RawKernel((HERE / "pairwise.cu").read_text(), "score", options=("--std=c++17",))
    sync()
    started = perf_counter()
    kernel.compile()
    sync()
    compile_seconds = perf_counter() - started
    output.mkdir(parents=True, exist_ok=False)
    counts_path = output / "motion_scores.csv"
    noise_path = output / "noise_free_scores.csv"
    write_json(output / "environment.json", {
        "phantom": phantom, "experiment": cfg, "standard_configuration": environment,
        "geometry": geom, "validation": validation["environment"],
        "phantom_metadata": read_json(path / "metadata.json"),
        "display_planes": [{"index": p, "signed_ring_difference": int(coordinates["signed_ring_difference"][p]),
                            "z_mm": float(coordinates["axial_midpoint_mm"][p])} for p in plane_indices],
        "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        "device_memory_available_bytes": int(cp.cuda.Device().mem_info[0]),
        "estimated_two_projection_upper_bytes": 2 * geom["n_bin"] * 10,
        "cuda_kernel_compilation_seconds": compile_seconds,
    })
    reference_path = ENV / "projections" / phantom / "reference_vrp.npy"
    saved = np.load(reference_path, mmap_mode="r")
    ref_total = read_json(reference_path.with_name("metadata.json"))["projection_sum_au"]
    poses = list(pose_list(cfg, center))
    for pose_index, (entry, pose) in enumerate(poses):
        print(f"{phantom} {pose_index + 1}/{len(poses)} {entry['pose']}", flush=True)
        moved = activity if not pose_index else warp_volume(activity, pose, grid.spacing, grid.origin)
        motion = displacement(activity, moved, pose, grid, support_world)
        if motion["fov_clipped"]:
            raise ValueError(f"Activity clipping at {entry['pose']}")
        sync()
        started = perf_counter()
        projection = Projection(projector.out_shape, plane_indices)
        if not pose_index:
            for section in projector.batches():
                projection[section] = saved[section]
        else:
            projector.forward_into(moved, projection)
        projection.finish()
        sync()
        projection_time = perf_counter() - started
        prep_time = projection.elapsed
        if not pose_index:
            reference = projection
            np.testing.assert_allclose(reference.total, ref_total, rtol=2e-12)
        append_rows(output / "motion_displacement.csv", [{"phantom": phantom, **entry, **motion}])
        append_rows(output / "projection_statistics.csv", [{
            "phantom": phantom, **entry, "sum_line_integrals": projection.total,
            "positive_bins": projection.positive, "valid_bins": geom["n_valid"], "total_bins": geom["n_bin"],
            "relative_count_change": projection.total / reference.total - 1,
        }])
        seeds = seed_batch(cfg, phantom, 0, 3, pose_index, 1)
        scores, totals, elapsed = timed_pairs(kernel, reference, projection, geometry_data, seeds, 0, 1)
        np.testing.assert_allclose(totals[0, :, [0, 11]], totals[1, :, [0, 11]], rtol=1e-11)
        if not pose_index:
            np.testing.assert_allclose(scores, 0, atol=1e-6)
        append_rows(noise_path, list(score_rows(phantom, entry, "noise_free", "", "", seeds, scores, totals, elapsed)))
        timings = [{"phantom": phantom, **entry, "duration_s": "", "split": "noise_free", "pairs": 1,
                    "projection_or_load_seconds": max(0, projection_time - prep_time),
                    "projection_cache_seconds": prep_time, "sampling_and_metrics_seconds": elapsed}]
        if entry["pose"] in {"static", "translation_X_+5", "rotation_Z_+5"}:
            slices = [np.take(moved, grid.shape[i]//2, axis=i) for i in range(3)]
            np.savez_compressed(output / f"{entry['pose']}_example.npz", planes=projection.display,
                                axial=slices[2], coronal=slices[1], sagittal=slices[0])
        for level, seconds in enumerate(cfg["pilot_durations_s"]):
            target = round(rate * seconds)
            splits = [(2, "motion", cfg["motion_repetitions"])] if pose_index else [
                (0, "calibration", cfg["calibration_pairs"]), (1, "static_test", cfg["test_pairs"])]
            for split_id, split, n in splits:
                seeds = seed_batch(cfg, phantom, level, split_id, pose_index, n)
                scores, totals, elapsed = timed_pairs(kernel, reference, projection, geometry_data, seeds,
                                                     target / reference.total, cfg["score_batch_pairs"])
                np.testing.assert_array_equal(totals[0, :, [0, 11]], totals[1, :, [0, 11]])
                assert np.isfinite(scores).all() and (scores >= 0).all()
                append_rows(counts_path, list(score_rows(phantom, entry, split, seconds, target, seeds, scores, totals, elapsed)))
                timings.append({"phantom": phantom, **entry, "duration_s": seconds, "split": split, "pairs": n,
                                "projection_or_load_seconds": "", "projection_cache_seconds": "",
                                "sampling_and_metrics_seconds": elapsed})
                print(f"  {split} {target:,}: {n} pairs in {elapsed:.2f} s", flush=True)
        pool = cp.get_default_memory_pool()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        append_rows(output / "runtime_memory.csv", [
            {**timing, "gpu_pool_reserved_bytes": pool.total_bytes(), "process_peak_rss_bytes": rss} for timing in timings
        ])
        del projection
        pool.free_all_blocks()
    write_json(output / "complete.json", {"phantom": phantom, "evaluated_motions": len(poses) - 1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom", required=True, choices=CASES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.phantom, args.output)
