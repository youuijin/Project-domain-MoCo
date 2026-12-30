"""Replay the displayed planes and time representation paths on identical pairs."""

import csv
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from projection import build_standard_projector
from simulation_environment.common import CASES, ENV, read_json, write_csv
from .run import HERE, Projection, geometry_coordinates, seed_batch, sync

ROOT = HERE / "results"


def diagnostic_plane(kernel, values, labels, shape, seed, member, scale):
    nv, nr, planes = shape
    groups, width = (nv + 3) // 4, ((nr + 3) // 4) * 16
    raw = np.pad(values, ((0, (-nv) % 4), (0, (-nr) % 4)))
    packed = raw.reshape(groups, 4, width // 16, 4).transpose(0, 2, 1, 3).reshape(groups, width)
    cdf = cp.cumsum(cp.asarray(packed), axis=1, dtype=cp.float64)
    sampled = cp.zeros((groups, width), dtype=cp.int32)
    kernel(((groups + 63) // 64,), (64,),
           (cdf, np.int32(width), np.int32(planes), np.int32(labels), np.int32(groups),
            np.float64(scale), np.uint64(seed), np.int32(member), sampled))
    return cp.asnumpy(sampled).reshape(groups, width // 16, 4, 4).transpose(0, 2, 1, 3).reshape(groups * 4, -1)[:nv, :nr]


def create(root, phantom):
    cfg = read_json(HERE / "config.json")
    shard = root / "shards" / phantom
    env = read_json(shard / "environment.json")
    shape = env["geometry"]["sinogram_shape"]
    indices = [p["index"] for p in env["display_planes"]]
    gpu_code = (HERE / "pairwise.cu").read_text()
    plane_kernel = cp.RawKernel(gpu_code, "diagnostic_plane", options=("--std=c++17",))
    static = np.load(shard / "static_example.npz")["planes"]
    moved = np.load(shard / "translation_X_+5_example.npz")["planes"]
    with (shard / "projection_statistics.csv").open() as handle:
        ref_sum, = (float(row["sum_line_integrals"]) for row in csv.DictReader(handle) if row["pose"] == "static")
    rate = env["standard_configuration"]["simulation"]["reference_true_rate_counts_per_s"]
    condition = 1
    scale = rate * condition / ref_sum
    with (shard / "motion_scores.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["metric"] == "normalized_l2" and r["representation"] == "original"
                and r["replicate"] == "0" and float(r["duration_s"]) == condition]
    static_seed, = [int(r["pair_seed"]) for r in rows if r["split"] == "static_test"]
    motion_seed, = [int(r["pair_seed"]) for r in rows if r["pose"] == "translation_X_+5" and r["split"] == "motion"]
    replay = {}
    for name, views, seed in (("static", static, static_seed), ("motion", moved, motion_seed)):
        replay[f"{name}_a"] = np.stack([diagnostic_plane(plane_kernel, p, idx, shape, seed, 0, scale)
                                       for p, idx in zip(static, indices, strict=True)])
        replay[f"{name}_b"] = np.stack([diagnostic_plane(plane_kernel, p, idx, shape, seed, 1, scale)
                                       for p, idx in zip(views, indices, strict=True)])
    np.savez_compressed(shard / "representative_pair_replay.npz", **replay,
                        expected_difference=(moved - static) * scale, seconds=condition)

    projector, _ = build_standard_projector()
    projector.view_batch_size = 4
    reference = Projection(shape, indices)
    saved = np.load(ENV / "projections" / phantom / "reference_vrp.npy", mmap_mode="r")
    for section in projector.batches():
        reference[section] = saved[section]
    reference.finish()
    coords = np.load(ENV / "reports" / "detector_and_vrp_coordinates.npz")
    geometry = geometry_coordinates(env["geometry"], coords)
    active = cp.flatnonzero(reference.present).astype(cp.int32)
    rows = []
    for mode, define in (("original", "-DNATIVE_ONLY"), ("pooling", "-DPOOLED_ONLY")):
        score = cp.RawKernel(gpu_code, "score", options=("--std=c++17", define))
        score.compile()
        for level, duration in enumerate(cfg["pilot_durations_s"]):
            times = []
            for repetition in range(3):
                seeds = cp.asarray(seed_batch(cfg, phantom, level, 99, repetition, 4))
                target = round(rate * duration)
                out = cp.empty((2, 28, len(seeds), len(active)), dtype=cp.float64)
                total = len(seeds) * len(active)
                sync()
                begin = perf_counter()
                score(((total + 127) // 128,), (128,),
                      (reference.cdf, reference.slots, reference.offsets,
                       reference.cdf, reference.slots, reference.offsets,
                       active, np.int32(len(active)), np.int32(shape[2]), np.int32(reference.width),
                       *geometry, np.float64(target / ref_sum), seeds, np.int32(len(seeds)), out))
                aggregate = cp.asnumpy(out.sum(axis=3))
                sync()
                times.append((perf_counter() - begin) / len(seeds))
                j = int(mode == "pooling")
                assert np.isfinite(aggregate[j]).all() and (aggregate[j, 0] > 0).all()
                del out
            rows.append({"phantom": phantom, "representation": mode, "expected_reference_count": target,
                         "median_seconds_per_pair": float(np.median(times)),
                         "minimum_seconds_per_pair": min(times), "repeats": len(times), "pairs_per_repeat": 4})
    write_csv(shard / "representation_benchmark.csv", rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom", choices=CASES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    create(args.root, args.phantom)
