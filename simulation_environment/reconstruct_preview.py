"""Reconstruct the reference Poisson draw with full-data MLEM."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np

from configuration import config
from projection import compute_backend_name, forward_project
from reconstruction import mlem, vision_mlem
from vision import VisionProjector

from phantom import common_grid
from projection import build_standard_projector
from simulation import poisson_view_blocks
from visualization import NAMES, VIEWS, intensity_ax
from .common import CASES, ENV, write_json


def replay_counts(root, name, row, display_plane):
    path = root / "projections" / name
    reference = np.load(path / "reference_vrp.npy", mmap_mode="r")
    alpha = float(row["scale_alpha"])
    counts = np.empty(reference.shape, dtype=np.int32)
    # Preserve the view blocks, float64 means and draw order of validate_projections.
    for view, _, block in poisson_view_blocks(reference, alpha, int(row["seed"])):
        counts[view] = block
    if "target_full_count" in row:
        path = root / "count_validation"
        plane_ids = json.loads((path / "summary.json").read_text())["example_planes"]
        with np.load(path / "representations" / name / f"count_{row['target_full_count']}.npz") as samples:
            for plane, kind in zip(plane_ids, ("direct", "oblique"), strict=True):
                np.testing.assert_array_equal(counts[..., plane["plane"]], samples[f"observed_{kind}_plane"])
            np.testing.assert_array_equal(counts.sum(axis=(0, 1), dtype=np.int64), samples["plane_observed"])
        observed_total = int(row["observed_total_counts"])
    elif "observed_total" in row:
        with np.load(path / "display_planes.npz") as samples:
            np.testing.assert_array_equal(counts[..., display_plane], samples[f"count_{row['target_count']}"])
        observed_total = int(row["observed_total"])
    else:
        observed_total = None
    if observed_total is not None and int(counts.sum(dtype=np.int64)) != observed_total:
        raise ValueError("Replayed draw does not match the archived observed count")
    return counts


def render_preview(root, output, *, compare_with=None, filename="mlem_comparison.png"):
    grid = common_grid()
    report = json.loads((output / "summary.json").read_text())
    comparison = json.loads((compare_with / "summary.json").read_text()) if compare_with is not None else None
    duration_s, target = report["frame_duration_s"], report["expected_total_counts"]
    nrows = 3 if comparison is not None else 2
    fig, axes = plt.subplots(nrows * len(CASES), 3, figsize=(9.8, 2.45 * nrows * len(CASES)), layout="constrained")
    norm = plt.Normalize(0, 1)
    for index, name in enumerate(CASES):
        reference = nib.load(root / "phantoms" / name / "activity.nii.gz").get_fdata(dtype=np.float32)
        recovered = nib.load(output / f"{name}_mlem.nii.gz").get_fdata(dtype=np.float32)
        total = report["reference_draws"][name]["observed_total_counts"]
        volumes = [(reference, "Reference")]
        if comparison is not None:
            previous = nib.load(compare_with / f"{name}_mlem.nii.gz")
            np.testing.assert_equal(previous.shape, grid.shape)
            np.testing.assert_allclose(previous.affine, grid.affine)
            earlier_counts = comparison["reference_draws"][name]["observed_total_counts"]
            earlier_duration = comparison.get("frame_duration_s", duration_s * comparison["expected_total_counts"] / target)
            earlier_scanner = comparison.get("scanner_model", "phase1")
            current_scanner = report.get("scanner_model", "phase1")
            labels = {"phase1": "Phase 1", "vision600": "Vision 600"}
            prefix = f"{labels[earlier_scanner]} · " if earlier_scanner != current_scanner else ""
            volumes.append((previous.get_fdata(dtype=np.float32), f"{prefix}{earlier_duration:g} s · {earlier_counts:,} counts"))
        prefix = "Vision 600 · " if report.get("scanner_model") == "vision600" else ""
        volumes.append((recovered, f"{prefix}{duration_s:g} s · {total:,} counts"))
        for axes_row, (volume, label) in zip(axes[nrows * index:nrows * (index + 1)], volumes, strict=True):
            for j, (ax, view) in enumerate(zip(axes_row, VIEWS)):
                image = intensity_ax(ax, volume, grid, view,
                                     f"{NAMES[name]} · {label}\n{view[0]}" if j == 0 else view[0],
                                     norm=norm, limit=120)
    fig.colorbar(image, ax=axes, label="Activity / original reference peak (a.u.)", shrink=.7, extend="max")
    fig.savefig(output / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def preview(root, output, iterations, *, duration_s=1., compare_with=None):
    if output.exists():
        raise FileExistsError(f"Preview already exists at {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "preview"
        _preview(root, staged, iterations, duration_s=duration_s, compare_with=compare_with)
        staged.rename(output)


def _preview(root, output, iterations, *, duration_s, compare_with):
    if not np.isfinite(duration_s) or duration_s <= 0 or iterations < 1:
        raise ValueError("A finite positive duration and at least one MLEM iteration are required")
    validation_table = root / "count_validation" / "count_statistics.csv"
    rows = {}
    if validation_table.is_file():
        with validation_table.open(newline="") as stream:
            rows = {r["phantom"]: r for r in csv.DictReader(stream)
                    if r["representation"] == "original_vrp" and float(r["duration_s"]) == duration_s}
    if not rows and (root / "reports" / "count_statistics.csv").is_file():
        with (root / "reports" / "count_statistics.csv").open(newline="") as stream:
            rows = {r["phantom"]: r for r in csv.DictReader(stream)
                    if float(r["frame_duration_s"]) == duration_s}
    if not rows:
        cfg = config("simulation")
        rate = cfg["reference_true_rate_counts_per_s"]
        for index, name in enumerate(CASES):
            if duration_s in cfg["frame_durations_s"]:
                entropy = [cfg["seed"], index, cfg["frame_durations_s"].index(duration_s)]
            else:
                entropy = [cfg["seed"], 37001, index, round(1000 * duration_s)]
            seed = int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])
            reference = root / "projections" / name / "metadata.json"
            reference_sum = json.loads(reference.read_text())["projection_sum_au"]
            target = round(rate * duration_s)
            rows[name] = {"seed": seed, "target_count": target, "scale_alpha": target / reference_sum}
    if any(name not in rows for name in CASES):
        raise ValueError(f"Missing reference Poisson draw for {duration_s:g} s")

    targets = {int(rows[name].get("target_full_count", rows[name].get("target_count"))) for name in CASES}
    if len(targets) != 1:
        raise ValueError("The two phantom draws must have the same expected total count")
    target = targets.pop()
    comparison = None
    if compare_with is not None:
        comparison = json.loads((compare_with / "summary.json").read_text())
        if (comparison["iterations"] != iterations or comparison["initialization"] != "uniform ones"
                or comparison["background"] != 0):
            raise ValueError("The comparison must use the same iterations, initialization and background")
    output.mkdir(parents=True, exist_ok=False)

    grid = common_grid()
    geometry = json.loads((root / "reports" / "geometry.json").read_text())
    configured = "scanner" if geometry.get("model") == "vision600" else "scanner_phase1"
    projector, _ = build_standard_projector(profile=configured)
    if list(projector.out_shape) != geometry["sinogram_shape"]:
        raise ValueError("Stored counts and configured scanner geometry differ")
    if comparison is not None and comparison["sinogram_shape"] != list(projector.out_shape):
        raise ValueError("Comparison sinogram shape differs from the current projector")
    report = {"algorithm": "full-data Poisson MLEM", "backend": compute_backend_name(), "iterations": iterations,
              "frame_duration_s": duration_s, "expected_total_counts": target,
              "scanner_model": "vision600" if isinstance(projector, VisionProjector) else "phase1", "sinogram_axis_order": "VRP",
              "sinogram_shape": list(projector.out_shape), "image_shape": list(grid.shape),
              "output_units": "normalized reference activity units (raw MLEM volume divided by alpha)",
              "initialization": "uniform ones", "background": 0, "reference_draws": {}}
    if comparison is not None:
        report["comparison_expected_total_counts"] = comparison["expected_total_counts"]

    sensitivity = None
    if isinstance(projector, VisionProjector):
        sensitivity = nib.load(root / "phantoms" / "sensitivity.nii.gz").get_fdata(dtype=np.float32)
    for name in CASES:
        row = rows[name]
        path = root / "projections" / name
        meta = json.loads((path / "metadata.json").read_text())
        counts = replay_counts(root, name, row, meta["display_plane"])
        np.testing.assert_equal(counts.shape, projector.out_shape)
        started = perf_counter()
        if sensitivity is None:
            result = mlem(projector, counts, iterations=iterations)
        else:
            result = vision_mlem(projector, counts, iterations, sensitivity=sensitivity)
        elapsed = perf_counter() - started
        if not np.isfinite(result).all() or result.min() < 0 or result.max() <= 0:
            raise ValueError("MLEM produced an invalid image")
        recovered = result / float(row["scale_alpha"])
        grid.save(output / f"{name}_mlem.nii.gz", recovered)
        total = int(counts.sum(dtype=np.int64))
        predicted = float((result.astype(np.float64) * sensitivity).sum()) if sensitivity is not None else float(
            forward_project(result, projector).sum(dtype=np.float64)
        )
        np.testing.assert_allclose(predicted, total, rtol=3e-4)
        report["reference_draws"][name] = {"seed": int(row["seed"]), "observed_total_counts": total,
                                          "predicted_total_counts": predicted, "mlem_wall_seconds": elapsed,
                                          "display_plane_count_verified": "observed_total" in row or "target_full_count" in row,
                                          "all_plane_totals_verified": "target_full_count" in row}
        print(f"{name}: {total:,} counts, {iterations} iterations in {elapsed:.2f} s", flush=True)

    write_json(output / "summary.json", report)
    render_preview(root, output, compare_with=compare_with)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ENV, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--duration-s", type=float, default=1.)
    parser.add_argument("--compare-with", type=Path, help="Directory containing an earlier preview at the same iterations")
    args = parser.parse_args()
    preview(args.root, args.output or args.root / "reconstruction_preview" / f"{args.duration_s:g}s", args.iterations, duration_s=args.duration_s, compare_with=args.compare_with)
