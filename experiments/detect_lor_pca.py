"""Test adjacent-window motion detection from PCA of non-TOF LOR midpoints."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from timeit import repeat

import numpy as np

from listmode import lor_midpoints
from metrics import axis_change_deg, midpoint_covariance, orientation_change_deg, principal_axes
from .detect_projection_motion import find_alerts, load_run, match_transitions, recorded_transitions


def stationary_threshold(events, expected_per_window, draws, seed):
    """Calibrate the score using block bootstrap samples of stationary midpoints."""
    block_size = 500
    usable = len(events) // block_size * block_size
    if usable < 2 * block_size:
        raise ValueError("The stationary calibration run needs at least 1,000 events")
    points = lor_midpoints(events[:usable]).reshape(-1, block_size, 3)
    means = points.mean(axis=1)
    seconds = np.einsum("nbi,nbj->nij", points, points) / block_size
    average = means.mean(axis=0)
    stationary_covariance = seconds.mean(axis=0) - np.outer(average, average)
    values, stationary_axes = np.linalg.eigh(stationary_covariance)
    index = 0 if values[1] - values[0] > values[2] - values[1] else 2
    blocks = max(1, round(expected_per_window / block_size))
    rng = np.random.default_rng(seed)
    samples, axis_samples = [], []
    for start in range(0, draws, 128):
        indices = rng.integers(len(means), size=(min(128, draws - start), 2, blocks))
        mean = means[indices].mean(axis=-2)
        second = seconds[indices].mean(axis=-3)
        axes, _ = principal_axes(second - mean[..., :, None] * mean[..., None, :])
        samples.append(orientation_change_deg(axes[:, 0], axes[:, 1]))
        axis_samples.append(axis_change_deg(axes[:, 0], axes[:, 1], index))
    return (
        float(np.quantile(np.concatenate(samples), 0.99)),
        float(np.quantile(np.concatenate(axis_samples), 0.99)),
        index,
        stationary_axes[:, index],
        values,
    )


def window_covariances(events, edges):
    limits = np.searchsorted(events["time_s"], edges)
    return np.stack([midpoint_covariance(events[a:b]) for a, b in zip(limits[:-1], limits[1:])]), np.diff(limits)


def timing_check(events, edges):
    indices = np.searchsorted(events["time_s"], edges[:3])
    a, b = (events[left:right] for left, right in zip(indices[:-1], indices[1:]))
    covariance = midpoint_covariance(a)
    axes, _ = principal_axes(covariance)

    def pair():
        first, _ = principal_axes(midpoint_covariance(a))
        second, _ = principal_axes(midpoint_covariance(b))
        return orientation_change_deg(first, second)

    def milliseconds(fn, calls):
        fn()
        return 1000 * median(repeat(fn, repeat=5, number=calls)) / calls

    return {
        "example_event_counts": [len(a), len(b)],
        "covariance_one_window_ms": milliseconds(lambda: midpoint_covariance(a), 40),
        "eigendecomposition_one_window_ms": milliseconds(lambda: np.linalg.eigh(covariance), 500),
        "angle_from_cached_axes_ms": milliseconds(lambda: orientation_change_deg(axes, axes), 500),
        "two_window_score_ms": milliseconds(pair, 30),
    }


def plot_scores(path, cases, threshold, duration, *, stable_axis=False):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(cases), 1, figsize=(11, 7), sharex=True, layout="constrained")
    field = "axis_scores" if stable_axis else "scores"
    alert_field = "axis_alerts" if stable_axis else "alerts"
    for ax, (name, case) in zip(axes, cases.items()):
        ax.plot(case["times"], case[field], color="#20679a", linewidth=1.5)
        ax.axhline(threshold, color="#333333", linestyle="--", linewidth=1.1)
        for left, right in case["transitions"]:
            ax.axvspan(left, right, color="#bf591c", alpha=0.2)
            if left == right:
                ax.axvline(left, color="#bf591c", alpha=0.45)
        for alert in case[alert_field]:
            ax.axvline(alert["declared_at_s"], color="#845390", linewidth=0.9)
        ax.set(title=name, ylabel="Principal-axis change (°)" if stable_axis else "PCA frame change (°)",
               xlim=(0, duration))
        ax.grid(alpha=0.2)
    axes[0].legend(handles=[
        Line2D([], [], color="#333333", linestyle="--", label="Static 99th percentile"),
        Patch(facecolor="#bf591c", alpha=0.2, label="Ground-truth motion"),
        Line2D([], [], color="#845390", label="Alert available"),
    ], loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("Window boundary (s)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_pca(random_run, rotation_run, static_run, calibration_run, output, *, window_s, draws, seed):
    if output.exists() or not np.isfinite(window_s) or window_s <= 0 or draws < 100:
        raise ValueError("Use a new output directory, a positive window, and at least 100 calibration draws")
    calibration_meta, calibration_events = load_run(calibration_run)
    duration = calibration_meta["duration_s"]
    windows = round(duration / window_s)
    if windows < 2 or not np.isclose(windows * window_s, duration):
        raise ValueError("The window must evenly divide the acquisition duration into at least two windows")
    edges = np.linspace(0, duration, windows + 1)
    expected = len(calibration_events) / windows
    cutoff, axis_cutoff, stable_index, stable_direction, eigenvalues = stationary_threshold(
        calibration_events, expected, draws, seed
    )
    cases, summary = {}, {}
    run_paths = {"Held-out static": static_run, "Pure X-axis rotation": rotation_run, "Random motion": random_run}
    for name, path in run_paths.items():
        meta, events = load_run(path)
        for key in ("duration_s", "scanner", "parallelproj_version", "sinogram_shape"):
            if meta[key] != calibration_meta[key]:
                raise ValueError("Duration and scanner geometry must match the calibration run")
        if len(events) != len(calibration_events) or meta.get("tof", False):
            raise ValueError("Use matched non-TOF acquisitions with the same count budget")
        covariance, counts = window_covariances(events, edges)
        axes, gaps = principal_axes(covariance)
        times = edges[1:-1]
        scores = orientation_change_deg(axes[:-1], axes[1:])
        axis_scores = axis_change_deg(axes[:-1], axes[1:], stable_index)
        alerts = find_alerts(times, edges[2:], scores, cutoff, consecutive=1)
        axis_alerts = find_alerts(times, edges[2:], axis_scores, axis_cutoff, consecutive=1)
        transitions = recorded_transitions(meta)
        matches, unmatched = match_transitions(alerts, transitions, window_s)
        axis_matches, axis_unmatched = match_transitions(axis_alerts, transitions, window_s)
        for pair, trace in ((matches, scores), (axis_matches, axis_scores)):
            for item in pair:
                in_range = (times >= item["start_s"] - window_s) & (times <= item["stop_s"] + window_s)
                item["local_peak_score_deg"] = float(trace[in_range].max()) if in_range.any() else None
        cases[name] = {"times": times, "scores": scores, "alerts": alerts, "transitions": transitions,
                       "counts": counts, "gaps": gaps, "axis_scores": axis_scores, "axis_alerts": axis_alerts}
        summary[name] = {"source": str(path.resolve()), "median_relative_eigengap": float(np.median(gaps)),
                         "episode_matches": matches, "unmatched_alerts": unmatched,
                         "stable_axis": {"episode_matches": axis_matches, "unmatched_alerts": axis_unmatched}}
        print(f"{name}: full PCA {sum(x['alert'] is not None for x in matches)}/{len(matches)}; "
              f"single axis {sum(x['alert'] is not None for x in axis_matches)}/{len(axis_matches)}", flush=True)
        if name == "Random motion":
            timing = timing_check(events, edges)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "pca"
        staged.mkdir()
        plot_scores(staged / "pca_detection.png", cases, cutoff, duration)
        plot_scores(staged / "pca_stable_axis_detection.png", cases, axis_cutoff, duration, stable_axis=True)
        with (staged / "scores.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("case", "boundary_s", "available_at_s", "score_deg", "stable_axis_score_deg", "previous_count", "current_count",
                             "previous_eigengap", "current_eigengap"))
            for name, case in cases.items():
                n, gaps = case["counts"], case["gaps"]
                writer.writerows(zip([name] * len(case["times"]), case["times"], edges[2:],
                                     case["scores"], case["axis_scores"], n[:-1], n[1:], gaps[:-1], gaps[1:]))
        (staged / "summary.json").write_text(json.dumps({
            "calibration_source": str(calibration_run.resolve()),
            "events_per_run": len(calibration_events), "window_s": window_s, "stationary_percentile": 99,
            "bootstrap_draws": draws, "cutoff_deg": cutoff, "stable_axis_cutoff_deg": axis_cutoff,
            "stationary_eigenvalues_mm2": eigenvalues.tolist(), "stable_axis_direction": stable_direction.tolist(),
            "timing": timing, "cases": summary,
        }, indent=2, allow_nan=False) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("random", "rotation", "static", "calibration"):
        parser.add_argument(f"--{name}-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--draws", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    try:
        run_pca(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))
