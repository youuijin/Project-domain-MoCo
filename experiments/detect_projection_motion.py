"""Benchmark windowed motion scores using only measured LORs and sinograms."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing import group_bins
from listmode import bin_listmode_frames
from metrics import DistributionGeometry, METHOD_LABELS, compare_distributions, listmode_cod
from projection import projector_from_metadata
from motion import MotionKeyframe, RigidPose


def load_run(path):
    metadata = json.loads((path / "metadata.json").read_text())
    events = np.load(path / "events.npy", mmap_mode="r", allow_pickle=False)
    return metadata, events


def window_measurements(events, edges, projector, width):
    limits = np.searchsorted(events["time_s"], edges)
    cod = np.stack([listmode_cod(events[a:b]) for a, b in zip(limits[:-1], limits[1:])])
    sinograms = np.stack([
        group_bins(counts, width) for counts in bin_listmode_frames(events, edges, projector)
    ])
    return sinograms, cod, np.diff(limits)


def calibrate_thresholds(calibration_events, stationary_bins, geometry, nominal, reference_windows, draws, rng):
    """Calibrate the two comparison types on a separate stationary acquisition."""
    probability = stationary_bins.astype(float) / stationary_bins.sum()
    mean = nominal * probability
    endpoints = (calibration_events["start_mm"].astype(float) + calibration_events["end_mm"]) / 2
    covariance = np.cov(endpoints, rowvar=False)
    cutoffs = {}
    for mode, a_windows in (("adjacent", 1), ("reference", reference_windows)):
        scores = []
        cod_difference = rng.multivariate_normal(np.zeros(3), covariance, size=draws)
        for index in range(draws):
            a, b = rng.poisson(a_windows * mean), rng.poisson(mean)
            shift = cod_difference[index] * np.sqrt(1 / a.sum() + 1 / b.sum())
            values = compare_distributions(a, b, geometry, cod_a=np.zeros(3), cod_b=shift)
            scores.append(list(values.values()))
        cutoffs[mode] = np.quantile(scores, 0.99, axis=0)
    return cutoffs


def score_windows(sinograms, cod, counts, geometry, edges, reference_windows):
    """Return comparison times, decision availability, and scores for both detectors."""
    pooled = sinograms[:reference_windows].sum(axis=0)
    fixed_cod = np.average(cod[:reference_windows], axis=0, weights=counts[:reference_windows])
    results = {}
    for mode, first in (("adjacent", 1), ("reference", reference_windows)):
        scores = []
        for i in range(first, len(sinograms)):
            a, cod_a = (sinograms[i - 1], cod[i - 1]) if mode == "adjacent" else (pooled, fixed_cod)
            pair = compare_distributions(a, sinograms[i], geometry, cod_a=cod_a, cod_b=cod[i])
            scores.append(list(pair.values()))
        times = edges[first:-1] if mode == "adjacent" else edges[first + 1:]
        results[mode] = (times, edges[first + 1:], np.asarray(scores))
    return results


def find_alerts(times, available_at, scores, threshold, *, consecutive):
    above = scores > threshold
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    stops = np.flatnonzero(above & ~np.r_[above[1:], False]) + 1
    alerts = []
    for start, stop in zip(starts, stops):
        if stop - start >= consecutive:
            peak = start + np.argmax(scores[start:stop])
            alerts.append({
                "first_crossing_s": float(times[start]),
                "peak_score_time_s": float(times[peak]),
                "last_crossing_s": float(times[stop - 1]),
                "declared_at_s": float(available_at[start + consecutive - 1]),
            })
    return alerts


def recorded_transitions(metadata):
    """Find intervals where consecutive ground-truth keyframes differ in pose."""
    keyframes = [MotionKeyframe(**frame) for frame in metadata["motion_keyframes"]]
    matrices = [RigidPose(tuple(frame.translation_mm), tuple(frame.rotation_deg)).matrix() for frame in keyframes]
    return [
        [after.time_s if after.interpolation == "step" else before.time_s, after.time_s]
        for before, after, a, b in zip(keyframes[:-1], keyframes[1:], matrices[:-1], matrices[1:])
        if not np.allclose(a, b)
    ]


def match_transitions(alerts, transitions, window_s):
    """Match one alert per ground-truth episode, with one window of tolerance."""
    unused = list(alerts)
    matches = []
    for number, (start, stop) in enumerate(transitions, start=1):
        near = [a for a in unused if start - window_s <= a["peak_score_time_s"] <= stop + window_s]
        match = min(near, key=lambda a: abs(a["peak_score_time_s"] - (start + stop) / 2), default=None)
        if match is not None:
            unused.remove(match)
        matches.append({"episode": number, "start_s": start, "stop_s": stop, "alert": match})
    return matches, unused


def summarize_alerts(results, cutoffs, transition, window_s, *, random_transitions=()):
    summary = {}
    for case, case_scores in results.items():
        summary[case] = {}
        for mode, (times, available_at, scores) in case_scores.items():
            methods = {}
            for index, name in enumerate(METHOD_LABELS):
                alerts = find_alerts(
                    times, available_at, scores[:, index], cutoffs[mode][index],
                    consecutive=1 if mode == "adjacent" else 2,
                )
                result = {"alerts": alerts, "alert_count": len(alerts)}
                if case == "sudden" and mode == "adjacent":
                    near = [a for a in alerts
                            if transition[0] - window_s <= a["peak_score_time_s"] <= transition[1] + window_s]
                    result["matched_alert"] = min(near, key=lambda a: a["declared_at_s"], default=None)
                if case == "random" and mode == "adjacent":
                    matches, unmatched = match_transitions(alerts, random_transitions, window_s)
                    result["episode_matches"] = matches
                    result["unmatched_alerts"] = unmatched
                methods[name] = result
            summary[case][mode] = methods
    return summary


def plot_detection(path, results, cutoffs, alerts, mode, transition, *, random_transitions=()):
    from matplotlib import pyplot as plt

    cases = [case for case in ("sudden", "gradual", "random") if case in results]
    palette = {"sudden": "#20679a", "gradual": "#bf591c", "random": "#527c3a"}
    intervals = {"sudden": [transition], "gradual": [], "random": random_transitions}
    fig, axes = plt.subplots(len(METHOD_LABELS), len(cases), figsize=(6 * len(cases), 10),
                             sharex=True, layout="constrained")
    for col, case in enumerate(cases):
        times, _, values = results[case][mode]
        static_times, _, static = results["static"][mode]
        for index, (method, label) in enumerate(METHOD_LABELS.items()):
            ax = axes[index, col]
            cutoff = cutoffs[mode][index]
            ax.plot(static_times, static[:, index] / cutoff, color="0.62", linewidth=1, label="Held-out static")
            ax.plot(times, values[:, index] / cutoff, color=palette[case],
                    linewidth=1.5, label="Motion case")
            ax.axhline(1, color="0.24", linestyle="--", linewidth=1, label="Static 99th percentile")
            for start, stop in intervals[case]:
                ax.axvspan(start, stop, color=palette[case], alpha=0.16)
            for alert in alerts[case][mode][method]["alerts"]:
                ax.axvline(alert["declared_at_s"], color="#845390", linewidth=0.9, alpha=0.65,
                           label="Alert declared")
            if col == 0:
                ax.set_ylabel(f"{label}\nscore / cutoff")
            if index == 0:
                ax.set_title(case.capitalize())
            ax.grid(axis="x", alpha=0.2)
        axes[-1, col].set_xlabel("Window boundary (s)" if mode == "adjacent" else "Window end (s)")
    artists, labels = axes[0, 0].get_legend_handles_labels()
    handles = dict(zip(labels, artists))
    axes[0, 0].legend(handles.values(), handles.keys(), fontsize=8, ncol=2)
    fig.suptitle("Adjacent-window change detection" if mode == "adjacent" else "Change from the initial window")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_detection(sudden, gradual, static, calibration, output, *, window_s, reference_s, width, draws, seed,
                  random=None):
    if (output.exists() or not np.isfinite([window_s, reference_s]).all()
            or window_s <= 0 or reference_s < window_s or width < 1 or draws < 100):
        raise ValueError("Use a new output directory, positive windows and group width, and at least 100 draws")
    calibration_meta, calibration_events = load_run(calibration)
    projector = projector_from_metadata(calibration_meta)
    duration = calibration_meta["duration_s"]
    windows, reference_windows = round(duration / window_s), round(reference_s / window_s)
    if (not np.isclose(windows * window_s, duration)
            or not np.isclose(reference_windows * window_s, reference_s) or reference_windows + 2 > windows):
        raise ValueError("Choose windows that tile the duration and reference, leaving at least two evaluation windows")
    edges = np.linspace(0, duration, windows + 1)
    native, = bin_listmode_frames(calibration_events, [0, duration], projector)
    calibration_nominal = len(calibration_events) * window_s / duration
    stationary = group_bins(native, width)
    del native
    traces, case_paths = {}, {"sudden": sudden, "gradual": gradual, "static": static}
    if random is not None:
        case_paths["random"] = random
    random_transitions = []
    geometry_keys = ("duration_s", "scanner", "parallelproj_version", "sinogram_shape",
                     "voxel_size_mm", "image_origin_mm", "image_shape")
    for case, path in case_paths.items():
        meta, events = load_run(path)
        if any(meta[key] != calibration_meta[key] for key in geometry_keys):
            raise ValueError("All runs must use the same acquisition duration and scanner geometry")
        traces[case] = window_measurements(events, edges, projector, width)
        if case == "sudden":
            transition = [frame["time_s"] for frame in meta["motion_keyframes"][1:3]]
        if case == "random":
            random_transitions = recorded_transitions(meta)
        print(f"{case}: {len(events):,} events in {windows} windows", flush=True)
    support = np.logical_or.reduce([stationary > 0, *(v[0].any(axis=0) for v in traces.values())])
    geometry = DistributionGeometry.from_projector(projector, width, support)
    cutoffs = calibrate_thresholds(calibration_events, stationary[support], geometry, calibration_nominal,
                                   reference_windows, draws, np.random.default_rng(seed))
    results = {case: score_windows(sino[:, support], cod, counts, geometry, edges, reference_windows)
               for case, (sino, cod, counts) in traces.items()}
    alerts = summarize_alerts(results, cutoffs, transition, window_s, random_transitions=random_transitions)
    summary = {
        "runs": {case: str(path.resolve()) for case, path in case_paths.items()},
        "stationary_calibration": str(calibration.resolve()),
        "window_s": window_s,
        "reference_s": reference_s,
        "sudden_transition_s": transition,
        "random_transitions_s": random_transitions,
        "group_width_view_radial": width,
        "calibration_draws_per_comparison_type": draws,
        "calibration": "Static sinogram Poisson sampling; Gaussian COD using measured LOR-midpoint covariance",
        "threshold_quantile_per_comparison": 0.99,
        "consecutive_exceedances": {"adjacent": 1, "reference": 2},
        "cutoffs": {mode: dict(zip(METHOD_LABELS, values.tolist())) for mode, values in cutoffs.items()},
        "results": alerts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "detection"
        staged.mkdir()
        for mode in cutoffs:
            plot_detection(staged / f"{mode}_detection.png", results, cutoffs, alerts, mode, transition,
                           random_transitions=random_transitions)
        with (staged / "scores.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["case", "comparison", "score_time_s", "available_at_s", *METHOD_LABELS])
            for case, case_results in results.items():
                for mode, (times, available, scores) in case_results.items():
                    for t, end, values in zip(times, available, scores):
                        writer.writerow([case, mode, t, end, *values])
        (staged / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sudden", type=Path, required=True)
    parser.add_argument("--gradual", type=Path, required=True)
    parser.add_argument("--random", type=Path, help="Optional random mixed-motion acquisition")
    parser.add_argument("--static", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--reference-s", type=float, default=5.0)
    parser.add_argument("--group-width", dest="width", type=int, default=8)
    parser.add_argument("--draws", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    try:
        run_detection(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))
