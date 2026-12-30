"""Compare five reconstruction-free PET motion scores across A/B windows."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing import group_bins
from phantom import resolve_phantom
from metrics import DistributionGeometry, METHOD_LABELS, compare_distributions, listmode_cod, summarize_scores
from motion import RigidPose, warp_volume
from projection import forward_project, make_projector, scale_for_expected_counts


def benchmark_level(base, moved, geometry, count, repeats, calibration_repeats, rng):
    summary, static, alternatives = benchmark_alternatives(
        base, {"motion": moved}, geometry, count, repeats, calibration_repeats, rng
    )
    summary["methods"] = summary.pop("comparisons")["motion"]
    return summary, static, alternatives["motion"]


def benchmark_alternatives(base, alternatives, geometry, count, repeats, calibration_repeats, rng):
    """Share the static calibration, A samples and static B samples across alternatives."""
    mean_a = base * scale_for_expected_counts(base, count)
    means_b = {
        name: moved * scale_for_expected_counts(moved, count) for name, moved in alternatives.items()
    }

    def scores(a, b):
        if not a.any() or not b.any():
            return [np.nan] * len(METHOD_LABELS)
        return list(compare_distributions(a, b, geometry).values())

    calibration = np.array([
        scores(rng.poisson(mean_a), rng.poisson(mean_a)) for _ in range(calibration_repeats)
    ])
    static_scores = []
    alternative_scores = {name: [] for name in means_b}
    for _ in range(repeats):
        a = rng.poisson(mean_a)
        static_scores.append(scores(a, rng.poisson(mean_a)))
        for name, mean in means_b.items():
            alternative_scores[name].append(scores(a, rng.poisson(mean)))
    static_scores = np.asarray(static_scores)
    alternative_scores = {name: np.asarray(values) for name, values in alternative_scores.items()}
    comparisons = {
        name: summarize_scores(calibration, static_scores, moving)
        for name, moving in alternative_scores.items()
    }
    return {"expected_counts_per_window": count, "comparisons": comparisons}, static_scores, alternative_scores


def plot_benchmark(path, summary):
    from matplotlib import pyplot as plt

    levels = summary["count_comparison"]
    counts = [level["expected_counts_per_window"] for level in levels]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for axis, key, label, baseline in zip(
        axes, ("auc", "detection_rate", "false_positive_rate"),
        ("ROC AUC", "Motion detection rate", "Static false positive rate"), (0.5, None, 0.05),
    ):
        for (method, name), marker in zip(METHOD_LABELS.items(), ("o", "s", "^", "D", "x")):
            values = [level["methods"][method].get(key, np.nan) for level in levels]
            axis.plot(counts, values, marker=marker, linewidth=1.5, markersize=5, label=name)
        if baseline is not None:
            axis.axhline(baseline, color="0.6", linestyle=":")
        axis.set(xscale="log", xlabel="Expected counts per A/B window", ylabel=label)
        if key != "false_positive_rate":
            axis.set_ylim(-0.03, 1.03)
        axis.grid(alpha=0.2)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("PET projection-domain A/B motion detection")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def project_poses(phantom_path, poses, width):
    with np.load(phantom_path) as phantom:
        activity, spacing, origin = (phantom[key] for key in ("activity", "voxel_size_mm", "image_origin_mm"))
    projector = make_projector(activity.shape, spacing, image_origin_mm=origin)
    base = group_bins(forward_project(activity, projector), width)
    moved = {
        name: group_bins(forward_project(warp_volume(activity, pose, spacing, origin), projector), width)
        for name, pose in poses.items()
    }
    support = np.logical_or.reduce([sino > 0 for sino in (base, *moved.values())])
    geometry = DistributionGeometry.from_projector(projector, width, support)
    return base[support].astype(float), {name: sino[support].astype(float) for name, sino in moved.items()}, geometry


def run_benchmark(phantom_path, output, *, pose, levels, repeats, calibration_repeats, width, seed):
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    base, alternatives, geometry = project_poses(phantom_path, {"motion": pose}, width)
    moved = alternatives["motion"]
    rng = np.random.default_rng(seed)
    summary = {
        "phantom": str(phantom_path.resolve()),
        "translation_mm": list(pose.translation_mm),
        "rotation_deg": list(pose.rotation_deg),
        "score_group_width_views_radial": width,
        "grouped_sinogram_shape": list(geometry.shape),
        "cod_source": "event-count-weighted midpoint of representative LOR per grouped VRP bin",
        "count_sampling": "independent Poisson draws per grouped VRP bin",
        "transition_excluded": True,
        "seed": seed,
        "repeats_per_condition": repeats,
        "calibration_repeats": calibration_repeats,
        "count_comparison": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "comparison"
        staged.mkdir()
        with (staged / "scores.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["expected_counts_per_window", "repeat", "condition", *METHOD_LABELS])
            for count in sorted(set(levels)):
                result, static, moving = benchmark_level(
                    base, moved, geometry, count, repeats, calibration_repeats, rng
                )
                summary["count_comparison"].append(result)
                for index, (static_scores, moving_scores) in enumerate(zip(static, moving)):
                    writer.writerow([count, index, "static", *static_scores])
                    writer.writerow([count, index, "motion", *moving_scores])
                print(f"{count:,} expected counts per window complete", flush=True)
        plot_benchmark(staged / "method_comparison.png", summary)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output)


def motion_title(values, unit, name):
    components = [(axis, value) for axis, value in zip(("x0", "x1", "x2"), values) if value]
    if len(components) == 1:
        axis, value = components[0]
        return f"{value:g}{unit} {name} ({axis})"
    vector = ", ".join(f"{value:g}" for value in values)
    return f"({vector}){unit} {name}"


def plot_motion_histograms(output, results, poses):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    motion_titles = {
        "translation": motion_title(poses["translation"].translation_mm, " mm", "translation"),
        "rotation": motion_title(poses["rotation"].rotation_deg, "°", "rotation"),
    }
    motion_colors = {"translation": "#d66b42", "lateral": "#22836e", "rotation": "#7254a3"}
    legend_labels = {"translation": "Static vs translated", "lateral": "Static vs lateral",
                     "rotation": "Static vs rotated"}
    if "lateral" in poses:
        motion_titles["lateral"] = motion_title(poses["lateral"].translation_mm, " mm", "lateral shift")
    columns = len(poses)
    static_color = "#4478a5"
    cutoff_color = "#30353b"
    for index, (method, label) in enumerate(METHOD_LABELS.items()):
        fig, axes = plt.subplots(
            len(results), columns, figsize=(5 * columns, 2.65 * len(results) + 0.9),
            squeeze=False, sharex="row", sharey="row", layout="constrained",
        )
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.89 if len(results) == 1 else 0.93))
        for row, (result, static, alternatives) in enumerate(results):
            count = result["expected_counts_per_window"]
            static_values = static[:, index]
            all_scores = np.concatenate([static_values, *(values[:, index] for values in alternatives.values())])
            edges = np.histogram_bin_edges(all_scores[np.isfinite(all_scores)], bins=25)
            for column, (name, moving) in enumerate(alternatives.items()):
                axis = axes[row, column]
                axis.hist(static_values, bins=edges, color=static_color, alpha=0.62)
                axis.hist(moving[:, index], bins=edges, color=motion_colors[name], alpha=0.68)
                stats = result["comparisons"][name][method]
                if "cutoff" in stats:
                    axis.axvline(stats["cutoff"], color=cutoff_color, linestyle="--", linewidth=1.15)
                    axis.text(
                        0.98, 0.96, f"Detected {stats['detection_rate']:.0%}  ·  AUC {stats['auc']:.2f}",
                        transform=axis.transAxes, ha="right", va="top", fontsize=9,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                    )
                axis.set_ylabel("Trials" if column == 0 else "")
                unit = " (mm)" if method.endswith("_mm") else ""
                axis.set_xlabel(f"{label} score{unit}")
                axis.set_title(f"{motion_titles[name]} · {count:,} counts/window", fontsize=10)
                axis.yaxis.set_major_locator(MaxNLocator(integer=True))
                axis.grid(axis="y", alpha=0.18)
        fig.suptitle(f"{label} | Static, translation and rotation", fontweight="bold", y=0.99)
        fig.legend(handles=[
            Line2D([], [], color=static_color, linewidth=5, label="Static vs static"),
            *(Line2D([], [], color=motion_colors[name], linewidth=5, label=legend_labels[name]) for name in poses),
            Line2D([], [], color=cutoff_color, linestyle="--", label="Static 95% cutoff"),
        ], loc="upper center", bbox_to_anchor=(0.5, 0.96 if len(results) > 1 else 0.94),
           ncol=columns + 2, frameon=False, fontsize=8)
        fig.savefig(output / f"{method}.png", dpi=160)
        plt.close(fig)


def run_motion_comparison(
    phantom_path, output, *, levels, repeats, calibration_repeats, width, seed,
    translation_mm=(8, 0, 0), rotation_deg=(0, 0, 15), lateral_mm=None,
):
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    poses = {"translation": RigidPose(translation_mm=tuple(translation_mm))}
    if lateral_mm is not None:
        poses["lateral"] = RigidPose(translation_mm=(lateral_mm, 0, 0))
    poses["rotation"] = RigidPose(rotation_deg=tuple(rotation_deg))
    base, moved, geometry = project_poses(phantom_path, poses, width)
    rng = np.random.default_rng(seed)
    results = []
    for count in sorted(set(levels)):
        results.append(benchmark_alternatives(base, moved, geometry, count, repeats, calibration_repeats, rng))
        print(f"{count:,} expected counts per window complete", flush=True)

    summary = {
        "phantom": str(phantom_path.resolve()),
        "poses": {
            name: {"translation_mm": pose.translation_mm, "rotation_deg": pose.rotation_deg}
            for name, pose in poses.items()
        },
        "score_group_width_views_radial": width,
        "cod_source": "event-count-weighted midpoint of representative LOR per grouped VRP bin",
        "seed": seed,
        "repeats_per_condition": repeats,
        "calibration_repeats": calibration_repeats,
        "count_comparison": [result for result, _, _ in results],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "comparison"
        staged.mkdir()
        plot_motion_histograms(staged, results, poses)
        with (staged / "scores.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["expected_counts_per_window", "repeat", "condition", *METHOD_LABELS])
            for result, static, alternatives in results:
                for name, scores in {"static": static, **alternatives}.items():
                    for index, trial in enumerate(scores):
                        writer.writerow([result["expected_counts_per_window"], index, name, *trial])
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output)


def compare_listmode_run(run, windows, width):
    """Compare one A window to one static B and one moving B in a saved acquisition."""
    from listmode import bin_listmode_frames
    from projection import projector_from_metadata

    metadata = json.loads((run / "metadata.json").read_text())
    duration = metadata["duration_s"]
    windows = np.asarray(windows).reshape(3, 2)
    if (not np.isfinite(windows).all() or windows[0, 0] < 0 or windows[-1, 1] > duration
            or np.any(windows[:, 0] >= windows[:, 1]) or np.any(windows[:-1, 1] > windows[1:, 0])):
        raise ValueError("Supply three ordered, disjoint, nonempty time windows within the acquisition")

    projector = projector_from_metadata(metadata)
    events = np.load(run / "events.npy", mmap_mode="r")
    labels = ("a", "b_static", "b_motion")
    details, grouped, centers = {}, [], []
    for label, (start, stop) in zip(labels, windows):
        first, last = np.searchsorted(events["time_s"], (start, stop))
        frame = events[first:last]
        center = listmode_cod(frame)
        sino, = bin_listmode_frames(frame, [start, stop], projector)
        grouped.append(group_bins(sino, width))
        centers.append(center)
        details[label] = {"interval_s": [start, stop], "counts": len(frame), "cod_mm": center.tolist()}
    support = np.logical_or.reduce([sino > 0 for sino in grouped])
    geometry = DistributionGeometry.from_projector(projector, width, support)
    a, static, moving = (sino[support] for sino in grouped)
    comparisons = {
        "a_vs_static": compare_distributions(a, static, geometry, cod_a=centers[0], cod_b=centers[1]),
        "a_vs_motion": compare_distributions(a, moving, geometry, cod_a=centers[0], cod_b=centers[2]),
    }
    for scores in comparisons.values():
        for key, score in scores.items():
            if not np.isfinite(score):
                scores[key] = None
    return {
        "run": str(run.resolve()),
        "score_group_width_views_radial": width,
        "windows": details,
        "cod_source": "mean midpoint of original list-mode LOR endpoints",
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Run paired Poisson sampling across count levels")
    benchmark.add_argument("phantom")
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--pose", type=float, nargs=6, default=(8, 0, 0, 0, 0, 0),
                           metavar=("TX", "TY", "TZ", "RX", "RY", "RZ"))
    benchmark.add_argument("--counts", type=int, nargs="+",
                           default=(250, 1_000, 2_500, 10_000, 25_000, 100_000, 1_000_000, 10_000_000))
    motions = commands.add_parser("motions", help="Plot matched translation and rotation histograms for each method")
    motions.add_argument("phantom")
    motions.add_argument("--output", type=Path, required=True)
    motions.add_argument("--counts", type=int, nargs="+", default=(250, 2_500, 25_000, 100_000))
    motions.add_argument("--translation-mm", type=float, nargs=3, default=(8, 0, 0),
                         metavar=("TX", "TY", "TZ"), help="Translation-only pose in scanner coordinates")
    motions.add_argument("--rotation-deg", type=float, nargs=3, default=(0, 0, 15),
                         metavar=("RX", "RY", "RZ"), help="Rotation-only pose about the scanner origin")
    motions.add_argument("--lateral-mm", type=float, help="Add a separate scanner X-axis translation condition")
    for command in (benchmark, motions):
        command.add_argument("--repeats", type=int, default=128)
        command.add_argument("--calibration-repeats", type=int, default=512)
        command.add_argument("--seed", type=int, default=42)
    listmode = commands.add_parser("listmode", help="Score three windows from a saved acquisition")
    listmode.add_argument("run", type=Path)
    listmode.add_argument("--windows", type=float, nargs=6, required=True,
                          metavar=("A_START", "A_END", "STATIC_START", "STATIC_END", "MOTION_START", "MOTION_END"))
    listmode.add_argument("--output", type=Path)
    for command in (benchmark, motions, listmode):
        command.add_argument("--group-width", type=int, default=8, help="Group neighbouring view and radial bins")
    args = parser.parse_args()
    try:
        if args.group_width < 1:
            raise ValueError("Group width must be positive")
        if args.command in ("benchmark", "motions"):
            if min(args.counts) < 1 or args.repeats < 2 or args.calibration_repeats < 2:
                raise ValueError("Use positive count levels and at least two repeats and calibration draws")
            settings = {
                "levels": args.counts, "repeats": args.repeats, "calibration_repeats": args.calibration_repeats,
                "width": args.group_width, "seed": args.seed,
            }
            phantom = resolve_phantom(args.phantom)
            if args.command == "benchmark":
                pose = RigidPose(tuple(args.pose[:3]), tuple(args.pose[3:]))
                run_benchmark(phantom, args.output, pose=pose, **settings)
            else:
                run_motion_comparison(
                    phantom, args.output,
                    translation_mm=args.translation_mm, rotation_deg=args.rotation_deg,
                    lateral_mm=args.lateral_mm, **settings,
                )
            print(args.output)
        else:
            summary = compare_listmode_run(args.run, args.windows, args.group_width)
            report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
            if args.output is None:
                print(report, end="")
            else:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x") as file:
                    file.write(report)
                print(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
