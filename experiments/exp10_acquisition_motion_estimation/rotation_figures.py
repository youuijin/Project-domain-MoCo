"""Plot rotation detections and estimates from the saved BrainWeb pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from configuration import PROJECT
from motion import KeyframedMotion, MotionKeyframe
from simulation_environment.common import read_json
from .figures import plt, read_rows, save

HERE = Path(__file__).resolve().parent
TRAJECTORIES = ("sudden", "gradual", "complex")
AXIS_COLORS = ("#cf532d", "#237b69", "#3456a3")
ROTATION_SHADE = "#e7ddf5"
MIXED_SHADE = "#e2edf4"
TRANSLATION_SHADE = "#f5eccf"
REFERENCE_SHADE = "#eef0f3"
METHODS = {
    "cod": ("COD", "#48627d"),
    "cod_cov": ("COD + covariance", "#277d65"),
    "regional": ("Regional moments", "#9c642b"),
    "extended": ("Third-order moments", "#6b4299"),
    "grouped": ("Grouped Hellinger", "#bd4659"),
}


def shade_motion(axis, path):
    for start, end in zip(path.keyframes[:-1], path.keyframes[1:], strict=True):
        rotation = not np.allclose(start.rotation_deg, end.rotation_deg)
        translation = not np.allclose(start.translation_mm, end.translation_mm)
        if rotation or translation:
            shade = MIXED_SHADE if rotation and translation else ROTATION_SHADE if rotation else TRANSLATION_SHADE
            axis.axvspan(start.time_s, end.time_s, color=shade, zorder=0)


def plot_detections(source, output, paths):
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(12, 12),
                             gridspec_kw={"height_ratios": [1.1, 1]*3})
    handles = []
    for index, (name, path) in enumerate(paths.items()):
        pose_axis, event_axis = axes[2*index:2*index+2]
        times = np.linspace(0., path.times_s[-1], 1201)
        gt = np.asarray([path(float(t)).rotation_deg for t in times])
        shade_motion(pose_axis, path)
        shade_motion(event_axis, path)
        for component, label, color in zip(gt.T, ("Rx", "Ry", "Rz"), AXIS_COLORS, strict=True):
            handles.append(pose_axis.plot(times, component, label=label, color=color, lw=1.6)[0])
        pose_axis.set(title=name.capitalize(), ylabel="GT rotation (°)")
        pose_axis.grid(axis="y", alpha=.2)
        rows = {row["feature"]: row for row in read_rows(source, "detection_results", "brainweb", name)
                if row["method"] == "cusum"}
        for level, (feature, (_, color)) in enumerate(METHODS.items()):
            boundaries = json.loads(rows[feature]["boundary_s"])
            event_axis.vlines(boundaries, level-.34, level+.34, color=color, linewidth=1.8)
        event_axis.set_yticks(range(len(METHODS)), [label for label, _ in METHODS.values()])
        event_axis.set_ylim(len(METHODS)-.5, -.5)
        event_axis.grid(axis="y", alpha=.18)
    from matplotlib.patches import Patch

    axes[0].legend(handles=handles[:3] + [Patch(color=ROTATION_SHADE, label="GT rotation only"),
                                         Patch(color=MIXED_SHADE, label="GT rotation + translation"),
                                         Patch(color=TRANSLATION_SHADE, label="GT translation only")],
                   loc="upper left", ncol=6, fontsize=8)
    axes[-1].set(xlabel="Acquisition time (s)", xlim=(0, 60), xticks=np.arange(0, 61, 5))
    fig.suptitle("BrainWeb 04 · CUSUM detections along the ground-truth rotation", fontweight="bold")
    fig.text(.5, .948, "Each tick marks a detected boundary at the start of its 0.5 s observation window.",
             ha="center", fontsize=10)
    fig.subplots_adjust(top=.916, bottom=.065, left=.17, right=.98, hspace=.52)
    fig.savefig(output/"rotation_detection_timeline.png", dpi=170)
    plt.close(fig)


def plot_estimates(source, output, paths):
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(13, 8.8),
                             gridspec_kw={"width_ratios": [2, 1]})
    all_errors = []
    for index, (name, path) in enumerate(paths.items()):
        pose_axis, error_axis = axes[index]
        rows = [r for r in read_rows(source, "motion_estimation", "brainweb", name)
                if r["workflow"] == "A" and r["reference"] == "R6"
                and r["method"] == "tiled_fused_interpolated"]
        ref = next(r for r in read_rows(source, "reference_selection", "brainweb", name)
                   if r["reference"] == "R6")
        start, end = float(ref["start_s"]), float(ref["stop_s"])
        times = np.linspace(0., path.times_s[-1], 1201)
        reference = Rotation.from_euler("xyz", path((start+end)/2).rotation_deg, degrees=True)
        gt = Rotation.from_euler("xyz", [path(float(time)).rotation_deg for time in times], degrees=True)
        relative = (gt * reference.inv()).as_euler("xyz", degrees=True)
        for axis in (pose_axis, error_axis):
            axis.axvspan(start, end, color=REFERENCE_SHADE, zorder=0)
            axis.grid(axis="y", alpha=.2)
        for component, color, label in zip(relative.T, AXIS_COLORS, ("Rx", "Ry", "Rz"), strict=True):
            pose_axis.plot(times, component, lw=1.5, color=color, label=label)
        errors = []
        for row in rows:
            left, right = float(row["start_s"]), float(row["stop_s"])
            midpoint = (left+right)/2
            overlap = float(row["shared_count_interval_s"]) > 0.
            if row["finite"] != "True":
                error_axis.plot(midpoint, .05, "x", color="black", transform=error_axis.get_xaxis_transform())
                continue
            saved_gt = Rotation.from_euler("xyz", [float(row[f"gt{i}"]) for i in range(3, 6)], degrees=True)
            exact_gt = Rotation.from_euler("xyz", path(midpoint).rotation_deg, degrees=True) * reference.inv()
            np.testing.assert_allclose(saved_gt.as_matrix(), exact_gt.as_matrix(), atol=1e-8)
            for component, color in zip(range(3, 6), AXIS_COLORS, strict=True):
                pose_axis.scatter(midpoint, float(row[f"est{component}"]), edgecolors=color, marker="D",
                                  facecolors="white" if overlap else color, s=34, zorder=4)
            error = float(row["rotation_geodesic_deg"])
            errors.append(error)
            error_axis.hlines(error, left, right, color="#573781", alpha=.45, lw=1.5)
            error_axis.scatter(midpoint, error, edgecolors="#573781", facecolors="white" if overlap else "#573781",
                               marker="D", s=33, zorder=4, clip_on=False)
        if errors:
            all_errors.extend(errors)
            error_axis.set_title(f"Median {np.median(errors):.2f}° · P95 {np.quantile(errors, .95):.2f}°"
                                 f"   ({len(errors)}/{len(rows)} finite)", loc="left", fontsize=11)
        pose_axis.set(title=f"{name.capitalize()} · R6 {start:g}–{end:g} s", ylabel="Relative Euler angle (°)")
        error_axis.set_ylabel("SO(3) error (°)")
    for axis in axes[:, 1]:
        axis.set_ylim(0, max(.15, max(all_errors, default=0.)*1.1))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.extend((Line2D([], [], color="#333333", marker="D", ls="none", label="Estimate · disjoint"),
                    Line2D([], [], color="#333333", markerfacecolor="white", marker="D", ls="none",
                           label="Estimate · shared counts"),
                    Patch(color=REFERENCE_SHADE, label="R6 interval")))
    axes[0, 0].legend(handles=handles, fontsize=8, ncol=2, loc="best")
    for axis in axes[-1]:
        axis.set(xlabel="Acquisition time (s)", xlim=(0, 60), xticks=np.arange(0, 61, 10))
    fig.suptitle("BrainWeb 04 · adaptive-frame rotation estimates with tiled fused interpolation",
                 fontweight="bold")
    save(fig, output, "rotation_estimation_accuracy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE/"figures"/"brainweb"/"rotation")
    args = parser.parse_args()
    scenarios = read_json(PROJECT/"simulation_environment"/"motion"/"natural"/"config.json")["scenarios"]
    paths = {name: KeyframedMotion([MotionKeyframe(**key) for key in scenarios[name]["keyframes"]])
             for name in TRAJECTORIES}
    args.output.mkdir(parents=True, exist_ok=True)
    plot_detections(args.source, args.output, paths)
    plot_estimates(args.source, args.output, paths)


if __name__ == "__main__":
    main()
