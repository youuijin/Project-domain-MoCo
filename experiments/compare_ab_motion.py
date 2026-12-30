"""Compare Poisson-only and translation-induced changes between two PET windows."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phantom import resolve_phantom
from nifti_io import save_sinogram_nifti
from metrics import difference_score
from preprocessing import group_bins
from motion import KeyframedMotion, MotionKeyframe, warp_volume
from projection import ScannerConfig, forward_project, make_projector, scale_for_expected_counts, to_numpy


def compare_count_level(base, shifted, expected_counts, repeats, rng):
    """Calibrate on independent static draws, then compare paired A/B experiments."""
    informative = (base > 0) | (shifted > 0)
    mean_a = base[informative] * scale_for_expected_counts(base, expected_counts)
    mean_b = shifted[informative] * scale_for_expected_counts(shifted, expected_counts)
    calibration_repeats = max(512, repeats)
    calibration = np.array([
        difference_score(rng.poisson(mean_a), rng.poisson(mean_a)) for _ in range(calibration_repeats)
    ])
    static_scores, moving_scores = [], []
    for _ in range(repeats):
        a = rng.poisson(mean_a)
        static_scores.append(difference_score(a, rng.poisson(mean_a)))
        moving_scores.append(difference_score(a, rng.poisson(mean_b)))
    cutoff = float(np.percentile(calibration, 95))
    static_scores, moving_scores = np.array(static_scores), np.array(moving_scores)
    differences = moving_scores[:, None] - static_scores[None, :]
    summary = {
        "expected_counts_per_window": expected_counts,
        "static_95_percent_cutoff": cutoff,
        "observed_false_positive_rate": float(np.mean(static_scores > cutoff)),
        "observed_detection_rate": float(np.mean(moving_scores > cutoff)),
        "auc": float(np.mean(differences > 0) + 0.5 * np.mean(differences == 0)),
    }
    return summary, static_scores, moving_scores


def plot_scores(path, results):
    from matplotlib import pyplot as plt

    columns = min(2, len(results))
    rows = (len(results) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.65 * columns, 3.3 * rows), squeeze=False,
                             layout="constrained")
    for ax, (summary, static, moving) in zip(axes.flat, results):
        edges = np.histogram_bin_edges(np.r_[static, moving], bins=25)
        ax.hist(static, bins=edges, alpha=0.72, color="#4478a5", label="Static vs static")
        ax.hist(moving, bins=edges, alpha=0.68, color="#d66b42", label="Static vs translated")
        ax.axvline(summary["static_95_percent_cutoff"], color="#30353b", linestyle="--", linewidth=1.2,
                   label="Static 95% cutoff")
        ax.set(title=f"{summary['expected_counts_per_window']:,} expected counts/window",
               xlabel="A/B difference score", ylabel="Trials")
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(results):]:
        ax.set_visible(False)
    fig.suptitle("Does translation exceed Poisson-only fluctuation?", fontweight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_sinograms(path, a, static_b, moving_b, plane, count_level):
    from matplotlib import pyplot as plt

    panels = [group_bins(counts[:, :, plane], 4) for counts in (a, static_b, moving_b)]
    combined = sum(panels)
    occupied_radials = np.flatnonzero(combined.any(axis=0))
    if occupied_radials.size:
        lo, hi = max(0, occupied_radials[0] - 2), min(combined.shape[1], occupied_radials[-1] + 3)
        panels = [image[:, lo:hi] for image in panels]
    vmax = max(float(np.percentile(sum(panels) / 3, 99)), 1)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
    for row, (label, b) in enumerate(zip(("Static B", "Translated B"), panels[1:])):
        residual = np.divide(b - panels[0], np.sqrt(b + panels[0]),
                             out=np.zeros_like(b, dtype=float), where=(b + panels[0]) > 0)
        for ax, image, title in zip(axes[row, :2], (panels[0], b), ("Same reference A", label)):
            counts_image = ax.imshow(image, cmap="magma", origin="lower", aspect="auto", vmin=0, vmax=vmax)
            ax.set_title(title)
        difference_image = axes[row, 2].imshow(
            residual, cmap="RdBu_r", origin="lower", aspect="auto", vmin=-5, vmax=5
        )
        axes[row, 2].set_title(f"{label}: (B − A) / √(A + B)")
    for ax in axes.flat:
        ax.set(xlabel="Grouped radial bin", ylabel="Grouped view")
    fig.colorbar(counts_image, ax=axes[:, :2], label="Counts per grouped bin", shrink=0.80)
    fig.colorbar(difference_image, ax=axes[:, 2], label="Signed difference (noise units)", shrink=0.80)
    fig.suptitle(f"Same A, different B   |   {count_level:,} expected counts/window   |   Central direct plane",
                 fontweight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_experiment(phantom_path, output, *, shift_mm, window_s, transition_s, levels, repeats, seed):
    if not np.isfinite([shift_mm, window_s, transition_s]).all() or window_s <= 0 or transition_s <= 0:
        raise ValueError("Window and transition durations must be positive and all values must be finite")
    if repeats < 2 or any(level <= 0 for level in levels):
        raise ValueError("Use at least two repeats and positive count levels")
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    with np.load(phantom_path) as phantom:
        activity, spacing, origin = (phantom[key] for key in ("activity", "voxel_size_mm", "image_origin_mm"))
    scanner = ScannerConfig()
    projector = make_projector(activity.shape, spacing, scanner, image_origin_mm=origin)
    end_transition = window_s + transition_s
    motion = KeyframedMotion([
        MotionKeyframe(0.0), MotionKeyframe(window_s),
        MotionKeyframe(end_transition, translation_mm=(shift_mm, 0, 0)),
        MotionKeyframe(end_transition + window_s, translation_mm=(shift_mm, 0, 0)),
    ])
    base = forward_project(activity, projector)
    shifted = forward_project(warp_volume(activity, motion(end_transition), spacing, origin), projector)
    transition = np.zeros_like(base)
    transition_times = window_s + (np.arange(4) + 0.5) * transition_s / 4
    for time_s in transition_times:
        moved = warp_volume(activity, motion(time_s), spacing, origin)
        transition += 0.25 * forward_project(moved, projector)

    rng = np.random.default_rng(seed)
    grouped_base, grouped_shifted = group_bins(base, 8), group_bins(shifted, 8)
    results = [
        compare_count_level(grouped_base, grouped_shifted, level, repeats, rng)
        for level in levels
    ]

    detail_level = min(levels, key=lambda level: abs(np.log(level / 1e6)))
    mean_a = base * scale_for_expected_counts(base, detail_level)
    mean_b = shifted * scale_for_expected_counts(shifted, detail_level)
    a, static_b, moving_b = (rng.poisson(mean) for mean in (mean_a, mean_a, mean_b))
    transition_counts = rng.poisson(transition * (scale_for_expected_counts(base, detail_level) * transition_s / window_s))
    lor = projector.lor_descriptor
    center_ring = np.argmin(np.abs(to_numpy(lor.scanner.ring_positions)))
    center_planes = (lor.start_plane_index == center_ring) & (lor.end_plane_index == center_ring)
    plane = int(np.flatnonzero(to_numpy(center_planes))[0])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "comparison"
        staged.mkdir()
        for name, counts in (("a", a), ("b_static", static_b), ("b_translated", moving_b),
                             ("transition", transition_counts)):
            save_sinogram_nifti(staged / f"{name}_counts.nii.gz", counts, "VRP")
        plot_sinograms(staged / "ab_sinograms.png", a, static_b, moving_b, plane, detail_level)
        plot_scores(staged / "motion_vs_poisson.png", results)
        summary = {
            "phantom": str(phantom_path.resolve()),
            "translation_mm": [shift_mm, 0, 0],
            "window_a_s": [0, window_s],
            "transition_s": [window_s, end_transition],
            "window_b_s": [end_transition, end_transition + window_s],
            "transition_projection_times_s": transition_times.tolist(),
            "transition_excluded_from_ab_test": True,
            "seed": seed,
            "repeats_per_condition": repeats,
            "calibration_repeats": max(512, repeats),
            "score_group_width_views_radial": 8,
            "count_comparison": [result[0] for result in results],
            "example_expected_counts_per_window": detail_level,
            "example_observed_counts": {
                "a": int(a.sum()), "b_static": int(static_b.sum()),
                "b_translated": int(moving_b.sum()), "transition": int(transition_counts.sum()),
            },
        }
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phantom")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shift-mm", type=float, default=8.0, help="Translation along scanner x0")
    parser.add_argument("--window-s", type=float, default=5.0)
    parser.add_argument("--transition-s", type=float, default=1.0)
    parser.add_argument("--counts", type=int, nargs="+", default=(10_000, 100_000, 1_000_000, 10_000_000))
    parser.add_argument("--repeats", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        run_experiment(
            resolve_phantom(args.phantom), args.output, shift_mm=args.shift_mm,
            window_s=args.window_s, transition_s=args.transition_s, levels=args.counts,
            repeats=args.repeats, seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)
