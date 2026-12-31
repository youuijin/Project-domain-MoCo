"""Render the representation, probe and latency comparisons."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "results"
FIG = OUT / "figures"
MODELS = ("R0_COD_cov", "R1_M4_coarse", "R1_M4_fine", "R2_M1", "R2_M3", "R2_M4", "R2_M5", "R3_M4")
COLORS = dict(zip(MODELS, ("#595b66", "#209386", "#5eb76c", "#536eaa", "#674890", "#c26724", "#cc4762", "#0088b6")))


def read(file):
    with (OUT / file).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    pairs = read("pairs.csv")
    dis = read("motion_discriminability.csv")
    info = read("latent_information.csv")
    det = read("detection_probe.csv")
    pose = read("pose_probe.csv")
    summary = read("representation_comparison.csv")
    runtime = read("runtime_memory.csv") + read("conventional_runtime.csv")
    conditions = [r for r in pairs if r["split"] == "unseen_pose" and
                  r["ref_count"] == r["moving_count"] == "300000"]
    panels = ("R0_COD_cov", "R2_M1", "R2_M4", "R2_M5")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.1))
    for ax, name in zip(axes.flat, panels):
        entries = [r for r in conditions if r["model"] == name]
        same = np.asarray([float(r["distance"]) for r in entries if float(r["magnitude_mm"]) == 0])
        changing = np.asarray([float(r["distance"]) for r in entries if float(r["magnitude_mm"]) > 0])
        bins = np.linspace(0, max(same.max(), changing.max()), 30)
        ax.hist(same, bins=bins, density=True, histtype="stepfilled", alpha=.5, color="#4e81b5", label="Same pose")
        ax.hist(changing, bins=bins, density=True, histtype="step", lw=1.8, color="#c35b39", label="Different poses")
        ax.set(title=name, xlabel="Latent distance", ylabel="Density")
    axes[0, 0].legend(frameon=False)
    save(fig, "01_distance_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharex=True)
    for ax, name in zip(axes, ("R2_M1", "R2_M4")):
        entries = [r for r in conditions if r["model"] == name]
        for k, family in enumerate(("translation", "rotation", "combined")):
            levels = [0, .25, .5, 1, 2, 5]
            distances = [[float(r["distance"]) for r in entries if r["family"] == family and
                          float(r["magnitude_mm"]) == x] for x in levels]
            interval = np.asarray([np.quantile(v, [.25, .5, .75]) for v in distances])
            ax.plot(levels, interval[:, 1], marker="o", label=family)
            ax.fill_between(levels, interval[:, 0], interval[:, 2], alpha=.15)
        ax.set(title=name, xlabel="Physical displacement (mm)", ylabel="Latent distance")
    axes[-1].legend(frameon=False)
    save(fig, "02_magnitude_vs_distance.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, family in zip(axes, ("translation", "rotation")):
        for name in MODELS:
            rows = [r for r in dis if r["model"] == name and r["split"] == "unseen_pose" and r["family"] == family
                    and r["ref_count"] == r["moving_count"] == "300000"]
            ax.plot([float(r["displacement_mm"]) for r in rows], [float(r["sensitivity_at_matched_fpr"]) for r in rows],
                    color=COLORS[name], marker=".", label=name)
        ax.set(xscale="log", ylim=(-.02, 1.04), xlabel="Physical displacement (mm)", title=family.title())
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Sensitivity at approximately 5% FPR")
    axes[-1].legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, "03_translation_rotation_sensitivity.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, name in enumerate(("R2_M1", "R2_M4")):
        with np.load(OUT / f"latent_{name}.npz") as data:
            xy, groups = data["pca"], data["labels"]
        other = {"pose": (1, groups[:, 0] == "brainweb04"), "count": (2, np.ones(len(xy), bool)),
                 "phantom": (0, np.ones(len(xy), bool))}
        for ax, (label, (column, valid)) in zip(axes[i], other.items()):
            if label == "pose":
                code = np.unique(groups[valid, column], return_inverse=True)[1]
                plotted = ax.scatter(*xy[valid].T, c=code, s=8, alpha=.5, cmap="viridis")
                fig.colorbar(plotted, ax=ax, shrink=.67, label="Pose index")
            else:
                for value in np.unique(groups[:, column]):
                    mask = groups[:, column] == value
                    ax.scatter(*xy[mask].T, s=8, alpha=.45, label=value)
                ax.legend(fontsize=7, frameon=False)
            ax.set(title=f"{name} · {label}", xlabel="PC 1", ylabel="PC 2")
    save(fig, "04_latent_pca.png")

    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    for name in MODELS:
        rows = [r for r in info if r["model"] == name and r["kind"] == "spectrum"]
        ev = np.array([float(r["value"]) for r in rows])
        ax.plot(np.arange(1, len(ev) + 1), ev / ev.sum(), color=COLORS[name],
                label=f"{name}  (rank {float(rows[0]['effective_rank']):.1f})")
    ax.set(xlabel="Component", ylabel="Fraction of latent variance", yscale="log", ylim=(1e-8, 1.1))
    ax.legend(fontsize=8, frameon=False)
    save(fig, "05_covariance_spectrum.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, split in zip(axes, ("seen_pose", "unseen_pose", "unseen_phantom")):
        for name in panels:
            rows = [r for r in det if r["model"] == name and r["split"] == split and r["family"] == "rotation"
                    and r["head"] == "distance" and r["ref_count"] == r["moving_count"]]
            ax.plot([int(r["ref_count"]) for r in rows], [float(r["auroc"]) for r in rows],
                    color=COLORS[name], marker="o", label=name)
        ax.set(xscale="log", title=split.replace("_", " ").title(), xlabel="Nominal true counts")
        ax.axhline(.5, color=".7", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Rotation AUROC")
    axes[-1].legend(fontsize=8, frameon=False)
    save(fig, "06_poisson_generalization.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    subset = ["R2_M1", "R2_M3", "R2_M4", "R2_M5"]
    for ax, key, title in zip(axes, ("mlp_detection_auroc", "mlp_moving_tre_mm"),
                              ("Frozen-probe AUROC", "Moving-pair median TRE (mm)")):
        values = [next(float(r[key]) for r in summary if r["model"] == name and r["family"] == "all") for name in subset]
        ax.bar(subset, values, color=[COLORS[name] for name in subset])
        ax.set_ylabel(title)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(values)*1.18)
    save(fig, "07_matched_objectives.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
    dim_names = {"R2_M4", "R2_M4_d32", "R2_M4_d128", "R2_M4_d256"}
    dims = sorted((int(r["dimension"]), float(r["mlp_detection_auroc"]), float(r["mlp_moving_tre_mm"]))
                  for r in summary if r["model"] in dim_names and r["family"] == "all")
    d, a, e = zip(*dims)
    for ax, v, label in zip(axes, (a, e), ("Detection AUROC", "Moving-pair median TRE (mm)")):
        ax.plot(d, v, marker="o", color="#c26724")
        ax.set(xlabel="Latent dimensions", ylabel=label, xticks=d)
    save(fig, "08_latent_dimension.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for r in summary:
        name = r["model"]
        x = [float(q["complete_ms"]) for q in runtime if q["model"] == name and float(q["exposure_s"]) == 1.
             and q.get("role") in ("gpu_sparse_group", "physical_detection")]
        if not x or r["family"] != "all" or name in dim_names - {"R2_M4"}:
            continue
        y = float(r["mlp_moving_tre_mm"])
        ax.scatter(np.median(x), y, s=55, color=COLORS.get(name, "#485463"))
        ax.annotate(name, (np.median(x), y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.axvline(10, linestyle="--", color=".5", label="10 ms design target")
    ax.set(xlabel="Complete 1 s frame processing (ms, batch 1)", ylabel="Unseen-pose median moving TRE (mm)")
    ax.legend(frameon=False)
    save(fig, "09_accuracy_vs_latency.png")

    local = read("local_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    seq = ["R0_COD_cov", "R2_M1", "R2_M4", "R2_M5"]
    axes_labels = ("tx", "ty", "tz", "rx", "ry", "rz")
    x = np.arange(6)
    for j, name in enumerate(seq):
        row = next(r for r in local if r["model"] == name and r["count"] == "300000")
        gains = np.array([float(row[f"axis_{axis}"]) for axis in axes_labels])
        ax.bar(x + j*.19, gains/gains.max(), width=.18, color=COLORS[name], label=name)
    ax.set(xticks=x+.285, xticklabels=axes_labels, ylabel="Sensitivity / largest axis within model")
    ax.legend(frameon=False)
    save(fig, "10_local_axes.png")


if __name__ == "__main__":
    main()
