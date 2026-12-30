"""Render the ten pilot figures from saved samples and signed-pose summaries."""

from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import colors
from matplotlib.ticker import PercentFormatter
import numpy as np

from phantom import common_grid
from simulation_environment.common import CASES
from visualization import NAMES, VIEWS, intensity_ax, sino

LABELS = {
    "normalized_l2": "L2", "ncc_distance": "1−NCC", "cod_mm": "COD",
    "covariance_mm2": "covariance", "radial_mean_mm": "radial mean",
    "radial_variance_mm2": "radial variance", "poisson_deviance": "Poisson LRT",
    "total_count_difference": "total count",
}
COUNTS = (30_000, 300_000, 1_500_000, 9_000_000)
COLORS = dict(zip(CASES, ("#346189", "#ae4f34")))
POISSON_LRT = "poisson_deviance"


def panel_file(root, phantom, name):
    return np.load(root / "shards" / phantom / f"{name}.npz", allow_pickle=False)


def image_examples(root, env):
    grid = common_grid()
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.7), layout="constrained")
    for row, phantom in zip(axes, CASES, strict=True):
        with panel_file(root, phantom, "static_example") as raw, panel_file(
            root, phantom, "translation_X_+5_example"
        ) as translate, panel_file(root, phantom, "rotation_Z_+5_example") as rotate:
            ref, moved, rotated = raw["axial"], translate["axial"], rotate["axial"]
        for i, (ax, array, title) in enumerate(zip(row, (ref, moved, rotated, moved-ref, rotated-ref),
             (NAMES[phantom], "+5 mm X", "+5° Z", "Translation − reference", "Rotation − reference"), strict=True)):
            if i < 3:
                base = intensity_ax(ax, array, grid, VIEWS[0], title, norm=plt.Normalize(0, 1), limit=115)
            else:
                diff = intensity_ax(ax, array, grid, VIEWS[0], title, norm=plt.Normalize(-.7, .7),
                                    cmap="coolwarm", limit=115)
    fig.colorbar(base, ax=axes[:, :3], shrink=.7, label="Activity (reference units)")
    fig.colorbar(diff, ax=axes[:, 3:], shrink=.7, label="Activity change")
    return fig


def projection_examples(root, env):
    fig, axes = plt.subplots(4, 4, figsize=(12, 9), layout="constrained")
    for offset, phantom in enumerate(CASES):
        with panel_file(root, phantom, "static_example") as static, panel_file(root, phantom, "translation_X_+5_example") as motion:
            reference, moved = static["planes"], motion["planes"]
        peak = float(max(reference.max(), moved.max()))
        for j, plane in enumerate(env[phantom]["display_planes"]):
            row = axes[2*offset + j]
            delta = np.abs(moved[j] - reference[j])
            # Relative to the larger local intensity. This is bounded under support changes.
            denom = np.maximum(moved[j], reference[j])
            relative = np.divide(delta, denom, where=denom > 0, out=np.zeros_like(delta))
            for ax, array, title, vmax in zip(row, (reference[j], moved[j], delta, relative),
                    ("Reference", "+5 mm X", "Absolute difference", "Relative to local max"), (peak,peak,peak,1), strict=True):
                art = sino(ax, array, title, norm=plt.Normalize(0, vmax))
                fig.colorbar(art, ax=ax, shrink=.6)
                ax.set_ylim(170, 350)
            row[0].set_ylabel(f"{NAMES[phantom]}\nΔring {plane['signed_ring_difference']} · radial bin")
    return fig


def poisson_examples(root, env):
    fig, axes = plt.subplots(4, 3, figsize=(10, 9), layout="constrained")
    for i, phantom in enumerate(CASES):
        with panel_file(root, phantom, "representative_pair_replay") as values:
            data = (values["static_b"] - values["static_a"],
                    values["motion_b"] - values["motion_a"], values["expected_difference"])
        vmax = max(np.max(np.abs(value)) for value in data)
        for k, plane in enumerate(env[phantom]["display_planes"]):
            row = axes[2*i+k]
            for ax, value, title in zip(row, data, ("H0 · Poisson pair", "H1 · Poisson pair", "Noise-free H1"), strict=True):
                art = ax.imshow(value[k].T, origin="lower", aspect="auto", cmap="coolwarm",
                                norm=colors.SymLogNorm(.04, vmin=-vmax, vmax=vmax), interpolation="nearest")
                ax.set(title=title, ylim=(170,350), xlabel="View")
            row[0].set_ylabel(f"{NAMES[phantom]}\nΔring {plane['signed_ring_difference']} · radial bin")
        fig.colorbar(art, ax=axes[2*i:2*i+2], shrink=.76, label="Difference (counts/bin)")
    fig.suptitle("300k expected counts · +5 mm X · exact replay of pilot pair seeds")
    return fig


def distributions(perf, rows):
    fig, axes = plt.subplots(2, 2, figsize=(9,6), layout="constrained")
    case, count, pose = "brainweb", 300_000, "translation_X_+5"
    for i, metric in enumerate((POISSON_LRT, "cod_mm")):
        for j, rep in enumerate(("original","pooling")):
            ax = axes[i,j]
            combo = [r for r in rows if (r["phantom"], int(r["expected_reference_count"]), r["metric"], r["representation"])
                     == (case,count,metric,rep)]
            vals = ([float(r["score"]) for r in combo if r["split"]=="static_test"],
                    [float(r["score"]) for r in combo if r["split"]=="motion" and r["pose"]==pose])
            for value,label,c in zip(vals,("Independent H0","H1 · +5 mm X"),("#43728c","#b55a3c"),strict=True):
                value = np.sort(value)
                ax.step(value,np.arange(1,len(value)+1)/len(value),where="post",label=label,color=c)
            row, = [r for r in perf if (r["phantom"],r["count"],r["pose"],r["metric"],r["representation"])
                    ==(case,count,pose,metric,rep)]
            ax.axvline(row["threshold"],color="#292b2d",ls="--",label="H0 calibration P95")
            ax.set(title=f"{rep} · {LABELS[metric]}", xlabel="Motion score", ylabel="Empirical CDF")
            if i==0 and j==0:
                ax.legend(fontsize=8)
    fig.suptitle("BrainWeb 04 · 300k expected counts")
    return fig


def signed_curves(perf, family):
    fig, axes = plt.subplots(3, 4, figsize=(12.5,8), layout="constrained", sharex=True, sharey=True)
    for i, axis in enumerate("XYZ"):
        for j, count in enumerate(COUNTS):
            ax = axes[i,j]
            group = [r for r in perf if (r["family"],r["axis"],r["count"],r["representation"],r["metric"])
                     ==(family,axis,count,"original",POISSON_LRT)]
            for case in CASES:
                for sign in (-1,1):
                    rows=sorted((r for r in group if r["phantom"]==case and r["amplitude"]*sign>0),
                                key=lambda r:abs(r["amplitude"]))
                    ax.plot([abs(r["amplitude"]) for r in rows],[r["auroc"] for r in rows], marker="o", ms=3,
                            color=COLORS[case], ls="--" if sign<0 else "-",
                            label=f"{NAMES[case]} {'−' if sign<0 else '+'}")
            ax.axhline(.5,color=".6",lw=.7)
            ax.set(ylim=(0,1.02),xticks=(2,5,10),title=f"{axis} · {count:,}")
            if j==0:
                ax.set_ylabel("AUROC")
            if i==2:
                ax.set_xlabel("Magnitude (mm)" if family=="translation" else "Magnitude (°)")
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=8)
    fig.suptitle(f"{family.capitalize()} · original · Poisson LRT")
    return fig


def count_curves(perf):
    fig, axes=plt.subplots(2,2,figsize=(9.5,7),layout="constrained",sharex=True,sharey=True)
    colors_=plt.get_cmap("tab10").colors
    for i,case in enumerate(CASES):
        for j,family in enumerate(("translation","rotation")):
            ax=axes[i,j]
            for (metric,label),color in zip(LABELS.items(),colors_):
                means=[median(r["auroc"] for r in perf if (r["phantom"],r["family"],r["representation"],r["metric"],r["count"])
                              ==(case,family,"original",metric,n)) for n in COUNTS]
                ax.plot(COUNTS,means,color=color,marker="o",ms=3,label=label)
            ax.axhline(.5,color=".6",lw=.7)
            ax.set(title=f"{NAMES[case]} · {family}", xscale="log", ylim=(0,1.02))
            if i==1: ax.set_xlabel("Expected reference count")
            if j==0: ax.set_ylabel("Median signed-pose AUROC")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=8)
    return fig


def phantom_comparison(perf):
    fig, axes=plt.subplots(2,2,figsize=(7.5,7),layout="constrained",sharex=True,sharey=True)
    lookup={(r["phantom"],r["count"],r["pose"]):r for r in perf if r["representation"]=="original" and r["metric"]==POISSON_LRT}
    for ax,count in zip(axes.flat,COUNTS,strict=True):
        for family,style,c in (("translation","o","#386f93"),("rotation","^","#ae4f34")):
            paired=[(r["auroc"],lookup[("brainweb",count,r["pose"])]["auroc"]) for r in lookup.values()
                    if r["phantom"]=="shepp_logan" and r["count"]==count and r["family"]==family]
            ax.scatter(*np.array(paired).T,s=19,marker=style,alpha=.72,label=family,color=c)
        ax.axline((0,0),(1,1),color=".6",lw=.8)
        ax.set(title=f"{count:,}",xlim=(0,1.03),ylim=(0,1.03),xlabel="Shepp–Logan AUROC",ylabel="BrainWeb 04 AUROC")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Matched signed conditions · original · Poisson LRT")
    return fig


def paired_pooling_effect(perf):
    """Take the median of pooling-minus-original AUROC within matched conditions."""
    lookup={(r["phantom"],r["pose"],r["count"],r["metric"],r["representation"]):r["auroc"] for r in perf}
    return np.array([[median(v-lookup[(*key[:4],"original")] for key,v in lookup.items() if key[2:]==(n,m,"pooling"))
                      for n in COUNTS] for m in LABELS])


def draw_pooling_effect(ax, effect, limit, title):
    art = ax.imshow(effect, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(xticks=range(len(COUNTS)), xticklabels=[f"{n:,}" for n in COUNTS],
           yticks=range(len(LABELS)), yticklabels=list(LABELS.values()), title=title,
           xlabel="Expected reference count")
    for i, j in np.ndindex(effect.shape):
        value = effect[i, j]
        display = "0.00" if abs(value) < 0.005 else f"{value:+.2f}"
        ax.text(j, i, display, ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.75 * limit else "#222222")
    return art


def pooling_effect_by_motion(perf):
    families = ("translation", "rotation")
    effects = [paired_pooling_effect([row for row in perf if row["family"] == family]) for family in families]
    limit = max(np.max(np.abs(effects)), 0.01)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained", sharey=True)
    for ax, family, effect in zip(axes, families, effects, strict=True):
        art = draw_pooling_effect(ax, effect, limit, family.capitalize())
    fig.colorbar(art, ax=axes, shrink=0.86, label="Paired median AUROC difference")
    fig.suptitle("Paired median AUROC · pooling − original\n"
                 "36 matched phantom–motion conditions per count and motion type", fontsize=13)
    return fig


def pooling(perf, benchmark):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    effect = paired_pooling_effect(perf)
    limit = max(np.max(np.abs(effect)), .01)
    art = draw_pooling_effect(axes[0], effect, limit, "Paired median AUROC · pooling − original")
    fig.colorbar(art, ax=axes[0],shrink=.8)
    for case in CASES:
        for rep,style in (("original","-"),("pooling","--")):
            data=sorted((r for r in benchmark if (r["phantom"],r["representation"])==(case,rep)),
                        key=lambda r:int(r["expected_reference_count"]))
            axes[1].plot([int(r["expected_reference_count"]) for r in data],
                         [1000*float(r["median_seconds_per_pair"]) for r in data],ls=style,marker="o",
                         color=COLORS[case],label=f"{NAMES[case]} · {rep}")
    axes[1].set(xscale="log",yscale="log",xlabel="Expected reference count",ylabel="Median ms/pair",
                title="CUDA replay · one representation")
    axes[1].legend(fontsize=7)
    return fig


def pooling_bars(perf, field, family=None):
    """Compare absolute median scores on matched phantom and motion conditions."""
    if family is not None:
        perf = [row for row in perf if row["family"] == family]
    n_conditions = len(CASES) * (18 if family is not None else 36)
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.6), layout="constrained", sharey=True)
    reps = ("original", "pooling")
    palette = ("#355f7e", "#cf7246")
    width = 0.32
    x = np.arange(len(COUNTS))
    show_auc = field == "auroc"
    label = "AUROC" if show_auc else "Sensitivity"
    for ax, (metric, title) in zip(axes.flat, LABELS.items(), strict=True):
        for i, (rep, color) in enumerate(zip(reps, palette, strict=True)):
            heights = []
            for count in COUNTS:
                matching = [row for row in perf
                            if (row["metric"], row["count"], row["representation"]) == (metric, count, rep)]
                assert len(matching) == n_conditions
                heights.append(median(row[field] for row in matching))
            bars = ax.bar(x + (i - 0.5) * 0.44, heights, width, color=color, label=rep)
            labels = [f"{height:.3f}" if show_auc else f"{height:.1%}" for height in heights]
            ax.bar_label(bars, labels=labels, padding=2, fontsize=7, color="#283b47")
        if show_auc:
            ax.axhline(0.5, color="#71808a", linewidth=0.8, linestyle="--", zorder=0)
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(title=title, xticks=x, xticklabels=("30k", "300k", "1.5M", "9M"),
               ylim=(0, 1.13), yticks=np.linspace(0, 1, 6))
        ax.grid(axis="y", color="#e4e9ed", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(label)
    for ax in axes[1]:
        ax.set_xlabel("Expected counts per window")
    handles, legends = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="outside lower center", ncol=2, frameon=False)
    context = "Dashed line: AUROC 0.5" if show_auc else "Threshold: stationary calibration 95th percentile"
    motion_label = f"{family.capitalize()} · " if family is not None else ""
    fig.suptitle(f"{motion_label}{label} by method · original vs 4×4 pooling\n"
                 f"Median across {n_conditions} matched phantom–motion conditions per count · {context}", fontsize=13)
    return fig


def displacement_plot(perf, motion):
    rms={(r["phantom"],r["pose"]):float(r["rms_mm"]) for r in motion}
    fig,axes=plt.subplots(1,2,figsize=(8.7,4.3),layout="constrained",sharey=True)
    for ax,case in zip(axes,CASES,strict=True):
        for family,marker,color in (("translation","o","#386f93"),("rotation","^","#ae4f34")):
            values=[(rms[case,r["pose"]],r["auroc"]) for r in perf if
                    (r["phantom"],r["family"],r["representation"],r["metric"],r["count"])==(case,family,"original",POISSON_LRT,300_000)]
            ax.scatter(*np.array(values).T,marker=marker,color=color,alpha=.72,label=family)
        ax.axhline(.5,color=".6",lw=.8)
        ax.set(title=NAMES[case],xlabel="RMS activity-support displacement (mm)",ylim=(0,1.04))
    axes[0].set_ylabel("AUROC")
    axes[0].legend(fontsize=8)
    fig.suptitle("300k expected counts · original · Poisson LRT")
    return fig


def render(root, env, perf, data, names):
    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    calls = (lambda: image_examples(root,env), lambda: projection_examples(root,env),
             lambda: poisson_examples(root,env), lambda: distributions(perf,data["motion_scores.csv"]),
             lambda: signed_curves(perf,"translation"), lambda: signed_curves(perf,"rotation"),
             lambda: count_curves(perf),lambda: phantom_comparison(perf),
             lambda: pooling(perf,data["representation_benchmark.csv"]),
             lambda: displacement_plot(perf,data["motion_displacement.csv"]))
    for i,((name,_),create) in enumerate(zip(names,calls,strict=True),1):
        fig=create()
        fig.savefig(destination / f"{i:02d}_{name}.png",dpi=180)
        plt.close(fig)
