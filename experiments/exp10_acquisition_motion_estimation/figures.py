"""Generate Experiment 10 plots from a completed output folder."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation_environment.common import read_json


def read_rows(directory, name, phantom, trajectory):
    with (directory/f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["phantom"]==phantom and row["trajectory"]==trajectory]


def save(fig, target, name):
    fig.tight_layout()
    fig.savefig(target/f"{name}.png", dpi=160)
    plt.close(fig)


def estimates(directory, phantom, trajectory, excerpt):
    rows = [row for name in ("motion_estimation","temporal_tracking")
            for row in read_rows(directory, name, phantom, trajectory)]
    if excerpt:
        rows.extend(read_rows(excerpt,"temporal_tracking",phantom,trajectory))
    return rows


def plot_case(directory, folder, excerpt=None):
    phantom, trajectory = folder.parent.name, folder.name
    target = directory/"figures"/phantom/trajectory
    target.mkdir(parents=True, exist_ok=True)
    title = f"{phantom} · {trajectory}"
    if read_json(directory/"config.json")["duration_s"] != 60:
        title += " · reduced-geometry smoke"
    with np.load(folder/"diagnostics.npz") as data:
        fig, axes = plt.subplots(2,1,sharex=True,figsize=(8,5))
        for j, axis in enumerate(axes):
            axis.plot(data["time"],data["truth"][:,j*3:j*3+3])
            for time in data["boundaries"]:
                axis.axvline(time,color="black",linestyle=":",linewidth=.8)
        axes[0].set(title=title+" · detected boundaries", ylabel="Translation (mm)")
        axes[1].set(xlabel="Acquisition time (s)",ylabel="Rotation (deg)")
        axes[0].legend(["X","Y","Z"],fontsize=8)
        save(fig,target,"01_trajectory_boundaries")
        fig, axes = plt.subplots(3,1,sharex=True,figsize=(8,7))
        axes[0].plot(data["detection_time"],data["cod"])
        axes[0].legend(["X","Y","Z"],fontsize=8)
        axes[0].set(title=title,ylabel="LOR midpoint COD (mm)")
        for key in ("cod_cov","regional","extended","grouped"):
            delta = np.linalg.norm(np.diff(data[key],axis=0),axis=1)
            scale = np.median(delta)
            axes[1].plot(data["detection_time"][1:],delta/max(scale,1e-12),label=key)
        axes[1].set(ylabel="Adjacent change / median")
        axes[1].legend(ncol=2,fontsize=8)
        axes[2].plot(data["detection_time"],data["detection_score"])
        axes[2].set(xlabel="Window start (s)",ylabel="Selected change score")
        save(fig,target,"02_detection_features")
    frames = read_rows(directory,"adaptive_frames",phantom,trajectory)
    fig, axes = plt.subplots(2,1,sharex=True,figsize=(8,5))
    for ax, key, label in zip(axes,("duration_s","counts"),("Duration (s)","Counts"),strict=True):
        ax.bar([float(r["start_s"]) for r in frames],[float(r[key]) for r in frames],
               width=[float(r["duration_s"]) for r in frames],align="edge",edgecolor="white")
        ax.set(ylabel=label)
    axes[0].set_title(title)
    axes[1].set_xlabel("Frame start (s)")
    save(fig,target,"03_adaptive_frames")
    if not (folder/"reference_images.npz").exists():
        return
    with np.load(folder/"reference_images.npz") as images:
        fig, axes = plt.subplots(2,4,figsize=(10,5))
        for axis, label in zip(axes.ravel(),("R0","R1","R2","R3","R4","R5","R6","R7"),strict=True):
            if label in images:
                image = images[label].T
                axis.imshow(image,origin="lower",cmap="gray",vmin=0,vmax=np.quantile(image,.995))
            axis.set_title(label)
            axis.set_axis_off()
        fig.suptitle(title+" · mid-axial slices")
        save(fig,target,"04_reference_images")
    rows = estimates(directory,phantom,trajectory,excerpt)
    finite = [r for r in rows if r["finite"]=="True"]
    groups = {}
    for row in finite:
        if row["workflow"]=="A" or row["workflow"]=="B" and float(row.get("nominal_width_s") or "nan")==1.0:
            if row["workflow"]=="B" and row.get("excerpt") not in ("first_observed_change","causal_full_1s"):
                continue
            suffix = " · full 1 s" if row.get("excerpt")=="causal_full_1s" else f" · {row['reference']} · 1 s"
            name = row["method"] + (suffix if row["workflow"]=="B" else "")
            groups.setdefault(name,[]).append(row)
    fig, axes = plt.subplots(2,1,sharex=True,figsize=(9,6))
    selected = groups.get("tiled_fused_interpolated") or groups.get("osem_registration") or next(iter(groups.values()),[])
    times = [(float(r["start_s"])+float(r["stop_s"]))/2 for r in selected]
    for j, ax in enumerate(axes):
        for i, axis in enumerate("XYZ"):
            key = j*3+i
            ax.plot(times,[float(r[f"gt{key}"]) for r in selected],linestyle=":",color=f"C{i}",label=f"{axis} GT")
            ax.plot(times,[float(r[f"est{key}"]) for r in selected],marker="o",color=f"C{i}",label=f"{axis} estimated")
    if selected:
        axes[0].legend(ncol=3,fontsize=8)
    else:
        axes[0].text(.5,.5,"No finite estimated trajectory",transform=axes[0].transAxes,ha="center")
    axes[0].set(title=title+" · relative rigid motion",ylabel="Translation (mm)")
    axes[1].set(xlabel="Frame midpoint (s)",ylabel="Euler angle (deg)")
    save(fig,target,"05_relative_trajectory")
    fig, ax = plt.subplots(figsize=(9,4))
    for name, group in groups.items():
        ax.scatter([(float(r["start_s"])+float(r["stop_s"]))/2 for r in group],
                   [float(r["tre_mm"]) for r in group],s=12,label=name)
    ax.axhline(1,color="black",linewidth=.8,linestyle=":")
    if groups:
        ax.legend(ncol=3,fontsize=7)
    ax.set(title=title,xlabel="Frame midpoint (s)",ylabel="RMS TRE (mm)")
    save(fig,target,"06_frame_tre")
    fig, ax = plt.subplots(figsize=(8,4))
    for label in sorted({r["reference"] for r in finite}):
        group = [r for r in finite if r["reference"]==label and r["method"]=="exact_sparse"]
        if group:
            ax.scatter([float(r["reference_mismatch"]) for r in group],
                       [float(r["tre_mm"]) for r in group],label=label,alpha=.6)
    if ax.collections:
        ax.legend(fontsize=8,ncol=4)
    ax.set(title=title,xlabel="Normalized reference L2 mismatch",ylabel="RMS TRE (mm)")
    save(fig,target,"07_reference_quality_tre")
    runtime = read_rows(directory,"total_runtime",phantom,trajectory)
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),sharey=True)
    aliases = {"exact_sparse":"Exact sparse", "osem_registration":"OSEM + registration",
               "local_fisher":"Local Fisher", "tiled_fused_interpolated":"Tiled fused",
               "tiled_fused_few_step":"Tiled few-step"}
    groups = ([r for r in runtime if r["workflow"]=="A"],
              [r for r in runtime if r["workflow"]=="B" and float(r["nominal_width_s"])==1])
    for ax, group, subtitle in zip(axes,groups,("Adaptive · selected reference","Fixed 1 s · causal R2 prefix"),strict=True):
        labels = [f"{aliases.get(r['method'],r['method'])}\n{r['frames']} frames" for r in group]
        positions = np.arange(len(labels))
        base = np.zeros(len(labels))
        for keys, label in [(("reference_reconstruction_s","registration_setup_s"),"Reference and registration setup"),
                            (("feature_setup_s","table_setup_s"),"Feature and projection table setup")]:
            components = np.asarray([sum(float(r[k]) for k in keys) for r in group])
            ax.bar(positions,components,bottom=base,label=label)
            base += components
        other = np.asarray([float(r["actual_subset_total_s"]) for r in group])-base
        ax.bar(positions,other,bottom=base,label="Frame processing and detection")
        ax.set_xticks(positions,labels,rotation=18,ha="right",fontsize=8)
        ax.set_title(subtitle)
    axes[0].set_ylabel("Seconds")
    axes[1].legend(fontsize=8)
    fig.suptitle(title+" · measured subsets")
    save(fig,target,"08_total_runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--excerpt", type=Path)
    args = parser.parse_args()
    for diagnostics in sorted(args.output.glob("acquisitions/*/*/diagnostics.npz")):
        plot_case(args.output, diagnostics.parent, args.excerpt)


if __name__=="__main__":
    main()
