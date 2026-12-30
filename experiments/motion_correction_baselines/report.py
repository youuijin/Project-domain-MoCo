"""Summarize baseline quality and timing, and render matched image panels."""
import csv
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib

HERE=Path(__file__).resolve().parent
METHODS=("baseline_0","baseline_1","baseline_2_park_based")
TRAJECTORIES=Path(__file__).resolve().parents[2]/"simulation_environment/motion/natural/config.json"


def main():
    with (HERE/"metrics.csv").open() as f:
        rows=list(csv.DictReader(f))
    extra=HERE/"iteration_check.csv"
    if extra.exists():
        with extra.open() as f:
            rows.extend(csv.DictReader(f))
    figure=HERE/"figures"
    figure.mkdir(exist_ok=True)
    trajectories=json.loads(TRAJECTORIES.read_text())["scenarios"]
    for p in sorted(HERE.glob("*_images.npz")):
        with np.load(p) as d:
            truth=d["truth"]
            support=truth>0
            scale=np.quantile(truth[support],.997)
            fig,axes=plt.subplots(3,5,figsize=(12.2,7.8),layout="constrained")
            alternative=HERE/(p.stem.replace("_images","")+"_baseline_1_10iter.nii.gz")
            first_label="B1 · First-frame sum (10 iter.)" if alternative.exists() else "B1 · First-frame sum (5 iter.)"
            for j,(key,title) in enumerate(zip(("truth","stationary",*METHODS),
                     ("Activity truth","Stationary MLEM","B0 · No correction",first_label,"B2 · Park-based EM"))):
                a=nib.load(alternative).get_fdata(dtype=np.float32) if key=="baseline_1" and alternative.exists() else d[key]
                normalizer=np.dot(a[support],truth[support])/max(np.dot(a[support],a[support]),1e-20)
                for i,axis in enumerate((2,1,0)):
                    section=np.take(a*normalizer,a.shape[axis]//2,axis=axis).T
                    axes[i,j].imshow(section,cmap="magma",origin="lower",vmin=0,vmax=scale)
                    axes[i,j].set(xticks=[],yticks=[])
                    if i==0:
                        axes[i,j].set_title(title)
                    if j==0:
                        axes[i,j].set_ylabel(("Axial","Coronal","Sagittal")[i])
            fig.suptitle(p.stem.replace("_images","").replace("_"," "))
            fig.savefig(figure/(p.stem+".png"),dpi=130)
            plt.close(fig)
        motion_file=HERE/p.name.replace("_images.npz","_motion.json")
        if motion_file.exists():
            motion=json.loads(motion_file.read_text())
            values=np.array(motion["cod"])
            smooth=np.array(motion["filtered"])
            scenario=p.stem.split("_")[-2]
            keyframes=trajectories[scenario]["keyframes"]
            transitions=[(a["time_s"],b["time_s"]) for a,b in zip(keyframes[:-1],keyframes[1:])
                         if any(a[k]!=b[k] for k in ("translation_mm","rotation_deg"))]
            fig,axes=plt.subplots(3,1,figsize=(9,5),sharex=True,layout="constrained")
            for j,ax in enumerate(axes):
                time=np.arange(len(values))+.5
                ax.plot(time,values[:,j],".-",color=".7",lw=.7,label="Raw COD")
                ax.plot(time,smooth[:,j],color="#136f85",label="Filtered COD")
                for index,(start,stop) in enumerate(transitions):
                    ax.axvspan(start,stop,color="#e5be61",alpha=.23,label="Simulated motion" if index==0 else None)
                for a,b in motion["intervals"]:
                    if a:
                        ax.axvline(a,color="#a34630",lw=.7)
                ax.set_ylabel("XYZ"[j]+" (mm)")
            axes[0].legend()
            axes[-1].set_xlabel("Acquisition time (s)")
            fig.savefig(figure/(p.name.replace("_images.npz","_segmentation.png")),dpi=135)
            plt.close(fig)
    text=["# Motion-correction baselines","",
          "Matched Vision 600 non-TOF pilot. The acquisition is 60 seconds at a nominal 300,000 true coincidences per second. "
          "Existing Sudden, Gradual and Complex trajectories are integrated within each one-second window using the archived "
          "motion engine and midpoint intervals of at most 0.25 seconds. Each baseline receives the same sampled events. "
          "No attenuation, scatter, random coincidence background or CT registration was added.","",
          "## Definitions","",
          "- **B0** merges all observations and runs 10 MLEM iterations on the standard 2 mm grid.",
          "- **B1** reconstructs six consecutive 10-second frames at 2 mm. It estimates a rigid transform to the first frame by "
          "GPU multiscale NCC registration, resamples each floating image once, and sums integrated activities. The primary "
          "comparison uses 10 MLEM iterations per frame to match B0. The first pilot used five per frame and is listed separately.",
          "- **B2** is a Park-based implementation. It computes a one-second, count-weighted LOR-midpoint COD in three dimensions "
          "and smooths it with a bilateral filter. An adjacent-only Ward-style merge yields variable-length intervals. The registration "
          "images use five MLEM iterations at approximately 4 mm. A chronological Summing Tree aligns each floating node by iterative "
          "3D resampling and mutual information of two orthogonal summed projections. It propagates composed transforms from the "
          "first interval. The final 10-iteration 2 mm MLEM uses each interval’s estimated transform in the forward model and the "
          "transpose trilinear warp in the backprojection and sensitivity. The tree sum serves as a registration target.",
          "",
          "## What the attachment specifies","",
          "Park et al. (2024), pp. 3–4 and Fig. 1, describe the one-second 3D distribution center, adaptive bilateral smoothing, "
          "Merging Adjacent Clustering, non-attenuation-corrected interval reconstructions, projection mutual information, Summing "
          "Tree Structure and correction within iterative reconstruction. Their clinical acquisition uses TOF and a different reconstruction schedule.","",
          "The paper does not specify enough detail to reproduce the Siemens prototype. It does not give the exact list-mode "
          "COD localization rule, bilateral kernel and adaptation rules, adjacent merge distance and stopping thresholds, minimum "
          "segment duration, production tree ordering and weighting, MI histogram/mask and optimizer schedule, or the implementation "
          "of motion-aware sensitivity and correction effects. The text describes two projections and Fig. 1A depicts three orthogonal views. "
          "This implementation uses two (axial and sagittal). The chosen 2 s temporal scale and 3 noise-unit range, robust MAD noise scale, "
          "adjacent Ward cost, χ²(3) 0.999 threshold, 3 s minimum segment, chronological fan-in three, 32 MI bins and bounded "
          "Powell optimizer (220 evaluations per registration) are pilot implementation choices. "
          "LOR midpoints are a geometric proxy for event location. The original clustering and tree references are the conference works "
          "cited as [13] and [14] in the attachment.","",
          "## Results","",
          "Image comparisons use the common first-second midpoint pose as the evaluation frame. The first ten-second reconstruction "
          "in B1 and the first cluster in B2 can average motion, especially under the Gradual trajectory. NRMSE is calculated within "
          "the known phantom support after a single fitted activity scale. The stationary reference is an independent equal-duration "
          "no-motion MLEM. Runtime excludes the shared acquisition simulation, image-quality metrics and file I/O. The first 4 mm frame "
          "reconstruction includes sensitivity preparation; later cases reuse it. The CSV records segmentation, aggregation, frame "
          "reconstruction, registration/merging, final reconstruction and operator setup separately. In the segmentation figures, "
          "shading shows simulated transition intervals for evaluation only and red lines show estimated cluster boundaries. "
          "A cluster can span more than one motion transition, as BrainWeb Complex does from 10 to 38 seconds.","",
          "| Phantom | Trajectory | Method | Frames | Relative NRMSE to truth | NCC to truth | Relative NRMSE to stationary | Runtime s |",
          "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"| {r['phantom']} | {r['scenario']} | {r['method']} | {r['frames']} | {float(r['nrmse_truth']):.3f} | "
                    f"{float(r['ncc_truth']):.3f} | {float(r['nrmse_stationary']):.3f} | {float(r['total_s']):.2f} |")
    primary=("baseline_0","baseline_1_10iter","baseline_2_park_based")
    if all(any(r["method"]==method for r in rows) for method in primary):
        text+=["","| Primary method | Cases | Median NRMSE to truth | Median NRMSE to stationary | Median runtime s |",
               "|---|---:|---:|---:|---:|"]
        for method in primary:
            selected=[r for r in rows if r["method"]==method]
            error=np.median([float(r["nrmse_truth"]) for r in selected])
            stationary=np.median([float(r["nrmse_stationary"]) for r in selected])
            latency=np.median([float(r["total_s"]) for r in selected])
            text.append(f"| {method} | {len(selected)} | {error:.3f} | {stationary:.3f} | {latency:.2f} |")
        cases=list(dict.fromkeys((r["phantom"],r["scenario"]) for r in rows))
        fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
        for i,(method,label) in enumerate(zip(primary,("B0","B1 · 10 iter.","B2 · Park-based"))):
            lookup={(r["phantom"],r["scenario"]):r for r in rows if r["method"]==method}
            for ax,key,title in zip(axes,("nrmse_truth","total_s"),("Relative NRMSE to activity truth","Processing time (s)")):
                ax.bar(np.arange(len(cases))+(i-1)*.24,
                       [float(lookup[c][key]) if c in lookup else np.nan for c in cases],.23,label=label)
                labels={"brainweb":"BrainWeb","shepp_logan":"Shepp–Logan"}
                ax.set(xticks=range(len(cases)),xticklabels=[labels.get(p,p)+"\n"+s for p,s in cases],ylabel=title)
        axes[-1].legend()
        fig.savefig(figure/"quality_runtime.png",dpi=150)
        plt.close(fig)
    text+=["","Run the baseline module for each phantom from the project root in the existing PET CUDA environment. "
           "The main module produces both B1 iteration settings. The iteration_check module can replay B1 with ten iterations "
           "on observations from an earlier run.","","    python -m experiments.motion_correction_baselines.run brainweb",
           "    python -m experiments.motion_correction_baselines.run shepp_logan",
           "    python -m experiments.motion_correction_baselines.report",
           "", "## Files","", "- [Configuration](config.json)","- [Metrics and runtime breakdown](metrics.csv)"]
    if extra.exists():
        text.append("- [B1 matched 10-iteration results and timing](iteration_check.csv)")
    for p in sorted(figure.glob("*.png")):
        text.append(f"- [{p.stem}](figures/{p.name})")
    (HERE/"report.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE)
    HERE=parser.parse_args().output.resolve()
    main()
