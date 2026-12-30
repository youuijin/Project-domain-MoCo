"""Summarize the completed follow-up and generate publication-readable figures."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import rankdata

from simulation_environment.common import CASES, read_json, write_csv
from ..run import HERE as PILOT
from .run import FEATURES, HERE, MC, REP

LRT_SCORES = {
    "deviance":"Original LRT", "normalized_deviance":"Count-normalized LRT",
    "absolute_count_difference":"Total-count difference", "one_minus_jaccard":"1 − occupied Jaccard",
    "conditional_score":"Conditional MC · 27 cells", "conditional_native_deviance":"Conditional full-bin deviance",
}
FEATURE_SCORES = {
    "cod_distance":"COD", "covariance_distance":"Covariance",
    "standardized_distance":"Standardized COD + covariance", "mahalanobis_distance":"Mahalanobis",
}
COLORS = {"shepp_logan":"#326588", "brainweb":"#b8563a"}
LABELS = {"shepp_logan":"Shepp–Logan", "brainweb":"BrainWeb 04"}
MotionKey = ("phantom","target","representation")
FIGURES = (
    "01_lrt_count_approximation.png", "02_lrt_overlap.png", "03_z_shift_total_count.png",
    "04_lrt_auroc.png", "05_signed_cod.png", "06_rotation_covariance.png", "07_feature_auroc.png",
    "08_reference_count_auroc.png", "09_difference_intensity_scales.png",
)


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def cohorts(rows, keys):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        settings = tuple(r[k] for k in keys)
        groups[settings][r["split"],r["pose"]].append(r)
    return groups


def calibrate_features(rows):
    records=[]
    for setting, groups in cohorts((r for r in rows if r["split"]!="noise_free"), MotionKey).items():
        calibration=groups["calibration","static"]
        assert len(calibration)==200
        keys=["delta_"+k for k in FEATURES]

        def as_feature(group):
            z=np.array([[float(r[k]) for k in keys] for r in group])
            # sqrt(2) accounts for the symmetric matrix's off-diagonal terms.
            z[:,[4,5,7]]*=np.sqrt(2)
            return z

        fit=as_feature(calibration[:100])
        scale=np.maximum(fit.std(axis=0,ddof=1),1e-8)
        standardized=fit/scale
        mean=standardized.mean(axis=0)
        cov=np.cov(standardized,rowvar=False)
        ridge=.05
        regularized=(1-ridge)*cov+ridge*np.eye(len(scale))
        inv=np.linalg.inv(regularized)
        rec=dict(zip(MotionKey,setting,strict=True))
        records.append({**rec,"fit_pairs":100,"cutoff_pairs":100,
                        "regularization":"5% shrinkage to identity after feature scaling",
                        "shrinkage":ridge,"minimum_scale":1e-8,
                        "condition_number_raw":float(np.linalg.cond(cov)),
                        "condition_number_regularized":float(np.linalg.cond(regularized)),
                        **dict(zip(("scale_"+k for k in FEATURES),scale,strict=True))})
        for (split,_),group in groups.items():
            normalized=as_feature(group)/scale
            centered=normalized-mean
            d=np.linalg.norm(normalized,axis=1)
            m=np.sqrt(np.einsum("bi,ij,bj->b",centered,inv,centered))
            for i,(r,value,maha) in enumerate(zip(group,d,m,strict=True)):
                r["standardized_distance"]=float(value)
                r["mahalanobis_distance"]=float(maha)
                r["calibration_role"]="fit" if split=="calibration" and i<100 else (
                    "cutoff" if split=="calibration" else "")
    for r in rows:
        if r["split"]=="noise_free":
            r.update(standardized_distance="",mahalanobis_distance="",calibration_role="")
    return records


def compare(null, static, motion):
    ordered=np.asarray(null)
    cutoff=np.quantile(ordered,.95,method="higher") if np.isinf(ordered).any() else np.quantile(ordered,.95)
    stacked=np.r_[static,motion]
    ranks=rankdata(stacked)[len(static):]
    auc=(ranks.sum()-len(motion)*(len(motion)+1)/2)/(len(static)*len(motion))
    return float(cutoff), auc, np.mean(np.array(motion)>cutoff), np.mean(np.array(static)>cutoff)


def performance(rows, section, keys, scores):
    output=[]
    for setting,groups in cohorts(rows,keys).items():
        calibration=groups["calibration","static"]
        if section=="features":
            calibration=[r for r in calibration if r["calibration_role"]=="cutoff"]
        static=groups["static_test","static"]
        assert {r["seed"] for r in static}.isdisjoint(r["seed"] for r in calibration)
        for (split,pose),motion in groups.items():
            if split!="motion":
                continue
            assert {r["seed"] for r in motion}.isdisjoint(r["seed"] for r in static+calibration)
            for metric in scores:
                prepared=[np.array([float(r[metric]) for r in block]) for block in (calibration,static,motion)]
                assert all(len(block) for block in prepared)
                cutoff,auc,tpr,fpr=compare(*prepared)
                entry=motion[0]
                output.append({"section":section,**dict(zip(keys,setting,strict=True)),
                               "family":entry["family"],"axis":entry["axis"],"amplitude":entry["amplitude"],
                               "pose":pose,"metric":metric,"calibration_pairs":len(calibration),
                               "static_test_pairs":len(static),"motion_pairs":len(motion),"threshold":cutoff,
                               "auroc":auc,"sensitivity":tpr,"test_fpr":fpr,
                               "known_reference_infinite_motion_scores":(
                                   int(np.isposinf(prepared[2]).sum()) if section=="reference" else "")})
    return output


def linearity(features):
    rows=[]
    for case in CASES:
        for rep in REP:
            f=[r for r in features if (r["phantom"],r["representation"],r["family"])==(case,rep,"translation")]
            for axis in "XYZ":
                subset=[r for r in f if r["axis"]==axis]
                x=np.array([float(r["amplitude"]) for r in subset])
                assert len(subset)==6
                for component in "xyz":
                    y=np.array([float(r[f"delta_{component}"]) for r in subset])
                    slope,intercept=np.polyfit(x,y,1)
                    residual=y-(slope*x+intercept)
                    rows.append({"phantom":case,"representation":rep,"translation_axis":axis,"cod_component":component,
                                 "slope_mm_per_mm":slope,"intercept_mm":intercept,
                                 "r_squared":1-(residual@residual)/np.sum((y-y.mean())**2),
                                 "max_abs_residual_mm":np.max(np.abs(residual))})
    return rows


def rotation_summary(features):
    out=[]
    for case in CASES:
        for rep in REP:
            data=[r for r in features if (r["phantom"],r["representation"],r["family"])==(case,rep,"rotation")]
            for gap in (False,True):
                block=[r for r in data if (r["eigenvectors_flagged"]=="True")==gap]
                for size in (2,5,10):
                    subset=[r for r in block if abs(int(r["amplitude"]))==size]
                    if subset:
                        e=[float(r["axis_residual_to_gt_deg_1"]) for r in subset]
                        out.append({"phantom":case,"representation":rep,"absolute_rotation_deg":size,
                                    "eigengap_flagged":gap,"poses":len(subset),
                                    "median_first_vector_residual_deg":median(e),
                                    "median_first_vector_change_deg":median(float(r["axis_change_deg_1"]) for r in subset)})
    return out


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/name,dpi=175)
    plt.close(fig)


def sparse_plots(root, lrt, projection):
    folder=root/"figures"
    chosen=[r for r in lrt if r["representation"]=="original" and
            (r["split"]=="static_test" or r["pose"]=="translation_Z_+10")]
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    fig2,axx=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for i,case in enumerate(CASES):
        for pose,color,label in (("static","#406782","Independent H0"),("translation_Z_+10","#be5b38","Z +10 mm")):
            for count in (30_000,300_000,1_500_000,9_000_000):
                group=[r for r in chosen if (r["phantom"],r["pose"],int(r["target"]))==(case,pose,count)]
                x=np.array([float(r["count_approximation"]) for r in group])
                y=np.array([float(r["deviance"]) for r in group])
                jac=[float(r["jaccard"]) for r in group]
                legend=label if count==30_000 else None
                axes[i].scatter(x,y,s=8,alpha=.4,color=color,label=legend)
                axx[i].scatter(jac,y/x,s=9,alpha=.42,color=color,label=legend)
        axes[i].plot([4e4,3e7],[4e4,3e7],ls="--",lw=1,color=".4",label="Equality")
        axes[i].set(title=LABELS[case], xlabel="2 log(2) × total counts",ylabel="Observed deviance",xscale="log",yscale="log")
        axx[i].set(title=LABELS[case],xlabel="Occupied-bin Jaccard",ylabel="Deviance / count approximation")
        for ax in (axes[i],axx[i]): ax.legend(fontsize=8)
    fig.suptitle("Sparse Poisson LRT · original sinogram")
    fig2.suptitle("Overlap lowers deviance relative to the count bound")
    save(fig,folder,FIGURES[0]); save(fig2,folder,FIGURES[1])
    fig,ax=plt.subplots(figsize=(6.8,4.5),layout="constrained")
    for case in CASES:
        rows=sorted((r for r in projection if (r["phantom"],r["family"],r["axis"])==(case,"translation","Z")),
                    key=lambda r:float(r["amplitude"]))
        ax.plot([float(r["amplitude"]) for r in rows],[100*float(r["expected_relative_total_change"]) for r in rows],
                "o-",color=COLORS[case],label=LABELS[case])
    ax.axhline(0,ls="--",lw=0.8,color=".5")
    ax.set(xlabel="Signed Z translation (mm)",ylabel="Expected total count change (%)",title="Reference-scaled motion projection totals")
    ax.legend()
    save(fig,folder,FIGURES[2])


def method_plot(root, perf, section, names, figure):
    fig,axes=plt.subplots(2,2,figsize=(9.8,6.7),sharex=True,sharey=True,layout="constrained")
    for i,rep in enumerate(REP):
        for j,family in enumerate(("translation","rotation")):
            ax=axes[i,j]
            counts=(30_000,300_000,1_500_000,9_000_000)
            for key,label in names.items():
                values=[median(r["auroc"] for r in perf if (r["section"],r["metric"],r["representation"],r["family"],r["target"])
                               ==(section,key,rep,family,str(c))) for c in counts]
                ax.plot(counts,values,marker="o",label=label)
            ax.axhline(.5,ls="--",lw=.8,color=".55")
            ax.set(title=f"{rep} · {family}",xscale="log",ylim=(0,1.04),ylabel="Median matched-pose AUROC")
            if i: ax.set_xlabel("Expected counts per frame")
    axes[0,0].legend(fontsize=7)
    save(fig,root/"figures",figure)


def noise_free_plots(root, features):
    fig,axes=plt.subplots(2,3,figsize=(11,6.5),sharex=True,layout="constrained")
    for i,case in enumerate(CASES):
        for j,axis in enumerate("XYZ"):
            ax=axes[i,j]
            rows=sorted((r for r in features if (r["phantom"],r["representation"],r["family"],r["axis"])
                         ==(case,"original","translation",axis)),key=lambda r:float(r["amplitude"]))
            for c in "xyz":
                ax.plot([float(r["amplitude"]) for r in rows],[float(r[f"delta_{c}"]) for r in rows],"o-",label=f"ΔCOD {c}")
            ax.axhline(0,ls="--",lw=.7,color=".6")
            ax.set(title=f"{LABELS[case]} · {axis} translation",ylabel="ΔCOD (mm)")
            if i: ax.set_xlabel("Ground-truth translation (mm)")
    axes[0,0].legend(fontsize=8)
    save(fig,root/"figures",FIGURES[4])
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    for i,case in enumerate(CASES):
        rows=[r for r in features if (r["phantom"],r["representation"],r["family"])==(case,"original","rotation")]
        for axis,color in zip("XYZ",("#2b6487","#2f916b","#a35983"),strict=True):
            subset=sorted((r for r in rows if r["axis"]==axis),key=lambda r:float(r["amplitude"]))
            x=[float(r["amplitude"]) for r in subset]
            axes[i,0].plot(x,[float(r["covariance_distance"]) for r in subset],"o-",label=axis,color=color)
            axes[i,1].plot(x,[float(r["axis_residual_to_gt_deg_1"]) for r in subset],"o-",label=axis,color=color)
            flagged=[r for r in subset if r["eigenvectors_flagged"]=="True"]
            axes[i,1].scatter([float(r["amplitude"]) for r in flagged],
                              [float(r["axis_residual_to_gt_deg_1"]) for r in flagged],
                              marker="x",s=55,color="#1b1b1b",zorder=4)
        axes[i,0].set(title=LABELS[case],ylabel="Covariance distance (mm²)",xlabel="Signed GT angle (°)")
        axes[i,1].set(title="Leading axis residual to rotated baseline",ylabel="Sign-invariant angle (°)",xlabel="Signed GT angle (°)")
    axes[0,0].legend(fontsize=8,title="Rotation axis")
    fig.suptitle("Noise-free covariance · × marks a relative eigengap below 5%")
    save(fig,root/"figures",FIGURES[5])


def reference_plot(root, perf):
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),sharey=True,layout="constrained")
    ratios=("1","5","10","30","known")
    for i,rep in enumerate(REP):
        for j,family in enumerate(("translation","rotation")):
            ax=axes[i,j]
            for count,color in ((30_000,"#3d617e"),(300_000,"#b86434"),(1_500_000,"#40805d")):
                values=[median(r["auroc"] for r in perf if (r["section"],r["representation"],r["family"],r["target"],
                           r["reference_exposure_ratio"])==("reference",rep,family,str(count),ratio)) for ratio in ratios]
                ax.plot(range(4),values[:4],marker="o",label=f"{count:,}",color=color)
                ax.scatter(4,values[-1],marker="D",color=color)
            ax.set(title=f"{rep} · {family}",ylim=(0,1.04),xticks=range(5),
                   xticklabels=("1×","5×","10×","30×","Noise-free"),ylabel="Median matched-pose AUROC")
            ax.axhline(.5,ls="--",lw=.7,color=".55")
            if i==1: ax.set_xlabel("Stationary reference exposure")
    axes[0,0].legend(title="Moving counts",fontsize=8)
    fig.suptitle("Accumulated reference · diamonds use known-reference Poisson deviance")
    save(fig,root/"figures",FIGURES[7])


def difference_plot(root, lrt, shards, pose="translation_Z_+10"):
    import cupy as cp
    from ..diagnostics import diagnostic_plane

    count = 1_500_000
    kernel = cp.RawKernel((PILOT/"pairwise.cu").read_text(), "diagnostic_plane", options=("--std=c++17",))
    panels = []
    for case in CASES:
        cfg = read_json(shards[case]/"run_config.json")
        geometry = cfg["geometry"]
        seconds = count/cfg["environment"]["simulation"]["reference_true_rate_counts_per_s"]
        seed = next(int(r["seed"]) for r in lrt if (r["phantom"],r["pose"],r["target"],r["representation"])
                    ==(case,pose,str(count),"original"))
        with np.load(shards[case]/"static_planes.npz") as reference, np.load(shards[case]/f"{pose}_planes.npz") as moved:
            scale = count/float(reference["total"])
            for j, (rd, label) in enumerate(((0,"Direct"),(8,"Oblique"))):
                index = geometry["example_plane_by_signed_rd"][str(rd)]
                a,b = reference["planes"][j],moved["planes"][j]
                raw = [diagnostic_plane(kernel,p,index,geometry["sinogram_shape"],seed,member,scale)
                       for member,p in enumerate((a,b))]
                expected = (b.astype(np.float64)-a)*scale
                observed = raw[1]-raw[0]
                panels.append((case,label,rd,index,expected,observed,seconds))
    fig,axes=plt.subplots(len(panels),4,figsize=(13,10),layout="constrained")
    titles=("Expected difference","Poisson difference","Expected per second","Poisson per second")
    for row,(case,label,rd,index,expected,observed,seconds) in enumerate(panels):
        images=(expected,observed,expected/seconds,observed/seconds)
        limits=(np.abs(expected).max(),np.abs(observed).max(),
                max(np.abs(images[2]).max(),np.abs(images[3]).max()))
        for col, img in enumerate(images):
            limit=max(limits[min(col,2)],1e-10)
            ax=axes[row,col]
            picture=ax.imshow(img.T,origin="lower",aspect="auto",interpolation="nearest",
                              cmap="RdBu_r",vmin=-limit,vmax=limit)
            colorbar=fig.colorbar(picture,ax=ax,shrink=.84)
            colorbar.set_label("counts/bin" if col<2 else "counts/bin/s",fontsize=8)
            colorbar.ax.tick_params(labelsize=8)
            ax.tick_params(labelsize=8)
            if row==0: ax.set_title(titles[col])
            if row==len(panels)-1: ax.set_xlabel("View index")
            if col==0: ax.set_ylabel(f"{LABELS[case]} · {label}\nRadial bin · Δring {rd}")
    shift = int(pose.rsplit("_", 1)[1])
    fig.suptitle(f"Z {shift:+d} mm at 1.5 million expected static counts per 5 s\n"
                 "Moved − stationary · per-row color limits shared between the right two panels")
    save(fig,root/"figures",FIGURES[8])


def med_auc(perf, section, metric, rep, family, count, ratio=None):
    return median(r["auroc"] for r in perf if
                  (r["section"],r["metric"],r["representation"],r["family"],r["target"])
                  ==(section,metric,rep,family,str(count)) and
                  (ratio is None or r["reference_exposure_ratio"]==str(ratio)))


def report(root, lrt, features, reference, projection, perf, fits, linear, timing):
    lines = [
        "# Experiment 0 follow-up", "",
        "The follow-up uses the existing Vision 600 simulation and the Shepp–Logan and BrainWeb 04 phantoms. "
        "It covers signed ±2, ±5, ±10 mm translations and ±2°, ±5°, ±10° rotations around each axis. "
        "The pilot inputs, seed 20261229, and results were preserved. Original and 4×4 view/radial sum pooling use the same sampled counts. "
        "The endpoint is motion detectability and feature behavior.", "",
        "The nominal stationary rate is 300,000 true coincidences/s. Within each trial, the same exposure-to-rate scale applies to the "
        "stationary and moved phantom. This preserves motion-associated sensitivity changes in the expected moving-frame total. "
        "All reported AUROCs compare one motion pose with its matched independent H0 test set. AUROC summarizes ranking "
        "using the fixed score direction. Detection sensitivity uses the 95th percentile of the matched independent H0 calibration scores "
        "with a strict greater-than rule. Repeated motion conditions share the appropriate H0 cohort.", "",
        "## A. Sparse Poisson LRT", "",
        "For equal exposures and observed totals $N_1,N_2$, the gap below the bound $2\\log(2)(N_1+N_2)$ is "
        "$2\\sum_{i:a_i b_i>0}[a_i\\log(1+b_i/a_i)+b_i\\log(1+a_i/b_i)]$. "
        "This gives equality for disjoint occupied supports. When the overlap loss is small, motions that lower the total can lower "
        "the original deviance as well. The following table shows matched Z shifts on the original sinogram at 1.5M expected counts per window. "
        "Jaccard and bound ratio are medians of the moving-pair replicates. H0 values are shown for comparison.", "",
        "| Phantom | Z shift | Expected count change | Median Jaccard | Median deviance / bound | Original AUROC | Normalized AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in CASES:
        for shift in (0,-2,2,-5,5,-10,10):
            pose=f"translation_Z_{shift:+d}" if shift else "static"
            group=[r for r in lrt if (r["phantom"],r["representation"],r["target"],r["pose"],r["split"])
                   ==(case,"original","1500000",pose,"motion" if shift else "static_test")]
            exp=100*float(group[0]["expected_relative_total_change"])
            jac=median(float(r["jaccard"]) for r in group)
            bound=median(float(r["deviance"])/float(r["count_approximation"]) for r in group)
            scores={r["metric"]:r["auroc"] for r in perf if
                    (r["phantom"],r["section"],r["representation"],r["target"],r["pose"])
                    ==(case,"lrt","original","1500000",pose)}
            aucs=[f"{scores[k]:.3f}" if shift else "—" for k in ("deviance","normalized_deviance")]
            lines.append(f"| {LABELS[case]} | {shift:+d} mm | {exp:+.3f}% | {jac:.5f} | {bound:.5f} | {aucs[0]} | {aucs[1]} |")
    lines += ["", "The weakest fixed-direction original LRT result for each phantom and motion family is shown below. "
              "The change in original deviance and bound compares median H1 with median H0. "
              "A motion can reduce the bound through count loss and increase deviance through reduced overlap. "
              "The two effects can oppose each other.", "",
              "| Phantom | Motion | Expected counts | Expected count change | Δ median bound | Δ median deviance | Original AUROC | Normalized AUROC |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    index = cohorts(lrt, MotionKey)
    eligible = [r for r in perf if r["section"]=="lrt" and r["representation"]=="original"]
    normalized = {(r["phantom"],r["target"],r["pose"]):r["auroc"] for r in eligible
                  if r["metric"]=="normalized_deviance"}
    for case in CASES:
        for family in ("translation","rotation"):
            worst=min((r for r in eligible if (r["phantom"],r["family"],r["metric"])==(case,family,"deviance")),
                      key=lambda r:r["auroc"])
            target,pose=worst["target"],worst["pose"]
            cohorts_for_case=index[case,target,"original"]
            h0,h1=cohorts_for_case["static_test","static"],cohorts_for_case["motion",pose]
            def delta_median(metric):
                return median(float(r[metric]) for r in h1)-median(float(r[metric]) for r in h0)
            units="mm" if family=="translation" else "°"
            lines.append(f"| {LABELS[case]} | {family} {worst['axis']} {int(worst['amplitude']):+d}{units} | "
                         f"{int(target):,} | {100*float(h1[0]['expected_relative_total_change']):+.3f}% | "
                         f"{delta_median('count_approximation'):+,.0f} | {delta_median('deviance'):+,.0f} | "
                         f"{worst['auroc']:.3f} | {normalized[case,target,pose]:.3f} |")
    lines += ["", "Every method uses larger scores as stronger motion evidence. Count-normalized deviance is $D/(N_1+N_2)$. "
              "Total-count variation uses $|N_1-N_2|$, and occupied-bin dissimilarity uses $1-\\mathrm{Jaccard}$. "
              "The full-bin conditional deviance removes the marginal count-imbalance term and uses an empirical H0 threshold. "
              "The conditional Monte Carlo test conditions on both observed frame totals and the combined counts in a fixed 3×3×3 "
              "view/radial/axial partition. A multivariate hypergeometric draw reallocates the counts given those margins, with "
              f"{MC} random reallocations, a plus-one p-value, and $-\\log p$ as the score. "
              "Both representations induce the same 27 groups. Ties at the minimum Monte Carlo p-value can limit AUROC resolution. "
              "Both conditional analyses use simulation or empirical calibration in the sparse regime.", "",
              "A and B reuse the pilot's 30k, 300k, 1.5M, and 9M expected counts and its independent 200 calibration and 200 static-test "
              "pairs per phantom and count, with 20 H1 pairs per pose. The six A methods are compared below. Values are medians across "
              "both phantoms and all signed poses within each motion family at 1.5M.", "",
              "| Metric | Original translation | Original rotation | Pooling translation | Pooling rotation |",
              "|---|---:|---:|---:|---:|"]
    for k,label in LRT_SCORES.items():
        vals = [med_auc(perf,"lrt",k,rep,family,1_500_000) for rep in REP for family in ("translation","rotation")]
        lines.append(f"| {label} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines += ["", "## B. LOR midpoint features", "",
              "Each occupied bin contributes its count to a 3D LOR midpoint. In pooling the representative midpoint is the "
              "4×4 block coordinate and the axial plane stays fixed. The weighted population covariance records six independent components. "
              "The Frobenius norm includes symmetric off-diagonals twice. The standardized score divides the combined nine-dimensional "
              "signed difference by independent H0 standard deviations, then takes its Euclidean norm. Mahalanobis centers with the H0 mean "
              "and uses the inverse of the H0 feature covariance after standardizing. The first 100 independent H0 calibration pairs fit "
              "center, scale, and covariance. The other 100 set the cutoff. Standard deviations have a floor of $10^{-8}$ in their "
              "respective units and the standardized covariance has 5% shrinkage toward the identity.", "",
              f"Across {len(fits)} fits, the maximum matrix condition number changed from "
              f"{max(x['condition_number_raw'] for x in fits):.2g} to "
              f"{max(x['condition_number_regularized'] for x in fits):.2g}.", "",
              "| Moving counts | Representation | Motion | COD | Covariance | Standardized combination | Mahalanobis |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for count in (30_000,300_000,1_500_000,9_000_000):
        for rep in REP:
            for family in ("translation","rotation"):
                vals=[med_auc(perf,"features",k,rep,family,count) for k in FEATURE_SCORES]
                lines.append(f"| {count:,} | {rep} | {family} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines += ["", "For each phantom and representation, regress each signed ΔCOD component separately against "
              "the six signed GT shifts along each axis. The table shows slopes on the original sinogram. The companion CSV includes "
              "every cross-axis slope, intercept, $R^2$, and maximum absolute residual, including pooling.", "",
              "| Phantom | GT shift axis | ΔCOD_x slope | ΔCOD_y slope | ΔCOD_z slope | Matched-axis R² |",
              "|---|---|---:|---:|---:|---:|"]
    for case in CASES:
        for axis in "XYZ":
            group=[r for r in linear if (r["phantom"],r["representation"],r["translation_axis"])==(case,"original",axis)]
            sl=" | ".join(f"{r['slope_mm_per_mm']:+.4f}" for r in group)
            r2=next(r["r_squared"] for r in group if r["cod_component"]==axis.lower())
            lines.append(f"| {LABELS[case]} | {axis} | {sl} | {r2:.4f} |")
    lines += ["", "For rotation, eigenvectors are ordered by descending eigenvalue and their stored sign makes the largest "
              "absolute component positive. The comparison angle uses $\\arccos|v^\\top w|$, so axes equivalent up to sign have zero discrepancy. "
              "The reference axis is also transformed by the known 3D rotation for comparison. "
              "A pair is flagged when either covariance has a minimum adjacent relative eigengap below 5%. "
              "Small gaps can make ordered eigenvectors unstable. The leading-axis residual compares the corresponding measured axis "
              "to the GT-rotated stationary axis.", "",
              "| Phantom | Representation | Flagged noise-free rotations | Median raw leading-axis change | Median residual to GT-rotated axis |",
              "|---|---|---:|---:|---:|"]
    for case in CASES:
        for rep in REP:
            group=[r for r in features if (r["phantom"],r["representation"],r["family"],r["split"])
                   ==(case,rep,"rotation","noise_free")]
            flagged=sum(r["eigenvectors_flagged"]=="True" for r in group)
            change=median(float(r["axis_change_deg_1"]) for r in group)
            residual=median(float(r["axis_residual_to_gt_deg_1"]) for r in group)
            lines.append(f"| {LABELS[case]} | {rep} | {flagged}/{len(group)} | {change:.2f}° | {residual:.2f}° |")
    lines += ["", "## C. Accumulated stationary reference", "",
              "Each finite-reference ratio has 120 calibration and 120 independent H0 test pairs per phantom and moving-frame target. "
              "H1 uses 20 independent pairs per pose. The common H0 rate is $\\hat r_i=(y_{1i}+y_{2i})/(\\tau_1+\\tau_2)$ "
              "with expected counts $m_{1i}=\\tau_1\\hat r_i$ and $m_{2i}=\\tau_2\\hat r_i$. The equal-rate vs separate-rate "
              "Poisson deviance uses these exposure-dependent expectations. The known-reference score is the one-sample Poisson deviance "
              "against the fixed stationary expected counts at the moving exposure. If an observed event has zero reference expectation, "
              "the score is infinite under the simulation model. These cases are retained in the CSV, given tied ranks, and quantified below. "
              "For the known-reference rows `count_a` is the deterministic expected count at the moving exposure.", "",
              "| Moving counts | Representation | Motion | 1× | 5× | 10× | 30× | Known reference |",
              "|---:|---|---|---:|---:|---:|---:|---:|"]
    for count in (30_000,300_000,1_500_000):
        for rep in REP:
            for family in ("translation","rotation"):
                vals=[med_auc(perf,"reference","deviance",rep,family,count,ratio) for ratio in (1,5,10,30,"known")]
                lines.append(f"| {count:,} | {rep} | {family} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines += ["", "| Moving counts | Representation | Infinite H0 test scores | Infinite translation scores | Infinite rotation scores |",
              "|---:|---|---:|---:|---:|"]
    known=[r for r in reference if r["reference_exposure_ratio"]=="known"]
    for count in (30_000,300_000,1_500_000):
        for rep in REP:
            matching=[r for r in known if (r["target"],r["representation"])==(str(count),rep)]
            groups=[[r for r in matching if r["split"]=="static_test"]]
            groups.extend([r for r in matching if r["family"]==family] for family in ("translation","rotation"))
            ratios=[f"{sum(int(r['zero_reference_observed_counts'])>0 for r in group)}/{len(group)}" for group in groups]
            lines.append(f"| {count:,} | {rep} | "+" | ".join(ratios)+" |")
    lines += ["", "## Figures", ""]
    for name, description in zip(FIGURES, (
        "Actual LRT and total-count approximation","LRT and occupied-bin overlap","Z shift and expected count change",
        "Original, normalized, and conditional LRT comparisons","Signed COD versus ground-truth translation",
        "Covariance and eigenvectors versus rotation","COD, covariance, and combined-feature AUROC",
        "Reference exposure versus AUROC","Noise-free and Poisson differences with separate and exposure-normalized scales",
    ),strict=True):
        lines.append(f"- [{description}](figures/{name})")
    lines += ["", "## Tables and reproducibility", "",
              "- [Per-pair LRT and overlap](lrt_analysis.csv)",
              "- [Per-pair features and noise-free feature differences](feature_analysis.csv)",
              "- [Per-pair accumulated and known reference scores](reference_count_analysis.csv)",
              "- [Per-pose AUROC, cutoff, sensitivity, and observed H0 false-positive rate](performance_summary.csv)",
              "- [Feature calibration and regularization](feature_calibration.csv)",
              "- [Signed COD regressions](noise_free_cod_linearity.csv)",
              "- [Rotation eigenvector residuals by eigengap](noise_free_rotation_axes.csv)",
              "- [Noise-free projection totals](projection_totals.csv)",
              "- [GPU and runtime measurements](runtime.csv)",
              "- [Small-subset numerical and runtime validation](subset_validation.json)", ""]
    for case in CASES:
        group=[r for r in timing if r["phantom"]==case]
        seconds=sum(float(r["wall_seconds"]) for r in group)
        memory=max(int(r["gpu_pool_reserved_bytes"]) for r in group)/1024**3
        lines += [f"{LABELS[case]} · {len(group)} poses including stationary. "
                  f"Measured GPU worker wall time was {seconds/60:.1f} minutes across poses, with a maximum "
                  f"end-of-pose CuPy memory-pool reservation of {memory:.2f} GiB.", ""]
    (root/"followup_report.md").write_text("\n".join(lines))


def main(root):
    shards={case:root/"shards"/case for case in CASES}
    for case,path in shards.items():
        assert read_json(path/"complete.json")=={"phantom":case,"mode":"full"}

    def merge(name):
        return [r for case in CASES for r in read_rows(shards[case]/name)]

    lrt=merge("lrt_analysis.csv")
    features=merge("feature_analysis.csv")
    reference=merge("reference_count_analysis.csv")
    projection=merge("projection.csv")
    timing=merge("timing.csv")
    assert (len(lrt),len(features),len(reference),len(projection),len(timing))==(17_920,18_068,57_600,74,74)
    assert all(int(r["joint_occupied"])<=min(int(r["occupied_a"]),int(r["occupied_b"])) for r in lrt)
    assert all(abs(float(r["deviance"])-float(r["count_approximation"])
                   -float(r["deviance_minus_approximation"]))<1e-7 for r in lrt)
    fits=calibrate_features(features)
    analytical=[r for r in features if r["split"]=="noise_free"]
    linear=linearity(analytical)
    rotations=rotation_summary(analytical)
    perf=performance(lrt,"lrt",MotionKey,LRT_SCORES)
    perf+=performance([r for r in features if r["split"]!="noise_free"],"features",MotionKey,FEATURE_SCORES)
    perf+=performance(reference,"reference",(*MotionKey,"reference_exposure_ratio"),["deviance"])
    for r in lrt:
        r["expected_count_a"]=int(r["target"])
        r["expected_count_b"]=int(r["target"])*(1+float(r["expected_relative_total_change"]))
        r["expected_count_change"]=r["expected_count_b"]-r["expected_count_a"]
    for r in perf:
        r.setdefault("reference_exposure_ratio","")
    assert len(perf)==7_920
    for name, rows in (("lrt_analysis.csv",lrt),("feature_analysis.csv",features),("reference_count_analysis.csv",reference),
                       ("performance_summary.csv",perf),("feature_calibration.csv",fits),("noise_free_cod_linearity.csv",linear),
                       ("noise_free_rotation_axes.csv",rotations),("projection_totals.csv",projection),("runtime.csv",timing)):
        write_csv(root/name,rows)
    sparse_plots(root,lrt,projection)
    method_plot(root,perf,"lrt",LRT_SCORES,FIGURES[3])
    noise_free_plots(root,analytical)
    method_plot(root,perf,"features",FEATURE_SCORES,FIGURES[6])
    reference_plot(root,perf)
    difference_plot(root,lrt,shards)
    report(root,lrt,features,reference,projection,perf,fits,linear,timing)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=HERE)
    main(cli.parse_args().root)
