"""Figures and comparisons for the projection-compression feasibility experiment."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
import numpy as np

from configuration import snapshot
from simulation_environment.common import CASES, ENV, read_json, write_csv, write_json
from .run import BG, COUNTS, HERE, PARAM, REFERENCE_COUNT, SEED, SOURCE, STEP

LABELS={"shepp_logan":"Shepp–Logan","brainweb":"BrainWeb 04"}
COLORS=dict(zip(CASES,("#227b9b","#b7593a"),strict=True))


def read(file):
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_all(shards,name):
    return [r for p in shards.values() for r in read(p/f"{name}.csv")]


class Figures:
    def __init__(self,output):
        self.folder=output/"figures"
        self.folder.mkdir(exist_ok=True)

    def write(self,fig,name,title):
        fig.suptitle(title)
        fig.savefig(self.folder/f"{name}.png",dpi=155)
        plt.close(fig)


def dimensions(f):
    coords=np.load(ENV/"reports/detector_and_vrp_coordinates.npz")
    z=coords["axial_midpoint_mm"]
    rd=coords["signed_ring_difference"]
    r=coords["signed_radial_mm"]
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
    valid=coords["geometry_valid_vr"]
    image=axes[0].imshow(np.where(valid,r,np.nan).T,origin="lower",aspect="auto",cmap="RdBu_r")
    axes[0].set(xlabel="Native view",ylabel="Native radial bin",title="Signed radial distance")
    fig.colorbar(image,ax=axes[0],label="mm")
    image=axes[1].scatter(z,rd,c=np.floor(z/8+.5),s=3,cmap="viridis")
    axes[1].set(xlabel="Axial midpoint (mm)",ylabel="Signed ring difference",title="8 mm midpoint grouping")
    fig.colorbar(image,ax=axes[1],label="Midpoint group")
    image=axes[2].scatter(z,rd,c=np.sign(rd)*((np.abs(rd)+3)//4),s=3,cmap="RdBu_r")
    axes[2].set(xlabel="Axial midpoint (mm)",ylabel="Signed ring difference",title="Signed grouping ×4")
    fig.colorbar(image,ax=axes[2],label="Signed group")
    f.write(fig,"01_physical_grouping","Geometry-aware disjoint groups · virtual detector slots excluded")


def density_plot(f,compression):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for case,ax in zip(CASES,axes,strict=True):
        for n,marker in zip(COUNTS,("o","s","^"),strict=True):
            rows=[r for r in compression if r["phantom"]==case and int(r["count"])==n and r["occupied_fraction"]]
            rows.sort(key=lambda r:float(r["compression_ratio"]))
            ax.plot([float(r["compression_ratio"]) for r in rows],[float(r["occupied_fraction"]) for r in rows],
                    marker=marker,label=f"{n:,}")
        ax.set(title=LABELS[case],xlabel="Physical-bin compression ratio",ylabel="Expected occupied fraction",
               xscale="log",yscale="log")
        ax.legend(fontsize=8)
    f.write(fig,"02_count_density","Poisson expected occupancy · controlled background")


def sensitivity_plot(f,shards):
    fig,axes=plt.subplots(2,6,figsize=(15,5.4),layout="constrained")
    image=None
    for i,case in enumerate(CASES):
        array=np.load(shards[case]/"motion_derivative_direct.npy")
        for j,ax in enumerate(axes[i]):
            q=array[:,:,j]
            scale=np.max(np.abs(q))
            image=ax.imshow(q.T/scale,origin="lower",aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
            ax.set(title=f"{PARAM[j]} · {scale:.2g}",ylim=(185,330),xticks=[],yticks=[])
            if j==0: ax.set_ylabel(LABELS[case])
    fig.colorbar(image,ax=axes,label="Derivative / panel maximum")
    f.write(fig,"03_sensitivity_maps","Direct-plane sensitivity · label shows absolute maximum in projector units")


def fisher_plots(f,information,compression):
    reps=("original","radial_x8","angular_x8","axial_midpoint","signed_ring_difference",
          "midpoint_ssrb","combined","combined_strong","features_independent_noisy")
    fig,axes=plt.subplots(2,len(reps),figsize=(16,4.5),layout="constrained")
    for i,case in enumerate(CASES):
        for j,name in enumerate(reps):
            r=next(x for x in information if (x["phantom"],x["representation"])==(case,name))
            matrix=np.array([[float(r[f"I_{p}_{q}"]) for q in PARAM] for p in PARAM])
            scale=np.sqrt(np.maximum(np.diag(matrix),1e-30))
            ax=axes[i,j]
            im=ax.imshow(matrix/scale[:,None]/scale[None,:],vmin=-1,vmax=1,cmap="RdBu_r")
            ax.set_title(name.replace("_","\n"),fontsize=7)
            ax.set(xticks=range(6),xticklabels=PARAM if i else [],yticks=range(6),yticklabels=PARAM if j==0 else [])
            ax.tick_params(labelsize=6)
    fig.colorbar(im,ax=axes,label="Normalized information coupling",shrink=.63)
    f.write(fig,"04_fisher_matrices","Poisson Fisher matrices and separate feature-information approximation")
    fig,axes=plt.subplots(2,3,figsize=(9,6.2),layout="constrained")
    named=("original","combined","combined_strong")
    matrices={}
    for case in CASES:
        for name in named:
            item=next(r for r in information if (r["phantom"],r["representation"])==(case,name))
            matrices[case,name]=np.array([[float(item[f"I_{p}_{q}"]) for q in PARAM] for p in PARAM])
    extent=max(np.max(np.abs(matrix)) for matrix in matrices.values())
    norm=SymLogNorm(linthresh=10,vmin=-extent,vmax=extent)
    for i,case in enumerate(CASES):
        for j,name in enumerate(named):
            ax=axes[i,j]
            im=ax.imshow(matrices[case,name],cmap="RdBu_r",norm=norm)
            ax.set(title=f"{LABELS[case]} · {name}",xticks=range(6),xticklabels=PARAM,
                   yticks=range(6),yticklabels=PARAM)
    fig.colorbar(im,ax=axes,label="Fisher matrix entries · shared symmetric log scale",shrink=.77)
    f.write(fig,"04b_fisher_values","Absolute Fisher information entries · 300k foreground and background target")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for case,ax in zip(CASES,axes,strict=True):
        for name in reps:
            r=next(x for x in information if (x["phantom"],x["representation"])==(case,name))
            values=[float(r[f"eigen_{j}"]) for j in range(1,7)]
            ax.plot(range(1,7),np.maximum(values,1e-9),"o-",ms=3,label=name)
        ax.set(title=LABELS[case],yscale="log",xlabel="Eigenvalue index",ylabel="Information eigenvalue")
    axes[1].legend(fontsize=7,ncol=2)
    f.write(fig,"05_information_spectra","300k events · scaled 6-DOF eigenvalue spectra")
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    lookup={(r["phantom"],r["representation"]):float(r["compression_ratio"]) for r in compression
            if int(r["count"])==REFERENCE_COUNT}
    for i,case in enumerate(CASES):
        for j,params in enumerate((PARAM[:3],PARAM[3:])):
            ax=axes[i,j]
            rows=sorted([r for r in information if r["phantom"]==case and not r["representation"].startswith("features")],
                        key=lambda r:lookup[case,r["representation"]])
            families={"radial":"x","angular":"o","physical":"D","ssrb":"s","combined":"^","original":"P"}
            def family(name):
                for prefix in ("radial","angular","combined"):
                    if name.startswith(prefix):
                        return prefix
                if name=="midpoint_ssrb":
                    return "ssrb"
                return name if name=="original" else "physical"
            axis_colors=("#4477aa","#ee7733","#228833")
            for p,color in zip(params,axis_colors,strict=True):
                for kind,symbol in families.items():
                    group=[r for r in rows if family(r["representation"])==kind]
                    ax.scatter([lookup[case,r["representation"]] for r in group],
                               [float(r[f"retention_{p}"]) for r in group],
                               marker=symbol,color=color,alpha=.8,s=36)
            ax.set(title=f"{LABELS[case]} · {'translation' if j==0 else 'rotation'}",xlabel="Compression ratio",
                   ylabel="Direction-specific retention",xscale="log",ylim=(0,1.05))
    handles=[Line2D([],[],marker="o",color=c,ls="",label=k)
             for k,c in zip("XYZ",axis_colors,strict=True)]
    handles += [Line2D([],[],marker=v,color=".3",ls="",label=k) for k,v in families.items()]
    fig.legend(handles=handles,loc="outside lower center",ncol=9,fontsize=8)
    f.write(fig,"06_information_retention","Fisher information retained relative to original VRP")


def estimation_plots(f,est,rt,compression,curves,jac,shards):
    ratios={(r["phantom"],r["representation"]):float(r["compression_ratio"]) for r in compression
            if int(r["count"])==REFERENCE_COUNT}
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for case,ax in zip(CASES,axes,strict=True):
        for count in COUNTS:
            groups=defaultdict(list)
            for r in est:
                if (r["phantom"],int(r["target"]),r["method"])==(case,count,"exact_compressed_bank"):
                    groups[r["representation"]].append(float(r["tre_mm"]))
            x=sorted(groups,key=lambda n:ratios[case,n])
            ax.scatter([ratios[case,n] for n in x],[median(groups[n]) for n in x],s=23,label=f"{count:,}")
        ax.set(title=LABELS[case],xscale="log",xlabel="Compression ratio",ylabel="Median RMS TRE (mm)")
        ax.legend(fontsize=8)
    f.write(fig,"07_compression_vs_tre","Common finite candidate bank · exact aggregated means")
    fig,axs=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for i,case in enumerate(CASES):
        for j,bg in enumerate((0,BG)):
            groups=[]
            for init in ("identity","cod","jacobian"):
                rows=[r for r in est if (r["phantom"],r["method"],r["initialization"],float(r["background_fraction"]))
                      ==(case,"exact_sparse",init,bg) and r["pose"] in ("tz","rx","combined_1","combined_2")]
                groups.append([float(r["tre_mm"]) for r in rows])
            axs[i,j].boxplot(groups,showfliers=True)
            axs[i,j].set(title=f"{LABELS[case]} · {bg*100:g}% background",xticks=(1,2,3),
                         xticklabels=("Identity","COD","Jacobian"),ylabel="RMS TRE (mm)")
    f.write(fig,"08_initialization","Exact sparse optimization · matched initializers")
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for case,ax in zip(CASES,axs,strict=True):
        groups=defaultdict(list)
        for r in curves:
            if r["phantom"]==case:
                groups[r["method"],r["initialization"]].append(float(r["nll"]))
        for (method,init),values in groups.items():
            y=np.minimum.accumulate(values)
            ok=np.isfinite(y)
            ax.plot(np.flatnonzero(ok),y[ok]-y[-1]+1e-8,label=f"{method} · {init}" if method=="exact_sparse" else method)
        ax.set(title=LABELS[case],yscale="log",xlabel="Evaluation",ylabel="Best NLL above final value / event")
        ax.legend(fontsize=6)
    f.write(fig,"09_convergence","Continuous matched combined motion · 300k events")
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    methods=("exact_sparse","exact_compressed_bank","exact_compressed_continuous","exact_sparse_trust_region",
             "local_positive_jacobian")
    vals=[median(float(r["total_s"])+float(r["initialization_s"]) for r in rt if r["method"]==m) for m in methods]
    ax.bar(range(len(vals)),vals)
    ax.set(xticks=range(len(vals)),xticklabels=[m.replace("_","\n") for m in methods],yscale="log",ylabel="Seconds")
    f.write(fig,"10_runtime","End-to-end evaluation time · shared bank timing is per batch")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for case,ax in zip(CASES,axes,strict=True):
        for name,ls in (("positive_relative_l2","-"),("linear_relative_l2","--"),("linear_negative_fraction",":")):
            grouped=defaultdict(list)
            for r in jac:
                if r["phantom"]==case:
                    grouped[abs(float(r["perturbation"]))].append(float(r[name]))
            x=sorted(grouped)
            ax.plot(x,[median(grouped[v]) for v in x],ls,marker="o",label=name.replace("_"," "))
        ax.set(title=LABELS[case],xlabel="Absolute single-axis perturbation (mm or °)",ylabel="Relative error / fraction")
        ax.legend(fontsize=7)
    f.write(fig,"11_local_model_accuracy","Local model error versus exact compressed projection")
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    results=[]
    for ax,case in zip(axs,CASES,strict=True):
        meta=read_json(shards[case]/"complete.json")
        prep=float(meta["precompute_s"])
        terms={r["method"]:float(r["total_s"])+float(r["initialization_s"]) for r in rt
               if r["phantom"]==case and r["method"] in ("exact_compressed_continuous","exact_sparse_trust_region",
                                                       "local_positive_jacobian")}
        x=np.arange(1,201)
        for method,t in terms.items():
            ax.plot(x,x*t+(prep if method=="local_positive_jacobian" else 0),label=method)
        ax.set(title=LABELS[case],xlabel="Frames",ylabel="Cumulative seconds")
        ax.legend(fontsize=6)
        local=terms["local_positive_jacobian"]
        for comparator in ("exact_compressed_continuous","exact_sparse_trust_region"):
            gain=terms[comparator]-local
            results.append({"phantom":case,"comparator":comparator,
                            "break_even_frames":int(np.ceil(prep/gain)) if gain>0 else "none",
                            "precomputation_s":prep,"local_s":local,"comparator_s":terms[comparator],
                            "persistent_local_bytes":meta["local_persistent_bytes"]})
    f.write(fig,"12_break_even","Projected cumulative cost · observed single-frame runtimes")
    return results


def report(output,info,compression,est,rt,jac,break_even,shards):
    lines=[
        "# Experiment 2 · Motion-sensitive projection compression", "",
        "The experiment reuses the validated Vision 600 non-TOF geometry, the two standard phantoms and "
        "representative poses from the archived 60-second Sudden, Gradual and Complex motion. It includes six "
        "single-axis conditions and three independently seeded static combined poses. Ground truth is used for "
        "data generation and scoring. Reconstruction and learning are outside this experiment.", "",
        "## A. Exact sparse continuous baseline", "",
        "The sparse objective uses a full sensitivity inner product and projects only the occupied LORs of the "
        "warped image. One optimization unit is 1 mm along an axis or 1 degree about a fixed axis (extrinsic XYZ). "
        "Bounded L-BFGS-B uses 0.04-unit numerical differences, with a deterministic feasibility poll if the "
        "starting point has infinite likelihood. The pure model preserves positive-observed/zero-expected conflicts. "
        "The controlled model allocates 0.2% of expected stationary counts uniformly over valid LORs and includes it "
        "in draws and predictions. All estimates retain the best finite candidate seen, including when the optimizer "
        "stops by evaluation budget. Convergence counts below use the optimizer's stop criterion. Feature initialization "
        "uses the corresponding Exp. 1 phantom calibration and stationary feature baseline.", "",
        "| Background | Initialization | Converged / trials | Finite / trials | Median TRE (mm) | Median evaluations | Median optimization (s) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for bg in (0.,BG):
        for init in ("identity","cod","jacobian"):
            rows=[r for r in est if (r["method"],r["initialization"],float(r["background_fraction"]))==
                  ("exact_sparse",init,bg) and r["pose"] in ("tz","rx","combined_1","combined_2")]
            n=len(rows)
            lines.append(f"| {100*bg:g}% | {init} | {sum(r['converged']=='True' for r in rows)}/{n} | "
                         f"{sum(int(r['finite_evaluations'])>0 for r in rows)}/{n} | "
                         f"{median(float(r['tre_mm']) for r in rows):.3f} | "
                         f"{median(int(r['n_evaluations']) for r in rows):g} | "
                         f"{median(float(r['total_s']) for r in rows):.3f} |")
    lines += [
        "",
        "## B/C. Geometry-aware sums and information", "",
        "Adjacent radial and angular pooling aligns with the calibrated detector-pair table. Angular sums use native view "
        "blocks inside one half-turn and never wrap across the seam. The signed radial convention and endpoint orientation "
        "stay those of the calibrated descriptor. The lists exclude virtual detector slots from valid-bin and background "
        "counts. The native grid has 1,327,872,000 slots and 1,204,448,000 valid LORs. Adjacent valid radial "
        "samples are nonuniform (about 0.74–1.60 mm apart), and axial ring spacing spans about 3.20–4.23 mm. "
        "Axial midpoint uses an 8 mm physical bucket with exact signed ring difference retained. Signed-ring "
        "grouping preserves measured midpoint coordinates to 0.001 mm and groups four adjacent ring differences on each "
        "side of zero; the direct class remains separate. Midpoint SSRB sums oblique and direct LORs at their nearest 4 mm "
        "midpoint, with unit weight. It provides a disjoint axial aggregation and does not include obliquity correction. "
        "Combined uses 4×4 angular/radial, 8 mm midpoint and signed groups of 8. Combined strong uses 8×8, 16 mm and signed groups of 16.",
        "",
        "Central differences use 0.5 mm/degree around the stationary pose. The full native Jacobian is streamed in eight-view slabs. "
        "The nominal information matrix is for 300k counts with the same 0.2% positive background. Strict numerical rank "
        "uses 1e-8 of the largest eigenvalue, and effective rank uses 1e-3. CRLB entries are in scaled parameter units "
        "and are blank when full rank is lost. Pure zero bins and pure zero bins with a nonzero central derivative are "
        "listed separately. Occupancy is the model expectation $\\sum_i (1-e^{-\\lambda_i})$, including virtual slots only "
        "as structural zeros. COD + covariance uses the Exp. 1 feature Jacobian and independent H0 noise covariance, "
        "and is listed as a feature-information approximation rather than a Poisson partition.", "",
        "| Phantom | Coarsening | Bin compression | Mean translation retention | Mean rotation retention | Effective rank |",
        "|---|---|---:|---:|---:|---:|"]
    ratios={(r["phantom"],r["representation"]):float(r["compression_ratio"]) for r in compression
            if int(r["count"])==REFERENCE_COUNT}
    for case in CASES:
        for name in ("radial_x8","angular_x8","axial_midpoint","signed_ring_difference",
                     "midpoint_ssrb","combined","combined_strong"):
            r=next(q for q in info if (q["phantom"],q["representation"])==(case,name))
            v=[np.mean([float(r[f"retention_{p}"]) for p in PARAM[subset]]) for subset in (slice(0,3),slice(3,6))]
            lines.append(f"| {LABELS[case]} | {name} | {ratios[case,name]:.2f}× | {v[0]:.3f} | {v[1]:.3f} | {r['effective_rank']} |")
    lines += ["", "## D. Matched compressed estimation", "",
              "At each count level all representations derive from the same noisy observation. The compressed preservation "
              "benchmark evaluates exact aggregated rates for a common bank of 33 candidates. That bank is declared independently "
              "of the GT poses; its finite resolution limits the achieved TRE. These evaluations still use forward projection. "
              "The original baseline uses continuous sparse optimization. The finite bank gives a controlled contrast across "
              "all compression levels at identical candidate poses. It does not give a like-for-like continuous optimization "
              "speed comparison. Exact continuous compressed optimization is evaluated for the selected representation in E.", "",
              "| Phantom | Target counts | Exact sparse Jacobian-initialized median TRE | Combined grid median TRE | Strong grid median TRE | Feature median TRE |",
              "|---|---:|---:|---:|---:|---:|"]
    for case in CASES:
        for count in COUNTS:
            cols=[]
            for rep,method in (("original","exact_sparse"),("combined","exact_compressed_bank"),
                               ("combined_strong","exact_compressed_bank"),("features","feature_jacobian")):
                q=[r for r in est if (r["phantom"],int(r["target"]),r["representation"],r["method"],float(r["background_fraction"]))
                   ==(case,count,rep,method,BG) and (method!="exact_sparse" or r["initialization"]=="jacobian")]
                cols.append(median(float(r["tre_mm"]) for r in q))
            lines.append(f"| {LABELS[case]} | {count:,} | "+" | ".join(f"{v:.3f}" for v in cols)+" |")
    lines += ["", "## E. Local rate approximation and acceleration", "",
              "The local representation is selected by largest worst-axis information retention among cached compressions "
              "with at least 160× bin reduction. The unconstrained linear approximation is evaluated as a diagnostic "
              "and never used where it gives negative Poisson means. The accelerated objective uses "
              "$\\lambda_0\\exp[\\mathrm{asinh}((J\\delta)/\\lambda_0)]$ on valid bins. It is positive and matches "
              "the precomputed value and derivative at identity. The local optimization uses a box of ±2 units, and applies "
              "the same direct-search budget, initialization and bounds to exact sparse, exact compressed and the local "
              "objective. The controlled comparison uses the first independent combined pose and 300k events for each phantom. "
              "The ±0.5, ±1, ±2 and ±5 probes characterize extrapolation even outside this trust region.", "",
              "| Phantom | Representation | Method | TRE (mm) | Seconds | Evaluations |",
              "|---|---|---|---:|---:|---:|"]
    for case in CASES:
        for name in ("exact_sparse_trust_region","exact_compressed_continuous","local_positive_jacobian"):
            r=next(v for v in est if (v["phantom"],v["method"])==(case,name))
            lines.append(f"| {LABELS[case]} | {r['representation']} | {name} | {float(r['tre_mm']):.3f} | "
                         f"{float(r['total_s']):.3f} | {r['n_evaluations']} |")
    lines += ["", "| Phantom | Comparator | Break-even frames | Shared precomputation (s) | Cached local model (GiB) |",
              "|---|---|---:|---:|---:|"]
    for r in break_even:
        lines.append(f"| {LABELS[r['phantom']]} | {r['comparator']} | {r['break_even_frames']} | "
                     f"{r['precomputation_s']:.3f} | {r['persistent_local_bytes']/2**30:.3f} |")
    lines += ["", "Break-even uses the full measured shared Fisher/local precomputation as a conservative one-time cost. "
              "Projected cumulative values use measured single-frame timings per method. They describe this hardware and budget "
              "and do not imply that changing the image-domain reference costs nothing. Persistent local memory is the selected "
              "reference/Jacobian buffer; runtime CSV memory records are checkpoints and not a device peak trace.", "",
              "## Files", "",
              "- [Compression and occupancy](compression_statistics.csv)",
              "- [Fisher matrices, rank, CRLB and worst direction](information_analysis.csv)",
              "- [Motion estimates](motion_estimation.csv)",
              "- [Optimization and GPU memory](optimization_runtime.csv)",
              "- [Local approximation probes](jacobian_approximation.csv)",
              "- [Break-even calculation](break_even.csv)",
              "- [Pilot validation](pilot_verified/pilot_validation.json)", ""]
    lines.extend(f"- [{p.stem.replace('_',' ')}](figures/{p.name})" for p in sorted((output/"figures").glob("*.png")))
    (output/"report.md").write_text("\n".join(lines)+"\n")


def main(output):
    shards={case:output/"shards"/case for case in CASES}
    assert all(read_json(p/"complete.json")["status"]=="PASS" for p in shards.values())
    info=read_all(shards,"information_analysis")
    compression=read_all(shards,"compression_statistics")
    estimates=read_all(shards,"motion_estimation")
    runtime=read_all(shards,"optimization_runtime")
    jac=read_all(shards,"jacobian_approximation")
    curves=read_all(shards,"convergence")
    for name,rows in (("information_analysis",info),("compression_statistics",compression),
                      ("motion_estimation",estimates),("optimization_runtime",runtime),
                      ("jacobian_approximation",jac),("convergence",curves)):
        write_csv(output/f"{name}.csv",rows)
    write_json(output/"config.json",{"simulation_environment":snapshot(),"seed":SEED,
         "source_trajectory":str(SOURCE.relative_to(HERE.parents[1])),"reference_count":REFERENCE_COUNT,
         "counts":list(COUNTS),"controlled_background_fraction":BG,"jacobian_step_mm_deg":STEP,
         "parameter_scales_mm_deg":[1.]*6,"support":"valid physical detector pairs; no seam wrapping",
         "full_case_summaries":{k:read_json(p/"complete.json") for k,p in shards.items()}})
    f=Figures(output)
    dimensions(f)
    density_plot(f,compression)
    sensitivity_plot(f,shards)
    fisher_plots(f,info,compression)
    break_even=estimation_plots(f,estimates,runtime,compression,curves,jac,shards)
    write_csv(output/"break_even.csv",break_even)
    report(output,info,compression,estimates,runtime,jac,break_even,shards)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=HERE,type=Path)
    main(parser.parse_args().output)
