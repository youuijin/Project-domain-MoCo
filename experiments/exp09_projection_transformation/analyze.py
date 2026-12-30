"""Render the Exp. 9 report and figures from persisted pilot measurements."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIGURES=HERE/"figures"


def read(name):
    p=HERE/(name+".csv")
    with p.open() as f:
        return list(csv.DictReader(f))


def groups(rows,*items):
    result=defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in items)].append(row)
    return result


def stats(rows,key):
    x=np.array([float(r[key]) for r in rows if r.get(key) not in ("",None)],dtype=float)
    return x[np.isfinite(x)]


def median(rows,key):
    x=stats(rows,key)
    return float(np.median(x)) if len(x) else float("nan")


def medabs(rows,key):
    x=stats(rows,key)
    return float(np.median(abs(x))) if len(x) else float("nan")


def marker(name):
    p=HERE/(name+".json")
    return json.loads(p.read_text()) if p.exists() else {}


def finish(fig,name):
    fig.savefig(FIGURES/(name+".png"),dpi=150)
    plt.close(fig)


def preview():
    path=HERE/"Vision600_fine_brainweb_preview.npz"
    if not path.exists():
        return
    with np.load(path) as d:
        q=d["q"]
        keep=(abs(q[:,2])<22)&(abs(q[:,3])<.07)&(abs(q[:,1])<110)
        a,b,c=[d[key][keep] for key in ("warp","teacher","linear")]
        q=q[keep]
        scale=np.quantile(b,.995)
        error=np.quantile(abs(np.r_[a-b,c-b]),.98)
        fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
        for ax,y,title in zip(axes[0],(a,b,c),("A · Image warp + FP","B · Exact inverse LOR","C · Fine linear interpolation")):
            m=ax.scatter(np.degrees(q[:,0]),q[:,1],c=y,s=5,cmap="magma",vmin=0,vmax=scale)
            ax.set(title=title,xlabel="Reference angle (deg)",ylabel="Signed radius (mm)")
        fig.colorbar(m,ax=list(axes[0]),label="Projected activity")
        for ax,y,title in zip(axes[1,:2],(a-b,c-b),("A − B","C − B")):
            m=ax.scatter(np.degrees(q[:,0]),q[:,1],c=y,s=5,cmap="coolwarm",vmin=-error,vmax=error)
            ax.set(title=title,xlabel="Reference angle (deg)",ylabel="Signed radius (mm)")
        fig.colorbar(m,ax=list(axes[1,:2]),label="Signed projection difference")
        axes[1,2].imshow(d["image"].T,origin="lower",cmap="magma")
        axes[1,2].set(title="Reference activity · axial",xticks=[],yticks=[])
        fig.suptitle("BrainWeb 04 · combined pose · representative low-obliqueness LOR samples")
        finish(fig,"01_projection_comparison")


def accuracy_plot(a,d):
    methods=("nearest","linear","cubic","scattered","image_warp_vs_inverse")
    stages=("Vision600","Vision600_fine")
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,data,title in zip(axes,(a,d),("Projection values","Pose directional derivatives")):
        for i,stage in enumerate(stages):
            selections=[[r for r in data if r["stage"]==stage and r["method"]==m and
                        r["pose"] in ("combined","boundary") and r.get("band","all")=="all"] for m in methods]
            ax.bar(np.arange(len(methods))+(i-.5)*.38,[100*median(s,"relative_l2") for s in selections],.37,
                   label="Fine physical table" if i else "Coarse table / native scattered")
        ax.set(yscale="log",xticks=range(len(methods)),xticklabels=("Nearest","Linear","Cubic","Scattered","Image warp"),
               title=title,ylabel="Median relative L2 error (%)")
    axes[1].legend(fontsize=8)
    finish(fig,"02_interpolation_and_derivatives")


def mass_plot(rows):
    data=[r for r in rows if r["section"]=="mass" and r["method"]!="A_sensitivity_warp"]
    if not data:
        return
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,(name,values) in zip(axes,groups(data,"phantom").items()):
        poses=list(dict.fromkeys(r["pose"] for r in values))
        for (method,),rr in groups(values,"method").items():
            plotted=[r for r in rr if r["relative_mass_error"] and np.isfinite(float(r["relative_mass_error"]))]
            if plotted:
                ax.plot([poses.index(r["pose"]) for r in plotted],100*stats(plotted,"relative_mass_error"),".-",label=method)
        ax.axhline(0,color=".5",linewidth=.7)
        ax.set(title=name[0],ylabel="Expected-count error versus A (%)",xticks=range(len(poses)),xticklabels=poses)
        ax.tick_params(axis="x",rotation=25)
    axes[0].legend(fontsize=8)
    finish(fig,"03_expected_count")


def motion_plot(rows):
    data=[r for r in rows if r["initializer"] in ("feature","archive") and float(r["bg"])==0. and
          r["pose"] in ("combined_1","rx_plus5")]
    if not data:
        return
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for (method,),rr in groups(data,"method").items():
        cc=sorted(groups(rr,"target").items(),key=lambda item:int(item[0][0]))
        for ax,key,scale in zip(axes,("tre_mm","runtime_s"),(1.,1000.)):
            ax.plot([int(count[0]) for count,_ in cc],[median(r,key)*scale for _,r in cc],".-",label=method)
    for ax,label in zip(axes,("Median TRE (mm)","Median frame time (ms)")):
        ax.set(xscale="log",yscale="log",xlabel="Expected count",ylabel=label)
    axes[0].axhline(1,color=".5",linewidth=.7)
    axes[1].legend(fontsize=8)
    finish(fig,"04_motion_estimation")


def capture_plot(rows):
    if not rows:
        return
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,(name,rr) in zip(np.atleast_1d(axes),groups(rows,"phantom").items()):
        for (method,),values in groups(rr,"method").items():
            xy=np.asarray([[float(r["initial_tre_mm"]),float(r["tre_mm"])] for r in values])
            ax.scatter(xy[:,0],xy[:,1],label=method)
        ax.axhline(1,color=".5",linewidth=.7)
        ax.set(title=name[0],xlabel="Initial TRE (mm)",ylabel="Final TRE (mm)")
        ax.legend(fontsize=8)
    if len(groups(rows,"phantom"))==1:
        axes[1].set_visible(False)
    finish(fig,"05_capture_sensitivity")


def confirmation_plot(rows):
    if not rows:
        return
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,(bg,rr) in zip(axes,groups(rows,"bg").items()):
        for (method,),selected in groups(rr,"method").items():
            times=stats(selected,"runtime_s")*1000
            errors=stats(selected,"tre_mm")
            if len(errors):
                ax.scatter(np.median(times),np.median(errors),label=method)
        ax.axhline(1,color=".6",linewidth=.7)
        ax.axvline(20,color=".6",linewidth=.7,linestyle=":")
        ax.set(xscale="log",title="True-only" if bg[0]=="0.0" else "0.2% known uniform background",
               xlabel="Median runtime (ms)",ylabel="Median TRE (mm)")
    axes[1].legend(fontsize=8)
    finish(fig,"06_matched_300k_confirmation")


def main():
    FIGURES.mkdir(exist_ok=True)
    a,d,coverage,geometry,rt=[read(f) for f in ("interpolation_accuracy","derivative_validation","support_coverage",
                                               "geometry_validation","runtime_memory")]
    likelihood=read("likelihood_comparison") if (HERE/"likelihood_comparison.csv").exists() else []
    motion=read("motion_estimation") if (HERE/"motion_estimation.csv").exists() else []
    fused=read("fused_validation") if (HERE/"fused_validation.csv").exists() else []
    tiled=read("tiled_validation") if (HERE/"tiled_validation.csv").exists() else []
    capture=read("capture_range") if (HERE/"capture_range.csv").exists() else []
    confirmed=read("matched_300k_extension") if (HERE/"matched_300k_extension.csv").exists() else []
    preview()
    accuracy_plot(a,d)
    mass_plot(likelihood)
    motion_plot(motion)
    capture_plot(capture)
    confirmation_plot(confirmed)
    status={stage:bool(marker(stage+"_complete")) for stage in ("small","vision","fine","likelihood","fused","tiled_fused","confirm")}
    gates=marker("estimation_gate")
    config=dict(scanner="existing Vision 600 non-TOF",coarse_grid={"theta_samples":144,"radial_mm":2.,"axial_mm":3.,"slope":.035},
                fine_grid={"theta_samples":288,"radial_mm":1.,"axial_mm":1.5,"slope":.0175},
                reconstructed_reference_outer_grid={"theta_samples":144,"radial_mm":3.,"axial_mm":4.,"slope":.04},
                counts=[30000,300000,1500000],matched_uniform_background_fraction=.002,stop_limit_s=7200,
                derivative_step_mm_or_deg=.25,validation_seed=920717,stages=status,gates=gates)
    (HERE/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    body=["# Experiment 9 · Physical projection-domain rigid motion transformation","",
          "We evaluate inverse-transformed lines using angle modulo π, signed transverse radius, axial intercept at the closest transverse point, "
          "and axial slope per millimetre of transverse distance. Reversal at the angular seam changes the signs of radius and slope. "
          "The Plücker check independently applies the inverse rigid rotation and translation to the line direction and moment. "
          "The Vision 600 experiment queries archived physical detector endpoints and excludes structural invalid pairs.","",
          f"The maximum endpoint reconstruction moment error was {max(stats(geometry,'roundtrip_moment_mm')):.3g} mm. "
          f"The maximum independent Plücker moment error was {max(stats(geometry,'plucker_moment_mm')):.3g} mm. "
          "The checks included all six motion axes, combined motion, near-seam lines, gap-adjacent detector pairs, and the axial edges.","",
          "## Forward projection and interpolation","",
          "A projects a warped image. B projects inverse-transformed arbitrary LORs into the unchanged voxel reference. C interpolates "
          "a precomputed physical-coordinate table or nearby physical native samples. A and B differ due to image resampling and "
          "numerical ray integration. B is the numerical teacher for C. Values use 100,000 common Vision 600 native LORs per pose. "
          "The structured grid includes synthetic LORs and therefore requires precomputation; native scattered IDW uses exact values "
          "on 260,000 sampled valid scanner LORs. The nearest, linear and cubic methods use the same structured ray table.","",
          "| Grid | Method | Median value L2 | Median directional derivative L2 | Positive teacher bins suppressed | Teacher-zero bins assigned positive rates |",
          "|---|---|---:|---:|---:|---:|"]
    selected=[r for r in a if r["stage"].startswith("Vision") and r["band"]=="all" and r["pose"] in ("combined","boundary")]
    for (stage,method),rr in groups(selected,"stage","method").items():
        dd=[r for r in d if r["stage"]==stage and r["method"]==method and r["pose"] in ("combined","boundary")]
        body.append(f"| {stage} | {method} | {median(rr,'relative_l2'):.2%} | {median(dd,'relative_l2'):.2%} | "
                    f"{sum(stats(rr,'positive_to_zero')):.0f} / {sum(stats(rr,'teacher_positive')):.0f} | "
                    f"{sum(stats(rr,'zero_to_positive')):.0f} |")
    cv=[r for r in coverage if r["stage"]=="Vision600_fine" and r["band"]=="all" and r["method"]=="linear"]
    if cv:
        body+=["",f"The fine linear validation had {sum(stats(cv,'unsupported_teacher_positive')):.0f} teacher-positive unsupported samples "
               f"and {sum(stats(cv,'unsupported')):.0f} unsupported samples overall across {sum(stats(cv,'evaluated')):.0f} queries. "
               "Outside-grid lines receive a zero only when they miss the padded reference support box. Other outside-grid queries remain unsupported. "
               "Band-specific gap, seam, obliqueness and axial coverage are in the CSV."]
    body+=["","| Stage | Construction | One-time reference table setup s | Table storage GB |","|---|---|---:|---:|"]
    for (stage,method),rr in groups([r for r in rt if r["table_bytes"]],"stage","method").items():
        body.append(f"| {stage} | {method} | {median(rr,'seconds'):.3f} | {median(rr,'table_bytes')/1e9:.3f} |")
    if motion:
        fused_setup=[r for r in motion if r["method"]=="fused_few_step"]
        archives=HERE.parent/"exp03_conventional_comparison"/"results"/"shards"
        feature_setup=[json.loads((archives/name/"reference_0.json").read_text())["reference_feature_precomputation_s"]
                       for name in ("brainweb","shepp_logan")]
        if fused_setup:
            body.append(f"The fused route's median measured setup time was {median(fused_setup,'reference_setup_s'):.2f} s "
                        "including R1 reconstruction, physical table construction and mass fitting. The reused feature recipe "
                        f"had {np.median(feature_setup):.2f} s median archived precomputation across the two phantoms, "
                        "reported separately from the pure likelihood and per-frame initialization.")
    body+=["","The working memory CSV includes CUDA allocations for the spline coefficients and queries. "
           "The study builds only the active reference's physical grids and does not persist full dense VRP arrays.","",
           "## Sparse likelihood and total expected counts","",
           "The sparse evaluation interpolates occupied LORs and forms a Poisson negative log likelihood with a separate expected-mass term. "
           "The pure inference path uses a quadratic total-count approximation fitted on independent synthetic poses with a common "
           "uniform native LOR sample. It is anchored to the stationary total measured once from the reference. The full sum streams "
           "physical native LORs and prunes only lines outside a conservative transverse support bound. "
           "A hybrid diagnostic uses interpolated occupied rates and image warping for total mass. The exact inverse occupied diagnostic "
           "also uses hybrid mass. A single central grid left unsupported R1 queries and yielded a non-finite mass in the first pass. "
           "The extended evaluation queries a broader and coarser table only when the fine central table cannot cover a line. "
           "Both tables are built from the same reconstructed reference. Unsupported LORs remain non-finite if both tables miss.","",
           "| Mass method | n | Median abs. relative error versus A | Worst abs. error | Median time ms |",
           "|---|---:|---:|---:|---:|"]
    mass=[r for r in likelihood if r["section"]=="mass"]
    for (method,),rr in groups(mass,"method").items():
        v=stats(rr,"relative_mass_error")
        worst=max(abs(v)) if len(v) else np.nan
        body.append(f"| {method} | {len(rr)} | {medabs(rr,'relative_mass_error'):.3%} | {worst:.3%} | {1000*median(rr,'end_to_end_s'):.2f} |")
    occupied=[r for r in likelihood if r["section"]=="occupied" and r["pose"]!="dev_combined"]
    body+=["","| Condition | Likelihood | Finite delta NLL | Median absolute NLL error per count | Zero occupied bins |",
           "|---|---|---:|---:|---:|"]
    for (bg,method),rr in groups(occupied,"background","method").items():
        body.append(f"| {bg} | {method} | {len(stats(rr,'nll_change_per_count'))}/{len(rr)} | "
                    f"{medabs(rr,'nll_error_per_count'):.5f} | {sum(stats(rr,'zero_occupied')):.0f} |")
    body+=["","## Blind motion estimation","",
           "Exact sparse and three-step Local Fisher use the same observations, reconstructed references and initializers as the "
           "interpolation methods when their gates pass. OSEM timings are historical replays on matching seeds. OSEM used the archived "
           "background-matched R1 for controlled observations. The other methods keep the true-only R1 for both background conditions. "
           "A separate two-frame BrainWeb gradual acquisition uses an exact estimate of the previous observed window. No supplied ground "
           "truth enters an initialization. Motion estimates are scored against ground truth after fitting. The CSV records individual "
           "translation and rotation errors, starting TRE, finite status, evaluation counts, and reference setup time.","",
           "| Background | Method | Initializer | n | Median/P95 TRE mm | ≤1 mm | Failed | Median/P95 ms |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for (bg,method,init),rr in groups(motion,"bg","method","initializer").items():
        e=stats(rr,"tre_mm")
        ms=stats(rr,"runtime_s")*1000.
        success=sum(e<=1)/len(rr)
        body.append(f"| {bg} | {method} | {init} | {len(rr)} | {np.median(e) if len(e) else np.nan:.3f}/"
                    f"{np.quantile(e,.95) if len(e) else np.nan:.3f} | {success:.1%} | {len(rr)-len(e)} | "
                    f"{np.median(ms):.2f}/{np.quantile(ms,.95):.2f} |")
    if fused:
        body+=["","The fused CUDA implementation evaluates the same 16-point linear interpolant and differentiates the four physical coordinates. "
               "It uses the regular lookup on lines that require the outer grid. Numerical validation used an independent development pose.","",
               "| Phantom | Relative rate L2 | Relative small-step derivative L2 | Fused value + gradient ms | Standard value-only ms |",
               "|---|---:|---:|---:|---:|"]
        for row in fused:
            body.append(f"| {row['phantom']} | {float(row['relative_rate_error']):.4%} | "
                        f"{float(row['small_step_relative_derivative_error']):.2%} | "
                        f"{1000*float(row['fused_value_and_gradient_s']):.3f} | {1000*float(row['standard_value_s']):.3f} |")
        body+=["","The fused pilot fits a wider quartic mass model using the 1,048,576-LOR common quadrature and an independent "
               "pose sample. Its finite support and count accuracy are evaluated before blind fitting. The configured bound is "
               "reduced if any held-out wide mass probe misses the accuracy tolerances.",""]
    if tiled:
        body+=["","The subset-fused CUDA variant gathers only lines outside the central grid and evaluates those lines on "
               "the outer grid in another kernel. Rays inside the central grid retain their original lookup and derivatives. "
               "This variant was verified with the matched uniform-background condition.",""]
        for row in tiled:
            body.append(f"- {row['phantom']} · {float(row['relative_rate_error']):.4%} rate L2 against the standard lookup, "
                        f"{float(row['small_step_relative_derivative_error']):.2%} derivative L2 against a small-step finite difference.")
    if capture:
        body+=["","The capture probe uses a fixed observed 300k combined-motion frame per qualifying phantom. Random direction offsets "
               "were imposed on the feature estimate at native scales of 0, 3, 6 and 9 mm/degree. Initial TRE is measured after defining "
               "the candidates. The sampled starts give an empirical sensitivity check.",""]
        for (method,),rr in groups(capture,"method").items():
            good=[r for r in rr if r["tre_mm"] and float(r["tre_mm"])<=1.]
            top=max(stats(good,"initial_tre_mm")) if good else np.nan
            body.append(f"- {method} succeeded on {len(good)}/{len(rr)} starts. The largest successful measured initial TRE was {top:.2f} mm.")
    if confirmed:
        body+=["","### Fixed 300k confirmation","",
               "All optimizer settings were frozen before the confirmation. It uses archived repetitions 1–3 at X rotation, Z translation "
               "and combined motion, shared by the five methods. The earlier multi-count pilot used repetition 0.","",
               "| Background | Method | n | Median/P95 TRE mm | ≤1 mm | Median/P95 ms |",
               "|---|---|---:|---:|---:|---:|"]
        for (bg,method),rr in groups(confirmed,"bg","method").items():
            tre=stats(rr,"tre_mm")
            elapsed=stats(rr,"runtime_s")*1000
            p95=float(np.quantile(tre,.95)) if len(tre) else np.nan
            body.append(f"| {bg} | {method} | {len(rr)} | {median(rr,'tre_mm'):.3f}/{p95:.3f} | "
                        f"{sum(tre<=1.)/len(rr):.1%} | {np.median(elapsed):.2f}/{np.quantile(elapsed,.95):.2f} |")
    body+=["","The static validation has two held-out poses per phantom and condition. "
           "A continuous capture-volume boundary cannot be inferred from these observations.","",
           "## Conclusions and gates",""]
    coarse=[r for r in selected if r["stage"]=="Vision600" and r["method"]=="linear"]
    fine=[r for r in selected if r["stage"]=="Vision600_fine" and r["method"]=="linear"]
    ab=[r for r in selected if r["stage"]=="Vision600" and r["method"]=="image_warp_vs_inverse"]
    native=[r for r in selected if r["stage"]=="Vision600" and r["method"]=="scattered"]
    body+=[
        f"1. Discrete projection accuracy. On the combined and boundary poses, fine linear interpolation had "
        f"{median(fine,'relative_l2'):.2%} median projection L2 error against the inverse-LOR teacher. "
        f"Image warping and reprojection differed from that teacher by {median(ab,'relative_l2'):.2%}.",
        f"2. Error source. Refinement reduced linear interpolation error from {median(coarse,'relative_l2'):.2%} to "
        f"{median(fine,'relative_l2'):.2%}, whereas the sampled native scattered method reached {median(native,'relative_l2'):.2%}. "
        "Coverage was a separate total-count failure in the central-grid R1 trial. The extended physical table resolves the "
        "sampled support problem without changing the scanner geometry.",
        "3. Image operations. The pure inference path uses table interpolation and a projection-derived mass model. "
        "The synthetic tables and their one-time stationary calibration use the reconstructed reference. "
        "Feature initialization also reuses an archived image-based setup. Exact sparse, Local Fisher and hybrid diagnostics retain voxel operations.",
           "4. Speed and accuracy. The matched 300k tables compare frame latency and TRE. Reference precomputation, "
        "mass fitting, active GPU memory and archive timing are accounted for separately.",
        "5. Optional DL residual. The measurements isolate support errors and derivative errors, especially at coarser grids. "
        "The conventional refinement and kernel provide the reference for any future correction. This pilot deferred learned correction "
        "and did not fit a pose-regression network.",""]
    for background,label in (("0.0","true-only"),("0.002","matched controlled background")):
        matched=[r for r in motion if r["bg"]==background and r["target"]=="300000" and
                 r["pose"] in ("combined_1","rx_plus5") and r["initializer"] in ("feature","archive")]
        if matched:
            body.append(f"The 300k {label} feature-initialized timing comparison below uses two common archived static poses per phantom.")
            for (method,),rr in groups(matched,"method").items():
                body.append(f"- {method} · {len(rr)} observations, {1000*median(rr,'runtime_s'):.2f} ms median runtime, "
                            f"{median(rr,'tre_mm'):.3f} mm median TRE.")
            body.append("")
    for name,statuses in gates.items():
        body.append(f"- {name} · "+", ".join(f"{label} {'pass' if ok else 'fail'}" for label,ok in statuses.items()))
    for name,measurements in marker("fused_complete").items():
        body.append(f"- {name} fused · {json.dumps(measurements,ensure_ascii=False)}")
    for name,measurements in marker("tiled_fused_complete").items():
        body.append(f"- {name} subset-fused · {json.dumps(measurements,ensure_ascii=False)}")
    body.extend(f"- {name} · {'completed' if passed else 'no completion marker'}" for name,passed in status.items())
    body+=["","The controlled-background cases use a known uniform term at 0.2% of nominal frame counts. "
           "This study uses non-TOF true-coincidence simulations and excludes attenuation, scatter, physical randoms and CT alignment.",
           "", "## Files",""]
    for path in sorted(HERE.glob("*.csv")):
        body.append(f"- [{path.stem}]({path.name})")
    for path in sorted(FIGURES.glob("*.png")):
        body.append(f"- [{path.stem}](figures/{path.name})")
    (HERE/"report.md").write_text("\n".join(body)+"\n")


if __name__=="__main__":
    main()
