"""Mechanism-first Exp. 8 pilot report and matched summaries."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from simulation_environment.common import write_json

HERE=Path(__file__).resolve().parent


def load(name):
    path=HERE/name
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name,rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def by(rows,*keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def values(rows,key):
    return np.array([float(r[key]) for r in rows])


def median(rows,key):
    v=values(rows,key)
    v=v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def summary(rows,timing="runtime_s"):
    e=values(rows,"tre_mm")
    t=values(rows,timing)*1000
    finite=e[np.isfinite(e)]
    return dict(n=len(e),median_tre_mm=np.median(finite) if len(finite) else np.nan,
                p95_tre_mm=np.quantile(finite,.95) if len(finite) else np.nan,
                success_1mm=np.mean(e<=1),finite_rate=np.isfinite(e).mean(),
                median_ms=np.median(t),p95_ms=np.quantile(t,.95),total_seconds=t.sum()/1000)


def plotting(a,audit,traces,temporal,field,matching,figures):
    def save(fig,name):
        fig.savefig(figures/f"{name}.png",dpi=145)
        plt.close(fig)

    if a:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        names=list(dict.fromkeys(r["layout"] for r in a))
        for (case,pose),v in by(a,"phantom","pose").items():
            coords=[names.index(r["layout"]) for r in v]
            axes[0].plot(coords,values(v,"tre_mm"),"o-",label=f"{case} · {pose}")
            axes[1].plot(coords,values(v,"runtime_s"),"o-")
        for ax in axes:
            ax.set(xticks=range(len(names)),xticklabels=names)
            ax.tick_params(axis="x",rotation=25)
        axes[0].set_ylabel("RMS TRE (mm)")
        axes[1].set(yscale="log",ylabel="Optimizer time (s)")
        axes[0].legend(fontsize=7)
        save(fig,"01_representation_ceiling")

    if audit:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for (case,condition),v in by(traces,"phantom","condition").items():
            axes[0].plot(values(v,"optimizer_step"),np.sqrt(values(v,"loss_mse_mm2")),
                         label=f"{case} · {condition}")
        axes[0].set(xlabel="Training steps",ylabel="Training RMS (mm)",yscale="log")
        if traces:
            axes[0].legend(fontsize=7)
        conditions=("small_training","independent_Poisson","independent_reference")
        for i,(case,) in enumerate(sorted(by(audit,"phantom"))):
            rows={r["condition"]:float(r["median_tre_mm"]) for r in audit if r["phantom"]==case}
            axes[1].bar(np.arange(3)+(i-.5)*.34,[rows.get(k,np.nan) for k in conditions],width=.32,label=case)
        axes[1].set(xticks=range(3),xticklabels=("Small train","New Poisson","New reference"),ylabel="Median RMS TRE (mm)")
        axes[1].legend(fontsize=8)
        save(fig,"02_training_audit")

    if temporal:
        names=list(dict.fromkeys(r["trajectory"] for r in temporal))
        fig,axes=plt.subplots(len(names),2,figsize=(11,3.2*len(names)),squeeze=False,layout="constrained")
        for i,trajectory in enumerate(names):
            for j,k in enumerate(("1","3")):
                ax=axes[i,j]
                v=[r for r in temporal if r["trajectory"]==trajectory and r["updates"]==k]
                for (method,),q in by(v,"method").items():
                    ax.plot(values(q,"frame"),values(q,"residual_over_interval_mm"),label=method)
                ax.axhline(1,ls=":",color=".5")
                ax.set(title=f"{trajectory} · {k} updates",xlabel="Frame (1 s)",ylabel="Interval RMS residual (mm)")
        axes[0,-1].legend(fontsize=7)
        save(fig,"03_temporal_tracking")

    preview=HERE/"temporal_image_preview.npz"
    if preview.exists():
        with np.load(preview) as data:
            views=data["views"]
            frame=int(data["frame"])
        fig,axes=plt.subplots(3,6,figsize=(13,6.8),layout="constrained")
        for i,orientation in enumerate(("Sagittal","Coronal","Axial")):
            vmax=float(np.quantile(views[1,i][views[1,i]>0],.99))
            for j,title in enumerate(("PET reference","Moving MLEM","Independent","Previous","Reset","GT aligned")):
                im=views[j,i]
                scale=vmax if j else float(np.quantile(im[im>0],.99))
                ax=axes[i,j]
                ax.imshow(im,origin="lower",extent=(-160,160,-160,160),cmap="inferno",vmin=0,vmax=scale)
                ax.set(xlim=(-110,110),ylim=(-110,110))
                if i==0:
                    ax.set_title(title)
                if j==0:
                    ax.set_ylabel(orientation)
        fig.suptitle(f"BrainWeb sudden · largest midpoint jump at frame {frame} · one update on the same noisy image")
        save(fig,"06_temporal_image_alignment")

    if field:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        names=list(dict.fromkeys(r["method"] for r in field))
        for i,(case,) in enumerate(sorted(by(field,"phantom"))):
            for ax,fieldname in zip(axes,("projection_rel_l2","derivative_rel_l2"),strict=True):
                vals=[median([r for r in field if r["phantom"]==case and r["method"]==name],fieldname) for name in names]
                ax.bar(np.arange(len(names))+(i-.5)*.35,vals,width=.34,label=case)
        for ax,title in zip(axes,("Projection","Motion derivative"),strict=True):
            ax.set(title=title,xticks=range(len(names)),xticklabels=names,ylabel="Median relative L2 error")
            ax.tick_params(axis="x",rotation=23)
        axes[-1].legend(fontsize=8)
        save(fig,"04_nonlinear_projection")

    scored=[r for r in matching if r["method"]!="native_sparse_continuous"]
    if scored:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        names=list(dict.fromkeys(r["method"] for r in scored))
        for ax,fieldname,label in zip(axes,("rank_correlation","tre_mm"),("Spearman vs exact candidate NLL","Selected RMS TRE (mm)"),strict=True):
            ax.bar(range(len(names)),[median([r for r in scored if r["method"]==name],fieldname) for name in names])
            ax.set(xticks=range(len(names)),xticklabels=names,ylabel=label)
            ax.tick_params(axis="x",rotation=24)
        save(fig,"05_matching_cost")


def main():
    a=load("representation_ceiling.csv")
    audit=load("training_audit.csv")
    traces=load("audit_optimization_trace.csv")
    temporal=load("temporal_tracking.csv")
    field=load("nonlinear_projection.csv")
    match=load("matching_cost.csv")
    regression=load("matching_regression.csv")
    figures=HERE/"figures"; figures.mkdir(exist_ok=True)
    plotting(a,audit,traces,temporal,field,match,figures)
    aa=[dict(comparison="static ceiling",method=k,**summary(v)) for (k,),v in by(a,"layout").items()]
    ee=[dict(comparison=f"temporal {trajectory}",method=method,updates=updates,**summary(v),
             interval_rms_mm=float(np.sqrt(np.mean(values(v,"residual_over_interval_mm")**2))),
             final_tre_mm=float(v[-1]["tre_mm"]),failed_updates=sum(r["finite_update"]!="True" for r in v))
        for (trajectory,method,updates),v in by(temporal,"trajectory","method","updates").items()]
    pool=[dict(comparison="temporal pooled",method=method,updates=updates,**summary(v),
               interval_rms_mm=float(np.sqrt(np.mean(values(v,"residual_over_interval_mm")**2))))
          for (method,updates),v in by(temporal,"method","updates").items()]
    dd=[dict(comparison="cached candidate ranking",method=k,**summary(v,"cached_bank_scoring_s"))
        for (k,),v in by(match,"method").items()]
    shared_matching={(r["phantom"],r["pose"],r["seed"]) for r in match}
    shared_ceiling={(r["phantom"],r["pose"],r["seed"]) for r in a}
    rm=[r for r in regression if (r["phantom"],r["pose"],r["seed"]) in shared_matching]
    ra=[r for r in regression if (r["phantom"],r["pose"],r["seed"]) in shared_ceiling]
    if rm:
        dd.append(dict(comparison="same-frame matching baseline",method="Exp7 direct same-reference",**summary(rm)))
    write("accuracy_efficiency.csv",aa+ee+pool+dd+([dict(comparison="same-frame ceiling baseline",
          method="Exp7 direct same-reference",**summary(ra))] if ra else []))
    status={}
    for name,marker,log in (("representation","representation_complete.json","physics.log"),
                            ("audit","audit_complete.json","audit.log"),("temporal","temporal_complete.json","temporal.log"),
                            ("nonlinear","nonlinear_complete.json","nonlinear.log"),("matching","matching_complete.json","matching.log")):
        path=HERE/marker
        if path.exists():
            status[name]="complete"
        else:
            logs=(HERE/log).read_text().splitlines() if (HERE/log).exists() else []
            status[name]=("incomplete "+logs[-1]) if logs else "no completion record"
    gate_path=HERE/"alternatives_gate.json"
    gate=json.loads(gate_path.read_text()) if gate_path.exists() else {}
    write_json(HERE/"progress.json",dict(stages=status,alternatives_gate=gate))
    write_json(HERE/"config.json",dict(count=300000,ceiling_budget=85,
               optimizer="L-BFGS-B analytic",initialization="archived R1 feature Jacobian",
               census_poses=["rz_plus5","combined_2"],temporal_frames=60,temporal_frame_s=1,
               quadrature_max_step_s=.25,temporal_seed=82107,alternatives_seed=82811))
    completed=HERE/"temporal_complete.json"
    temporal_setup=json.loads(completed.read_text()) if completed.exists() else {}
    body=["# Experiment 8 · Motion information and estimation feasibility","",
          "The pilot uses the existing Vision 600 non-TOF scanner and independent stationary reconstructed PET references. "
          "The comparisons below use shared observations within each stage. The native and grouped ceiling uses 4 archived frames at 300k across "
          "two phantoms. Temporal tracking uses the BrainWeb simulation over all three archived 60 s scenarios. "
          "Training audits are phantom-specific. No clinical or population-level conclusions are drawn.","",
          "## A · Representation ceiling","",
          "The native method is exact sparse Poisson. Each grouped method sums expected counts over the same physical bins as its observed counts, "
          "and uses the adjoint of that same grouping. The positive-count term and complete expected-mass term are both evaluated. "
          "Forward mass, adjoint dot products and directional gradients were checked. The 6-DOF solver uses the same data-derived feature-Jacobian "
          "start and 85-evaluation limit. It does not receive the injected direction. Grouped timing includes full streamed projection and "
          "backprojection and is a feasibility cost.","",
          "| Layout | n | Median TRE mm | P95 TRE mm | ≤1 mm | Median time s |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in aa:
        body.append(f"| {r['method']} | {r['n']} | {r['median_tre_mm']:.3f} | {r['p95_tre_mm']:.3f} | "
                    f"{r['success_1mm']:.1%} | {r['median_ms']/1000:.3f} |")
    errors=[float(r["derivative_error"]) for r in a if r["derivative_error"]]
    if errors:
        body.append(f"The largest tested grouped directional-derivative relative error was {max(errors):.2%}.")
    body+=["","## B · Audit of the existing correspondence network","",
           "The worker used the existing CUDA PyTorch environment and Exp. 7 architecture. Training inputs retained the original count "
           "normalization. Independent-repeat tests drew Poisson counts at the same training poses, so their difference probes noise rather "
           "than unseen motion. A second reconstructed reference was then substituted for the same repeat. A clean single-example test verifies "
           "that the code can transmit supervision and memorize a pose. It cannot establish input discriminability by itself.","",
           "| Phantom | Condition | n | Median TRE mm | P95 TRE mm | Translation prediction SD mm |",
           "|---|---|---:|---:|---:|---:|"]
    for r in audit:
        body.append(f"| {r['phantom']} | {r['condition']} | {r['n']} | {float(r['median_tre_mm']):.3f} | "
                    f"{float(r['p95_tre_mm']):.3f} | {float(r['prediction_translation_sd']):.3f} |")
    if traces:
        first=[r for r in traces if r["optimizer_step"]=="1"]
        body.append(f"Encoder gradient norms on the first step ranged from {min(values(first,'encoder_gradient')):.3g} "
                    f"to {max(values(first,'encoder_gradient')):.3g} across the clean and small-set controls.")
        body.append("The audit checked factor-of-two exposure invariance of normalized input, a known +90° rotation, physical translation "
                    "scaling and left composition on a probe point. The CSV records input norms and the encoded reference–moving difference "
                    "for the overfitting controls.")
    body+=["","The learning-curve table includes the recorded 48- and 96-pose validation runs. Larger pose counts were deferred while the "
           "small-set and independent-reference failures remained unresolved.","",
           "## E · One underlying acquisition for all causal policies","",
           "Each one-second interval uses the motion engine's keyframe boundaries and midpoint quadrature at a maximum 0.25 s moving step. "
           "Warped activity is exposure averaged before one linear projection and one Poisson draw. None of the initializers sees previous "
           "ground truth. The reset threshold is the stationary 95th percentile of changes in the feature pose. The midpoint TRE and RMS residual "
           "over the acquisition interval are both recorded. Per-method total time sums its measured frame costs and excludes the shared simulation.","",
           "| Initialization | Updates | Median TRE mm | Interval RMS mm | ≤1 mm | Median ms | P95 ms | Total s |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in pool:
        body.append(f"| {r['method']} | {r['updates']} | {r['median_tre_mm']:.3f} | {r['interval_rms_mm']:.3f} | "
                    f"{r['success_1mm']:.1%} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | {r['total_seconds']:.2f} |")
    recovery=[]
    if temporal:
        from ..exp04_accelerated_estimation.run import metric
        from ..exp03_conventional_comparison.run import EXP1
        points=np.load(EXP1/"shards"/"brainweb"/"tre_points.npy")
        for (name,method,n),rr in by(temporal,"trajectory","method","updates").items():
            order=sorted(rr,key=lambda r:int(r["frame"]))
            gt=np.array([[float(r[f"gt{i}"]) for i in range(6)] for r in order])
            est=np.array([[float(r[f"est{i}"]) for i in range(6)] for r in order])
            motion=np.array([metric(b,a,points)["tre_mm"] for a,b in zip(gt[:-1],gt[1:],strict=True)])
            jump=int(np.argmax(motion))+1
            errors=values(order,"tre_mm")
            candidates=[i for i in range(jump,len(errors)-1) if np.all(errors[i:i+2]<=1)]
            recovery.append(dict(trajectory=name,method=method,updates=n,largest_jump_frame=jump,
                recovery_s=candidates[0]-jump if candidates else "",terminal_tre_mm=errors[-1],
                cumulative_translation_path_error_mm=np.linalg.norm(np.diff(est[:,:3],axis=0),axis=1).sum()-
                                                       np.linalg.norm(np.diff(gt[:,:3],axis=0),axis=1).sum()))
        write("tracking_recovery_and_drift.csv",recovery)
        body+=["","The recovery table starts at the largest adjacent midpoint-pose change and requires two consecutive frames within 1 mm. "
               "It records terminal TRE and signed excess length of the estimated translation path as drift diagnostics."]
        for r in recovery:
            if r["trajectory"]=="sudden" and r["updates"]=="1":
                time=f"{r['recovery_s']} s" if r["recovery_s"]!="" else "unrecovered in the window"
                body.append(f"- Sudden, one-update {r['method']} recovered in {time} and ended at {r['terminal_tre_mm']:.3f} mm TRE.")
        if temporal_setup:
            body.append(f"- The common reconstructed reference took {temporal_setup['reference_reconstruction_s']:.2f} s and "
                        f"Fisher proposal setup took {temporal_setup['fisher_setup_s']:.2f} s.")
        for r in temporal_setup.get("simulation",[]):
            body.append(f"- {r['trajectory']} full comparative replay took {r['total_wall_s']:.1f} s, of which {r['simulation_s']:.1f} s was shared simulation.")
    if (figures/"06_temporal_image_alignment.png").exists():
        body+=["","The image comparison uses the same 300k moving MLEM volume at the largest sudden midpoint jump. "
                "Each pose is applied once after reconstruction for display. The moving and aligned panels share the same display scale."]
    body+=["","## C · Low-dimensional nonlinear response","",
           "The reference-specific models share exact grouped teacher projections. All predicted cells are clipped to nonnegative rates and "
           "their full sum enters the Poisson objective. Unsupported positive observations produce infinite objective values. "
           "The PCA models use 16 modes with quadratic or compact RBF coefficient regression. Directional derivatives use the same finite "
           "difference points for the exact and approximate projections.","",
           "| Method | Projection rel. L2 | Derivative rel. L2 | Finite candidate NLL | Rank vs exact NLL | Exact projection ms | Prediction ms |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for (method,),v in by(field,"method").items():
        rank=median(v,"rank_correlation")
        rank_display=f"{rank:.3f}" if np.isfinite(rank) else "—"
        finite_candidates=int(values(v,"finite_candidates").sum())
        candidate_count=int(values(v,"candidate_count").sum())
        body.append(f"| {method} | {median(v,'projection_rel_l2'):.3f} | {median(v,'derivative_rel_l2'):.3f} | "
                    f"{finite_candidates}/{candidate_count} | {rank_display} | "
                    f"{1000*median(v,'exact_s'):.2f} | {1000*median(v,'predict_s'):.3f} |")
    if field:
        body.append(f"Median reference teacher setup and fitting times were {median(field,'teacher_setup_s'):.2f} s and "
                    f"{median(field,'fitting_s'):.2f} s. The separate reference reconstruction took "
                    f"{median(field,'reference_reconstruction_s'):.2f} s. Finite support and total mass error are recorded per frame.")
    body+=["","## D · Learned matching cost","",
           "Candidates surround the data-derived feature estimate; the injected pose is excluded. All candidate templates are exact grouped "
           "projections. Learned scores use physical marginals and global rate discrepancy, and predict relative NLL, pairwise order, or "
           "whether a training hypothesis generated the observation. This separates ranking accuracy from the cost of generating the bank. GPU batch scoring times "
           "exclude the explicitly measured bank construction, so the cached score is not an end-to-end acceleration claim.","",
           "| Method | n | Rank vs exact | Median TRE mm | ≤1 mm | Cached score ms |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in dd:
        v=[q for q in match if q["method"]==r["method"] and q["rank_correlation"]]
        rank=f"{median(v,'rank_correlation'):.3f}" if v else "—"
        body.append(f"| {r['method']} | {r['n']} | {rank} | {r['median_tre_mm']:.3f} | {r['success_1mm']:.1%} | {r['median_ms']:.3f} |")
    cached=[r for r in match if r["method"]=="exact_bank"]
    if cached:
        body.append(f"The median bank construction time was {median(cached,'bank_setup_s'):.2f} s per frame.")
    body+=["","## Interpretation and priority",""]
    threshold=[r for r in pool if r["median_ms"]<=20 and r["median_tre_mm"]<=.5 and r["success_1mm"]>=.95]
    if threshold:
        body.append("The temporal configurations satisfying all three pilot operating criteria were "+
                    ", ".join(f"{r['method']} with {r['updates']} updates" for r in threshold)+".")
    elif pool:
        body.append("The temporal configurations did not meet all three pilot operating criteria together.")
    operating_points={(r["method"],r["updates"]):r for r in pool}
    if {("reset","1"),("independent","2")}<=operating_points.keys():
        reset,independent=[operating_points[k] for k in (("reset","1"),("independent","2"))]
        body.append(f"One reset-enabled Fisher update gave {reset['median_tre_mm']:.3f} mm median TRE, "
                    f"{reset['success_1mm']:.1%} success and {reset['median_ms']:.2f} ms median frame time. "
                    f"Two independent Fisher updates gave {independent['median_tre_mm']:.3f} mm, "
                    f"{independent['success_1mm']:.1%} and {independent['median_ms']:.2f} ms under the same replay. "
                    f"The median frame-time reduction was {1-reset['median_ms']/independent['median_ms']:.1%}.")
    if ra:
        r=summary(ra)
        matching_keys={(v["phantom"],v["pose"],v["seed"]) for v in ra}
        grouped=[v for v in a if v["layout"]=="16x6x8x5" and (v["phantom"],v["pose"],v["seed"]) in matching_keys]
        if grouped:
            q=summary(grouped)
            body.append(f"On the same {len(grouped)} replay frames with the same reference and 114,240-cell layout, "
                        f"the frozen Exp. 7 direct head had {r['median_tre_mm']:.3f} mm median TRE and exact grouped optimization "
                        f"had {q['median_tre_mm']:.3f} mm. The learned encoder pools the grid internally.")
    if len(a)>4:
        body.append("Comparing an exact optimization with the earlier network at the same grid size separates the information ceiling "
                    "from learned readout error. The audit assesses gradients, memorization and two specific distribution shifts, "
                    "and cannot identify a unique architecture or data cause from two phantoms.")
    for (phantom,),rr in by(audit,"phantom").items():
        trials={r["condition"]:r for r in rr}
        if {"train","small_training","independent_Poisson","independent_reference"}<=trials.keys():
            fit,repeat,swap=[float(trials[k]["median_tre_mm"])
                             for k in ("small_training","independent_Poisson","independent_reference")]
            var=float(trials["train"]["prediction_translation_sd"])
            body.append(f"The frozen {phantom} checkpoint had {var:.2g} mm translation prediction standard deviation on its training set. "
                        f"Retraining on 12 examples gave {fit:.3f} mm median TRE on the fitted counts, {repeat:.3f} mm after resampling "
                        f"only the photons, and {swap:.3f} mm after also changing reconstructed reference. In this controlled check, "
                        "the resampled observations account for the main increase in error.")
    if field:
        best_projection=min(by(field,"method").items(),key=lambda item: median(item[1],"projection_rel_l2"))
        best_derivative=min(by(field,"method").items(),key=lambda item: median(item[1],"derivative_rel_l2"))
        body.append(f"The lowest projection error came from {best_projection[0][0]} "
                    f"({median(best_projection[1],'projection_rel_l2'):.1%}). The lowest derivative error came from "
                    f"{best_derivative[0][0]} ({median(best_derivative[1],'derivative_rel_l2'):.1%}). "
                    "Derivative and candidate ordering errors constrain use in a continuous optimizer.")
    if cached:
        baseline=summary(cached,"cached_bank_scoring_s")
        learned=[r for r in dd if r["method"] not in ("exact_bank","native_sparse_continuous","Exp7 direct same-reference")]
        if learned:
            best=min(learned,key=lambda r:r["median_tre_mm"])
            body.append(f"The lowest learned bank-selection TRE was {best['median_tre_mm']:.3f} mm for {best['method']}. "
                        f"Reranking the same bank by exact NLL gave {baseline['median_tre_mm']:.3f} mm. "
                        "These estimates share the candidate proposal coverage and the cost of building exact projection templates.")
    body+=["","The next priority is independent validation of causal physical warm starts with explicit reset and recovery analysis. "
           "Attenuation, scatter, randoms and CT alignment were outside this pilot. Earlier compact PCI results are for a simplified baseline. "
           "A full DL-HMC++ reproduction was outside the pilot scope.","","## Stage completion",""]
    body.extend(f"- {k} · {v}" for k,v in status.items())
    if gate and not gate["passed"]:
        body.append(f"- Nonlinear and matching gate · {gate['reason']}")
    body+=["","## Files",""]
    body.extend(f"- [{p.stem}]({p.name})" for p in sorted(HERE.glob("*.csv")))
    body.extend(f"- [{p.stem}](figures/{p.name})" for p in sorted(figures.glob("*.png")))
    (HERE/"report.md").write_text("\n".join(body)+"\n")


if __name__=="__main__":
    main()
