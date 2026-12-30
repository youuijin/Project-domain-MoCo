"""Measured budget curves, feature ablations and matched Exp. 4 pilot summaries."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from configuration import snapshot
from simulation_environment.common import read_json, write_json
from ..exp03_conventional_comparison import run as exp3
from .features import ADAPTIVE_CAPS, AXIAL_EDGES, RADIAL_SPLIT, RIDGE, VARIANTS
from .run import BUDGETS, COUNTS, DEADLINES, HERE, RULES, SEED, rows

POINTS=(.5,1.,2.)
FRAMES=(1,10,60,120,600)
FEATURES=tuple(VARIANTS)
PROPOSED=("feature_only","fixed_refinement","adaptive_refinement")
CONVENTIONAL=("MLEM","OSEM","low_resolution","backprojection")
PALETTE=dict(zip(CONVENTIONAL+PROPOSED,("#4477aa","#228877","#7d964c","#ba913d","#8d65ab","#d05e3d","#c52c6d"),strict=True))


def write(path,data):
    fields=list(dict.fromkeys(k for r in data for k in r))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def scalar(data,key):
    return np.array([float(r[key]) for r in data])


def statistic(data,key,q=.5,finite=False):
    values=scalar(data,key)
    if finite:
        values=values[np.isfinite(values)]
    return float(np.quantile(values,q)) if len(values) else np.nan


def group(data,*keys):
    output=defaultdict(list)
    for r in data:
        output[tuple(r[k] for k in keys)].append(r)
    return output


def summarize(items,time="runtime_s"):
    tre=scalar(items,"tre_mm")
    finite=np.isfinite(tre)
    summary=dict(trials=len(items),finite_rate=float(finite.mean()),failure_rate=float(1-finite.mean()),
                 median_tre_mm=statistic(items,"tre_mm",finite=True),p95_tre_mm=statistic(items,"tre_mm",.95,True),
                 median_ms=1000*statistic(items,time),p95_ms=1000*statistic(items,time,.95),
                 translation_mm=statistic(items,"translation_error_mm",finite=True),
                 rotation_deg=statistic(items,"rotation_geodesic_deg",finite=True))
    summary.update({f"success_{cut:g}mm":float(np.mean(tre<=cut)) for cut in POINTS})
    if "trigger" in items[0]:
        summary["refinement_fraction"]=np.mean([r["trigger"]=="True" for r in items])
    return summary


def key(r):
    return r["phantom"],r["pose"],int(r["target"]),int(r["repeat"]),int(r["seed"])


def paired_data(new,conventional):
    cov={key(r) for r in conventional}
    assert cov.issubset({key(r) for r in new})
    matched=[r for r in new if key(r) in cov]+conventional
    outcomes=group(matched,"phantom","pose","target","repeat","seed")
    for records in outcomes.values():
        assert {r["method"] for r in records}==set(PROPOSED+CONVENTIONAL)
        assert len({r["observed"] for r in records})==1
    return matched


def historical(matched):
    chosen=read_json(exp3.HERE/"config.json")["primary_settings"]
    mapping={
        ("B1_MLEM",f"i{chosen['mlem_iterations']}"):"MLEM",
        ("B2_OSEM",f"s{chosen['subsets']}_i{chosen['osem_iterations']}"):"OSEM",
        ("B3_LowRes",f"{chosen['lowres_primary_spacing']}mm_i{chosen['lowres_iterations']}"):"low_resolution",
        ("B4_Backprojection","normalized"):"backprojection",
        ("B5_Feature","regularized_ls"):"exp03_feature",
        ("B7_Sparse","identity"):"exp03_exact",
        ("B8_FeatureSparse","jacobian"):"exp03_feature_exact",
    }
    shared={key(r):r for r in matched}
    result=[]
    for r in rows(exp3.HERE/"results"/"motion_estimation.csv"):
        pair=r["method"],r["configuration"]
        if r["reference"]!="R1" or float(r["background_fraction"]) or pair not in mapping or key(r) not in shared:
            continue
        assert r["observed"]==shared[key(r)]["observed"]
        result.append({**r,"method":mapping[pair],"runtime_s":r["end_to_end_s"]})
    assert len(result)==len(shared)*len(mapping)
    return result


def matched_accuracy(summary):
    output=[]
    for count in COUNTS:
        here=[r for r in summary if int(r["target"])==count and r["source"]=="paired_pilot"]
        for cut in POINTS:
            for minimum in (.8,.95):
                label=f"success_{cut:g}mm"
                chosen={}
                for domain,methods in (("image",CONVENTIONAL),("projection",PROPOSED)):
                    eligible=[r for r in here if r["method"] in methods and r[label]>=minimum]
                    chosen[domain]=min(eligible,key=lambda r:r["median_ms"],default={})
                a,b=chosen["image"],chosen["projection"]
                output.append(dict(target=count,tolerance_mm=cut,minimum_success=minimum,image=a.get("method",""),
                                   projection=b.get("method",""),image_ms=a.get("median_ms",""),
                                   projection_ms=b.get("median_ms",""),image_success=a.get(label,""),
                                   projection_success=b.get(label,""),speedup=a["median_ms"]/b["median_ms"] if a and b else ""))
    return output


def matched_runtime(summary):
    result=[]
    for count in COUNTS:
        for budget in (10,30,60,100,200):
            for source,methods in (("image",CONVENTIONAL),("projection",PROPOSED)):
                best=min((r for r in summary if int(r["target"])==count and r["source"]=="paired_pilot" and
                          r["method"] in methods and r["median_ms"]<=budget and r["finite_rate"]>=.8),
                         key=lambda r:r["median_tre_mm"],default={})
                result.append(dict(target=count,budget_ms=budget,domain=source,method=best.get("method",""),
                                   median_tre_mm=best.get("median_tre_mm",""),median_ms=best.get("median_ms","")))
    return result


def cumulative(matched,native_sensitivity):
    result=[]
    for (case,method),v in group(matched,"phantom","method").items():
        first=v[0]
        runtime=scalar(v,"runtime_s")
        scan=float(first["scanner_setup_s"])
        ref=float(first["reference_s"])
        specific=float(first["method_setup_s"])
        for n in FRAMES:
            result.append(dict(phantom=case,method=method,frames=n,observations=len(runtime),scanner_s=scan,
                               reference_s=ref,method_setup_s=specific,native_sensitivity_compute_s=native_sensitivity,
                               measured_sum_s=scan+ref+specific+runtime[:n].sum() if n<=len(runtime) else "",
                               projected_s=scan+ref+specific+n*float(runtime.mean()),
                               projected_cold_native_s=scan+native_sensitivity+ref+specific+n*float(runtime.mean()),
                               projected_with_model_rebuild_s=scan+ref+n*(specific+float(runtime.mean()))))
    return result


class Figures:
    def __init__(self,out):
        self.path=out/"figures"
        self.path.mkdir(exist_ok=True)

    def save(self,fig,name,title):
        fig.suptitle(title)
        fig.savefig(self.path/f"{name}.png",dpi=150)
        plt.close(fig)


def budget_figures(figs,budget,actual,gradtrace):
    base=[r for r in budget if r["split"]=="test" and r["target"]=="300000" and
          r["group"]=="numerical" and r["criterion"]=="evaluations"]
    colors={"identity":"#456ca1","cod":"#8b5b9e","jacobian":"#cc6448"}
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for (start,),v in group(base,"initializer").items():
        chunks=group(v,"limit")
        ax.plot(BUDGETS,[statistic(chunks[str(n)],"tre_mm",finite=True) for n in BUDGETS],"o-",
                label=start,color=colors[start])
    ax.set(xlabel="Objective evaluation budget",ylabel="Median RMS TRE (mm)")
    ax.legend()
    figs.save(fig,"01_evaluation_budget","Numerical L-BFGS-B · 300k replay · R1")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for (method,),v in group([r for r in gradtrace if r["bg"]=="0.0"],"method").items():
        traces=group(v,"phantom","seed")
        t=np.arange(10,251,10)/1000
        y=[]
        for instant in t:
            values=[]
            for items in traces.values():
                ready=[r for r in items if float(r["runtime_s"])<=instant]
                values.append(float(ready[-1]["best_tre_mm"]) if ready else np.nan)
            values=np.array(values)
            y.append(np.median(values[np.isfinite(values)]) if np.isfinite(values).any() else np.nan)
        ax.plot(t*1000,y,label=method)
    ax.set(xlabel="Elapsed optimizer time (ms)",ylabel="Median RMS TRE of best objective pose (mm)")
    ax.legend()
    figs.save(fig,"02_elapsed_time","Paired 300k gradient timing · R1 true-only")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for start,v in sorted(group(actual,"initializer").items()):
        chunks=group(v,"limit")
        pairs=[(statistic(chunks[str(s)],"runtime_s")*1000,statistic(chunks[str(s)],"tre_mm",finite=True)) for s in DEADLINES]
        ax.plot(*zip(*pairs),"o-",label=f"{start[0]} · deadline")
    combined=[r for r in budget if r["criterion"]=="time_actual"]
    ax.scatter([statistic(combined,"runtime_s")*1000],[statistic(combined,"tre_mm",finite=True)],
               marker="D",label="Combined stop · Jacobian")
    ax.axvline(60,color=".5",ls=":")
    ax.set(xlabel="Actual median elapsed (ms)",ylabel="Median RMS TRE (mm)")
    ax.legend(fontsize=8)
    figs.save(fig,"03_early_stopping","Strict evaluation-level deadlines · 300k replay")


def gradient_figures(figs,validation,runtime):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    valid=[r for r in validation if r["finite"]=="True" and r["design"]=="components"]
    for field,label in (("analytic_rel_error","Analytic"),("image_fd_rel_error","Image FD")):
        by=group([r for r in valid if r["case"].startswith("toy")],"step")
        steps=sorted(float(k[0]) for k in by)
        axes[0].plot(steps,[statistic(by[str(n)],field) for n in steps],"o-",label=label)
    axes[0].set(xlabel="Central difference step (mm / degree)",ylabel="Relative gradient error",yscale="log")
    axes[0].legend()
    for (method,),v in group([r for r in runtime if r["bg"]=="0.0" and r["limit_s"]],"method").items():
        deadlines=sorted(group(v,"limit_s").items(),key=lambda a:float(a[0][0]))
        axes[1].plot([1000*statistic(x,"end_to_end_s") for _,x in deadlines],
                     [statistic(x,"tre_mm",finite=True) for _,x in deadlines],"o-",label=method)
    axes[1].set(xlabel="Actual median optimizer + preparation (ms)",ylabel="Median RMS TRE (mm)")
    axes[1].legend()
    figs.save(fig,"04_gradient_comparison","Small geometry agreement and 300k time-matched comparison")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    hold=[r for r in runtime if r["bg"]=="0.0" and r["limit_s"]=="0.06"]
    methods=("numerical","image_fd","analytic")
    bottom=np.zeros(len(methods))
    for field,label in (("preprocess_s","Preparation"),("warp_s","Warp"),("forward_s","Forward"),
                        ("backward_s","Adjoint"),("derivative_s","Warp derivative"),("likelihood_s","Likelihood"),
                        ("optimizer_s","Optimizer overhead")):
        values=np.array([1000*statistic([r for r in hold if r["method"]==m],field) for m in methods])
        ax.bar(methods,values,bottom=bottom,label=label)
        bottom+=values
    ax.legend(ncols=3,fontsize=8)
    ax.set(ylabel="Component medians (ms)")
    figs.save(fig,"05_gradient_runtime","60 ms optimizer deadline · 300k true-only")


def feature_figures(figs,features,new):
    chosen=[r for r in features if r["split"]=="test" and r["target"]=="300000" and
            r["estimator"]=="ridge_025" and r["family"]!="trajectory"]
    groups=group(chosen,"phantom","variant")
    case_names=sorted({r["phantom"] for r in chosen})
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    x=np.arange(len(FEATURES))
    for i,case in enumerate(case_names):
        y=[statistic(groups[case,name],"tre_mm") for name in FEATURES]
        ax.bar(x+(i-.5)*.34,y,width=.32,label=case)
    ax.set(xticks=x,xticklabels=FEATURES,ylabel="Median RMS TRE (mm)")
    ax.tick_params(axis="x",labelrotation=24)
    ax.legend()
    figs.save(fig,"06_feature_ablation","Feature ablation · 300k · common ridge setting")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for case in case_names:
        for name in FEATURES:
            v=groups[case,name]
            dim=int(v[0]["dimension"])
            value=statistic(v,"tre_mm")
            ax.scatter(dim,value,label=case if name==FEATURES[0] else None)
            if case==case_names[0]:
                ax.annotate(name,(dim,value),xytext=(3,2),textcoords="offset points",fontsize=7)
    ax.set(xlabel="Feature dimension",ylabel="Median RMS TRE (mm)")
    ax.legend()
    figs.save(fig,"07_feature_dimension","Dimension versus accuracy · 300k · R1")
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    selected=[r for r in new if int(r["target"])==300000 and r["family"] in ("rotation","translation","independent_combined")]
    for ax,field,label in zip(axes,("translation_error_mm","rotation_geodesic_deg"),("Translation error (mm)","Rotation error (°)"),strict=True):
        for i,method in enumerate(PROPOSED):
            family=("translation","rotation","independent_combined")
            vals=[statistic([r for r in selected if r["method"]==method and r["family"]==n],field) for n in family]
            ax.bar(np.arange(3)+(i-1)*.24,vals,width=.22,label=method,color=PALETTE[method])
            ax.set(xticks=range(3),xticklabels=("Translation","Rotation","Combined"),ylabel=label)
    axes[-1].legend(fontsize=7)
    figs.save(fig,"08_motion_error","Translation and rotation error · 300k held-out")


def outcomes_figures(figs,new,summary,accuracy,costs):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,case in zip(axes,sorted({r["phantom"] for r in new}),strict=True):
        chosen=[r for r in new if r["phantom"]==case and r["target"]=="300000"]
        for i,method in enumerate(PROPOSED):
            rs=summarize([r for r in chosen if r["method"]==method])
            ax.bar(np.arange(2)+(i-1)*.24,[rs["refinement_fraction"],rs["success_1mm"]],width=.22,
                   label=method,color=PALETTE[method])
        ax.set(title=case,ylim=(0,1.05),xticks=range(2),xticklabels=("Refined","TRE ≤ 1 mm"),ylabel="Fraction")
    axes[-1].legend(fontsize=7)
    figs.save(fig,"09_selective_refinement","Frozen policy · 300k held-out")
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True,layout="constrained")
    for ax,count in zip(axes,COUNTS,strict=True):
        available=[r for r in summary if r["source"]=="paired_pilot" and int(r["target"])==count]
        for r in available:
            ax.scatter(r["median_ms"],r["median_tre_mm"],color=PALETTE[r["method"]],label=r["method"])
        frontier=[]
        for r in sorted(available,key=lambda x:(x["median_ms"],x["median_tre_mm"])):
            if not frontier or r["median_tre_mm"]<frontier[-1]["median_tre_mm"]:
                frontier.append(r)
        ax.plot([r["median_ms"] for r in frontier],[r["median_tre_mm"] for r in frontier],
                color=".4",linestyle=":",linewidth=1)
        ax.set(title=f"{count:,}",xscale="log",yscale="log",xlabel="Median frame time (ms)")
        ax.axvline(60,color=".65",ls=":")
        ax.axhline(.5,color=".65",ls=":")
    axes[0].set_ylabel("Median RMS TRE (mm)")
    axes[-1].legend(fontsize=7)
    figs.save(fig,"10_accuracy_runtime","Conventional and proposed methods · identical inputs")
    fig,axes=plt.subplots(2,3,figsize=(11,6.2),sharey="row",layout="constrained")
    for i,count in enumerate(COUNTS):
        ax=axes[0,i]
        for side,mark in (("image","o"),("projection","s")):
            r=[v for v in accuracy if v["target"]==count and v["minimum_success"]==.8 and v[side]]
            ax.plot([v["tolerance_mm"] for v in r],[v[f"{side}_ms"] for v in r],marker=mark,ls="",label=side)
            for item in r:
                align="right" if item["tolerance_mm"]==2 else "left"
                ax.annotate(f"{item[f'{side}_success']:.0%}",(item["tolerance_mm"],item[f"{side}_ms"]),
                            xytext=(0,5),ha=align,textcoords="offset points",fontsize=8)
        ax.set(title=f"{count:,}",xticks=POINTS,xlim=(.3,2.2))
        matched=[r for r in accuracy if r["target"]==count and r["minimum_success"]==.8 and r["speedup"]!=""]
        axes[1,i].axhline(1,color=".6",linestyle=":")
        axes[1,i].scatter([r["tolerance_mm"] for r in matched],[r["speedup"] for r in matched],color="#8d65ab")
        if not matched:
            axes[1,i].text(.5,.5,"No match",transform=axes[1,i].transAxes,ha="center")
        axes[1,i].set(xticks=POINTS,xlim=(.3,2.2),xlabel="TRE threshold (mm)")
    axes[0,0].set(yscale="log",ylabel="Fastest median time (ms)")
    axes[1,0].set(yscale="log",ylabel="Image time / projection time")
    axes[0,-1].legend(fontsize=8)
    figs.save(fig,"11_matched_accuracy","Speed and accuracy at ≥80% observed success")
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for ax,case in zip(axes,sorted({r["phantom"] for r in costs}),strict=True):
        for (method,),v in group([r for r in costs if r["phantom"]==case],"method").items():
            ax.plot([r["frames"] for r in v],[r["projected_s"] for r in v],color=PALETTE[method],label=method)
            measured=[r for r in v if r["measured_sum_s"]!=""]
            ax.scatter([r["frames"] for r in measured],[r["measured_sum_s"] for r in measured],color=PALETTE[method],s=18)
        ax.set(title=case,xscale="log",yscale="log",xlabel="Number of frames")
    axes[0].set_ylabel("Cumulative time (s)")
    axes[-1].legend(fontsize=7)
    figs.save(fig,"12_cumulative_runtime","Reference and method setup included · spots measured, lines extrapolated")


def report(out,policies,summary,delta,accuracy,budget,actual,validation,runtime,features,new,matched,costs):
    nframes=len({key(r) for r in matched})
    pure300=[r for r in summary if r["target"]=="300000" and r["source"]=="paired_pilot"]
    targets=[r["method"] for r in pure300 if r["median_ms"]<=60 and r["median_tre_mm"]<=.5 and r["success_1mm"]>=.95]
    angles=[r for r in validation if r["finite"]=="True" and r["design"]=="components" and r["step"]=="0.05"]
    small=[r for r in angles if r["case"].startswith("toy")]
    full=[r for r in angles if not r["case"].startswith("toy")]
    true_runtime=[r for r in runtime if r["bg"]=="0.0" and r["limit_s"]=="0.06"]
    trace_audit=rows(out/"exp03_trace_audit.csv")
    hits=[int(r["later_evaluations"]) for r in trace_audit if r["tolerance_mm"]=="1.0" and r["later_evaluations"]]
    oracle=rows(out/"oracle_comparison.csv")
    r0=sum(r["finite"]=="True" for r in oracle if r["method"]=="original_feature_refine")
    counts={n:sum(k[2]==n for k in {key(r) for r in matched}) for n in COUNTS}
    body=[
        "# Experiment 4 · Accelerated projection-based motion estimation","",
        f"The paired pilot used {nframes} seed-replayed observations for the image-versus-projection summary "
        f"({counts[30000]} at 30k, {counts[300000]} at 300k, {counts[1500000]} at 1.5M). "
        "All were regenerated with the archived Exp. 3 seeds and checked against their archived total counts. "
        "The original occupied-bin arrays were unavailable for a bitwise check. Within this pilot the paired methods "
        "used the same occupied-bin arrays. The refiner and feature family were selected before evaluating "
        "the held-out repetitions. Development poses were different from the test poses. Gradient comparison used repeats "
        "0 and 1, and the selective-refinement pilot used repeats 2 through 4 for the static conditions. "
        "The sudden, gradual and complex trajectories "
        "were represented by one archived pose each per phantom.","",
        "The common environment was Vision 600 fully 3D non-TOF and independent stationary 9M PET reference per phantom. "
        "Oracle comparisons and 0.2% numerical background support checks are tabulated independently. "
        "The background model is spatially uniform across valid LORs. Attenuation, scatter, randoms and CT alignment were omitted.","",
        "## Target operating point","",
        f"The research targets were median time ≤60 ms, median TRE ≤0.5 mm and ≥95% of frames at ≤1 mm TRE. "
        +(f"The 300k configurations that satisfied all three pilot targets were {', '.join(targets)}."
          if targets else "No tested 300k configuration met all three targets together."),"",
        "| 300k method | Frames | Median time (ms) | P95 time (ms) | Median TRE (mm) | P95 TRE (mm) | ≤1 mm | Refined |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(pure300,key=lambda x:(CONVENTIONAL+PROPOSED).index(x["method"])):
        frac=f"{r['refinement_fraction']:.0%}" if "refinement_fraction" in r else "—"
        body.append(f"| {r['method']} | {r['trials']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
                    f"{r['median_tre_mm']:.3f} | {r['p95_tre_mm']:.3f} | {r['success_1mm']:.1%} | {frac} |")
    body+=["","## Evaluation budgets and gradients","",
           f"Exp. 3 saved traces that first reached 1 mm TRE had a median {np.median(hits):g} later objective calls "
           "when pooled over the archived trace conditions. That is a retrospective TRE diagnostic. Evaluation-budget prefix "
           "comparisons retained the best finite objective actually evaluated. The separate deadline replay stopped at the next "
           "evaluation boundary and recorded the overshoot. Optimizer-accepted iterations and numerical gradient calls are "
           "counted independently. Relative objective change, parameter update, gradient norm, consecutive small changes and "
           "their combined rule were compared on independent development poses. The combined fixed rule used two successive "
           "small relative improvements plus a small update or gradient norm.",""]
    for n in (7,21,50,100,200):
        v=[r for r in budget if r["split"]=="test" and r["target"]=="300000" and r["initializer"]=="jacobian" and
           r["criterion"]=="evaluations" and r["group"]=="numerical" and int(r["limit"])==n]
        body.append(f"A {n}-evaluation ceiling produced {1000*statistic(v,'runtime_s'):.1f} ms median optimizer time "
                    f"and {statistic(v,'tre_mm',finite=True):.3f} mm median TRE on the 300k Jacobian-initialized subset.")
    for cap in (.010,.060):
        v=[r for r in actual if float(r["limit"])==cap]
        body.append(f"The {1000*cap:g} ms numerical optimizer deadline had {1000*statistic(v,'overshoot_s'):.1f} ms "
                    f"median overrun and {1000*statistic(v,'overshoot_s',.95):.1f} ms P95 overrun across replayed initializers.")
    body+=["",f"At a 0.05 mm/degree central difference step, the maximum relative component-vector error was "
           f"{max(scalar(small,'analytic_rel_error')):.2%} for the analytic toy checks and "
           f"{max(scalar(full,'analytic_rel_error')):.2%} for the full-geometry checks. These include positive-background "
           "and pure model comparisons. Directions, translations, rotations, combined poses and multiple finite-difference "
           "steps are in the validation table. The trilinear derivative uses symmetric slopes at interior knots, zero outside "
           "support and one-sided slopes at the outer in-grid edge. The derivative is undefined at a discontinuous padding edge "
           "and is left undefined for non-finite likelihood. Both adjoint methods use one occupied-LOR forward projection and "
           "one occupied-LOR backprojection per finite evaluation. The image finite difference variant uses twelve additional warps.","",
           "| R1 300k · 60 ms optimizer cap | Median end-to-end (ms) | Median TRE (mm) | Median evals | Median overrun (ms) |",
           "|---|---:|---:|---:|---:|"]
    for (method,),v in group(true_runtime,"method").items():
        body.append(f"| {method} | {1000*statistic(v,'end_to_end_s'):.2f} | {statistic(v,'tre_mm',finite=True):.3f} | "
                    f"{statistic(v,'evaluations'):.0f} | {1000*statistic(v,'overshoot_s'):.2f} |")
    full_budget=group([r for r in runtime if r["bg"]=="0.0" and not r["limit_s"]],"method")
    a,b=full_budget["numerical",],full_budget["analytic",]
    body+=["",f"With the full 200-evaluation ceiling, numerical and analytic median elapsed times were "
           f"{1000*statistic(a,'end_to_end_s'):.1f} and {1000*statistic(b,'end_to_end_s'):.1f} ms. Their corresponding "
           f"median TREs were {statistic(a,'tre_mm',finite=True):.3f} and {statistic(b,'tre_mm',finite=True):.3f} mm."]
    body+=["","## Features and adaptive refinement","",
           "The 3D midpoint moments were computed directly on the measured occupied LORs. Exp. 2 retained 92–98% of Ry "
           "information under angular ×4 pooling and 99–100% when retaining signed ring difference. Its axial-midpoint-only "
           "representation retained 44–62% of Ry information. The ablation kept separate angular sectors, axial midpoint bands "
           "and geometry regions based on physical transverse line distance and signed ring difference. Regional blocks use "
           "count fraction, centroid and covariance. Third-order moments are centralized globally.","",
           "Noise covariance was fit from 64 parametric Poisson samples around each reconstructed reference, standardized "
           "with 15% correlation shrinkage, and scaled by exposure for residual and uncertainty. Three ridge strengths, "
           "weighted least squares and a local quadratic model were compared. Reference projections were streamed exactly, "
           "and their global moments were checked against the original scanner implementation. The fixed variant uses a "
           "60 ms deadline. The adaptive variant chooses its trigger and one of 60, 100 or 200 ms on development data. "
           "Both variants reuse the first scored pose in the optimizer and use the same gradient method. "
           "Likelihood improvement and final update are diagnostics of an already-running refinement. They were measured "
           "on development frames and incur an objective call if used as a pre-refinement trigger.",""]
    for case,p in policies.items():
        body.append(f"{case} selected {p['variant']}/{p['estimator']} and {p['optimizer']} on independent data. "
                    f"Its frozen trigger used {p['indicator']} at {p['threshold']} with a {1000*p['adaptive_cap_s']:g} ms cap. "
                    f"Reference feature model construction took {p['deterministic_feature_s']:.2f} s and noise calibration "
                    f"took {p['noise_calibration_s']:.2f} s. Reference reconstruction took {p['reference_s']:.2f} s.")
        v=[r for r in features if r["phantom"]==case and r["split"]=="test" and r["target"]=="300000"
           and r["estimator"]=="ridge_025" and r["family"]!="trajectory"]
        by=group(v,"variant")
        best=min(by,key=lambda k:statistic(by[k],"tre_mm"))
        body.append(f"With the same ridge setting at 300k, {case}'s global covariance had "
                    f"{statistic(by['covariance',],'tre_mm'):.3f} mm median TRE. "
                    f"{best[0]} had the lowest ablation median ({statistic(by[best],'tre_mm'):.3f} mm).")
    diagnostics=[r for r in rows(out/"decision_calibration.csv") if r["target"]=="300000"]
    gain=scalar(diagnostics,"feature_tre_mm")-scalar(diagnostics,"refined_tre_mm")
    checks=[]
    for field in ("residual","uncertainty","condition","likelihood_improvement","last_update"):
        score=scalar(diagnostics,field)
        finite=np.isfinite(score)&np.isfinite(gain)
        if finite.sum()>=3 and np.ptp(score[finite])>0 and np.ptp(gain[finite])>0:
            checks.append(f"{field} {spearmanr(score[finite],gain[finite]).statistic:.2f}")
    body.append("Development Spearman correlations with refinement TRE improvement were "
                +(", ".join(checks) if checks else "undefined for the available diagnostic values")+".")
    body+=["",f"The separate oracle refinement yielded finite objective solutions on {r0}/6 representative frames. "
           "All TRE threshold success rates keep failed frames in the denominator. Median and P95 TRE are computed among "
           "finite pose estimates. The held-out sample is a pilot and does not establish a clinical tolerance or a population-level guarantee.","",
           "## Baseline remeasurement and total cost","",
           "Conventional methods used Exp. 3's development-selected settings. The remeasurement included EM support "
           "mask and denominator allocation in preprocessing and rebuilt the reference registration caches. "
           "The archived paired timings are available alongside the new measurements. Runtime summaries include projection "
           "preparation and feature extraction at the relevant stage. Common scanner setup and reference and method-specific "
           "precomputations are separately listed in the cumulative table.",""]
    for r in delta:
        body.append(f"At 300k, {r['method']} had archived median {r['archived_ms']:.2f} ms and current "
                    f"median {r['new_ms']:.2f} ms on the same observations. This is a fresh run with current GPU timing.")
    matched_target=[r for r in accuracy if r["target"]==300000 and r["tolerance_mm"]==1. and r["minimum_success"]==.8][0]
    if matched_target["speedup"]!="":
        body.append(f"At ≥80% success within 1 mm, the fastest eligible 300k conventional and projection methods took "
                    f"{matched_target['image_ms']:.2f} and {matched_target['projection_ms']:.2f} ms. Their success rates were "
                    f"{matched_target['image_success']:.1%} and {matched_target['projection_success']:.1%}.")
    else:
        body.append("The pilot did not supply an eligible method from both classes at the 300k, 1 mm and 80% operating point.")
    for methods in (CONVENTIONAL,PROPOSED):
        best=min((r for r in pure300 if r["method"] in methods and r["median_ms"]<=60),
                 key=lambda r:r["median_tre_mm"],default=None)
        if best:
            body.append(f"At a matched median budget of 60 ms, {best['method']} was the most accurate eligible method "
                        f"in its class at {best['median_tre_mm']:.3f} mm median TRE.")
    for (case,),items in group([r for r in costs if r["method"]=="adaptive_refinement"],"phantom").items():
        r=next(x for x in items if x["frames"]==600)
        body.append(f"For {case}, adaptive refinement projects to {r['projected_s']:.1f} s over 600 frames with a reusable "
                    f"reference-specific model, and {r['projected_with_model_rebuild_s']:.1f} s when rebuilding it per frame.")
    body+=["","Cumulative observed values sum measured components for the available paired workload. Larger workloads are "
           "extrapolated with the measured mixed-count frame mean. The no-reuse scenario rebuilds method precomputation "
           "for each frame and retains the common reconstructed PET reference. The cold-native-sensitivity column includes "
           f"a separate {costs[0]['native_sensitivity_compute_s']:.2f} s GPU measurement of the full native sensitivity "
           "backprojection. Baseline subset and grid-specific sensitivities are already part of method setup.","",
           "## Implications","",
           "The gradient timing table identifies whether the savings in objective evaluations offset backprojection and "
           "warp-derivative work in actual wall time. The held-out comparative tables expose any accuracy loss from finite "
           "budgets, early stopping and skipped refinement. A future learned initializer can be evaluated by initial TRE, "
           "calibrated failure detection and the number of subsequent exact objective calls. A feature surrogate can be "
           "evaluated on cross-phantom residual calibration before using it to decide when to skip refinement.","",
           ]
    tested=[r for r in new if r["method"]=="adaptive_refinement" and r["target"]=="300000"]
    missed=[r for r in tested if float(r["tre_mm"])>1. or r["finite"]!="True"]
    for (case,family),items in sorted(group(missed,"phantom","family").items()):
        body.append(f"The 300k adaptive pilot missed the 1 mm operating point on {len(items)} {case} {family} frames.")
    body+=["","## Data and figures",""]
    names=("budget_analysis","deadline_replay","exp03_trace_audit","gradient_validation","gradient_runtime",
           "feature_validation","feature_ablation","decision_calibration","selective_refinement","oracle_comparison","conventional_remeasurement",
           "accuracy_efficiency","matched_accuracy","matched_runtime","cumulative_runtime")
    body.extend(f"- [{n.replace('_',' ')}]({n}.csv)" for n in names)
    body.append("- [Native sensitivity timing and cache validation](native_sensitivity.json)")
    body.extend(f"- [{p.stem.replace('_',' ')}](figures/{p.name})" for p in sorted((out/"figures").glob("*.png")))
    (out/"report.md").write_text("\n".join(body)+"\n")


def main(out):
    assert read_json(out/"ab_complete.json")["status"]=="PASS"
    completion=read_json(out/"pilot_complete.json")
    assert completion["status"]=="PASS"
    policies=completion["policies"]
    new=rows(out/"selective_refinement.csv")
    conventional=rows(out/"conventional_remeasurement.csv")
    matched=paired_data(new,conventional)
    old=historical(matched)
    summary=[]
    for source,v in (("paired_pilot",matched),("exp03_archived",old),("full_projection_pilot",new)):
        for (count,method),items in group(v,"target","method").items():
            summary.append(dict(source=source,target=count,method=method,**summarize(items)))
    write(out/"accuracy_efficiency.csv",summary)
    accuracy=matched_accuracy(summary)
    write(out/"matched_accuracy.csv",accuracy)
    write(out/"matched_runtime.csv",matched_runtime(summary))
    native=read_json(out/"native_sensitivity.json")
    costs=cumulative(matched,native["seconds"])
    write(out/"cumulative_runtime.csv",costs)
    delta=[]
    for method in CONVENTIONAL:
        a,b=[next(r["median_ms"] for r in summary if r["source"]==source and r["target"]=="300000" and r["method"]==method)
             for source in ("exp03_archived","paired_pilot")]
        delta.append(dict(method=method,archived_ms=a,new_ms=b))
    write(out/"conventional_timing_comparison.csv",delta)
    budget=rows(out/"budget_analysis.csv")
    actual=rows(out/"deadline_replay.csv")
    validation=rows(out/"gradient_validation.csv")
    runtime=rows(out/"gradient_runtime.csv")
    features=rows(out/"feature_ablation.csv")
    figs=Figures(out)
    budget_figures(figs,budget,actual,rows(out/"gradient_traces.csv"))
    gradient_figures(figs,validation,runtime)
    feature_figures(figs,features,new)
    outcomes_figures(figs,new,summary,accuracy,costs)
    write_json(out/"config.json",dict(environment=snapshot(),seed=SEED,counts=COUNTS,budgets=BUDGETS,
               time_caps_s=DEADLINES,early_stop=RULES,feature_ridge=RIDGE,axial_midpoint_thresholds_mm=AXIAL_EDGES,
               radial_distance_threshold_mm=RADIAL_SPLIT,ring_difference_thresholds=(-8,9),angular_sectors=4,
               adaptive_caps_s=ADAPTIVE_CAPS,hardware=native["hardware"],
               primary_paired_observations=len({key(r) for r in matched}),policies=policies))
    report(out,policies,summary,delta,accuracy,budget,actual,validation,runtime,features,new,matched,costs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    main(parser.parse_args().output)
