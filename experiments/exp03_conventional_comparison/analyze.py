"""Aggregate the paired pilot, accuracy–efficiency curves, and reference effects."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from configuration import snapshot
from phantom import common_grid
from simulation_environment.common import CASES, read_json, write_json
from visualization import VIEWS, intensity_ax
from .run import CONTROL, COUNTS, HERE, SEED

METHODS=("B1_MLEM","B2_OSEM","B3_LowRes","B4_Backprojection","B5_Feature",
         "B6_Dense","B7_Sparse","B8_FeatureSparse")
COLORS=dict(zip(METHODS,("#4378a6","#009988","#77a658","#b89b37","#9453a5","#a88899","#cd653d","#e31b5d"),strict=True))
LABELS={m:m.split("_",1)[1] for m in METHODS}
METRICS=("translation_error_mm","rotation_geodesic_deg","tre_mm")
TIMES=("preprocess_s","reconstruction_s","registration_s","feature_s","initialization_s","optimization_s","transfer_s")
GROUP=("reference","background_fraction","target","method","configuration")
THRESHOLDS=(.5,1.,2.)
FRAME_COUNTS=(1,10,60,120,600)


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cohort(rows):
    result=defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in GROUP)].append(row)
    return result


def numeric(rows,field):
    return np.array([float(r[field]) for r in rows])


def stats(rows):
    results=[]
    for g,items in cohort(rows).items():
        row=dict(zip(GROUP,g,strict=True))
        total=len(items)
        success=[x for x in items if x["finite"]=="True"]
        tre=numeric(items,"tre_mm")
        finite=tre[np.isfinite(tre)]
        statuses=[x["status"] for x in items]
        row.update(n=total,finite=len(success),finite_rate=len(success)/total,
                   formal_convergence_rate=sum(x["converged"]=="True" for x in items)/total,
                   budget_rate=statuses.count("evaluation budget")/total,
                   failure_rate=1-len(success)/total,
                   nonfinite_objective_fraction=(numeric(items,"nonfinite_objective_evaluations").sum()
                     /max(numeric(items,"objective_evaluations").sum(),1)),
                   median_tre_mm=float(np.median(finite)) if len(finite) else np.nan,
                   p95_tre_mm=float(np.quantile(finite,.95)) if len(finite) else np.nan,
                   max_tre_mm=float(finite.max()) if len(finite) else np.nan,
                   median_end_to_end_s=median(numeric(items,"end_to_end_s")),
                   median_translation_error_mm=median(numeric(success,"translation_error_mm")) if success else np.nan,
                   median_rotation_geodesic_deg=median(numeric(success,"rotation_geodesic_deg")) if success else np.nan)
        row.update({f"success_tre_{a:g}mm":np.count_nonzero(tre<=a)/total for a in THRESHOLDS})
        row.update({f"median_{k}":median(numeric(items,k)) for k in TIMES})
        results.append(row)
    return results


def mark_pareto(table):
    for r in table:
        within=[q for q in table if tuple(q[k] for k in GROUP[:3])==tuple(r[k] for k in GROUP[:3])]
        x,y=r["median_end_to_end_s"],r["median_tre_mm"]
        r["pareto_finite_tre"]=bool(np.isfinite(y) and not any(
            a["median_end_to_end_s"]<=x and a["median_tre_mm"]<=y
            and (a["median_end_to_end_s"]<x or a["median_tre_mm"]<y) for a in within))


def matched_accuracy(table):
    rows=[]
    for ref in ("R0","R1"):
        for bg in (0.,CONTROL):
            for target in COUNTS:
                pool=[r for r in table if r["reference"]==ref and float(r["background_fraction"])==bg
                      and int(r["target"])==target and r["method"] in METHODS and r["method"]!="B6_Dense"]
                for threshold in THRESHOLDS:
                    key=f"success_tre_{threshold:g}mm"
                    classes={"image":[r for r in pool if r["method"] in METHODS[:4]],
                             "projection":[r for r in pool if r["method"] in (METHODS[4],METHODS[6],METHODS[7])]}
                    qualified={k:min([x for x in v if x[key]>=.8],key=lambda r:r["median_end_to_end_s"],default=None)
                               for k,v in classes.items()}
                    row={"reference":ref,"background_fraction":bg,"target":target,"tre_threshold_mm":threshold,
                         "required_success_rate":.8}
                    for k,r in qualified.items():
                        row[f"{k}_method"]=r["method"] if r else ""
                        row[f"{k}_configuration"]=r["configuration"] if r else ""
                        row[f"{k}_median_s"]=r["median_end_to_end_s"] if r else ""
                        row[f"{k}_success_rate"]=r[key] if r else ""
                        row[f"{k}_best_observed_success_rate"]=max((v[key] for v in classes[k]),default=np.nan)
                    row["image_over_projection_speedup"]=(row["image_median_s"]/row["projection_median_s"]
                                                          if all(qualified.values()) else "")
                    rows.append(row)
    return rows


def time_budget(table):
    results=[]
    for ref in ("R0","R1"):
        for count in COUNTS:
            rows=[r for r in table if (r["reference"],float(r["background_fraction"]),int(r["target"]))==(ref,0,count)
                  and r["method"] in METHODS and r["method"]!="B6_Dense" and r["finite_rate"]>=.8]
            for budget in (.025,.05,.1,.25,.5,1.):
                for name,methods in (("image",METHODS[:4]),("projection",(METHODS[4],METHODS[6],METHODS[7]))):
                    group=[q for q in rows if q["method"] in methods and q["median_end_to_end_s"]<=budget]
                    best=min(group,key=lambda r:r["median_tre_mm"]) if group else None
                    results.append({"reference":ref,"target":count,"budget_s":budget,"class":name,
                                    "method":best["method"] if best else "",
                                    "configuration":best["configuration"] if best else "",
                                    "median_tre_mm":best["median_tre_mm"] if best else "",
                                    "finite_rate":best["finite_rate"] if best else ""})
    return results


def reference_comparison(rows):
    out=[]
    index={}
    for r in rows:
        key=tuple(r[k] for k in GROUP[1:])
        group=index.setdefault(key,{})
        group[r["reference"]]=r
    for key,g in index.items():
        a,b=g["R0"],g["R1"]
        out.append({**dict(zip(GROUP[1:],key,strict=True)),
                    "oracle_median_tre_mm":a["median_tre_mm"],"reconstructed_median_tre_mm":b["median_tre_mm"],
                    "median_tre_delta_mm":b["median_tre_mm"]-a["median_tre_mm"],
                    "oracle_finite_rate":a["finite_rate"],"reconstructed_finite_rate":b["finite_rate"],
                    "oracle_success_1mm":a["success_tre_1mm"],"reconstructed_success_1mm":b["success_tre_1mm"],
                    "oracle_runtime_s":a["median_end_to_end_s"],"reconstructed_runtime_s":b["median_end_to_end_s"]})
    return out


def cumulative(rows):
    out=[]
    groups=cohort(rows)
    for row in rows:
        key=tuple("mixed" if k=="target" else row[k] for k in GROUP)
        groups[key].append(row)
    for key,group in groups.items():
        for case in CASES:
            subset=[r for r in group if r["phantom"]==case]
            if not subset: continue
            a=subset[0]
            duration=numeric(subset,"end_to_end_s")
            scan=float(a["scanner_setup_s"])
            ref=float(a["reference_common_s"])
            setup=float(a["method_setup_s"])
            for n in FRAME_COUNTS:
                out.append({**dict(zip(GROUP,key,strict=True)),"phantom":case,"frames":n,"available_frames":len(subset),
                            "scanner_s":scan,"reference_s":ref,"method_setup_s":setup,
                            "measured_seconds":scan+ref+setup+duration[:n].sum() if n<=len(subset) else "",
                            "extrapolated_seconds":scan+ref+setup+n*duration.mean()})
    return out


class Figures:
    def __init__(self,output):
        self.directory=output/"figures"
        self.directory.mkdir(exist_ok=True)

    def save(self,fig,name,title):
        fig.suptitle(title)
        fig.savefig(self.directory/f"{name}.png",dpi=145)
        plt.close(fig)


def preview_images(f,paths):
    grid=common_grid()
    titles={"truth":"Truth (display)","B1_MLEM":"MLEM · 5","B2_OSEM":"OSEM",
            "B3_LowRes":"Low-res · 4 mm","B4_Backprojection":"Norm. BP"}
    labels={"brainweb":"BrainWeb 04","shepp_logan":"Shepp–Logan"}
    cases=[case for case in labels if case in paths]
    for count in COUNTS:
        fig,axes=plt.subplots(3*len(cases),len(titles),figsize=(13,6.5*len(cases)),layout="constrained")
        for block,case in enumerate(cases):
            with np.load(paths[case]/f"preview_{count}.npz") as images:
                for j,(k,label) in enumerate(titles.items()):
                    im=images[k]
                    scale=np.percentile(im[im>0],99)
                    for i,view in enumerate(VIEWS):
                        row=block*len(VIEWS)+i
                        artist=intensity_ax(axes[row,j],im/max(scale,1e-12),grid,view,label if row==0 else None,
                                            norm=plt.Normalize(0,1),limit=112,labels=False)
                        if j==0:
                            axes[row,j].set_ylabel(f"{labels[case]}\n{view[0]}" if i==0 else view[0])
        fig.colorbar(artist,ax=axes,label="Relative to each volume's 99th percentile",shrink=.75)
        fig.supxlabel("Image coordinates (mm)")
        f.save(fig,f"01_frame_reconstruction_{count}",f"Same {count:,}-target noisy combined frame per phantom")
    with np.load(paths["brainweb"]/"preview_300000.npz") as images:
        ref,moving,registered=[images[k] for k in ("reference","B1_MLEM","registered")]
    ref=ref/np.percentile(ref[ref>0],99)
    vmax=np.percentile(moving[moving>0],99)
    moving,registered=moving/vmax,registered/vmax
    views=(("Reference",ref),("Moving",moving),("Registered",registered),("Before difference",moving-ref),("After difference",registered-ref))
    fig,axes=plt.subplots(3,5,figsize=(13,7.5),layout="constrained")
    artists=[]
    for i,view in enumerate(VIEWS):
        for j,(label,im) in enumerate(views):
            artist=intensity_ax(axes[i,j],im,grid,view,label if i==0 else None,
                                cmap="inferno" if j<3 else "RdBu_r",
                                norm=plt.Normalize(0,1) if j<3 else plt.Normalize(-.6,.6),limit=112,labels=False)
            if i==0:
                artists.append(artist)
        axes[i,0].set_ylabel(view[0])
    fig.colorbar(artists[0],ax=axes[:,:3],label="Relative intensity",shrink=.75)
    fig.colorbar(artists[-1],ax=axes[:,3:],label="Relative intensity difference",shrink=.75)
    fig.supxlabel("Image coordinates (mm)")
    f.save(fig,"02_registration","BrainWeb · 300k combined pose · R1 · MLEM 5 + rigid registration")


def choose_primary(settings):
    return {"B1_MLEM":f"i{settings['mlem_iterations']}","B2_OSEM":f"s{settings['subsets']}_i{settings['osem_iterations']}",
            "B3_LowRes":f"{settings['lowres_primary_spacing']}mm_i{settings['lowres_iterations']}",
            "B4_Backprojection":"normalized","B5_Feature":"regularized_ls","B7_Sparse":"identity",
            "B8_FeatureSparse":"jacobian"}


def effort(f,table):
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for n in COUNTS:
        rows=[r for r in table if
              (r["reference"],float(r["background_fraction"]),r["method"],int(r["target"]))==("R1",0,"B1_MLEM",n)]
        rows.sort(key=lambda r:int(r["configuration"][1:]))
        x=[int(r["configuration"][1:]) for r in rows]
        axes[0].plot(x,[r["median_tre_mm"] for r in rows],"o-",label=f"{n:,}")
        axes[1].plot(x,[r["median_end_to_end_s"] for r in rows],"o-")
    axes[0].set(ylabel="Median RMS TRE (mm)",xlabel="MLEM updates")
    axes[1].set(ylabel="Median end-to-end (s)",xlabel="MLEM updates")
    axes[0].legend(fontsize=8)
    f.save(fig,"03_mlem_effort","Reconstruction effort versus accuracy · R1 pure pilot")


def osem_effort(f,development):
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for i,count in enumerate((30_000,300_000)):
        for subsets in (2,4):
            rows=sorted((r for r in development if r["stage"]=="osem" and
                         int(r["count"])==count and int(r["subsets"])==subsets),
                        key=lambda r:int(r["iterations"]))
            updates=[int(r["iterations"])*subsets for r in rows]
            axes[i,0].plot(updates,numeric(rows,"tre_mm"),"o-",label=f"{subsets} subsets")
            axes[i,1].plot(updates,numeric(rows,"seconds"),"o-")
        axes[i,0].set(title=f"{count:,} counts",ylabel="RMS TRE (mm)")
        axes[i,1].set(title=f"{count:,} counts",ylabel="Update + registration time (s)")
    for ax in axes[-1]:
        ax.set_xlabel("Forward calls and backprojection calls (each)")
    axes[0,0].legend()
    f.save(fig,"03_osem_development","OSEM subset and iteration selection · held-out development conditions")


def count_plots(f,primary):
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for ax,key,label in zip(axs,("median_translation_error_mm","median_rotation_geodesic_deg","median_tre_mm"),
                           ("Translation error (mm)","Rotation error (°)","RMS TRE (mm)"),strict=True):
        for method in METHODS:
            g=[r for r in primary if r["reference"]=="R1" and float(r["background_fraction"])==0. and r["method"]==method]
            if not g: continue
            g.sort(key=lambda r:int(r["target"]))
            ax.plot([int(r["target"]) for r in g],[r[key] for r in g],"o-",color=COLORS[method],label=LABELS[method])
        ax.set(xscale="log",xlabel="Moving target counts",ylabel="Median "+label)
    axs[-1].legend(fontsize=7)
    f.save(fig,"04_count_accuracy","Pilot accuracy by count · R1 true-only · finite estimates")


def pareto(f,table):
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True,layout="constrained")
    for i,ref in enumerate(("R0","R1")):
        for j,n in enumerate(COUNTS):
            ax=axes[i,j]
            rows=[r for r in table if (r["reference"],float(r["background_fraction"]),int(r["target"]))
                  ==(ref,0.,n) and r["method"] in METHODS and r["method"]!="B6_Dense"]
            for m in METHODS:
                group=[r for r in rows if r["method"]==m and np.isfinite(r["median_tre_mm"])]
                if group:
                    face=[COLORS[m] if r["finite_rate"]>=.8 else "none" for r in group]
                    ax.scatter([r["median_end_to_end_s"] for r in group],[r["median_tre_mm"] for r in group],
                               s=32,facecolors=face,edgecolors=COLORS[m],label=LABELS[m],alpha=.8)
            front=sorted((r for r in rows if r["pareto_finite_tre"]),key=lambda q:q["median_end_to_end_s"])
            ax.plot([v["median_end_to_end_s"] for v in front],[v["median_tre_mm"] for v in front],
                    color=".32",ls=":",lw=1)
            ax.set(title=f"{ref} · {n:,}",xscale="log",yscale="log")
            if i==1:
                ax.set_xlabel("Median end-to-end (s)")
            if j==0:
                ax.set_ylabel("Median RMS TRE (mm)")
    axes[0,0].legend(fontsize=6,ncol=2)
    f.save(fig,"05_pareto","Accuracy–runtime Pareto · true-only · open markers indicate <80% finite estimates")


def breakdown(f,primary):
    subset=[r for r in primary if (r["reference"],float(r["background_fraction"]),int(r["target"]))==("R1",0,300000)]
    order={m:i for i,m in enumerate(METHODS)}
    subset.sort(key=lambda r:order[r["method"]])
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    bottoms=np.zeros(len(subset))
    for key in TIMES:
        y=np.array([r["median_"+key] for r in subset])
        ax.bar(range(len(y)),y,bottom=bottoms,label=key.replace("_s",""))
        bottoms+=y
    ax.set(xticks=range(len(subset)),xticklabels=[LABELS[r["method"]] for r in subset],ylabel="Seconds")
    ax.legend(fontsize=8,ncol=4)
    f.save(fig,"06_runtime_breakdown","R1 · 300k true-only · component medians")


def paired_plots(f,reference,speed,cumulative_rows,traces,primary):
    fig,axes=plt.subplots(1,3,figsize=(11.8,3.8),sharey=True,layout="constrained")
    positions={threshold:i for i,threshold in enumerate(THRESHOLDS)}
    for ax,count in zip(axes,COUNTS,strict=True):
        r=[q for q in speed if q["reference"]=="R1" and q["background_fraction"]==0 and q["target"]==count]
        eligible=any(v[f"{side}_median_s"]!="" for v in r for side in ("image","projection"))
        for side,marker in (("image","o"),("projection","s")):
            group=[v for v in r if v[f"{side}_median_s"]!=""]
            ax.plot([positions[v["tre_threshold_mm"]] for v in group],[v[f"{side}_median_s"] for v in group],
                    ls="",marker=marker,label=side)
            for v in group:
                label=f"{LABELS[v[f'{side}_method']]}\n{v[f'{side}_success_rate']:.0%}"
                ax.annotate(label,(positions[v["tre_threshold_mm"]],v[f"{side}_median_s"]),
                            xytext=(0,7),ha="center",textcoords="offset points",fontsize=7)
        ax.set(title=f"{count:,} target counts",xticks=list(positions.values()),
               xticklabels=[f"{value:g}" for value in positions],xlim=(-.45,2.45),
               xlabel="TRE success threshold (mm)")
        if not eligible:
            ax.text(.5,.5,"No eligible configuration",transform=ax.transAxes,ha="center")
    axes[0].set_ylabel("Fastest eligible median time (s)")
    if any(len(line.get_ydata()) for ax in axes for line in ax.lines):
        axes[0].set_yscale("log")
        low,high=axes[0].get_ylim()
        axes[0].set_ylim(low,high*1.8)
    axes[0].legend(fontsize=8)
    f.save(fig,"07_matched_accuracy","R1 pure model · ≥80% observed success required · missing points are unmatched")
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,count in zip(axes,(30_000,1_500_000),strict=True):
        groups={r["method"]:r for r in primary if (r["reference"],float(r["background_fraction"]),int(r["target"]))
                ==("R1",0,count)}
        selected=[r for r in reference if (int(r["target"]),float(r["background_fraction"]))==(count,0.)
                  and r["method"] in groups and r["configuration"]==groups[r["method"]]["configuration"]]
        for i,(key,label) in enumerate((("oracle_median_tre_mm","Oracle"),("reconstructed_median_tre_mm","Reconstructed"))):
            x=np.arange(len(selected))+(i-.5)*.36
            ax.bar(x,[v[key] for v in selected],width=.34,label=label)
        ax.set(title=f"{count:,}",xticks=range(len(selected)),
               xticklabels=[LABELS[r["method"]] for r in selected],ylabel="Median RMS TRE (mm)")
        ax.tick_params(axis="x",labelrotation=35,labelsize=7)
    axes[0].legend(fontsize=8)
    f.save(fig,"08_reference_robustness","Matched stationary references · true-only")
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for axs,bg,title in zip(axes,("0.0","0.002"),("True-only, full budget","Controlled support, matched budget"),strict=True):
        groups=defaultdict(list)
        for r in traces:
            if (r["phantom"],r["target"],r["reference"],r["pose"],r["background_fraction"])==(
                "brainweb","300000","R1","combined_1",bg):
                groups[r["method"]].append(r)
        objective_floor=min((float(r["objective"]) for group in groups.values() for r in group
                             if np.isfinite(float(r["objective"]))),default=0.)
        for method,group in groups.items():
            a=numeric(group,"objective")
            if not np.isfinite(a).any():
                axs[0].plot([],[],label=f"{method} (no finite evaluation)")
                continue
            best=np.minimum.accumulate(a)
            valid=np.isfinite(best)
            exit_status=group[0]["termination"].split(":")[-1].strip()
            label=f"{method.replace('_',' ')} ({exit_status})"
            relative=best[valid]-objective_floor+1e-12
            axs[0].plot(numeric(group,"evaluation")[valid],relative,label=label)
            axs[1].plot(numeric(group,"elapsed_s")[valid],relative)
            err=numeric(group,"evaluation_tre_mm")
            order=np.flatnonzero(valid)
            running=[]
            chosen=order[0]
            for j in order:
                if a[j]<a[chosen]:
                    chosen=j
                running.append(err[chosen])
            axs[2].plot(numeric(group,"elapsed_s")[valid],running)
        for ax in axs[:2]:
            ax.set_ylabel("Best objective above common minimum")
            if ax.has_data() and any(len(line.get_ydata()) for line in ax.lines):
                ax.set_yscale("log")
        axs[0].set(title=title,xlabel="Evaluations")
        axs[1].set(xlabel="Elapsed (s)")
        axs[2].set(ylabel="TRE of best objective pose (mm)",xlabel="Elapsed (s)")
        if groups:
            axs[0].legend(fontsize=6)
    f.save(fig,"09_optimization","BrainWeb R1 · 300k combined frame")
    fig,axes=plt.subplots(1,2,figsize=(10.8,4),layout="constrained")
    for j,case in enumerate(CASES):
        ax=axes[j]
        configs={r["method"]:r["configuration"] for r in primary if (r["reference"],float(r["background_fraction"]),
                                                                     int(r["target"]))==("R1",0,300000)}
        by=defaultdict(list)
        for r in cumulative_rows:
            if (r["phantom"],r["reference"],float(r["background_fraction"]),str(r["target"]))==(
                case,"R1",0,"mixed") and configs.get(r["method"])==r["configuration"]:
                by[r["method"]].append(r)
        for m,v in by.items():
            v.sort(key=lambda r:r["frames"])
            ax.plot([r["frames"] for r in v],[r["extrapolated_seconds"] for r in v],
                    "-",color=COLORS[m],label=LABELS[m])
            measured=[r for r in v if r["measured_seconds"]!=""]
            ax.scatter([r["frames"] for r in measured],[r["measured_seconds"] for r in measured],s=18,color=COLORS[m])
        ax.set(title=case,xlabel="Moving frames",ylabel="Cumulative elapsed (s)")
        if by:
            ax.set(xscale="log",yscale="log")
            if j==1:
                ax.legend(fontsize=7)
    f.save(fig,"10_cumulative_runtime","R1 · mixed pilot counts · setup included · points measured, lines extrapolated")


def generate_report(output,table,primary,reference,speed,settings,paths,dense_summary,cumulative_rows):
    main_condition={(int(r["target"]),r["method"]):r for r in primary
                    if r["reference"]=="R1" and float(r["background_fraction"])==0.}
    sparse=main_condition[300_000,"B7_Sparse"]
    mlem=main_condition[300_000,"B1_MLEM"]
    comparison=[]
    for method in ("B2_OSEM","B3_LowRes","B4_Backprojection"):
        r=main_condition[300_000,method]
        comparison.append(f"{LABELS[method]} {r['median_end_to_end_s']:.3f} s / {r['median_tre_mm']:.3f} mm")
    em_state_timed=all(read_json(path/"environment.json").get("em_state_in_preprocessing_timing",False)
                      for path in paths.values())
    timing_note=("" if em_state_timed else
                 "In these pilot runs, EM support-mask and denominator allocation fell between the preprocessing "
                 "and iterative timing intervals. The runner now includes these allocations in preprocessing. ")
    lines=[
        "# Experiment 3 · Conventional and projection-domain motion estimation", "",
        f"At 300k moving counts with a reconstructed PET reference, exact sparse optimization took "
        f"{sparse['median_end_to_end_s']:.3f} s/frame at {sparse['median_tre_mm']:.3f} mm median TRE, "
        f"compared with {mlem['median_end_to_end_s']:.3f} s/frame and {mlem['median_tre_mm']:.3f} mm for "
        f"development-selected MLEM plus registration. Additional median time/error pairs were {', '.join(comparison)}.", "",
        f"This pilot summary covers {len(paths)} completed phantom shard{'s' if len(paths)>1 else ''} "
        "on the unchanged Vision 600 non-TOF geometry. "
        "The main true-only experiment uses eight static conditions and five independent draws per count and phantom. "
        "A separate test across translation, rotation and combined motion uses 0.2% uniform synthetic background. "
        "Three archived trajectory poses are evaluated as held poses at 300k, one draw per phantom, and excluded from the main summaries. "
        "R0 uses the simulated image as an oracle. R1 uses an independent stationary 9M expected-count MLEM reference. "
        "Each comparison uses the same moving observation in every eligible method and both reference conditions.", "",
        "The R1 sparse model uses the measured reference image in its reconstructed count scale and rescales by the nominal "
        "reference and moving exposures. It does not use the GT intensity or a GT reference mask. The Jacobian is recomputed "
        "from that reference. The Oracle feature Jacobian is reused from Exp. 1. Background is a support-control condition "
        "and is not a physical contamination study. No attenuation, scatter, random coincidence, TOF or final motion-corrected "
        "reconstruction is included.", "",
        "## Method selection and timing", "",
        f"Two held-out controlled-background BrainWeb development samples selected {settings['metric'].upper()} with "
        f"{settings['reg_init']} initialization, GPU registration "
        f"at two resolutions and {settings['projection_optimizer']} for the exact sparse objective. "
        f"The B1 display configuration uses {settings['mlem_iterations']} iterations, OSEM uses {settings['subsets']} "
        f"interleaved subsets × {settings['osem_iterations']} iterations, and low-resolution MLEM uses "
        f"{settings['lowres_iterations']} iterations (primary {settings['lowres_primary_spacing']} mm nominal). "
        "The independent pilot retains the entire B1 checkpoint curve and all three nominal low resolutions.", "",
        "Low-resolution grids keep the exact 320 mm FOV. The 3, 4 and 6 mm nominal spacings become approximately "
        "2.991, 4.000 and 5.926 mm. OSEM uses a separate full valid-LOR sensitivity for each subset. "
        "The timing benchmark runs the existing EM updates with a GPU-resident occupied-bin numerator and cached sensitivities "
        "for both MLEM and OSEM. Registration samples fixed physical reference "
        "points and directly maps reference coordinates to the moving scanner. The same GPU registration is used for B1–B4. "
        "Registration uses trilinear interpolation, a fixed-reference mask above 5.5% of smoothed peak intensity, "
        "up to 9,000 samples per level, 3.5 and 1.8 mm Gaussian scales, and bounds of ±18 mm and ±18°. "
        "L-BFGS-B uses a 0.05 mm/degree finite-difference step, relative objective tolerance 1e-10, "
        "projected gradient tolerance 2e-6, and up to seven line-search steps. Registration budgets are 43 and "
        "57 objective evaluations at the two levels. The projected likelihood uses a 100-evaluation budget, "
        "with a 22-evaluation matched dense/sparse benchmark.", "",
        "The scanner sensitivity is loaded from the validated environment. Reference pyramids and subset sensitivities "
        "are reused and their setup costs are listed separately.", "",
        "Repeated timings use GPU 2 sequentially, float32 image/projector data, float64 count totals and CUDA synchronization "
        "at measured boundaries. SciPy optimizer logic runs on CPU with OMP/OpenBLAS limited to two threads. "
        "CUDA projectors were warmed before measurement. Runtime components include any transfer intrinsic to the call. "
        "The transfer column is reserved for standalone transfers. The reconstruction and registration images stay "
        "on the GPU. CPU model is Intel Xeon w7-3565X. GPU model and checkpoint allocation are stored separately. "
        "GPU utilization was checked for card selection and is not a per-trial profile. Per-frame times sum the timed "
        "algorithm components from a common occupied-bin input. Acquisition binning, pilot disk I/O and one-time setup are "
        f"outside those times. {timing_note}Setup is included in the cumulative figures. "
        "Simulation and reference sampling are independently timed.", "",
        "## R1 true-only comparison and robustness", "",
        "| Count | Method | Median TRE (mm) | P95 TRE (mm) | Median frame (s) | Finite / total | ≤1 mm |",
        "|---:|---|---:|---:|---:|---:|---:|"]
    for count in COUNTS:
        subset=[r for r in primary if r["reference"]=="R1" and float(r["background_fraction"])==0. and int(r["target"])==count]
        subset.sort(key=lambda r:METHODS.index(r["method"]))
        for r in subset:
            lines.append(f"| {count:,} | {r['method']} · {r['configuration']} | {r['median_tre_mm']:.3f} | "
                         f"{r['p95_tre_mm']:.3f} | {r['median_end_to_end_s']:.3f} | {r['finite']}/{r['n']} | {r['success_tre_1mm']:.0%} |")
    comparables=[r for r in speed if r["reference"]=="R1" and r["background_fraction"]==0 and r["tre_threshold_mm"]==1.]
    lines += ["", "Median and tail errors summarize finite estimates. Success fractions keep failed trials in their denominator. "
              "The 0.5/1/2 mm TRE operating points are research thresholds. Matched timing compares fastest observed "
              "configurations when both method classes reach at least 80% success. Configuration sweeps and Pareto fronts "
              "are descriptive. The primary rows above were chosen from development settings.", ""]
    for r in comparables:
        count=r["target"]
        if r["image_over_projection_speedup"]=="":
            lines.append(f"At {count:,} counts, one or both classes fell below 80% success at 1 mm TRE.")
        else:
            lines.append(f"At {count:,} counts and the 1 mm operating point, the fastest eligible image configuration was "
                         f"{r['image_method']} / {r['image_configuration']} at {r['image_median_s']:.3f} s and the projection "
                         f"configuration was {r['projection_method']} / {r['projection_configuration']} at "
                         f"{r['projection_median_s']:.3f} s (image/projection {r['image_over_projection_speedup']:.2f}×).")
    for count,threshold in ((300_000,2.),(1_500_000,.5)):
        r=next(item for item in speed if (item["reference"],item["background_fraction"],item["target"],
                                         item["tre_threshold_mm"])==("R1",0,count,threshold))
        if r["image_over_projection_speedup"]!="":
            lines.append(f"At {count:,} counts and {threshold:g} mm, {r['image_method']} reached "
                         f"{r['image_success_rate']:.1%} success in {r['image_median_s']:.3f} s and "
                         f"{r['projection_method']} reached {r['projection_success_rate']:.1%} in "
                         f"{r['projection_median_s']:.3f} s.")
    low=sorted((r for (n,_),r in main_condition.items() if n==30_000),
               key=lambda r:(-r["success_tre_1mm"],r["median_end_to_end_s"]))
    best=low[0]
    lines += ["", f"At 30k, {best['method']}/{best['configuration']} had the highest observed ≤1 mm success "
              f"among the development-selected configurations ({best['success_tre_1mm']:.0%})."]
    lines += ["", "## Reference fidelity and computational bottlenecks", ""]
    configs={r["method"]:r["configuration"] for r in primary if (r["reference"],float(r["background_fraction"]),int(r["target"]))==("R1",0,300000)}
    for method in ("B1_MLEM","B4_Backprojection","B5_Feature","B7_Sparse","B8_FeatureSparse"):
        candidate=next(r for r in reference if r["method"]==method and r["configuration"]==configs[method]
                       and int(r["target"])==300000 and float(r["background_fraction"])==0)
        lines.append(f"{method} at 300k had finite-estimate median TRE {candidate['oracle_median_tre_mm']:.3f} mm "
                     f"with R0 and {candidate['reconstructed_median_tre_mm']:.3f} mm with R1. The finite-trial rates were "
                     f"{candidate['oracle_finite_rate']:.0%} and {candidate['reconstructed_finite_rate']:.0%}.")
    for method in ("B1_MLEM","B3_LowRes","B4_Backprojection","B7_Sparse","B8_FeatureSparse"):
        row=next(r for r in primary if (r["reference"],r["method"],int(r["target"]),float(r["background_fraction"]))
                 ==("R1",method,300000,0))
        bottleneck=max(TIMES,key=lambda k:row["median_"+k])
        lines.append(f"The largest median component of {method} at R1 300k was {bottleneck.removesuffix('_s')} "
                     f"({row['median_'+bottleneck]:.3f} s).")
    lines += ["", "| R1 true-only reference | Measured counts | Forward-projected counts | 20 MLEM updates (s) | Jacobian (s) |",
              "|---|---:|---:|---:|---:|"]
    for case,path in paths.items():
        r=read_json(path/"reference_0.json")
        lines.append(f"| {case} | {r['reference_observed']:,} | {r['sum_lambda']:,.1f} | "
                     f"{r['reference_reconstruction_s']:.3f} | {r['reference_jacobian_s']:.3f} |")
    lines += ["", "| Mixed counts, R1 | Method | 120 frames, measured sum (s) | 600 frames, estimated (s) |",
              "|---|---|---:|---:|"]
    for case in paths:
        for method in ("B1_MLEM","B2_OSEM","B5_Feature","B7_Sparse","B8_FeatureSparse"):
            costs={r["frames"]:r for r in cumulative_rows if r["phantom"]==case and r["target"]=="mixed" and
                   r["reference"]=="R1" and float(r["background_fraction"])==0 and r["method"]==method and
                   r["configuration"]==configs[method]}
            lines.append(f"| {case} | {method} | {costs[120]['measured_seconds']:.2f} | "
                         f"{costs[600]['extrapolated_seconds']:.2f} |")
    lines += ["", "## Optimization and follow-up hypotheses", ""]
    for ref,bg in (("R0",0),("R1",0),("R1",CONTROL)):
        for name,variant in (("B7_Sparse","identity"),("B8_FeatureSparse","cod"),("B8_FeatureSparse","jacobian")):
            r=next(x for x in table if (x["reference"],float(x["background_fraction"]),int(x["target"]),x["method"],x["configuration"])
                   ==(ref,bg,300000,name,variant))
            lines.append(f"At {ref} 300k and {100*bg:g}% uniform background, {name}/{variant} had "
                         f"{r['finite_rate']:.0%} finite outcomes, {r['formal_convergence_rate']:.0%} formal convergence, "
                         f"{r['budget_rate']:.0%} evaluation-budget exits, {r['nonfinite_objective_fraction']:.1%} non-finite "
                         f"objective evaluations, and {r['median_end_to_end_s']:.3f} s median runtime "
                         f"at {r['median_tre_mm']:.3f} mm median TRE.")
    lines += ["", "The dense representative and its matched sparse control use the same identity start, optimizer, bounds, "
              "objective definition and strict evaluation budget. The sparse implementation substitutes a sensitivity dot product "
              "for the full expected-mass term and evaluates only observed bins. Dense timing includes streaming full forward projection. "
              "Sparse budget exits are reported separately from absent finite solutions. The controlled background changes the forward "
              "model consistently and supplies positive rates across valid LORs.", "",
              "| Reference | Method | Trials | Median runtime (s) | Median TRE (mm) |",
              "|---|---|---:|---:|---:|"]
    for r in dense_summary:
        lines.append(f"| {r['reference']} | {r['method']} | {r['n']} | "
                     f"{r['median_end_to_end_s']:.3f} | {r['median_tre_mm']:.3f} |")
    lines += ["", "Future learned initialization or a learned proposal could be judged by finite-start rate and downstream evaluation count. "
              "A learned optimizer is a separate hypothesis. More informative comparisons would check a reference uncertainty model and "
              "derivative-free or support-aware steps under the pure likelihood. Extending to attenuation requires consistent "
              "pose-dependent attenuation factors and sensitivity. Scatter and randoms require explicitly validated additive "
              "models and rates. CT integration requires a verified CT-to-PET physical mapping and validation of which reference "
              "structures remain informative under these models.", "",
              "## Scope and reproducibility", "",
              f"The analysis includes {120*len(paths)} main true-only observations, {45*len(paths)} controlled-background "
              f"observations, and {3*len(paths)} additional true-only held-trajectory observations. "
              "The optional 1.5M and 180M reference reconstructions "
              "were kept outside the primary 9M reference comparison. Dense optimization is limited to representative combined "
              "draws in the controlled-background pilot. The smoke run tested dense optimization on the BrainWeb 300k translation, "
              "rotation and combined arms. Dense/sparse matched-budget estimates are kept out of the main Pareto comparison.", "",
              "Run `python -m experiments.exp03_conventional_comparison.run` from the project root with a stage, phantom and "
              "output directory. Then run `python -m experiments.exp03_conventional_comparison.analyze` to assemble the report. "
              "The reported CuPy values are pool checkpoints. The 600-frame cost uses the measured per-frame mean and setup "
              "cost. The mixed-count pilot supplies measured points through 120 frames per phantom.", "",
              "## Results and figures", "",
              "- [Development settings and comparisons](development/development.csv)",
              "- [Frame-level estimates and optimizer status](results/motion_estimation.csv)",
              "- [Accuracy–efficiency and Pareto data](results/accuracy_efficiency.csv)",
              "- [Accuracy by phantom and motion family](results/accuracy_by_phantom_and_motion.csv)",
              "- [Matched accuracy](results/matched_accuracy.csv)",
              "- [Matched time budget](results/matched_budget.csv)",
              "- [Reference comparison](results/reference_comparison.csv)",
              "- [Runtime components](results/runtime_breakdown.csv)",
              "- [Cumulative timings](results/cumulative_runtime.csv)",
              "- [Optimizer status](results/optimizer_analysis.csv)",
              "- [Matched dense/sparse short budget](results/dense_sparse_same_budget.csv)",
              "- [Optimization traces with evaluation-only TRE](results/optimization_traces.csv)",
              "- [Reconstruction settings and iteration timing](results/reconstruction_statistics.csv)", ""]
    for case in paths:
        lines.extend([f"- [{case} hardware and warm-up](results/shards/{case}/environment.json)",
                      f"- [{case} sensitivity setup and retained bytes](results/shards/{case}/sensitivity_setup.csv)"])
    lines.extend(f"- [{p.stem.replace('_',' ')}](figures/{p.name})" for p in sorted((output/"figures").glob("*.png")))
    (output/"report.md").write_text("\n".join(lines)+"\n")


def main(output,partial=False):
    results=output/"results"
    available=[k for k in CASES if (results/"shards"/k/"complete.json").is_file()]
    if not partial:
        assert set(available)==set(CASES)
    assert available
    paths={k:results/"shards"/k for k in available}
    for path in paths.values():
        assert read_json(path/"complete.json")["status"]=="PASS"
    settings=read_json(output/"development"/"settings.json")
    dev=read(output/"development"/"development.csv")
    # Lock primary reporting choices from development, before looking at test-result metrics.
    for field,group,specific in (("mlem_iterations","registration","iterations"),
                                  ("lowres_primary_spacing","lowres","spacing")):
        scores=defaultdict(list)
        for row in dev:
            if row["stage"]!=group: continue
            if group=="registration" and (row["method"],row["init"])!=(settings["metric"],settings["reg_init"]):
                continue
            if group=="lowres" and int(float(row["iterations"]))!=settings["lowres_iterations"]:
                continue
            scores[int(float(row[specific]))].append(float(row["tre_mm"]))
        settings[field]=min(scores,key=lambda x:np.mean([v if np.isfinite(v) else 50 for v in scores[x]]))
    all_rows=[r for p in paths.values() for r in read(p/"motion_estimation.csv")]
    trial=[r for r in all_rows if r["family"]!="trajectory"]
    test=[r for r in trial if r["method"]!="B7_MatchedDenseBudget"]
    conventional_plus=[r for r in test if r["method"]!="B6_Dense"]
    matched={}
    comparisons=defaultdict(set)
    for r in all_rows:
        key=tuple(r[k] for k in ("phantom","pose","target","background_fraction","repeat"))
        value=(r["seed"],r["observed"])
        assert matched.setdefault(key,value)==value
        arm=(r["reference"],r["method"],r["configuration"])
        assert arm not in comparisons[key]
        comparisons[key].add(arm)
    for arms in comparisons.values():
        assert sum(method not in ("B6_Dense","B7_MatchedDenseBudget") for _,method,_ in arms)==28
    for case in available:
        selected=[key for key in matched if key[0]==case and key[3]=="0.0" and
                  any(r["pose"]==key[1] and r["family"]!="trajectory" for r in all_rows)]
        assert len(selected)==120
        assert sum(key[0]==case and key[3]=="0.002" for key in matched)==45
        assert sum(key[0]==case for key in matched)==168
    table=stats(test)
    mark_pareto(table)
    primary_choices=choose_primary(settings)
    primary=[r for r in table if primary_choices.get(r["method"])==r["configuration"]]
    # Dense and sparse matched-budget comparisons are stored separately so the
    # representative subsample cannot distort the full pilot's Pareto front.
    matched_dense=[r for r in trial if r["method"] in ("B6_Dense","B7_MatchedDenseBudget")]
    dense_summary=stats(matched_dense)
    reference=reference_comparison(table)
    speed=matched_accuracy(table)
    cumulative_rows=cumulative(conventional_plus)
    reconstruction=[r for p in paths.values() for r in read(p/"reconstruction_statistics.csv")]
    traces=[r for p in paths.values() for r in read(p/"convergence.csv")]
    for r in traces:
        # The pilot records full-budget traces on the true-only preview and
        # matched-budget traces on the controlled-background combined frame.
        r.setdefault("background_fraction",str(CONTROL if r["method"] in
                    ("B6_Dense","B7_MatchedDenseBudget") else 0.0))
    write(results/"reconstruction_statistics.csv",reconstruction)
    write(results/"motion_estimation.csv",all_rows)
    write(results/"runtime_breakdown.csv",[{k:r[k] for k in ("phantom","pose","target","repeat","seed",
          "reference","background_fraction","method","configuration",*TIMES,
          "end_to_end_s","reference_common_s","scanner_setup_s","method_setup_s","simulation_s",
          "forward_projection_calls","backprojection_calls","pool_reserved_checkpoint_bytes",
          "pool_active_checkpoint_bytes")} for r in all_rows])
    write(results/"optimizer_analysis.csv",[{k:r[k] for k in ("phantom","pose","target","reference","background_fraction",
          "repeat","method","configuration","finite","converged","status","nonfinite_objective_evaluations",
          "objective_evaluations","optimization_s","tre_mm")} for r in all_rows])
    write(results/"optimization_traces.csv",traces)
    write(results/"accuracy_efficiency.csv",table)
    breakdown_groups=defaultdict(list)
    for r in test:
        breakdown_groups[r["phantom"],r["family"]].append(r)
    write(results/"accuracy_by_phantom_and_motion.csv",
          [{"phantom":case,"family":family,**r}
           for (case,family),group in breakdown_groups.items() for r in stats(group)])
    write(results/"reference_comparison.csv",reference)
    write(results/"cumulative_runtime.csv",cumulative_rows)
    write(results/"matched_accuracy.csv",speed)
    write(results/"matched_budget.csv",time_budget(table))
    write(results/"dense_sparse_same_budget.csv",dense_summary)
    device={k:read_json(p/"environment.json") for k,p in paths.items()}
    write_json(output/"config.json",{"environment":snapshot(),"seed":SEED,"primary_settings":settings,
                                    "reference_true_count":9_000_000,"repetitions":5,"pilot_counts":list(COUNTS),
                                    "hardware":device,"controlled_background_fraction":CONTROL,
                                    "pilot_only":True,"matched_trials":len(matched),"completed_cases":available})
    f=Figures(output)
    preview_images(f,paths)
    effort(f,table)
    osem_effort(f,dev)
    count_plots(f,primary)
    pareto(f,table)
    breakdown(f,primary)
    paired_plots(f,reference,speed,cumulative_rows,traces,primary)
    generate_report(output,table,primary,reference,speed,settings,paths,dense_summary,cumulative_rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=HERE,type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    main(args.output,args.partial)
