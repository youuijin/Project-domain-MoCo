"""Plot completed Pilot 4 measurements with seed ranges and matched observations."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .common import OUT, read


def rows(name, **filters):
    if not (OUT/name).exists():
        return []
    return [r for r in read(name) if all(r.get(key)==str(value) for key,value in filters.items())]


def spread(items, names, field, key="model"):
    values=[np.array([float(r[field]) for r in items if r[key]==name and r.get(field)]) for name in names]
    summary=[(np.median(v),np.min(v),np.max(v)) if len(v) else (np.nan,)*3 for v in values]
    return np.array(summary).T


def bars(ax,x,values,label=None,**kwargs):
    median,minimum,maximum=values
    present=np.isfinite(median)
    ax.bar(np.asarray(x)[present],median[present],yerr=np.stack((median-minimum,maximum-median))[:,present],
           capsize=3,label=label,**kwargs)


def save(fig,filename):
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/f"{filename}.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


def model_plots():
    values=rows("integrated_model_comparison.csv",subject="04",split="test",ref_count=300000,moving_count=300000,
                kind="all",stratum="all",target_roi="six_point_70mm")
    if not values:
        return
    labels=("A0","A1","A2","A3_fixed","A4_fixed","A3_scaled","A4_scaled")
    fig,ax=plt.subplots(figsize=(8,4))
    x=np.arange(len(labels))
    bars(ax,x-.17,spread(values,labels,"median_tre"),"Median",width=.34)
    bars(ax,x+.17,spread(values,labels,"p95_tre"),"P95",width=.34)
    ax.set(xticks=x,xticklabels=["A0","A1","A2","A3 fixed","A4 fixed","A3 longer","A4 longer"],
           ylabel="Moving TRE (mm)",title="Integrated model ablation · BrainWeb 04 · 300k")
    ax.legend()
    save(fig,"01_integrated_model")

    fig,ax=plt.subplots(figsize=(7,4))
    for mode,description,counts,names in (
        ("fixed","800 steps",(96,512,1024,2048),("A2","A4_fixed","A5_fixed","A6_fixed")),
        ("scaled","Longer budget",(512,1024,2048),("A4_scaled","A5_scaled","A6_scaled"))):
        metric,lo,hi=spread(values,names,"p95_tre")
        ax.errorbar(counts,metric,yerr=(metric-lo,hi-metric),fmt="o-",capsize=3,label=description)
    ax.set(xscale="log",xticks=[96,512,1024,2048],xticklabels=[96,512,1024,2048],
           xlabel="Underlying training poses",ylabel="Moving P95 TRE (mm)",title="Pose scaling · BrainWeb 04 · 300k")
    ax.legend()
    save(fig,"02_pose_scaling")


def anatomy_plots():
    selected=rows("subject_generalization.csv",split="test",ref_count=300000,moving_count=300000,
                  kind="all",stratum="all",target_roi="six_point_70mm")
    if not selected:
        return
    labels=("A4_fixed","A6_fixed","B2","B3")
    keys=("04","18","20")
    x=np.arange(4)
    fig,ax=plt.subplots(figsize=(8,4))
    for i,subject in enumerate(keys):
        group=[r for r in selected if r["subject"]==subject]
        bars(ax,x+(i-1)*.23,spread(group,labels,"p95_tre"),f"BrainWeb {subject}",width=.23)
    ax.set(xticks=x,xticklabels=["B0 · 512","B1 · 2,048","B2 · 512","B3 · 2,048"],ylabel="Moving P95 TRE (mm)",
           title="Subject diversity at matched total pose and update budgets")
    ax.legend()
    save(fig,"03_subject_diversity")

    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
    categories=(*keys,"shepp_logan")
    present=[tag for tag in labels if any(r["model"]==tag for r in selected)]
    for ax,field,description in zip(axes,("median_tre","p95_tre"),("Median","P95"),strict=True):
        for i,tag in enumerate(present):
            group=[r for r in selected if r["model"]==tag]
            bars(ax,x+(i-(len(present)-1)/2)*.19,spread(group,categories,field,"subject"),
                 ("B0","B1","B2","B3")[labels.index(tag)],width=.19)
        ax.set(xticks=x,xticklabels=["04","18","20","Shepp–Logan"],ylabel=f"{description} TRE (mm)")
    axes[1].legend()
    save(fig,"09_subject_performance")


def resolution_and_small():
    resolution=rows("input_resolution_comparison.csv",split="matched_native_test",kind="all",stratum="all")
    if resolution:
        names=("A4_fixed","res_intermediate","res_fine")
        x=np.arange(3)
        fig,axes=plt.subplots(1,3,figsize=(11,3.6))
        rotation=rows("input_resolution_comparison.csv",split="matched_native_test",kind="rotation",stratum="all")
        for ax,source,metric,title in zip(axes,(resolution,rotation,resolution),
                ("p95_tre","median_rotation_deg","peak_mib"),("P95 TRE (mm)","Median rotation error (°)","Peak torch allocation (MiB)"),strict=True):
            bars(ax,x,spread(source,names,metric))
            ax.set(xticks=x,xticklabels=["13,824","41,472","114,240"],xlabel="Input cells",ylabel=title)
        save(fig,"04_input_resolution")
    values=rows("small_rotation_sensitivity.csv",subject="04",split="test",kind="rotation",target_roi="six_point_70mm")
    if values:
        fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
        counts=[150000,300000,1500000]
        for ax,amp in zip(axes,("0.25","0.5"),strict=True):
            for tag,label in (("A4_fixed","0.5 mm base"),("small_oversample","Oversampling"),("small_multiscale","Multiscale + oversampling"),
                              ("small_quarter","0.25 mm supervision"),("small_one","1 mm supervision")):
                sample=[r for r in values if r["ref_count"]==r["moving_count"] and r["stratum"]==amp and r["model"]==tag]
                midpoint,lo,hi=spread(sample,list(map(str,counts)),"sensitivity_5pct","ref_count")
                if sample:
                    ax.errorbar(np.array(counts)/1000,midpoint,yerr=(midpoint-lo,hi-midpoint),fmt="o-",capsize=3,label=label)
            ax.set(xscale="log",xticks=np.array(counts)/1000,xticklabels=[150,300,1500],
                   title=f"{amp} mm-equivalent pure rotation",xlabel="Counts per frame (thousands)",ylim=(-.03,1.03))
        axes[0].set_ylabel("Sensitivity at empirical 5% FPR")
        axes[1].legend()
        save(fig,"05_small_rotation_counts")


def refinement_plots():
    file="refinement_budget.csv" if (OUT/"refinement_budget.csv").exists() else "refinement_budget_complex.csv"
    physical=rows(file,scenario="complex",policy="first1")
    if not physical:
        return
    labels=("C0","C1","C2","C3","C4_selective","OSEM_NCC","exact_sparse")
    x=np.arange(len(labels))
    ticks=["DL","1 update","2 updates","3 updates","Selective","OSEM+NCC","Exact sparse"]
    fig,ax=plt.subplots(figsize=(9,4))
    bars(ax,x-.18,spread(physical,labels,"median_tre_mm","branch"),"Median",width=.36)
    bars(ax,x+.18,spread(physical,labels,"p95_tre_mm","branch"),"P95",width=.36)
    ax.set(xticks=x,xticklabels=ticks,ylabel="Brain ROI TRE (mm)",title="Complex 60 s · matched first observed second")
    ax.legend()
    save(fig,"06_refinement_budget")
    fig,ax=plt.subplots(figsize=(8,4.7))
    for location,entry in enumerate(physical):
        a,b=float(entry["complete_s"]),float(entry["p95_tre_mm"])
        ax.scatter(a,b)
        ax.annotate(ticks[labels.index(entry["branch"])],(a,b),xytext=(4,5+9*(location%2)),textcoords="offset points",fontsize=8)
    ax.set(xscale="log",xlabel="Complete acquisition processing (s)",ylabel="Brain ROI P95 TRE (mm)",
           title="Accuracy and processing time · matched Complex acquisition")
    save(fig,"10_accuracy_runtime")


def trajectory_plots():
    station=rows("temporal_frames.csv",acquisition="stationary",policy="adjacent_cumulative",seed="archived")
    if station:
        fig,ax=plt.subplots(figsize=(8,4))
        for tag,gate,label in (("prior_direction_reference","none","Prior direction head"),("pilot3_geometric","none","Pilot 3 geometric"),
                ("geometric","none","Integrated"),("geometric","hard","Integrated hard gate"),
                ("geometric","soft","Integrated soft gate"),("expanded_integrated","none","Expanded integrated"),
                ("multi_subject","none","Multi-subject integrated")):
            chosen=[r for r in station if r["model"]==tag and r["gate"]==gate]
            if chosen:
                ax.plot([int(r["second"]) for r in chosen],[float(r["brain_tre_mm"]) for r in chosen],label=label)
        ax.set(xlabel="Elapsed second",ylabel="Accumulated Brain ROI TRE (mm)",title="Stationary drift · adjacent composition")
        ax.legend(fontsize=8,ncol=2)
        save(fig,"07_stationary_drift")
    models=rows("temporal_frames.csv",policy="first_observed_1s",seed="archived",gate="none")
    if not models:
        return
    for component,suffix,unit,filename in (("r","_deg","rotation (°)","08_continuous_trajectories"),
                                         ("t","","translation (mm)","08b_continuous_translation")):
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
        for ax,scene in zip(axes.flat,("stationary","sudden","gradual","complex"),strict=True):
            current=[r for r in models if r["acquisition"]==scene and r["model"]=="geometric"]
            for tag,label in (("geometric","Integrated"),("expanded_integrated","Expanded"),("multi_subject","Multi-subject")):
                chosen=[r for r in models if r["acquisition"]==scene and r["model"]==tag]
                if chosen:
                    a=np.array([[float(r[f"estimated_{component}{i}{suffix}"]) for i in "xyz"] for r in chosen])
                    ax.plot([int(r["second"]) for r in chosen],np.linalg.norm(a,axis=1),label=label)
            if current:
                a=np.array([[float(r[f"target_{component}{i}{suffix}"]) for i in "xyz"] for r in current])
                ax.plot([int(r["second"]) for r in current],np.linalg.norm(a,axis=1),"k--",label="Truth")
            ax.set(title=scene.capitalize(),ylabel=f"Relative {unit}",xlabel="Elapsed second")
        axes[0,0].legend(fontsize=8)
        save(fig,filename)


def main():
    model_plots()
    anatomy_plots()
    resolution_and_small()
    refinement_plots()
    trajectory_plots()


if __name__=="__main__":
    main()
