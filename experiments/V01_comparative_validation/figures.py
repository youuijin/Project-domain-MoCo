"""Visual comparisons using the same acquisition denominators as the report."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT
from .comparison import aggregate, statistic


def select(rows,**fields):
    return [r for r in rows if all(r.get(k)==v for k,v in fields.items())]


def primary(rows):
    return [r|dict(display=r.get("cohort") or r["model"]) for r in rows if r["track"]=="A" and
            r["scope"] in ("matched","validation selected","budget-limited validation selected")]


def short(name):
    names={"Proposed":"Proposed (Ours)","OSEM_NCC":"OSEM + NCC","Park_projected_MI":"Park fixed MI",
           "Park_MAC_Summing_Tree":"MAC + Tree","Park_MAC_Tree_observed_anchor":"Observed bridge"}
    return names.get(name,name.replace("DL_HMC_plus","DL-HMC++").replace("DL_HMC","DL-HMC").replace(" best","")
                     .replace(" scratch_f32_b32"," scratch FP32").replace(" scratch_staged"," staged scratch"))


def save(fig,stem,title):
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    fig.suptitle(title,weight="bold")
    fig.savefig(dest/f"{stem}.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def draw(rows,frames,ablation,*,comparison_only=False):
    eligible=[r|dict(display=r.get("cohort") or r["model"]) for r in rows if r["track"]=="A" and
              (r["scope"]=="matched" or r.get("budget")=="best")]
    combined=select(eligible,arm="combined")
    table={r["display"]:r for r in aggregate(combined,("display",))}
    order=sorted(table,key=lambda k:k!="Proposed")
    colors={m:plt.get_cmap("tab10")(i%10) for i,m in enumerate(order)}
    y=np.arange(len(order))

    fig,ax=plt.subplots(figsize=(8,max(2.7,.55*len(order)+1.4)))
    ax.barh(y-.18,[table[m]["median_tre_mm"] for m in order],height=.32,color="#6ca7bb",label="Median TRE")
    ax.barh(y+.18,[table[m]["p95_tre_mm"] for m in order],height=.32,color="#25536e",label="P95 TRE")
    ax.set_yticks(y,[short(m) for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Median across acquisitions (mm)")
    ax.legend(loc="lower right",bbox_to_anchor=(1,1.015),ncol=2,frameon=False)
    fig.subplots_adjust(top=.86)
    save(fig,"01_method_tre","Combined background | validation-selected checkpoints")

    example=next(r["observation"] for r in combined if r["model"]=="Proposed" and r["subject"]=="20" and r["scene"]=="complex")
    displayed=[m for m in order if "scratch" not in m]
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),sharex=True)
    fig.subplots_adjust(left=.08,right=.98,top=.89,bottom=.24,wspace=.30,hspace=.20)
    for ax,key in zip(axes.ravel(),("tx_mm","ty_mm","tz_mm","rx_deg","ry_deg","rz_deg"),strict=True):
        ref=select(frames,observation=example,model="Proposed")
        ax.plot([float(x["time_s"]) for x in ref],[float(x["gt_"+key]) for x in ref],color="#252525",lw=2,label="Truth")
        for m in displayed:
            model=next(r["model"] for r in combined if r["display"]==m)
            f=select(frames,observation=example,model=model)
            ax.plot([float(x["time_s"]) for x in f],[float(x["est_"+key]) for x in f],color=colors[m],label=short(m),lw=1.1)
        ax.set_ylabel(key.replace("_"," "))
        if ax in axes[1]:
            ax.set_xlabel("Time (s)")
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",bbox_to_anchor=(.5,.045),ncol=3,frameon=False)
    save(fig,"02_trajectory","BrainWeb 20 | complex motion with combined background")

    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    markers=("o","s","^","v","D","X","P","*","<",">")
    for i,m in enumerate(order):
        x,p=table[m]["complete_s"],table[m]["p95_tre_mm"]
        ax.scatter(x,p,color=colors[m],marker=markers[i%len(markers)],s=75,edgecolor="white",linewidth=.5,label=short(m))
    ax.margins(.16,.14)
    ax.set_xscale("log")
    ax.set(xlabel="Complete processing time (s, log scale)",ylabel="Median sequence P95 TRE (mm)")
    ax.legend(loc="center left",bbox_to_anchor=(1.02,.5),frameon=False,fontsize=8)
    save(fig,"03_accuracy_runtime","Accuracy and processing time")

    if comparison_only:
        return

    fig,ax=plt.subplots(figsize=(8,max(2.8,.53*len(order)+1.4)))
    offset=np.zeros(len(order))
    stages={"loading_s":"Observed data read","backprojection_s":"PCI backprojection",
            "reference_recon_s":"Reference reconstruction","moving_recon_s":"Moving reconstruction",
            "registration_s":"Registration","inference_s":"Network","rigid_transform_s":"Rigid transform"}
    for key,label in stages.items():
        x=np.array([statistic(select(combined,display=m),key) or 0. for m in order])
        if np.any(x):
            ax.barh(y,x,left=offset,label=label)
            offset+=x
    ax.set_yticks(y,[short(m) for m in order])
    ax.invert_yaxis()
    ax.set_xlabel("Within-stage median per acquisition (s)")
    ax.legend(frameon=False,fontsize=8,ncol=2)
    save(fig,"04_cost_breakdown","Warm processing costs")

    fig,ax=plt.subplots(figsize=(8,4))
    for m in order:
        p=[statistic(select(combined,display=m,subject=s),"p95_tre_mm") for s in ("04","18","20")]
        ax.plot(("04","18","20"),p,marker="o",color=colors[m],label=short(m))
    ax.set(xlabel="BrainWeb subject",ylabel="Median sequence P95 TRE (mm)")
    ax.legend(frameon=False,fontsize=8,ncol=2)
    save(fig,"05_subject","Performance by subject | combined background")

    fig,ax=plt.subplots(figsize=(8,4))
    for m in order:
        p=[statistic(select(eligible,display=m,arm=a),"p95_tre_mm") for a in ("true","combined")]
        ax.plot(("True only","10% random + 20% scatter"),p,marker="o",color=colors[m],label=short(m))
    ax.set_ylabel("Median sequence P95 TRE (mm)")
    ax.legend(frameon=False,fontsize=8,ncol=2)
    save(fig,"06_background","Effect of prompt background")

    fig,ax=plt.subplots(figsize=(8,4.3))
    edges=[0,.25,1,2,4,6,9,12,18,30]
    identifiers={r["observation"] for r in combined}
    for m in order:
        models={r["model"] for r in combined if r["display"]==m}
        f=[x for x in frames if x["model"] in models and x["observation"] in identifiers]
        points=[]
        for a,b in zip(edges[:-1],edges[1:],strict=True):
            sub=[x for x in f if a<=float(x["reference_distance_mm"])<b]
            if sub:
                points.append((statistic(sub,"reference_distance_mm"),statistic(sub,"tre_mm",.95)))
        if points:
            ax.plot(*zip(*points),marker="o",color=colors[m],label=short(m))
    ax.set(xlabel="Ground-truth displacement from observed reference (mm)",ylabel="Frame P95 TRE by magnitude bin (mm)")
    ax.legend(frameon=False,fontsize=8,ncol=2)
    save(fig,"07_magnitude","Error by motion magnitude")

    groups=defaultdict(list)
    for item in ablation:
        if item["component"]!="background training with replay" or item["context"].endswith("combined"):
            groups[item["component"]].append(item)
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout="constrained")
    for ax,(key,group) in zip(axes.ravel(),groups.items()):
        models=list(dict.fromkeys(r["model"] for r in group))
        metric="p95_gain_mm" if key=="relative motion range" else "p95_tre_mm"
        ax.bar([short(m) for m in models],[statistic(select(group,model=m),metric) for m in models],color="#467c97")
        ax.tick_params(axis="x",labelrotation=18,labelsize=8)
        ax.set_ylabel("P95 gain (mm)" if metric=="p95_gain_mm" else "P95 TRE (mm)")
        ax.set_title(key)
    save(fig,"08_ablation","Matched ablations within each pilot protocol")
