"""Publication-style summaries of information, accuracy and runtime."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P=Path(__file__).resolve().parent/"results"
F=P/"figures"
AXES=("tx","ty","tz","rx","ry","rz")


def read(name):
    with (P/name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(fig,name):
    fig.tight_layout()
    fig.savefig(F/name,dpi=175,bbox_inches="tight")
    plt.close(fig)


def numeric(rows,key):
    return np.array([float(r[key]) for r in rows])


def match(rows,count=300000,family="all",head="joint",split="unseen_pose"):
    return [r for r in rows if r["split"]==split and r["family"]==family and r["head"]==head
            and int(r["ref_count"])==int(r["moving_count"])==count]


def main():
    F.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    physical=read("fisher_matrix_analysis.csv")
    local=read("information_loss_by_stage.csv")
    learning=read("observability_learning.csv")
    trained=read("trained_local_sensitivity.csv")
    ae=read("autoencoder_comparison.csv")
    native=read("native_geometry_comparison.csv")
    temporal=read("temporal_tracking.csv")
    bias=read("stationary_bias.csv")
    frames=read("temporal_frames.csv")
    runtime=read("runtime_memory.csv")
    keys=[f"eigen_{i+1}" for i in range(6)]
    colors=["#304d70","#d05b33","#057a75","#835093","#9b8750","#6f778c"]
    p=[r for r in physical if r["phantom"]=="brainweb04" and float(r["displacement_mm"])==.25 and float(r["floor"])==.0001]
    l=[r for r in local if r["phantom"]=="brainweb04"]
    fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
    choices=[("native",p,"Native Poisson"),("coarse",p,"13,824 cells"),("fine",p,"114,240 cells"),
             ("encoder_sqrt_plus_total",[r for r in l if r["layout"]=="coarse"],"Coarse input readout"),
             ("R1_M1_coarse_latent",l,"Coarse supervised latent"),("R1_M1_coarse_head",l,"Coarse pose head")]
    for k,(stage,rows,label) in enumerate(choices):
        subset=[r for r in rows if r["stage"]==stage]
        spectra=np.median(np.array([numeric(subset,n) for n in keys]),axis=1)
        ax=axs[int(k>=3)]
        ax.plot(np.arange(1,7),np.maximum(spectra,1e-6),marker="o",color=colors[k],label=label)
        ax.set(xlabel="Ordered information eigenvalue",yscale="log")
        ax.legend(frameon=False,fontsize=8)
    axs[0].set(title="Poisson Fisher · 10⁻⁴ floor",ylabel="Median information (mm-equivalent⁻²)")
    axs[1].set(title="Empirical noise-weighted sensitivity")
    save(fig,"01_information_spectrum.png")

    fig,axs=plt.subplots(1,2,figsize=(11,4))
    reg=[r for r in physical if float(r["floor"])==.0001 and r["stage"] in ("native","coarse") and float(r["displacement_mm"])==.25]
    learned=[r for r in l if r["stage"] in ("R1_M1_coarse_latent","R1_M4_coarse_latent")]
    for ax,subset,keys_used in zip(axs,(reg,learned),(AXES,AXES)):
        mat=np.array([[float(r[f"eigvec1_{k}"]) for k in keys_used] for r in subset])
        image=ax.imshow(mat,cmap="coolwarm",vmin=-1,vmax=1,aspect="auto")
        ax.set_xticks(np.arange(6),AXES)
        ax.set_yticks(np.arange(len(subset)),[f"{r['phantom'].split('_')[0]} {r['pose_id']} · {r['stage'].replace('_coarse_latent','')}" for r in subset],fontsize=7)
    fig.colorbar(image,ax=axs[1],label="Weakest direction coefficient")
    save(fig,"02_weak_directions.png")

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for k,stage in enumerate(("coarse","fine")):
        vals=[r for r in p if r["stage"]==stage]
        e=np.array([numeric(vals,f"generalized_{i+1}") for i in range(6)])
        axs[0].plot(np.arange(1,7),np.median(e,axis=1),marker="o",label=stage,color=colors[k])
        axs[0].fill_between(np.arange(1,7),e.min(1),e.max(1),alpha=.13,color=colors[k])
    axs[0].set(xlabel="Generalized eigenvalue index",ylabel="Retention relative to native",ylim=(0,1))
    axs[0].legend(frameon=False)
    norms=read("normalization_ablation.csv")
    for k,stage in enumerate(("raw_counts_exposure","total_normalized","encoder_sqrt_plus_total")):
        subset=[r for r in norms if r["phantom"]=="brainweb04" and r["layout"]=="coarse" and r["stage"]==stage]
        steps=(.25,.5,1.,2.)
        axs[1].plot(steps,[np.median(numeric([r for r in subset if float(r["displacement_mm"])==h],"min_eigen")) for h in steps],
                    marker="o",label=stage.replace("_"," "),color=colors[k])
    axs[1].set(xlabel="Perturbation (mm-equivalent)",ylabel="Empirical minimum information")
    axs[1].legend(frameon=False,fontsize=8)
    save(fig,"03_native_grouping_normalization.png")

    fig,ax=plt.subplots(figsize=(7.4,4.2))
    objectives=("M0","M1","M2","M3","M4","M3_separation")
    for k,name in enumerate(objectives):
        vals=match(learning)
        vals=[r for r in vals if r["model"]==name]
        at=[r for r in trained if r["model"]==name]
        seeds=sorted({r["seed"] for r in at})
        v=[np.median(numeric([r for r in vals if r["seed"]==s],"same_pose_noise_distance")) for s in seeds]
        w=[np.median(numeric([r for r in at if r["seed"]==s],"min_eigen")) for s in seeds]
        ax.scatter(v,w,label=name,color=colors[k],s=52)
    ax.set(xlabel="Same-pose normalized latent distance",ylabel="Weakest empirical information (0.5 mm)",yscale="log")
    ax.legend(frameon=False)
    save(fig,"04_noise_vs_observability.png")

    fig,axs=plt.subplots(1,2,figsize=(9,3.9))
    for i,(family,key,title) in enumerate((("rotation","auroc","Rotation AUROC"),
                                          ("all","moving_p95_tre_mm","Moving P95 TRE (mm)"))):
        for k,name in enumerate(objectives):
            v=numeric([r for r in match(learning,family=family) if r["model"]==name],key)
            if not len(v):
                continue
            axs[i].scatter(np.full(len(v),k),v,alpha=.5,color=colors[k])
            axs[i].plot([k-.23,k+.23],[np.median(v)]*2,color=colors[k],lw=3)
        axs[i].set(xticks=np.arange(6),xticklabels=("M0","M1","M2","M3","M4","M3 dir."),ylabel=title)
    save(fig,"05_observability_objectives.png")

    fig,ax=plt.subplots(figsize=(7.5,4.4))
    for k,name in enumerate(("AE1","AE2_independent","AE2_expected","AE3","AE3_regional","AE4")):
        subset=[r for r in ae if r["model"]==name and r["split"]=="unseen_pose" and r["family"]=="all"
                and r["head"]==("joint" if name.startswith(("AE3","AE4")) else "frozen_mlp")
                and int(r["ref_count"])==int(r["moving_count"])==300000]
        if subset:
            ax.scatter(numeric(subset,"reconstruction_deviance"),numeric(subset,"moving_median_tre_mm"),
                       color=colors[k],label=name,s=52)
    ax.set(xlabel="Validation Poisson deviance / expected prompt",ylabel="Unseen moving median TRE (mm)")
    ax.legend(frameon=False,fontsize=8)
    save(fig,"06_reconstruction_vs_motion.png")

    fig,axs=plt.subplots(1,2,figsize=(8.8,3.8))
    for i,(field,family,ylabel) in enumerate((("auroc","rotation","Rotation AUROC"),
                                              ("moving_p95_tre_mm","all","Moving P95 TRE (mm)"))):
        for k,name in enumerate(("D0","D1","D2","D3")):
            v=numeric([r for r in match(native,family=family,split="test") if r["model"]==name],field)
            axs[i].scatter(np.full(len(v),k),v,color=colors[k],alpha=.65)
            axs[i].plot([k-.25,k+.25],[np.median(v)]*2,color=colors[k],lw=3)
        axs[i].set(xticks=np.arange(4),xticklabels=("D0 pooled","D1 cell rep.","D2 native","D3 native basis"),ylabel=ylabel)
        axs[i].tick_params(axis="x",labelrotation=16)
    save(fig,"07_native_geometry.png")

    fig,axs=plt.subplots(1,2,figsize=(10.2,4))
    names=("T0","T0_finetune","T1_identity","T2_reverse","T3_composition","T4_detection_gate")
    for j,mode in enumerate(names):
        v=[r for r in frames if r["control"]==mode and r["acquisition"]=="stationary" and r["strategy"]=="cumulative_adjacent"]
        axs[0].plot(numeric(v,"second"),numeric(v,"brain_tre_mm"),label=mode,color=colors[j])
        rows=[r for r in bias if r["control"]==mode and r["diagnostic"]=="repeated_stationary_acquisition"]
        central=[np.median(numeric(rows,f"mean_{k}")) for k in AXES]
        axs[1].bar(np.arange(6)+(j-2)*.14,central,width=.14,color=colors[j])
    axs[0].set(xlabel="Second",ylabel="Stationary cumulative Brain TRE (mm)")
    axs[0].legend(frameon=False,fontsize=8)
    axs[1].set(ylabel="Median systematic bias (mm-equivalent)",xticks=np.arange(6),xticklabels=AXES)
    save(fig,"08_stationary_bias_drift.png")

    fig,ax=plt.subplots(figsize=(8.3,4.5))
    by=match(learning)+match(ae)+match(native,split="test")
    for i,name in enumerate(("M0","M0_raw","M2","M3","M4","M3_separation","AE3","AE4","D0","D1","D2","D3")):
        v=[r for r in by if r["model"]==name]
        t=[r for r in runtime if r["model"]==name and float(r["frame_s"])==1.]
        if not v or not t:
            continue
        x=np.median(numeric(t,"complete_ms"))
        y=np.median(numeric(v,"moving_p95_tre_mm"))
        ax.scatter(x,y,color=colors[i%len(colors)],s=48)
        ax.annotate(name,(x,y),xytext=(4,4 if i%2 else -9),textcoords="offset points",fontsize=8)
    ax.axvline(10,linestyle="--",color=".5",label="10 ms design target")
    ax.set(xlabel="Batch-1 complete inference (ms)",ylabel="Unseen moving P95 TRE (mm)")
    ax.legend(frameon=False)
    save(fig,"09_accuracy_latency.png")


if __name__=="__main__":
    main()
