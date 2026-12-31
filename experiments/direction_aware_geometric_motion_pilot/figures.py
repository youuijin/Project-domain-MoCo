"""Scientific figures for the three pilot hypotheses and tracking checks."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P=Path(__file__).resolve().parent/"results"
F=P/"figures"
COLORS=("#365d82","#25867c","#b66d35","#674b8f","#ac4565","#737f46")
AXES=("tx","ty","tz","rx","ry","rz")
LABELS={"direct_reference":"Direct regression","direction_reference":"Direction separation",
        "geometric":"Geometric C2","layout_candidate":"Axial-rich pooling","expanded":"Expanded pose set",
        "pilot2_existing_gate":"Pilot 2 hard gate","pilot2_existing_ungated":"Pilot 2 ungated"}


def read(name):
    with (P/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.tight_layout()
    fig.savefig(F/name,dpi=180,bbox_inches="tight")
    plt.close(fig)


def numbers(rows,key):
    return np.array([float(r[key]) for r in rows])


def primary(rows,split="unseen_pose"):
    return [r for r in rows if r["split"]==split and r["ref_count"]==r["moving_count"]=="300000"]


def main():
    F.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    objectives=read("direction_objective_ablation.csv")
    cosine=read("direction_cosines.csv")
    confusion=read("direction_confusion.csv")
    fisher=read("fisher_retention.csv")
    layouts=read("pooling_layout_comparison.csv")
    heads=read("geometry_head_validation.csv")
    pose=read("pose_head_comparison.csv")
    learning=read("learning_curve.csv")
    tracks=read("temporal_tracking.csv")
    frames=read("temporal_frames.csv")
    run=read("runtime_memory.csv")
    osem=read("osem_ncc_matched.csv")
    fig,axs=plt.subplots(1,2,figsize=(8.4,3.6))
    for j,(ax,tag) in enumerate(zip(axs,("A0","A3"),strict=True)):
        grouped={}
        for r in cosine:
            if r["checkpoint"].split("_")[0]==tag:
                grouped.setdefault((r["axis_a"],r["axis_b"]),[]).append(float(r["cosine"]))
        gram=np.array([[np.mean(grouped[(a,b)]) for b in AXES] for a in AXES])
        im=ax.imshow(gram,cmap="coolwarm",vmin=-1,vmax=1)
        ax.set_xticks(range(6),AXES); ax.set_yticks(range(6),AXES)
        ax.set_title(f"{tag} · Mean response cosine")
    fig.colorbar(im,ax=axs[1],shrink=.85)
    save(fig,"01_direction_loss_mechanism.png")

    ordered=[f"{sign}{a}" for sign in ("+","-") for a in AXES]
    fig,axs=plt.subplots(1,2,figsize=(10,4.1))
    for ax,tag in zip(axs,("A0","A3"),strict=True):
        m=np.zeros((12,12))
        for r in confusion:
            if r["checkpoint"].split("_")[0]==tag:
                m[ordered.index(r["true_direction"]),ordered.index(r["predicted_direction"])]+=int(r["samples"])
        image=ax.imshow(m/m.sum(1,keepdims=True),vmin=0,vmax=1,cmap="Blues")
        ax.set_xticks(range(12),ordered,rotation=55,fontsize=8)
        ax.set_yticks(range(12),ordered,fontsize=8)
        ax.set(title=f"{tag} · Signed axis",xlabel="Predicted",ylabel="Perturbation")
    fig.colorbar(image,ax=axs[1],shrink=.8)
    save(fig,"02_direction_confusion.png")

    fig,ax=plt.subplots(figsize=(7.4,4))
    selected=["native","B0_coarse","B3_axial","B6_joint_axial","Bfine"]
    f=[r for r in fisher if r["split"]=="holdout" and r["phantom"]=="brainweb04" and
       float(r["step_mm"])==.25 and float(r["floor"])==.0001]
    for k,n in enumerate(selected):
        samples=[r for r in f if r["layout"]==n]
        eigen=np.stack([numbers(samples,f"eigen_{j+1}") for j in range(6)])
        ax.plot(range(1,7),np.median(eigen,axis=1),marker="o",label=n,color=COLORS[k])
        ax.fill_between(range(1,7),eigen.min(1),eigen.max(1),color=COLORS[k],alpha=.12)
    ax.set(xlabel="Eigenvalue index",ylabel="Fisher information",yscale="log")
    ax.legend(frameon=False,fontsize=8)
    save(fig,"03_fisher_spectrum.png")

    fig,axs=plt.subplots(1,2,figsize=(9,4.2),sharey=True)
    for ax,split in zip(axs,("development","holdout"),strict=True):
        for row in layouts:
            group=[r for r in fisher if r["split"]==split and r["phantom"]=="brainweb04" and
                   r["layout"]==row["layout"] and float(r["floor"])==.0001 and float(r["step_mm"])==.25]
            x=int(row["cells"]); y=np.median(numbers(group,"generalized_1"))
            ax.scatter(x,y,color=COLORS[0] if row["layout"]=="B0_coarse" else COLORS[1] if row["selected"]=="True" else "#a5a5a5")
            ax.annotate(row["layout"].split("_")[0],(x,y),xytext=(8,0),textcoords="offset points",fontsize=8)
        ax.set(xscale="log",xlim=(10500,230000),title=split.title(),xlabel="Disjoint cells (log scale)")
    axs[0].set_ylabel("Minimum generalized retention")
    save(fig,"04_retention_vs_cell_budget.png")

    fig,axs=plt.subplots(1,2,figsize=(8.2,3.8))
    for i,(field,family) in enumerate((("auroc","rotation"),("moving_p95_tre_mm","all"))):
        for j,tag in enumerate(("A0","A1","A2","A3","A4")):
            q=[r for r in primary(objectives) if r["tag"]==tag and r["family"]==family]
            y=numbers(q,field)
            axs[i].scatter(np.full(len(y),j),y,color=COLORS[j],alpha=.65)
            axs[i].plot([j-.22,j+.22],[np.median(y)]*2,color=COLORS[j],lw=3)
        axs[i].set(xticks=range(5),xticklabels=("A0","A1","A2","A3","A4"),
                   ylabel=("Rotation AUROC" if i==0 else "Moving P95 TRE (mm)"))
    save(fig,"05_direction_objectives.png")

    fig,axs=plt.subplots(1,2,figsize=(9,4.0))
    for j,key in enumerate(("identical_tre_mm","reverse_tre_mm")):
        for i in range(5):
            vals=numbers([r for r in heads if r["checkpoint"].startswith(f"A3_C{i}_frozen")],key)
            axs[j].scatter(np.full(len(vals),i),np.maximum(vals,1e-8),color=COLORS[i],s=42)
        axs[j].set(xticks=range(5),xticklabels=[f"C{i}" for i in range(5)],yscale="log",
                   ylabel=("Identical-frame TRE (mm)" if j==0 else "Reverse-composition TRE (mm)"))
    save(fig,"06_geometry_consistency.png")

    fig,ax=plt.subplots(figsize=(7.7,4.5))
    for i,model in enumerate(dict.fromkeys(r["model"] for r in tracks)):
        for gate in dict.fromkeys(r["gate"] for r in tracks if r["model"]==model):
            static=[r for r in tracks if r["model"]==model and r["acquisition"]=="stationary" and
                    r["policy"]=="adjacent_cumulative" and r["gate"]==gate]
            rotation=[r for r in tracks if r["model"]==model and r["acquisition"]=="complex" and
                      r["policy"]=="adjacent" and r["gate"]==gate and r["pure_rotation_sensitivity"]!=""]
            if static and rotation:
                ax.scatter(np.median(numbers(static,"terminal_tre_mm")),np.median(numbers(rotation,"pure_rotation_sensitivity")),
                           label=f"{LABELS[model]} · {gate}",color=COLORS[i%len(COLORS)])
    ax.set(xlabel="Stationary terminal drift (mm)",ylabel="Complex pure-rotation sensitivity",ylim=(-.05,1.05))
    ax.legend(frameon=False,fontsize=7)
    save(fig,"07_drift_vs_rotation.png")

    fig,axs=plt.subplots(1,2,figsize=(8.5,3.8))
    for j,key in enumerate(("moving_median_tre_mm","moving_p95_tre_mm")):
        subset=[r for r in primary(learning) if r["family"]=="all"]
        for kind,color in (("fixed",COLORS[0]),("scaled",COLORS[3])):
            x=[];y=[]
            for n in (96,256,512):
                q=[r for r in subset if int(r["pose_count"])==n and (n==96 or r["tag"].endswith(kind))]
                if q:
                    x.append(n);y.append(np.median(numbers(q,key)))
            axs[j].plot(x,y,color=color,marker="o",label=kind)
        axs[j].set(xlabel="Underlying training poses",ylabel=("Moving median TRE (mm)" if j==0 else "Moving P95 TRE (mm)"))
        axs[j].legend(frameon=False)
    save(fig,"08_pose_scaling.png")

    fig,axs=plt.subplots(4,2,figsize=(10.5,9.0))
    for panels,scene in zip(axs,("stationary","sudden","gradual","complex"),strict=True):
        for ax,field,ylabel in zip(panels,("tx","rz_deg"),("Relative Tx (mm)","Relative Rz (deg)"),strict=True):
            truth=None
            for i,model in enumerate(("direct_reference","direction_reference","geometric","expanded")):
                q=[r for r in frames if r["acquisition"]==scene and r["policy"]=="adjacent_cumulative" and
                   r["seed"]=="archived" and r["gate"]=="none" and r["model"]==model]
                if q:
                    ax.plot(numbers(q,"second"),numbers(q,f"estimated_{field}"),color=COLORS[i],label=LABELS[model])
                    truth=q
            if truth is not None:
                ax.plot(numbers(truth,"second"),numbers(truth,f"target_{field}"),color="black",ls="--",label="Target")
            ax.set(title=scene.title(),xlabel="Time (s)",ylabel=ylabel)
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig,"09_continuous_trajectories.png")

    fig,ax=plt.subplots(figsize=(8,4.2))
    opt=[r for r in tracks if r["acquisition"]=="complex" and r["policy"]=="first_observed_1s" and
         r["seed"]=="archived" and r["gate"]=="none"]
    for i,row in enumerate(opt):
        time=[r for r in run if r["model"]==row["model"] and r["acquisition"]=="complex" and
              r["kind"]=="fixed_first1_entire_acquisition"]
        if time:
            ax.scatter(float(time[0]["complete_trajectory_ms"]),float(row["p95_tre_mm"]),label=LABELS[row["model"]],color=COLORS[i])
    classic=[r for r in osem if r["kind"]=="summary" and r["acquisition"]=="complex"][0]
    ax.scatter(float(classic["complete_trajectory_ms"]),float(classic["p95_tre_mm"]),label="OSEM + NCC",color="#444444")
    ax.set(xscale="log",xlabel="Complete archived 60 s acquisition processing (ms)",ylabel="Fixed-reference brain P95 TRE (mm)")
    ax.set_xticks((200,500,1000,2000,5000),("200","500","1,000","2,000","5,000"))
    ax.legend(frameon=False,fontsize=8)
    save(fig,"10_accuracy_vs_runtime.png")


if __name__=="__main__":
    main()
