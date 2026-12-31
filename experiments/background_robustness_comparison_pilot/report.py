"""Consolidate Pilot 5 observations, plots, and the Korean report."""
import json
import re
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .common import HERE, OUT, PACKAGE
from .io import read, save, write

COLORS={"B0":"#344760","B3_tuned":"#ae5137","B4_tuned":"#247c78","B5_tuned":"#6454a4","B4_replay":"#9b6d18"}
CORE=tuple(COLORS)
METHODS=("B0","B3_tuned","B4_tuned","B5_tuned","B4_replay","OSEM_NCC","Park_projected_MI",
         "Park_MAC_Summing_Tree","exact_sparse","DL_HMC_frozen_Vision","DL_HMC_plus_frozen_Vision")
LABELS={"OSEM_NCC":"OSEM + NCC","Park_projected_MI":"Park projected MI","Park_MAC_Summing_Tree":"Park MAC + Tree",
        "exact_sparse":"Exact sparse","DL_HMC_frozen_Vision":"DL-HMC adapted","DL_HMC_plus_frozen_Vision":"DL-HMC++ adapted"}
for key,label in zip(CORE,("B0 true-only","B3 combined","B4 variable","B5 direction","B4 replay"),strict=True):
    LABELS[key]=label


def family(name):
    return re.sub(r"_184\d{3}$","",name)


def filt(rows,**parameters):
    return [r for r in rows if all(r.get(k)==str(v) for k,v in parameters.items())]


def model(rows,tag):
    return [r for r in rows if family(r["method"])==tag]


def value(rows,key):
    values=[float(r[key]) for r in rows if r.get(key) not in ("",None,"nan")]
    return median(values) if values else None


def fmt(value,digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def comparisons(rows):
    reference=[r for r in filt(rows,subject="04",seed="archived",input="native") if r["arm"] in ("true","combined")]
    methods=("B0","B4_tuned","B4_replay","OSEM_NCC","Park_projected_MI","Park_MAC_Summing_Tree")
    series=[]
    for case in ("stationary","sudden","gradual","complex"):
        for arm in ("true","combined"):
            same=filt(reference,scene=case,arm=arm)
            if same:
                series.append([case,arm,*(fmt(value(model(same,m),"p95_tre_mm")) for m in methods)])
    wins=[]
    for comparison in ("Park_projected_MI","Park_MAC_Summing_Tree","OSEM_NCC","DL_HMC_frozen_Vision","DL_HMC_plus_frozen_Vision"):
        opponent=model(reference,comparison)
        data=[]
        for baseline in opponent:
            prediction=filt(model(reference,"B4_tuned"),observation=baseline["observation"])
            if prediction:
                data.append((value(prediction,"p95_tre_mm")<float(baseline["p95_tre_mm"]),
                             value(prediction,"complete_s")<float(baseline["complete_s"])))
        if data:
            wins.append([LABELS[comparison],len(data),sum(x[0] for x in data),sum(x[1] for x in data)])
    return table(["Trajectory","Background",*(LABELS[m] for m in methods)],series),table(
        ["비교군","동일 관측 수","B4 P95 우세","B4 처리 시간 우세"],wins)


def pci_scale_table(rows):
    data=[]
    for method in ("DL_HMC_frozen_Vision","DL_HMC_plus_frozen_Vision"):
        for scale,name in (("물리 PCI 스케일",method),("Reference 99-percentile",method+"_ref_norm")):
            selected=model(rows,name)
            if selected:
                data.append([LABELS[method],scale,*(fmt(value(filt(selected,arm=arm),"p95_tre_mm")) for arm in ("true","combined")),
                             fmt(value(filt(selected,arm="combined"),"max_pose_matrix_std"),4)])
    return table(["모델","PCI intensity","True-only P95 (mm)","Combined P95 (mm)","Combined pose 변동"],data)


def table(header,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in (header,["---"]*len(header),*rows))


def put(fig,number,name):
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/f"{number:02d}_{name}.png",dpi=165,bbox_inches="tight")
    plt.close(fig)


def setup(xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(9,4.8))
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis="y",alpha=.22)
    return fig,ax


def plot(neural,all_rows,frames):
    grid=[r for r in neural if r["arm"].startswith("grid_")]
    if grid:
        fig,ax=setup("Nominal random + scatter fraction of prompts (%)","Complex P95 TRE (mm)")
        for method in CORE:
            groups=defaultdict(list)
            for r in model(grid,method):
                _,random,scatter=r["arm"].split("_")
                groups[int(random[1:])+int(scatter[1:])].append(r)
            x=sorted(groups)
            if x:
                ax.plot(x,[value(groups[k],"p95_tre_mm") for k in x],"o-",label=LABELS[method],color=COLORS[method])
        ax.legend(ncol=2,fontsize=8)
        put(fig,1,"background_fraction")
    cases=filt(neural,subject="04",scene="complex",seed="archived")
    if cases:
        fig,ax=setup("Training condition","P95 TRE (mm)")
        groups=[m for m in CORE if model(cases,m)]
        i=np.arange(len(groups))
        for j,arm in enumerate(("true","combined")):
            ax.bar(i+(j-.5)*.36,[value(filt(model(cases,m),arm=arm),"p95_tre_mm") for m in groups],width=.36,
                   label="True-only" if j==0 else "Random + scatter")
        ax.set_xticks(i,labels=[LABELS[m] for m in groups],rotation=12,ha="right")
        ax.legend()
        put(fig,2,"training_comparison")
    combined=filt(all_rows,subject="04",scene="complex",seed="archived",arm="combined",input="native")
    matched=[r for r in combined if r["track"]=="fixed_first1"]
    methods=[m for m in METHODS if model(matched,m)]
    if len(methods)>1:
        fig,ax=setup("Method","Brain ROI TRE (mm)")
        x=np.arange(len(methods))
        for j,(k,label) in enumerate((("median_tre_mm","Median"),("p95_tre_mm","P95"))):
            ax.bar(x+(j-.5)*.37,[value(model(matched,m),k) for m in methods],width=.37,label=label)
        ax.set_xticks(x,labels=[LABELS[m] for m in methods],rotation=30,ha="right")
        ax.legend()
        put(fig,3,"matched_methods")
        fig,ax=setup("Complete processing after model/scanner preparation (s)","P95 TRE (mm)")
        for m in methods:
            rows=model(matched,m)
            ax.scatter(value(rows,"complete_s"),value(rows,"p95_tre_mm"),label=LABELS[m],color=COLORS.get(m))
        ax.set_xscale("log")
        ax.legend(fontsize=8,ncol=2)
        put(fig,5,"accuracy_runtime")
        parts=("loading_s","inference_s","backprojection_s","network_s","reference_recon_s","moving_recon_s",
               "registration_s","selection_s","detection_s")
        fig,ax=setup("Method","Processing time (s)")
        groups=[m for m in ("B0","B4_tuned","OSEM_NCC","Park_projected_MI","Park_MAC_Summing_Tree",
                            "DL_HMC_plus_frozen_Vision","DL_HMC_frozen_Vision") if model(combined,m)]
        if groups:
            bottom=np.zeros(len(groups))
            for key in parts:
                amount=np.array([value(model(combined,m),key) or 0. for m in groups])
                if amount.any():
                    ax.bar(np.arange(len(groups)),amount,bottom=bottom,label=key.replace("_s","").replace("_"," "))
                    bottom+=amount
            ax.set_xticks(np.arange(len(groups)),labels=[LABELS[m] for m in groups],rotation=22,ha="right")
            ax.legend(fontsize=8)
            put(fig,6,"computational_cost")
    trace=filt(frames,subject="04",scene="complex",seed="archived",arm="combined",track="fixed_first1")
    if trace:
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
        first=[r for r in trace if r["method"]=="B0"]
        for ax,kind,suffix,unit in zip(axes,"tr",("","_deg"),("mm","°"),strict=True):
            if first:
                target=np.array([[float(row[f"target_{kind}{axis}{suffix}"]) for axis in "xyz"] for row in first])
                ax.plot([int(r["second"]) for r in first],np.linalg.norm(target,axis=1),"k--",label="Truth")
            for m in ("B0","B4_tuned","B4_replay","OSEM_NCC","Park_projected_MI","DL_HMC_plus_frozen_Vision"):
                rows=[r for r in model(trace,m) if not r["method"].startswith("B") or m=="B0" or r["method"].endswith("184113")]
                if rows:
                    samples=np.array([[float(row[f"estimated_{kind}{axis}{suffix}"]) for axis in "xyz"] for row in rows])
                    ax.plot([int(r["second"]) for r in rows],np.linalg.norm(samples,axis=1),label=LABELS[m],alpha=.82)
            ax.set_ylabel(f"{'Translation' if kind=='t' else 'Rotation'} magnitude ({unit})")
        axes[0].legend(fontsize=8,ncol=2)
        axes[-1].set_xlabel("Time after acquisition start (s)")
        put(fig,4,"translation_rotation_trajectories")
    unseen=[r for r in filt(all_rows,scene="complex",arm="combined",input="native",track="fixed_first1") if r["subject"] in ("18","20")]
    if unseen:
        fig,ax=setup("Method", "Unseen-subject P95 TRE (mm)")
        groups=[m for m in METHODS if model(unseen,m)]
        i=np.arange(len(groups))
        for j,subject in enumerate(("18","20")):
            ax.bar(i+(j-.5)*.36,[value(filt(model(unseen,m),subject=subject),"p95_tre_mm") for m in groups],width=.36,
                   label=f"BrainWeb {subject}")
        ax.set_xticks(i,labels=[LABELS[m] for m in groups],rotation=30,ha="right")
        ax.legend()
        put(fig,7,"unseen_subjects")


def main():
    main_rows=read("background_generalization.csv")
    neural=main_rows or read("preliminary_neural.csv")
    conventional=read("conventional_scores.csv")
    all_rows=neural+conventional
    frames=read("neural_frames.csv")+read("conventional_frames.csv")
    common_observations={r["observation"] for r in conventional if r["method"]=="OSEM_NCC"}
    matched=[r for r in all_rows if r["observation"] in common_observations and r["input"]=="native" and
             r["track"]=="fixed_first1"]
    if matched:
        write("matched_all_methods.csv",matched)
    if all_rows:
        write("runtime_memory.csv",all_rows)
    if frames:
        write("temporal_evaluation.csv",frames)
    official=[r for r in conventional if r["method"].startswith("DL_HMC")]
    if official:
        write("dl_hmc_comparison.csv",official)
    subset=filt(neural,subject="04",scene="complex",seed="archived")
    if subset:
        write("background_training_comparison.csv",subset)
    if all_rows:
        plot(neural,all_rows,frames)
    audit=OUT/"inference_dependency_audit.json"
    if audit.exists():
        payload=json.loads(audit.read_text())
        for key in ("conventional_dependency_audit","pci_audit","official_runtime_audit","official_ref_normalization_audit"):
            resource=OUT/f"{key}.json"
            if resource.exists():
                payload[key]=json.loads(resource.read_text())
        save(audit.name,payload)

    train_rows=[]
    train_names=sorted({family(r["method"]) for r in subset},key=lambda x:(len(x),x))
    for name in train_names:
        train_rows.append([name,*(fmt(value(filt(model(subset,name),arm=arm),"p95_tre_mm"))
                                  for arm in ("true","random","scatter","combined"))])
    train_table=table(["모델","True-only","Random-only","Scatter-only","Random + scatter"],train_rows)
    complexity=filt(all_rows,subject="04",scene="complex",seed="archived",arm="combined")
    method_rows=[]
    for m in METHODS:
        data=model(complexity,m)
        if data:
            method_rows.append([LABELS[m],data[0]["track"],*(fmt(value(data,k)) for k in
                ("median_tre_mm","p95_tre_mm","tre_le1","complete_s"))])
    method_table=table(["방법","Framing","Median TRE (mm)","P95 TRE (mm)","TRE ≤1 mm","처리 (s)"],method_rows)
    by_motion,comparisons_table=comparisons(all_rows)
    pci_scale=pci_scale_table(filt(all_rows,subject="04",scene="complex",seed="archived"))
    stress_rows=[]
    for arm in ("unseen","high","low","mismatch","fixedprompt","150k","75k"):
        data=filt(neural,subject="04",scene="complex",arm=arm,input="grouped")
        if data:
            stress_rows.append([arm,*(fmt(value(model(data,m),"p95_tre_mm")) for m in CORE)])
    stress_table=table(["Group-level stress",*CORE],stress_rows)
    repetition=[]
    for seed in ("archived","192911","192913"):
        data=filt(neural,subject="04",scene="complex",seed=seed,arm="combined")
        if data:
            repetition.append([seed,data[0]["input"],*(fmt(value(model(data,m),"p95_tre_mm")) for m in CORE)])
    replication_table=table(["True acquisition","Input",*CORE],repetition)
    subjects=[]
    for m in METHODS:
        fields=[filt(model(all_rows,m),subject=s,scene="complex",arm="combined",input="native") for s in ("18","20")]
        if any(fields):
            subjects.append([LABELS[m],*(fmt(value(x,"p95_tre_mm")) for x in fields)])
    subjects_table=table(["방법","18 P95 (mm)","20 P95 (mm)"],subjects)
    rotation=[]
    rotation_rows=filt(read("direction_sensitivity.csv"),kind="rotation",stratum="small",ref_count=300000,moving_count=300000)
    for m in CORE:
        rr=model(rotation_rows,m)
        if rr:
            rotation.append([LABELS[m],*(fmt(value(filt(rr,arm=a),"sensitivity_5pct")) for a in ("true","combined"))])
    rotation_table=table(["모델","True-only 민감도","Random + scatter 민감도"],rotation)
    files=sorted((OUT/"figures").glob("*.png"))
    summary_paths=("background_training_comparison.csv","background_generalization.csv","direction_sensitivity.csv",
        "park_matched_comparison.csv","park_original_pipeline.csv","dl_hmc_comparison.csv","matched_all_methods.csv",
        "temporal_evaluation.csv","runtime_memory.csv","inference_dependency_audit.json")
    remaining=[p for p in summary_paths if not (OUT/p).exists() or (OUT/p).stat().st_size<3]
    save("progress.json",dict(pending=remaining,figures=len(files),training_checkpoints=len(list(PACKAGE.parent.glob("*.pt"))),
        frozen_checkpoints=len(list(PACKAGE.glob("*.pt"))),
        neural_runs=len(neural),conventional_runs=len(conventional),matched_native_runs=len(matched)))
    baseline=value(model(filt(subset,arm="combined"),"B0"),"p95_tre_mm")
    tuned=value(model(filt(subset,arm="combined"),"B4_tuned"),"p95_tre_mm")
    clean=value(model(filt(subset,arm="true"),"B0"),"p95_tre_mm")
    tuned_clean=value(model(filt(subset,arm="true"),"B4_tuned"),"p95_tre_mm")
    replay=value(model(filt(subset,arm="combined"),"B4_replay"),"p95_tre_mm")
    replay_clean=value(model(filt(subset,arm="true"),"B4_replay"),"p95_tre_mm")
    mismatch=filt(neural,subject="04",scene="complex",input="grouped",arm="mismatch")
    mismatch_base=value(model(mismatch,"B0"),"p95_tre_mm")
    mismatch_b4=value(model(mismatch,"B4_tuned"),"p95_tre_mm")
    rotation_b0=value(filt(model(rotation_rows,"B0"),arm="combined"),"sensitivity_5pct")
    rotation_b4=value(filt(model(rotation_rows,"B4_tuned"),arm="combined"),"sensitivity_5pct")
    native=filt(all_rows,subject="04",scene="complex",seed="archived",arm="combined",input="native")
    replay_time=value(model(native,"B4_replay"),"complete_s")
    park_time=value(model(native,"Park_projected_MI"),"complete_s")
    figures="\n".join(f"- [{p.stem.replace('_',' ')}](results/figures/{p.name})" for p in files)
    prep=[]
    for name in ("profiles","archived","unseen","enrich"):
        resource=OUT/f"prepare_{name}.json"
        if resource.exists():
            prep.append([name,fmt(json.loads(resource.read_text())["seconds"],1)])
    prep_table=table(["관측 준비 단계","실제 경과 시간 (s)"],prep)
    status="아직 필요한 결과는 "+", ".join(remaining)+"입니다." if remaining else f"{len(summary_paths)}개 정량·감사 산출물과 그림 {len(files)}개를 확인했습니다."
    from .report_template import REPORT
    (HERE/"report.md").write_text(REPORT.format(status=status,baseline=fmt(baseline),tuned=fmt(tuned),clean=fmt(clean),
        tuned_clean=fmt(tuned_clean),replay=fmt(replay),replay_clean=fmt(replay_clean),train_table=train_table,
        mismatch_base=fmt(mismatch_base),mismatch_b4=fmt(mismatch_b4),rotation_b0=fmt(rotation_b0),rotation_b4=fmt(rotation_b4),
        replay_time=fmt(replay_time),park_time=fmt(park_time),
        method_table=method_table,stress_table=stress_table,subjects_table=subjects_table,rotation_table=rotation_table,
        replication_table=replication_table,by_motion=by_motion,comparisons_table=comparisons_table,figures=figures,
        prep_table=prep_table,pci_scale=pci_scale),encoding="utf-8")


if __name__=="__main__":
    main()


if __name__=="__main__":
    main()
