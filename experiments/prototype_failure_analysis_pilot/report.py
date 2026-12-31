"""Render and verify the frozen prototype benchmark."""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from .common import ARMS,CONFIG,HERE,OUT,SCENES,read,save,write

COLORS=dict(stationary="#525a73",sudden="#b44938",gradual="#267e78",complex="#6654a2")
NAMES=dict(B0="Original B0",B4_replay="Original B4 replay",selected="Locked prototype",
           OSEM_NCC="OSEM + NCC",Park_projected_MI="Park fixed MI",
           Park_MAC_Summing_Tree="Park MAC + Tree",Park_MAC_Tree_observed_anchor="Park with observed bridge")


def sub(rows,**fields):
    return [r for r in rows if all(r.get(k)==str(v) for k,v in fields.items())]


def numeric(rows,key):
    return np.array([float(r[key]) for r in rows if r.get(key) not in (None,"","nan")])


def quantile(rows,key,q=.5):
    v=numeric(rows,key)
    return float(np.quantile(v,q)) if v.size else None


def fmt(x,n=3):
    return f"{x:.{n}f}" if x is not None else "—"


def table(headers,data):
    return "\n".join("| "+" | ".join(map(str,x))+" |" for x in (headers,["---"]*len(headers),*data))


def put(fig,k,name):
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/f"{k:02d}_{name}.png",dpi=175,bbox_inches="tight")
    plt.close(fig)


def frame_plots(rows):
    selected=sub(rows,model="B4_replay",arm="combined")
    if not selected:
        return
    fig,axes=plt.subplots(2,3,figsize=(11.6,6.6),sharex=True)
    for ax,name in zip(axes.flat,("tx_mm","ty_mm","tz_mm","rx_deg","ry_deg","rz_deg"),strict=True):
        for scene in SCENES[1:]:
            r=sub(selected,scene=scene)
            ax.plot(numeric(r,"time_s"),numeric(r,"gt_"+name),"--",color=COLORS[scene],lw=1.2)
            ax.plot(numeric(r,"time_s"),numeric(r,"est_"+name),color=COLORS[scene],label=scene.capitalize())
        ax.set_ylabel(f"{name[0].upper()}{name[1]} ({'mm' if name.startswith('t') else '°'})")
        ax.grid(alpha=.15)
    axes[0,0].legend(title="Dashed = ground truth",fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds")
    put(fig,1,"six_dof_trajectories")
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    for ax,scene in zip(axes,SCENES[1:],strict=True):
        for arm,style in (("true","--"),("combined","-")):
            r=sub(rows,model="B4_replay",scene=scene,arm=arm)
            ax.plot(numeric(r,"time_s"),numeric(r,"tre_mm"),style,label=arm,
                    color=COLORS[scene] if arm=="combined" else "#29415c")
            for frame in sub(r,phase="transition") if arm=="combined" else []:
                x=float(frame["time_s"])
                ax.axvspan(x-.5,x+.5,color="#dc9d68",alpha=.25)
        ax.set(ylabel=f"{scene.capitalize()}\nTRE (mm)")
        ax.grid(alpha=.15)
    axes[0].legend()
    axes[-1].set_xlabel("Seconds")
    put(fig,2,"frame_tre_transitions")


def diagnostics(coverage,capture,within,dependence):
    if coverage:
        fig,ax=plt.subplots(figsize=(8,4.4))
        bank=sub(coverage,source="supervised_pose_bank")
        train=numeric(bank,"rms_mm")
        ax.hist(train,bins=np.linspace(0,19,39),weights=numeric(bank,"weight"),density=True,
                label="Training pair draws",alpha=.35,color="#455d7a")
        for scene in SCENES[1:]:
            a=numeric(sub(coverage,source="evaluation",scene=scene),"rms_mm")
            ax.hist(a,bins=np.linspace(0,19,39),histtype="step",density=True,color=COLORS[scene],label=scene.capitalize())
        ax.axvline(train.max(),ls=":",color="#455d7a",label="Training support edge")
        ax.set(xlabel="Ground-truth relative GM/WM displacement (mm)",ylabel="Density")
        ax.legend(fontsize=8)
        put(fig,3,"training_motion_coverage")
    if capture:
        fig,axes=plt.subplots(1,3,figsize=(11.5,4.0),sharex=True,sharey=True)
        for ax,family in zip(axes,("translation","rotation","combined"),strict=True):
            ax.plot([0,18],[0,18],color="#939aa6",ls=":",lw=1.)
            for arm,count,style in (("true",300000,"o-"),("combined",300000,"s-"),("true",1500000,"^--")):
                r=sub(capture,model="B4_replay",family=family,arm=arm,counts=count)
                x=sorted(set(numeric(r,"magnitude_mm")))
                ax.plot(x,[quantile(sub(r,magnitude_mm=str(d)),"median_estimated_mm") for d in x],style,
                        label=f"{arm}, {count//1000}k",markersize=3)
            extended=sub(read("mitigation_capture.csv"),model=f"extended_range_{CONFIG['method_seed']}",
                         family=family,arm="true",counts=300000)
            if extended:
                x=sorted(set(numeric(extended,"magnitude_mm")))
                ax.plot(x,[quantile(sub(extended,magnitude_mm=str(d)),"median_estimated_mm") for d in x],"d-.",
                        color="#913d6c",label="Range trial, true 300k",markersize=3)
            ax.set(title=family.capitalize(),xlabel="True displacement (mm)")
            ax.grid(alpha=.15)
        axes[0].set_ylabel("Estimated displacement (mm)")
        axes[1].legend(fontsize=8,loc="upper left")
        put(fig,4,"motion_magnitude_response")
    if within:
        r=sub(within,model="B4_replay",arm="true",protocol="matched_expected_count",replicate=0)
        fig,axes=plt.subplots(1,3,figsize=(11.6,4.1),sharey=True)
        for ax,scene in zip(axes,SCENES[1:],strict=True):
            for mode,mark in (("integrated1","o"),("midpoint","+"),("integrated05","x")):
                t=sub(r,scene=scene,observation=mode)
                ax.scatter(numeric(t,"within_frame_rms_mm"),numeric(t,"tre_mm"),marker=mark,s=16,alpha=.7,label=mode)
            ax.set(title=scene.capitalize(),xlabel="Original 1 s physical mixing (mm)")
        axes[0].set_ylabel("Midpoint TRE (mm)")
        axes[-1].legend(fontsize=8)
        put(fig,5,"within_frame_contamination")
    if dependence:
        r=sub(dependence,model="B4_replay",arm="true",policy="direct_across_references")
        fig,axes=plt.subplots(1,3,figsize=(11.4,4.2),sharey=True)
        for ax,scene in zip(axes,SCENES[1:],strict=True):
            for start in (0,10,20,30,40):
                t=sub(r,scene=scene,reference_start=start)
                ax.scatter(numeric(t,"reference_distance_mm"),numeric(t,"tre_mm"),s=15,alpha=.6,label=f"{start} s")
            ax.set(title=scene.capitalize(),xlabel="Distance from reference (mm)")
        axes[0].set_ylabel("TRE for same moving frames (mm)")
        axes[-1].legend(fontsize=7,title="Observed reference")
        put(fig,6,"reference_distance")


def confirmation_plots(fresh,matched):
    if fresh:
        fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
        for ax,arm in zip(axes,ARMS,strict=True):
            x=np.arange(len(SCENES))
            for i,model in enumerate(("B0","B4_replay","selected")):
                y=[quantile(sub(fresh,model=model,scene=s,arm=arm),"p95_tre_mm") for s in SCENES]
                ax.bar(x+(i-1)*.25,y,width=.25,label=NAMES[model])
            ax.set(xticks=x,xticklabels=[x.capitalize() for x in SCENES],title=arm.capitalize())
            ax.grid(axis="y",alpha=.18)
        axes[0].set_ylabel("Median acquisition P95 TRE (mm)")
        axes[1].legend(fontsize=8)
        put(fig,7,"independent_prototype_comparison")
    if matched:
        fig,ax=plt.subplots(figsize=(9.5,5.4))
        r=sub(matched,arm="combined")
        for name,label in NAMES.items():
            g=sub(r,model=name)
            if g:
                ax.scatter(quantile(g,"complete_s"),quantile(g,"p95_tre_mm"),label=label,s=45)
        ax.set(xscale="log",xlabel="60 s acquisition processing after warm setup (s)",ylabel="Median acquisition P95 TRE (mm)")
        ax.legend(fontsize=8,ncol=2)
        ax.grid(alpha=.2)
        put(fig,8,"accuracy_runtime")


def correlation(rows,a,b):
    x,y=numeric(rows,a),numeric(rows,b)
    if len(x)<3 or len(x)!=len(y) or np.ptp(x)<1e-8 or np.ptp(y)<1e-8:
        return None
    return float(spearmanr(x,y).statistic)


def worst_analysis(rows,within):
    raw=read("worst_frame_analysis.csv")
    if not raw:
        return
    def key(r):
        return tuple(r[k] for k in ("model","scene","arm","frame"))
    activity={key(x):x for x in rows}
    counter=defaultdict(list)
    for x in within:
        if x["protocol"]=="matched_expected_count":
            counter[key(x)+(x["observation"],)].append(x)
    out=[]
    for r in raw:
        k=key(r)
        other=activity.get((k[0],k[1],"true",k[3]))
        mid=quantile(counter[k+("midpoint",)],"tre_mm")
        i1=quantile(counter[k+("integrated1",)],"tre_mm")
        cues=[]
        if float(r["reference_distance_mm"])>5.12:
            cues.append("beyond_training_pair_rms")
        if r["phase"]=="held" and float(r["reference_distance_mm"])>5:
            cues.append("persistent_on_held_pose")
        if float(r["within_frame_rms_mm"])>=.25:
            cues.append("physically_mixed")
        if r["arm"]!="true" and other and float(r["tre_mm"])-float(other["tre_mm"])>.35:
            cues.append("larger_error_with_background")
        if mid is not None and i1 is not None and i1-mid>.25:
            cues.append("less_error_in_matched_count_midpoint_diagnostic")
        out.append(r|dict(observed_cues=" | ".join(cues),same_frame_true_only_tre_mm=other["tre_mm"] if other else "",
                          paired_midpoint_diagnostic_delta_mm=i1-mid if mid is not None and i1 is not None else ""))
    write("worst_frame_analysis.csv",out)


def interactions(a,capture,dependence):
    frows=[]
    for model in ("B0","B3","B4","B4_replay"):
        for arm in ("true","combined","mismatch"):
            g=sub(a,model=model,scene="complex",arm=arm)
            if g:
                frows.append(dict(model=model,arm=arm,scene="complex",p95_tre_mm=quantile(g[1:],"tre_mm",.95),
                    median_signed_magnitude_bias_mm=quantile(g[1:],"magnitude_bias_mm")))
        for axis in range(6):
            for arm in ARMS:
                g=[r for r in sub(capture,model=model,counts=300000,family="rotation",axis=axis,arm=arm)
                   if float(r["magnitude_mm"])<=.5]
                if g:
                    frows.append(dict(model=model,arm=arm,capture_axis="xyz"[(axis//2+1)%3]+("-" if axis%2==0 else "+"),
                        small_rotation_latent_distance=quantile(g,"latent_distance"),
                        small_rotation_signed_accuracy=quantile(g,"signed_accuracy"),
                        small_rotation_sensitivity_5pct=quantile(g,"sensitivity_5pct")))
    if frows:
        write("background_interaction.csv",frows)
    pairs=[]
    for model in ("B0","B3","B4","B4_replay"):
        for scene in SCENES[1:]:
            for arm in ARMS:
                for ref in (0,10,20,30,40):
                    v=sub(dependence,model=model,scene=scene,arm=arm,policy="direct_across_references",reference_start=ref)
                    if v:
                        pairs.append(dict(model=model,scene=scene,arm=arm,reference_second=ref,
                           median_reference_distance_mm=quantile(v,"reference_distance_mm"),p95_tre_mm=quantile(v,"tre_mm",.95),
                           target_first=45,target_last=59))
    if pairs:
        write("paired_reference_distance.csv",pairs)
    return frows,pairs


def tables(a,capture,within,refs,conf,matched,backgrounds,pairs):
    local=[]
    for scene in SCENES[1:]:
        for arm in ARMS:
            g=sub(a,model="B4_replay",scene=scene,arm=arm)
            held=[r for r in g if r["phase"]=="held" and float(r["reference_distance_mm"])>5]
            transition=sub(g,phase="transition")
            local.append([scene,arm,fmt(quantile(g[1:],"tre_mm",.95)),fmt(quantile(held,"tre_mm",.95)),
                fmt(quantile(held,"within_frame_rms_mm")),fmt(quantile(transition,"tre_mm",.95)),
                fmt(correlation(g,"reference_distance_mm","tre_mm"))])
    sizes=[]
    for arm in ARMS:
        for h in (5.,10.,15.):
            r=sub(capture,model="B4_replay",arm=arm,magnitude_mm=h)
            sizes.append([arm,h,*(fmt(quantile(sub(r,counts=x),"median_estimated_mm")) for x in (300000,1500000)),
                          *(fmt(quantile(sub(r,counts=x),"p95_tre_mm")) for x in (300000,1500000))])
    criterion=[]
    for family in ("translation","rotation","combined"):
        for arm in ARMS:
            for count in (300000,1500000):
                q=sub(capture,model="B4_replay",family=family,arm=arm,counts=count)
                good=[]
                for h in CONFIG["capture_magnitudes_mm"]:
                    r=[x for x in q if np.isclose(float(x["magnitude_mm"]),h)]
                    if r and quantile(r,"p95_tre_mm")<=CONFIG["capture_p95_limit_mm"] and quantile(r,"signed_accuracy")>=CONFIG["capture_signed_accuracy_floor"]:
                        good.append(h)
                criterion.append([family,arm,count,max(good,default="—")])
    mixing=[]
    mixing_phases=[]
    for scene in SCENES[1:]:
        for mode in ("matched_expected_count","realistic_exposure"):
            v=sub(within,scene=scene,model="B4_replay",protocol=mode,arm="true")
            if v:
                mixing.append([scene,mode,*(fmt(quantile(sub(v,observation=k),"tre_mm",.95))
                                            for k in ("integrated1","midpoint","integrated05"))])
        matched_count=sub(within,scene=scene,model="B4_replay",protocol="matched_expected_count",arm="true")
        for phase in ("transition","held_far"):
            phase_rows=[r for r in matched_count if (r["phase"]=="transition" if phase=="transition"
                       else r["phase"]=="held" and float(r["reference_distance_mm"])>5.)]
            if phase_rows:
                mixing_phases.append([scene,phase,*(fmt(quantile(sub(phase_rows,observation=k),"tre_mm",.95))
                    for k in ("integrated1","midpoint","integrated05"))])
    policies=[]
    for scene in SCENES[1:]:
        g=sub(refs,model="B4_replay",scene=scene,arm="combined")
        policies.append([scene,*(fmt(quantile(sub(g,policy=k),"p95_tre_mm")) for k in ("R0","R1","R2","R3","R4","R5"))])
    confirm=[]
    for g in ("04","18","20"):
        apply=sub(conf,subject=g)
        for scene in SCENES:
            for arm in ARMS:
                q=sub(apply,scene=scene,arm=arm)
                if q:
                    confirm.append([g,scene,arm,*(fmt(quantile(sub(q,model=k),"p95_tre_mm")) for k in ("B0","B4_replay","selected"))])
    cost=[]
    for model,label in NAMES.items():
        r=sub(matched,model=model,arm="combined")
        if r:
            cost.append([label,len(r),fmt(quantile(r,"p95_tre_mm")),fmt(quantile(r,"complete_s"))])
    bench=[]
    for scene in SCENES:
        for arm in ARMS:
            x=sub(matched,scene=scene,arm=arm)
            if x:
                bench.append([scene,arm,*(fmt(quantile(sub(x,model=name),"p95_tre_mm")) for name in
                   ("selected","OSEM_NCC","Park_projected_MI","Park_MAC_Tree_observed_anchor","Park_MAC_Summing_Tree"))])
    frows=[]
    for name in ("B0","B3","B4","B4_replay"):
        frows.append([name,*(fmt(quantile(sub(backgrounds,model=name,arm=x,scene="complex"),"p95_tre_mm"))
                             for x in ("true","combined","mismatch"))])
    paired=[]
    for scene in SCENES[1:]:
        group=sub(pairs,model="B4_replay",scene=scene,arm="true")
        paired.append([scene,*(fmt(quantile(sub(group,reference_second=r),k)) for r in (0,40)
                                for k in ("median_reference_distance_mm","p95_tre_mm"))])
    plateau=[]
    for scene in ("sudden","gradual"):
        rows=sub(a,model="B4_replay",scene=scene,arm="true",frame=59)
        if rows:
            r=rows[0]
            plateau.append([scene,fmt(float(r["tre_mm"])),fmt(float(r["gt_tz_mm"])),fmt(float(r["est_tz_mm"])),
                            fmt(float(r["gt_rx_deg"])),fmt(float(r["est_rx_deg"]))])
    seeds=[]
    seed_rows=read("development_seed_check.csv")
    for name in ("B3","B4","B4_replay"):
        for scene in ("sudden","gradual"):
            g=sub(seed_rows,model=name,scene=scene,arm="true")
            if g:
                seeds.append([name,scene,len(g),fmt(quantile(g,"p95_tre_mm")),fmt(quantile(g,"held_far_p95_mm"))])
    return dict(
        phases=table(["Scene","Prompts","P95 (mm)","Held >5 mm P95","Held mixing median","Transition P95","Distance Spearman ρ"],local),
        plateau=table(["Scene","59.5 s TRE","GT tz (mm)","Est tz (mm)","GT rx (°)","Est rx (°)"],plateau),
        seed_check=table(["Model","Scene","Training seeds","True-only P95 (mm)","Held >5 mm P95 (mm)"],seeds),
        capture=table(["Prompts","GT mm","Est. 300k","Est. 1.5M","P95 300k","P95 1.5M"],sizes),
        capture_criterion=table(["Family","Prompts","Counts","Largest sampled passing displacement (mm)"],criterion),
        mixing=table(["Scene","Count protocol","C0 integrated1 P95","C1 midpoint P95","C2 centered 0.5 s P95"],mixing),
        mixing_phases=table(["Scene","Phase","C0 P95","C1 P95","C2 P95"],mixing_phases),
        references=table(["Scene","R0","R1","R2","R3","R4","R5"],policies),
        paired_reference=table(["Scene","R0 distance (mm)","R0 P95 (mm)","40 s ref distance (mm)","40 s ref P95 (mm)"],paired),
        background=table(["Model","True-only P95","Combined P95","Mismatched background P95"],frows),
        confirmation=table(["Subject","Scene","Prompts","B0","B4 replay","Selected"],confirm),
        baseline_by_scene=table(["Scene","Prompts","Selected","OSEM+NCC","Park fixed MI","Park observed bridge",
                                 "Park adaptive native anchor"],bench),
        runtime=table(["Method","Acquisitions","Median sequence P95 (mm)","Median complete (s)"],cost))


def main():
    a=read("frame_level_errors.csv")
    coverage=read("training_motion_coverage.csv")
    capture=read("capture_range.csv")
    within=read("within_frame_motion.csv")
    refs=read("reference_policy_summary.csv")
    dependence=read("reference_dependence.csv")
    conf=read("independent_confirmation.csv")
    matched=read("matched_baselines.csv")
    worst_analysis(a,within)
    frame_plots(a)
    diagnostics(coverage,capture,within,dependence)
    confirmation_plots(conf,matched)
    lockfile=OUT/"locked_prototype.json"
    lock=json.loads(lockfile.read_text()) if lockfile.exists() else {}
    records=read("selected_mitigation.csv")
    rules=table(["Candidate","Policy","Sudden/Gradual gain","vs. step control","Complex loss","Stationary loss","Small rotation loss","Frame P95 (ms)","Pass"],[
        [r["model"],r["policy"],*(fmt(float(r[k])) for k in ("mean_sudden_gradual_p95_gain_mm","gain_vs_step_control_mm",
          "max_complex_p95_loss_mm","max_stationary_p95_loss_mm","small_rotation_sensitivity_loss","development_batch1_p95_ms")),r["passes"]]
        for r in records])
    figures=sorted((OUT/"figures").glob("*.png"))
    resources=("frame_level_errors.csv","worst_frame_analysis.csv","training_motion_coverage.csv","capture_range.csv",
               "within_frame_motion.csv","reference_dependence.csv","selected_mitigation.csv","independent_confirmation.csv",
               "matched_baselines.csv","runtime_memory.csv")
    if matched:
        write("runtime_memory.csv",matched)
    pending=[name for name in resources if not (OUT/name).exists()]
    edge=max(numeric(sub(coverage,source="supervised_pose_bank"),"rms_mm"),default=0.)
    maxima=[max(numeric(sub(coverage,source="evaluation",scene=s),"rms_mm"),default=0.) for s in SCENES[1:]]
    final=sub(conf,model="selected")
    values=[quantile(sub(final,scene=s,arm="combined"),"p95_tre_mm") for s in SCENES[1:]]
    base=[quantile(sub(conf,model="B4_replay",scene=s,arm="combined"),"p95_tre_mm") for s in SCENES[1:]]
    changes=[x-y if x is not None and y is not None else None for x,y in zip(base,values,strict=True)]
    choice=lock.get("model","개발 결과 판정 전")
    policy=lock.get("policy","—")
    stationary_base=sub(conf,model="B4_replay",scene="stationary")
    stationary_selected=sub(final,scene="stationary")
    save("progress.json",dict(pending=pending,figures=len(figures),fresh_acquisitions=len(set(r["observation"] for r in conf)),
                 choice=choice,policy=policy,large_neural_architecture_added=False))
    from .report_template import REPORT,DECISION
    frows,pairs=interactions(a,capture,dependence)
    fields=tables(a,capture,within,refs,conf,matched,frows,pairs)
    runtime_scope=sub(matched,arm="combined")
    fields.update(label=f"{choice} + {policy}",policy=policy,trainedge=fmt(edge),s_peak=fmt(maxima[0]),g_peak=fmt(maxima[1]),x_peak=fmt(maxima[2]),
        source_checkpoint=lock.get("source_checkpoint","—"),
        rules=rules,s_gain=fmt(values[0]),g_gain=fmt(values[1]),x_gain=fmt(values[2]),frame_ms=fmt(quantile(final,"batch1_median_ms")),
        frame_p95_ms=fmt(quantile(final,"batch1_p95_ms")),
        selected_complete=fmt(quantile(sub(runtime_scope,model="selected"),"complete_s")),
        ncc_complete=fmt(quantile(sub(runtime_scope,model="OSEM_NCC"),"complete_s")),
        selected_sudden=fmt(quantile(sub(runtime_scope,model="selected",scene="sudden"),"p95_tre_mm")),
        ncc_sudden=fmt(quantile(sub(runtime_scope,model="OSEM_NCC",scene="sudden"),"p95_tre_mm")),
        jitter_base=fmt(quantile(stationary_base,"stationary_jitter_mm")),
        jitter_selected=fmt(quantile(stationary_selected,"stationary_jitter_mm")),
        delta_s=fmt(changes[0]),delta_g=fmt(changes[1]),delta_x=fmt(changes[2]),
        pending="남은 결과는 "+", ".join(pending)+"입니다." if pending else "요청한 정량 파일을 확인했습니다.",
        figure_links="\n".join(f"- [{p.stem.replace('_',' ')}](results/figures/{p.name})" for p in figures))
    (HERE/"report.md").write_text(REPORT.format(**fields),encoding="utf-8")
    if lock:
        (HERE/"prototype_decision.md").write_text(DECISION.format(**fields),encoding="utf-8")


if __name__=="__main__":
    main()
