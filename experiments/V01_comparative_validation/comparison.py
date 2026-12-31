"""Assemble paired acquisition-level summaries from the V-01 and archived observations."""
import csv
from collections import defaultdict
import json

import numpy as np

from .common import CONFIG, OUT, PILOT4, PILOT5, PILOT6, read, save, write

METRICS=("median_tre_mm","p95_tre_mm","tre_le1","translation_error_mm","rotation_error_deg",
         "stationary_jitter_mm","stationary_terminal_tre_mm","transition_p95_mm",
         "within_frame_p95_mm","large_motion_bias_mm","sudden_recovery_s","sudden_recovered",
         "small_rotation_sensitivity","complete_s")


def read_at(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def values(items,key):
    return np.array([float(r[key]) for r in items if r.get(key) not in (None,"","nan")])


def statistic(items,key,q=.5):
    arr=values(items,key)
    return float(np.quantile(arr,q)) if len(arr) else ""


def aggregate(rows,fields):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r.get(f,"") for f in fields)].append(r)
    return [dict(zip(fields,k))|dict(acquisitions=len({r["observation"] for r in v}),
              subjects=len({r["subject"] for r in v}),training_seeds=len({r.get("training_seed") for r in v if r.get("training_seed")}),
              checkpoint_acquisition_rows=len(v))|{m:statistic(v,m) for m in METRICS}
            for k,v in sorted(groups.items())]


def enrich(rows,frames):
    index=defaultdict(list)
    for f in frames:
        index[(f["model"],f["observation"])].append(f)
    for r in rows:
        f=index[(r["model"],r["observation"])]
        transition=[x for x in f if x["phase"]=="transition"]
        large=[x for x in f if float(x["reference_distance_mm"])>=5.]
        r.update(transition_p95_mm=statistic(transition,"tre_mm",.95),
                 within_frame_p95_mm=statistic(f,"within_frame_residual_mm",.95),
                 large_motion_bias_mm=statistic(large,"magnitude_bias_mm"),large_motion_frames=len(large),
                 nominal_true_rate_s=CONFIG["test_nominal_true_per_second"],
                 median_observed_count_per_frame=statistic(f,"observed_count"))
        if r["scene"]=="sudden" and transition:
            end=max(int(x["frame"]) for x in transition)
            tail={int(x["frame"]):float(x["tre_mm"]) for x in f if int(x["frame"])>end}
            recovery=next((i-end for i in sorted(tail) if tail[i]<=1 and tail.get(i+1,np.inf)<=1),None)
            r["sudden_recovered"]=int(recovery is not None)
            r["sudden_recovery_s"]=recovery if recovery is not None else ""
        if r["track"]=="A" and f:
            truth=np.array([[float(x[f"gt_r{a}_deg"]) for a in "xyz"] for x in f])
            estimate=np.array([[float(x[f"est_r{a}_deg"]) for a in "xyz"] for x in f])
            translation=np.array([[float(x[f"gt_t{a}_mm"]) for a in "xyz"] for x in f])
            mag=np.linalg.norm(truth,axis=1)
            small=(mag>=.15)&(mag<=1.)&(np.linalg.norm(translation,axis=1)<=.3)
            if small.any():
                directed=np.sum(truth[small]*estimate[small],axis=1)/mag[small]
                r["small_rotation_frames"]=int(small.sum())
                r["small_rotation_sensitivity"]=float(np.mean(directed>=.15))
            if r["scene"]=="stationary":
                r["stationary_rotation_false_positive"]=float(np.mean(np.linalg.norm(estimate,axis=1)>=.15))
        if r["scene"]=="stationary" and f:
            ordered=sorted(f,key=lambda x:int(x["frame"]))
            r["stationary_terminal_tre_mm"]=float(ordered[-1]["tre_mm"])
            if not r.get("stationary_jitter_mm"):
                from scipy.spatial.transform import Rotation
                from ..prototype_failure_analysis_pilot.common import rms,labels
                truth,_,roi=labels(r["scene"],r["subject"],fresh=True)
                base=truth[0]
                if r["track"]=="B" and r["model"]=="Park_MAC_Summing_Tree":
                    from scipy.spatial.transform import Slerp
                    _,fine,_=labels(r["scene"],r["subject"],fresh=True)
                    dt=(float(r["ref_start"])+float(r["ref_end"]))/2.
                    seq=fine.reshape(-1,4,4)
                    t=(np.arange(len(seq))+.5)/10
                    base=np.eye(4)
                    base[:3,:3]=Slerp(t,Rotation.from_matrix(seq[:,:3,:3]))([dt]).as_matrix()[0]
                    base[:3,3]=[np.interp(dt,t,seq[:,i,3]) for i in range(3)]
                pred=np.tile(np.eye(4),(len(ordered),1,1))
                pred[:,:3,3]=[[float(x[f"est_t{a}_mm"]) for a in "xyz"] for x in ordered]
                pred[:,:3,:3]=Rotation.from_rotvec(np.deg2rad(
                    [[float(x[f"est_r{a}_deg"]) for a in "xyz"] for x in ordered])).as_matrix()
                r["stationary_jitter_mm"]=float(np.median(rms(pred[1:],pred[:-1],base@roi@base.T))) if len(pred)>1 else ""


def calibration():
    if not (OUT/"dl_sanity_checks.csv").exists():
        return {}
    rows=read("dl_sanity_checks.csv")
    controls={r["model"]:r for r in rows if r["check"]=="moving_fixed_delta" and r["variant"]=="all"}
    large={r["model"]:r for r in rows if r["check"]=="moving_fixed_delta" and r["variant"]=="large_motion"}
    curves=defaultdict(list)
    for name in ("dl_training_curves.csv","dl_diagnostic_curves.csv","dl_staged_curves.csv"):
        if (OUT/name).exists():
            for r in read(name):
                curves[r["run"]].append(r)
    verdict={}
    for m,r in controls.items():
        if r["protocol"]=="zero_shot":
            verdict[m]="zero-shot control"
            continue
        a=large.get(m)
        if float(r["prediction_rms_variation"])<=.1:
            verdict[m]="weak motion response"
        elif not a or float(a["p95_tre"])>=.95*float(a["zero_p95_tre"]):
            verdict[m]="limited capture range"
        elif r["budget"]=="800":
            verdict[m]="fixed steps"
        else:
            hist=curves[m.rsplit("_",1)[0]]
            steps=sorted({int(x["step"]) for x in hist})
            previous=[float(x["p95_tre"]) for x in hist if len(steps)>=4 and int(x["step"])==steps[-4]]
            last=[float(x["p95_tre"]) for x in hist if int(x["step"])==steps[-1]]
            changing=bool(previous and last and np.mean(last)<.95*np.mean(previous))
            verdict[m]="budget-limited validation selected" if changing else "validation selected"
    return verdict


def deltas(rows):
    reference={r["observation"]:r for r in rows if r["model"]=="Proposed"}
    grouped=defaultdict(list)
    for r in rows:
        if r["model"]!="Proposed" and r["observation"] in reference:
            grouped[(r["model"],r["track"],r["arm"])].append((r,reference[r["observation"]]))
    rng=np.random.default_rng(819449)
    records=[]
    for (m,track,arm),pairs in sorted(grouped.items()):
        for measure in ("p95_tre_mm","median_tre_mm","tre_le1","complete_s"):
            subj=defaultdict(list)
            for a,b in pairs:
                if a.get(measure) not in ("",None) and b.get(measure) not in ("",None):
                    subj[a["subject"]].append(float(b[measure])-float(a[measure]))
            if not subj:
                continue
            keys=sorted(subj)
            pool=np.concatenate([subj[k] for k in keys])
            draws=rng.integers(len(keys),size=(CONFIG["bootstrap_replicates"],len(keys))) if len(keys)>1 else []
            bootstrap=[np.median(np.concatenate([subj[keys[k]] for k in idx])) for idx in draws]
            records.append(dict(method=m,track=track,arm=arm,metric=measure,direction="Proposed minus comparator",
                      acquisitions=len(pool),subjects=len(keys),median_difference=float(np.median(pool)),
                      proposed_favorable_fraction=float(np.mean(pool>0) if measure=="tre_le1" else np.mean(pool<0)),
                      cluster_descriptive_low=float(np.quantile(bootstrap,.025)) if len(bootstrap) else "",
                      cluster_descriptive_high=float(np.quantile(bootstrap,.975)) if len(bootstrap) else "",
                      subject_medians=json.dumps({k:float(np.median(v)) for k,v in sorted(subj.items())})))
    return records


def ablation():
    records=[]
    source=PILOT4/"integrated_model_comparison.csv"
    candidates=read_at(source)
    local=[("direction objective",("A0","A1")),("antisymmetric pose head",("A3_fixed","A4_fixed")),
           ("training pose bank",("A4_fixed","A5_fixed","A6_fixed"))]
    for label,models in local:
        for r in candidates:
            if r["model"] in models and r["split"]=="test" and r["kind"]==r["stratum"]=="all" and r["ref_count"]==r["moving_count"]=="300000":
                records.append(dict(component=label,context="Pilot 4 matched 300k/s held-out pairs",source=source.name,
                    model=r["model"],seed=r["seed"],subject=r["subject"],roi=r["target_roi"],budget=r["steps"],poses=r["train_poses"],
                    p95_tre_mm=r["p95_tre"],median_tre_mm=r["median_tre"],n=r["observations"]))
    source=PILOT4/"input_resolution_comparison.csv"
    for r in read_at(source):
        if r["kind"]==r["stratum"]=="all" and r["ref_count"]==r["moving_count"]=="300000":
            records.append(dict(component="pooling resolution",context="Pilot 4 matched native draws",source=source.name,
                model=r["layout"],seed=r["seed"],roi=r["target_roi"],p95_tre_mm=r["p95_tre"],median_tre_mm=r["median_tre"],
                n=r["observations"],cells=r["cells"]))
    source=PILOT5/"background_training_comparison.csv"
    for r in read_at(source):
        if r["model"].startswith(("B0_tuned_","B4_replay_")) and r["subject"]=="04" and r["arm"] in ("true","combined"):
            records.append(dict(component="background training with replay",context="Pilot 5 archived Complex "+r["arm"],
                source=source.name,model=r["model"].rsplit("_",1)[0],seed=r["model"].rsplit("_",1)[1],
                roi="GM/WM",budget="800 additional steps",p95_tre_mm=r["p95_tre_mm"],
                median_tre_mm=r["median_tre_mm"],n=r["frames"]))
    source=PILOT6/"selected_mitigation.csv"
    for r in read_at(source):
        if r["policy"]=="R0" and r["model"].startswith(("matched_steps_","extended_range_")):
            records.append(dict(component="relative motion range",context="Pilot 6 development Sudden and Gradual gain",
                source=source.name,model=r["model"].rsplit("_",1)[0],seed=r["model"].rsplit("_",1)[1],
                roi="GM/WM",budget="800 additional steps",p95_gain_mm=r["mean_sudden_gradual_p95_gain_mm"]))
    write("consolidated_ablation.csv",records)
    return records


def collect():
    archived=read_at(PILOT6/"matched_baselines.csv")
    selected=read("v01_scored.csv") if (OUT/"v01_scored.csv").exists() else []
    frames=read("v01_frames.csv") if (OUT/"v01_frames.csv").exists() else []
    has_frozen=sum(r["model"]=="Proposed" for r in selected)==48
    if not has_frozen:
        selected=[r for r in selected if r["model"]!="Proposed"]
        frames=[f for f in frames if f["model"]!="Proposed"]
        selected.extend(r|dict(model="Proposed",track="A",runtime_source="Pilot 6 archived") for r in archived if r["model"]=="selected")
        frames.extend(r|dict(model="Proposed") for r in read_at(PILOT6/"confirmation_frames.csv") if r["model"]=="selected")
    selected.extend(r|dict(track="B" if "adaptive" in r["track"] else "A",runtime_source="Pilot 6 archived",
                           warm_repeats=1) for r in archived if r["model"] not in ("selected","B0","B4_replay"))
    frames.extend(read_at(PILOT6/"baseline_frames.csv"))
    checks=calibration()
    for r in selected:
        r["scope"]=checks.get(r["model"],"selected subset" if r["model"]=="exact_sparse" else
                             "adaptive pipeline" if r["track"]=="B" else "matched")
        r["runtime_source"]=r.get("runtime_source") or "V-01 isolated GPU stages"
        r["cohort"]=r.get("architecture","")+(" "+r["protocol"]+" "+r["budget"] if r.get("architecture") else "")
    enrich(selected,frames)
    if has_frozen:
        a={r["observation"]:r for r in archived if r["model"]=="selected"}
        compare=[dict(observation=r["observation"],archived_p95_mm=a[r["observation"]]["p95_tre_mm"],
                      rerun_p95_mm=r["p95_tre_mm"],absolute_delta_mm=abs(float(r["p95_tre_mm"])-float(a[r["observation"]]["p95_tre_mm"])))
                 for r in selected if r["model"]=="Proposed"]
        write("frozen_reproduction.csv",compare)
    write("acquisition_level_results.csv",selected)
    summary=aggregate(selected,("model","track","scope","arm"))
    write("matched_accuracy.csv",[r for r in summary if r["track"]=="A"])
    write("trajectory_level_results.csv",aggregate(selected,("model","track","scope","scene","arm")))
    write("subject_level_results.csv",aggregate(selected,("model","track","scope","subject","arm")))
    cohort_rows=defaultdict(list)
    for r in selected:
        if r.get("cohort") and r.get("training_seed") not in ("0",0,"",None):
            cohort_rows[(r["cohort"],r["observation"])].append(r)
    cohort_totals=[v[0]|dict(model=cohort)|{m:statistic(v,m) for m in METRICS}
                   for (cohort,_),v in cohort_rows.items() if len(v)>1]
    write("paired_effect_sizes.csv",deltas(selected+cohort_totals))
    timing=("loading_s","reference_recon_s","moving_recon_s","detection_s","selection_s","registration_s","backprojection_s",
            "inference_s","rigid_transform_s","profile_pooling_gpu_s","complete_s","cold_setup_s","scanner_setup_s","cold_scanner_s",
            "cold_model_s","derived_cache_read_s","evaluation_batch","warm_repeats","warm_min_s","warm_max_s","warm_p95_s",
            "median_frame_ms","p95_frame_ms","batch1_median_ms","batch1_p95_ms")
    memory=("peak_torch_mib","peak_device_sampled_mib","device_pool_current_mib")
    for name,measure in (("runtime_breakdown.csv",timing),("memory_comparison.csv",memory)):
        write(name,({k:r.get(k,"") for k in ("model","track","arm","observation","scope","runtime_source")+measure} for r in selected))
    audits={k:json.loads((p/k).read_text()) for p,k in (
        (PILOT6,"baseline_dependency_audit.json"),(PILOT6,"inference_dependency_audit.json"),
        (OUT,"pci_dependency_audit.json"),(OUT,"exact_dependency_audit.json"),
        (OUT,"frozen_dependency_audit.json"),(OUT,"dl_dependency_audit.json")) if (p/k).exists()}
    save("inference_dependency_audit.json",dict(archived_and_completed_stages=audits,
         frozen_rerun=has_frozen,dl_scored_models=sorted(checks),
         neural_input="observed native counts to grouped projection or PCI, and known frame indices for DL-HMC",
         gt_use="offline pose scoring and training/development labels only",
         raw_list_mode_decoding=False,patient_specific_fitting=False))
    return selected,frames,summary,ablation()
