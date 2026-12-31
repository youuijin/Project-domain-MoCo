"""Lock one candidate on development data before evaluating independent trajectories."""
from collections import defaultdict
import json
from shutil import copy2

import numpy as np
import torch

from .common import ARMS,CHECKPOINTS,CONFIG,OUT,SCENES,checkpoint,labels,read,save,write
from .diagnose import capture,encode,load_model,load_prompts,per_frame,policies,prediction,summarize
from .deploy import process
from .common import P5


def capture_quality(rows,model):
    selected=[r for r in rows if r["model"]==model and float(r["magnitude_mm"])<=.5 and
              r["family"]=="rotation" and int(r["counts"])==300000]
    return float(np.mean([float(r["sensitivity_5pct"]) for r in selected]))


def main():
    torch.set_num_threads(2)
    lock=OUT/"locked_prototype.json"
    if lock.exists():
        raise RuntimeError("Prototype is already locked. Preserve the pre-confirmation decision.")
    base="B4_replay"
    seed=CONFIG["method_seed"]
    filename="mitigation_capture.csv"
    available=all((CHECKPOINTS/f"{tag}_{seed}.pt").exists() for tag in ("matched_steps","extended_range"))
    names=[base]+([f"matched_steps_{seed}",f"extended_range_{seed}"] if available else [])
    if available and not (OUT/filename).exists():
        capture(names,filename)
    stationary_quality=read(filename if available else "capture_range.csv")
    baseline_small=capture_quality(stationary_quality,base)
    preliminary=read("reference_policy_summary.csv")
    far=[r for r in read("frame_level_errors.csv") if r["model"]==base and r["scene"] in ("sudden","gradual") and
         r["arm"]=="true" and int(r["frame"])>0]
    near=[float(r["tre_mm"]) for r in far if float(r["reference_distance_mm"])<=5]
    beyond=[float(r["tre_mm"]) for r in far if float(r["reference_distance_mm"])>10]
    choose_keyframe=bool(near and beyond and np.median(beyond)>np.median(near)+.3)
    def keyframe_development(policy):
        rows=[r for r in preliminary if r["model"]==base and r["policy"]==policy and r["scene"] in ("sudden","gradual")]
        return np.mean([float(r["p95_tre_mm"]) for r in rows])
    keyframe=min(("R4","R5"),key=keyframe_development) if choose_keyframe else None
    candidates=[(name,"R0") for name in names]+([(base,keyframe)] if keyframe else [])
    rows=[]
    metrics={}
    for name,policy in candidates:
        model=load_model(name)
        if model.threshold<=0:
            model.threshold=.01653
        group={}
        for scene in SCENES:
            truth,fine,roi=labels(scene)
            for arm in ARMS:
                y=load_prompts(scene,arm)
                z=encode(model,y)
                if policy=="R0":
                    pred,dist=prediction(model,z[:1],z)
                    change=[]
                else:
                    pred,_,_,_,change=policies(model,z,y)[policy]
                    _,dist=prediction(model,z[:1],z)
                tag=dict(model=name,policy=policy,scene=scene,arm=arm,reference_switches=len(change))
                items=per_frame(pred[1:],dist[1:],y.sum(1),y[0].sum(),truth,fine,roi,tag)
                row=tag|summarize(items)
                rows.append(row)
                group[scene,arm]=row["p95_tre_mm"]
        metrics[name,policy]=group
    base_group=metrics[base,"R0"]
    threshold=CONFIG["thresholds"]
    candidate_rows=[]
    def gain(g,src):
        return float(np.mean([src[key]-g[key] for key in g if key[0] in ("sudden","gradual")]))
    for name,policy in candidates:
        group=metrics[name,policy]
        same=metrics.get((f"matched_steps_{seed}","R0"),base_group) if name.startswith("extended_") else base_group
        measure=gain(group,base_group)
        relative_gain=gain(group,same)
        complex_loss=max(group["complex",arm]-base_group["complex",arm] for arm in ARMS)
        stationary_loss=max(group["stationary",arm]-base_group["stationary",arm] for arm in ARMS)
        worst_loss=max(group.values())-max(base_group.values())
        small_loss=baseline_small-capture_quality(stationary_quality,name)
        model=load_model(name)
        with np.load(P5/"native_04_complex_archived_combined.npz",allow_pickle=False) as prompt:
            _,_,_,timings,_,_=process(model,prompt,policy)
        batch1_ms=float(np.quantile(timings[1:],.95)*1000)
        if policy!="R0":
            # The local policy retains the same head; trajectory-dependent suppression is assessed independently.
            relative_gain=measure
        passed=(measure>=threshold["minimum_sudden_gradual_p95_gain_mm"] and
                relative_gain>=threshold["minimum_sudden_gradual_p95_gain_mm"] and
                complex_loss<=threshold["maximum_complex_p95_loss_mm"] and
                stationary_loss<=threshold["maximum_stationary_p95_loss_mm"] and
                worst_loss<=threshold["maximum_worst_condition_loss_mm"] and
                small_loss<=threshold["maximum_small_rotation_sensitivity_loss"] and
                batch1_ms<=threshold["maximum_frame_inference_ms"])
        if name.startswith("matched_steps"):
            passed=False
        candidate_rows.append(dict(model=name,policy=policy,mean_sudden_gradual_p95_gain_mm=measure,
            gain_vs_step_control_mm=relative_gain,max_complex_p95_loss_mm=complex_loss,
            max_stationary_p95_loss_mm=stationary_loss,worst_p95_loss_mm=worst_loss,
            small_rotation_sensitivity_loss=small_loss,development_batch1_p95_ms=batch1_ms,passes=bool(passed)))
    legal=[x for x in candidate_rows if x["passes"]]
    chosen=max(legal,key=lambda x:x["mean_sudden_gradual_p95_gain_mm"],default=candidate_rows[0])
    write("selected_mitigation.csv",[r|dict(selected=r["model"]==chosen["model"] and r["policy"]==chosen["policy"])
                                     for r in candidate_rows])
    write("mitigation_development_summary.csv",rows)
    # Export exactly the checkpoint and policy that were chosen before opening any confirmation observation.
    folder,key=checkpoint(chosen["model"],seed)
    package=CHECKPOINTS/"final"
    package.mkdir(exist_ok=True,parents=True)
    copy2(folder/f"{key}.pt",package/"prototype.pt")
    copy2(folder/"geometry_B0_coarse.npz",package/"geometry_B0_coarse.npz")
    (package/"protocol.json").write_text(json.dumps(dict(policy=chosen["policy"],source_checkpoint=key,
        time_unit="one second",input="native sparse prompts",maximum_keyframes=3 if chosen["policy"]!="R0" else 1)),
        encoding="utf-8")
    save("locked_prototype.json",dict(model=chosen["model"],policy=chosen["policy"],source_checkpoint=key,
         candidate=chosen,used_confirmation=False,thresholds=threshold,diagnostic_keyframe_candidate=keyframe))


if __name__=="__main__":
    with torch.inference_mode():
        main()
