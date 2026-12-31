"""Assemble completed Pilot 4 measurements and reproducibility artifacts."""
import json
from statistics import mean, median

from .common import CACHE, CKPT, CONFIG, HERE, OUT, P3, read, save, write
from .figures import main as plot
from .report_template import REPORT

EXPECTED = ("subject_split_audit.json","integrated_model_comparison.csv","pose_scaling.csv","subject_generalization.csv",
    "activity_generalization.csv","input_resolution_comparison.csv","small_rotation_sensitivity.csv","refinement_budget.csv",
    "refinement_selection.csv","stationary_bias.csv","temporal_tracking.csv","matched_osem_comparison.csv",
    "runtime_memory.csv","inference_dependency_audit.json","decision.csv")


def items(name, **fields):
    if not (OUT/name).exists():
        return []
    return [r for r in read(name) if all(r.get(k)==str(v) for k,v in fields.items())]


def number(rows,key):
    values=[float(r[key]) for r in rows if r.get(key) not in (None,"","nan")]
    return median(values) if values else None


def display(value,digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def static(model,subject="04",kind="all",table="integrated_model_comparison.csv",stratum="all",count=300000):
    return items(table,model=model,subject=subject,kind=kind,split="test",stratum=stratum,
                 ref_count=count,moving_count=count,target_roi="six_point_70mm")


def table(headers,records):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in (headers,["---"]*len(headers),*records))


def pairs():
    lines=[]
    for tag in ("A0","A1","A2","A3_fixed","A4_fixed","A3_scaled","A4_scaled","A5_fixed","A5_scaled","A6_fixed","A6_scaled"):
        values=static(tag)
        if values:
            lines.append([tag,values[0]["train_poses"],values[0]["steps"],
                *(display(number(values,k)) for k in ("median_tre","p95_tre","tre_le1")),
                display(number(static(tag,kind="rotation"),"median_rotation_deg"))])
    return table(["모델","Poses","Steps","Median TRE (mm)","P95 TRE (mm)","TRE ≤1 mm 비율","회전 오차 (°)"],lines)


def subjects():
    lines=[]
    for name,tag in (("B0","A4_fixed"),("B1","A6_fixed"),("B2","B2"),("B3","B3")):
        values=[static(tag,s,table="subject_generalization.csv") for s in ("04","18","20")]
        if any(values):
            lines.append([name,*(display(number(v,"p95_tre")) for v in values)])
    return table(["설정","04 P95 (mm)","18 P95 (mm)","20 P95 (mm)"],lines) if lines else "Subject 비교를 아직 완료하지 않았습니다."


def resolutions():
    lines=[]
    for cells,tag in ((13824,"A4_fixed"),(41472,"res_intermediate"),(114240,"res_fine")):
        data=items("input_resolution_comparison.csv",model=tag,split="matched_native_test",stratum="all",kind="all")
        rot=items("input_resolution_comparison.csv",model=tag,split="matched_native_test",stratum="all",kind="rotation")
        information=items("input_resolution_empirical_information.csv",model=tag)
        if data:
            lines.append([cells,display(number(data,"p95_tre")),display(number(rot,"median_rotation_deg")),
                          display(number(data,"parameters"),0),display(number(data,"peak_mib"),1),
                          display(number(information,"weakest_information"))])
    return table(["Cells","P95 TRE (mm)","회전 오차 (°)","파라미터","Torch peak (MiB)","Latent weakest information"],lines) if lines else "Matched native 해상도 평가를 아직 완료하지 않았습니다."


def small_rotation():
    lines=[]
    for tag in ("A4_fixed","small_oversample","small_multiscale","small_quarter","small_one"):
        vals=[[number(static(tag,kind="rotation",table="small_rotation_sensitivity.csv",stratum=h,count=c),
                      "sensitivity_5pct") for c in CONFIG["counts"]] for h in ("0.25","0.5")]
        if any(v is not None for group in vals for v in group):
            lines.append([tag,*(" / ".join(display(x,2) for x in group) for group in vals)])
    return table(["모델","0.25 mm · 150k / 300k / 1.5M","0.5 mm · 150k / 300k / 1.5M"],lines)


def activity_table():
    lines=[]
    for tag in ("A4_fixed","A6_fixed","B2","B3"):
        values=[static(tag,s,table="activity_generalization.csv") for s in ("04","04alt","18","18alt")]
        if any(values):
            lines.append([tag,*(display(number(v,"p95_tre")) for v in values)])
    return table(["모델","04 기존","04 activity 변화","18 기존","18 activity 변화"],lines) if lines else ""


def physical_data():
    if (OUT/"refinement_budget.csv").exists():
        return items("refinement_budget.csv"),"isolated_acquisition_timing"
    return items("refinement_budget_complex.csv"),"concurrent_pilot_timing"


def physical_table(physical):
    keys=("median_tre_mm","p95_tre_mm","complete_s","objective_calls","accepted_updates","refinement_frequency")
    lines=[[r["branch"],*(display(float(r[k])) for k in keys)] for r in physical if r["scenario"]=="complex" and r["policy"]=="first1"]
    return table(["방법","Median TRE (mm)","P95 TRE (mm)","처리 (s)","Objective calls","수락 update","적용률"],lines) if lines else "관측 reference 기반 전체 Complex refinement 결과를 아직 저장하지 않았습니다."


def reference_table(physical):
    lines=[]
    for policy in ("first1","first5","stable"):
        runs={r["branch"]:r for r in physical if r["scenario"]=="complex" and r["policy"]==policy}
        if not runs:
            continue
        ref=runs["C4_selective"]
        lines.append([policy,ref["reference_count"],ref["reference_seconds"],
            *(display(float(ref[k])) for k in ("reference_contamination_mm","reference_reconstruction_s","refinement_frequency")),
            *(display(float(runs[k]["p95_tre_mm"])) for k in ("C0","C4_selective","OSEM_NCC"))])
    return table(["Reference","Counts","초","혼입 RMS (mm)","재구성 (s)","C4 적용률","C0 P95","C4 P95","NCC P95"],lines) if lines else ""


def decision_gates():
    rows=items("gate_motion_preservation.csv",scene="gradual",policy="adjacent")
    if not rows:
        return ""
    lines=[[r["gate"],r["motion_frames"],r["subquarter_motion_frames"],r["motion_suppressed_to_10pct"],
            r["subquarter_suppressed_to_10pct"]] for r in rows]
    return table(["Gate","Moving pairs","≤0.25 mm pairs","실제 motion의 10% 미만","≤0.25 mm의 10% 미만"],lines)


def track_table():
    lines=[]
    scenes=("stationary","sudden","gradual","complex","complex_random_scatter")
    rows=items("temporal_tracking.csv",seed="archived",gate="none",policy="first_observed_1s")
    for tag in ("prior_direct_reference","prior_direction_reference","pilot3_geometric","geometric","expanded_integrated","multi_subject"):
        subset=[r for r in rows if r["model"]==tag]
        if subset:
            lines.append([tag,*(display(number([r for r in subset if r["acquisition"]==s],"p95_tre_mm")) for s in scenes)])
    return table(["모델","Stationary","Sudden","Gradual","Complex","Complex + R/S"],lines) if lines else "연속 추적 결과를 아직 저장하지 않았습니다."


def track_subject_table():
    lines=[]
    for tag in ("geometric","expanded_integrated","multi_subject"):
        groups=[items("subject_temporal.csv",subject=s,model=tag,acquisition="complex",policy="first_observed_1s",gate="none")
                for s in ("18","20")]
        if any(groups):
            lines.append([tag,*(display(number(g,"p95_tre_mm")) for g in groups)])
    return table(["모델","18 Complex P95 (mm)","20 Complex P95 (mm)"],lines) if lines else ""


def small_aggregation():
    lines=[]
    for h in ("0.25","0.5"):
        for policy in ("single","observed_aggregate"):
            rows=items("observed_small_rotation_aggregation.csv",model="small_multiscale",motion_mm=h,policy=policy)
            if rows:
                keys=("detected_by_6s_frac","predetection_false_alarm","previous_pose_count_fraction")
                lines.append([h,policy,*(display(mean(float(r[k]) for r in rows)) for k in keys)])
    return table(["회전 (mm-eq.)","Policy","6초 이내 탐지율","시작 전 frame 오탐률","이전 pose count 비율"],lines) if lines else ""


def matched_rows(physical,mode):
    matched=[dict(r)|dict(source=mode) for r in physical]
    track=items("temporal_frames.csv",seed="archived",policy="first_observed_1s",gate="none")
    for row in items("temporal_tracking.csv",seed="archived",policy="first_observed_1s",gate="none"):
        timing=items("runtime_memory.csv",model=row["model"],acquisition=row["acquisition"],kind="fixed_first1_entire_acquisition")
        if not timing:
            continue
        data=timing[0]
        errors=[float(r["brain_tre_mm"]) for r in track if r["model"]==row["model"] and r["acquisition"]==row["acquisition"]]
        matched.append(dict(scenario=row["acquisition"],policy="first1",branch=row["model"],frames=row["frames"],
            complete_s=float(data["complete_trajectory_ms"])/1000,median_tre_mm=row["median_tre_mm"],p95_tre_mm=row["p95_tre_mm"],
            tre_le1=sum(v<=1 for v in errors)/len(errors) if errors else "",peak_torch_mib=data["peak_torch_mib"],
            scanner_initialization_s=float(data["scanner_and_model_ms"])/1000,source="isolated_frozen_dl"))
    if matched:
        write("matched_osem_comparison.csv",matched)
    return matched


def consolidate(physical,mode):
    current=items("runtime_memory.csv")
    if current and physical:
        main=[r for r in current if r["kind"]!="physical_acquisition"]
        for row in physical:
            main.append(dict(model=row["branch"],acquisition=row["scenario"],kind="physical_acquisition",
                policy=row["policy"],frames=row["frames"],source=mode,
                complete_trajectory_ms=float(row["complete_s"])*1000,
                reference_reconstruction_ms=float(row["reference_reconstruction_s"])*1000,
                scanner_initialization_ms=float(row["scanner_initialization_s"])*1000,
                peak_device_mib=row.get("physical_run_peak_device_mib_sampled",row.get("peak_device_mib_sampled")),
                physical_objective_calls=row["objective_calls"],physical_accepted_updates=row["accepted_updates"]))
        write("runtime_memory.csv",main)
    bias=items("stationary_bias.csv")
    tracking=items("temporal_tracking.csv",acquisition="stationary",policy="adjacent_cumulative")
    if bias and tracking:
        write("stationary_bias.csv",[r for r in bias if r.get("metric_scope")!="continuous_stationary"]+
            [dict(metric_scope="continuous_stationary")|r for r in tracking])
    audit=OUT/"inference_dependency_audit.json"
    physical_audit=OUT/"physical_dependency_audit.json"
    if audit.exists() and physical_audit.exists():
        merged=json.loads(audit.read_text(encoding="utf-8"))
        merged["physical"]=json.loads(physical_audit.read_text(encoding="utf-8"))
        save(audit.name,merged)


def review(physical,matched,mode):
    decisions=[]
    def add(question,judgment,evidence):
        decisions.append(dict(question=question,judgment=judgment,evidence=evidence))
    def p95(tag):
        return number(static(tag),"p95_tre")
    a3,a4,larger=p95("A3_fixed"),p95("A4_fixed"),p95("A4_scaled")
    add("통합 모델의 개선","positive" if a3 is not None and a4 is not None and a4<a3 else "inconclusive",
        f"800-step A3/A4 P95 {display(a3)}/{display(a4)} mm. A4 4,267-step P95 {display(larger)} mm.")
    tests=[(p95(f"A{i}_fixed"),a4) for i in (5,6)]
    gains=[a<b for a,b in tests if a is not None and b is not None]
    add("512 초과 pose 다양성","positive" if len(gains)==2 and all(gains) else "negative" if len(gains)==2 and not any(gains) else "inconclusive",
        f"800-step A5/A6 P95 {display(tests[0][0])}/{display(tests[1][0])} mm. A4 {display(a4)} mm.")
    anat=[]
    for solo,multi in (("A4_fixed","B2"),("A6_fixed","B3")):
        for subject in ("18","20"):
            x,y=(number(static(tag,subject,table="subject_generalization.csv"),"p95_tre") for tag in (solo,multi))
            if x is not None and y is not None:
                anat.append(y<x)
    add("Subject 다양성","positive" if len(anat)==4 and all(anat) else "negative" if len(anat)==4 and not any(anat) else "inconclusive",
        f"동일 총 poses와 800-step의 unseen P95 비교에서 {sum(anat)}/{len(anat)} 개선.")
    resolution=lambda m,k,f: number(items("input_resolution_comparison.csv",split="matched_native_test",model=m,kind=k,stratum="all"),f)
    levels=("A4_fixed","res_intermediate","res_fine")
    res=[resolution(m,"all","p95_tre") for m in levels]
    rot=[resolution(m,"rotation","median_rotation_deg") for m in levels]
    joint=[a<res[0] and b<rot[0] for a,b in zip(res[1:],rot[1:]) if None not in (a,b,res[0],rot[0])]
    add("높은 해상도의 실제 정확도","positive" if any(joint) else "negative" if len(joint)==2 else "inconclusive",
        "Matched native 세 해상도의 P95 " + " / ".join(map(display,res)) + " mm.")
    small=[]
    for tag in ("small_oversample","small_multiscale","small_quarter","small_one"):
        for c in CONFIG["counts"]:
            for h in ("0.25","0.5"):
                a,b=(number(static(m,kind="rotation",table="small_rotation_sensitivity.csv",stratum=h,count=c),
                            "sensitivity_5pct") for m in ("A4_fixed",tag))
                if a is not None and b is not None:
                    small.append(b-a)
    add("작은 회전 민감도","positive" if small and median(small)>.02 else "negative" if small and max(small)<=.02 else "inconclusive",
        "0.25/0.5 mm별 경험적 5% FPR 민감도 변화 중앙값 "+display(median(small) if small else None)+".")
    d=items("temporal_tracking.csv",acquisition="stationary",policy="adjacent_cumulative",gate="none")
    drift=[number([r for r in d if r["model"]==m],"stationary_drift_mm")
           for m in ("prior_direction_reference","geometric","expanded_integrated")]
    add("확장 모델의 정지 안정성","positive" if None not in drift and drift[2]<drift[0] else "negative" if None not in drift
        else "inconclusive","Direct / integrated 512 / expanded terminal TRE "+ " / ".join(map(display,drift))+" mm.")
    selected=[r for r in physical if r["scenario"]=="complex" and r["policy"]=="first1"]
    values={r["branch"]:r for r in selected}
    ncc=values.get("OSEM_NCC")
    repairs=[r for r in selected if r["branch"] in ("C1","C2","C3","C4_selective")]
    improvements=[]
    for policy in ("first1","first5","stable"):
        arms={r["branch"]:r for r in physical if r["scenario"]=="complex" and r["policy"]==policy}
        if "C0" in arms and "C4_selective" in arms:
            gain=float(arms["C0"]["p95_tre_mm"])-float(arms["C4_selective"]["p95_tre_mm"])
            improvements.append((policy,gain))
    effective=any(gain>.05 for _,gain in improvements)
    add("Sparse refinement 정확도","positive" if effective else "negative" if improvements else "inconclusive",
        "Complex C4의 C0 대비 P95 개선 "+", ".join(f"{policy} {gain:.3f} mm" for policy,gain in improvements)+"."
        if improvements else "비교를 위한 physical run이 필요.")
    proven=bool(repairs and ncc and mode=="isolated_acquisition_timing")
    fast=[r for r in repairs if proven and float(r["complete_s"])<float(ncc["complete_s"])]
    add("Refinement 포함 속도","positive" if proven and fast else "negative" if proven else "inconclusive",
        f"같은 Complex에서 OSEM+NCC보다 짧게 측정된 refinement 경로 {len(fast)}개." if proven else "독립 GPU 시간 측정이 필요.")
    check=[r for r in matched if r["scenario"]=="complex" and r["policy"]=="first1" and r["branch"]!="OSEM_NCC" and
           r["source"] in ("isolated_frozen_dl","isolated_acquisition_timing")]
    frontier=[r["branch"] for r in check if ncc and all(float(r[k])<=float(ncc[k]) for k in ("p95_tre_mm","median_tre_mm"))
              and float(r["complete_s"])<float(ncc["complete_s"])]
    add("OSEM+NCC 수준 정확도와 속도 동시 달성","positive" if proven and frontier else "negative" if proven else "inconclusive",
        "Complex에서 OSEM+NCC의 median, P95와 전체 처리 시간을 동시에 충족한 경로 "+(", ".join(frontier) or "확인 전 또는 없음")+".")
    audited=all((OUT/f).exists() for f in ("inference_dependency_audit.json","physical_dependency_audit.json"))
    add("배포용 입력 제약","positive" if audited else "inconclusive","동결 모델과 geometry-only physical 경로의 파일 접근 감사.")
    nominal,background=(number(items("temporal_tracking.csv",model="geometric",acquisition=scene,seed="archived",
                                    gate="none",policy="first_observed_1s"),"p95_tre_mm")
                        for scene in ("complex","complex_random_scatter"))
    background_gap=background-nominal if None not in (background,nominal) else None
    add("후속 연구 방향","positive" if background_gap is not None and background_gap>.5 else "inconclusive",
        f"통합 모델의 Complex background에 따른 P95 차이 {display(background_gap)} mm. "
        "관측 background에서의 projection matching과 작은 회전에서의 count·FPR 의존성을 우선 검증.")
    write("decision.csv",decisions)
    return decisions


def deployment_summary(matched):
    rows={r["branch"]:r for r in matched if r["scenario"]=="complex" and r["policy"]=="first1"}
    if not {"expanded_integrated","OSEM_NCC","C4_selective"}.issubset(rows):
        return ""
    fast,ncc,refined=(rows[k] for k in ("expanded_integrated","OSEM_NCC","C4_selective"))
    gains=[]
    for policy in ("first5","stable"):
        branches={r["branch"]:r for r in matched if r["scenario"]=="complex" and r["policy"]==policy}
        if {"C0","C4_selective"}.issubset(branches):
            gain=float(branches["C0"]["p95_tre_mm"])-float(branches["C4_selective"]["p95_tre_mm"])
            gains.append(f"{policy} {gain:.3f} mm")
    reference_note=("Reference별 C4의 P95 감소량은 "+", ".join(gains)+"입니다. ") if gains else ""
    return (f"동일 Complex의 첫 1초 관측을 reference로 사용했을 때 확장 통합 DL의 P95는 "
            f"{float(fast['p95_tre_mm']):.3f} mm, OSEM+NCC의 P95는 {float(ncc['p95_tre_mm']):.3f} mm였습니다. "
            f"전체 처리 시간은 각각 {float(fast['complete_s']):.3f}초와 {float(ncc['complete_s']):.3f}초였습니다. "
            f"C4는 P95를 {float(refined['p95_tre_mm']):.3f} mm까지 낮추는 데 {float(refined['complete_s']):.3f}초를 썼습니다. "
            "첫 1초 reference에서는 확장 통합 DL을 기본 경로로 채택했습니다. "
            +reference_note+
            "처리 시간 표는 scanner와 모델이 준비된 뒤의 결과입니다. 새 scanner 준비 비용과 reference가 관측될 때까지의 지연은 별도입니다.")


def main():
    physical,mode=physical_data()
    consolidate(physical,mode)
    matched=matched_rows(physical,mode)
    decisions=review(physical,matched,mode)
    plot()
    completed=[f for f in EXPECTED if (OUT/f).exists() and (OUT/f).stat().st_size>2]
    if "input_resolution_comparison.csv" in completed and not items("input_resolution_comparison.csv",split="matched_native_test"):
        completed.remove("input_resolution_comparison.csv")
    pending=[f for f in EXPECTED if f not in completed]
    resources={f.stem:json.loads(f.read_text()) for f in OUT.glob("projection_*_resources.json")}
    checkpoints=[dict(path=str(f.relative_to(HERE)),bytes=f.stat().st_size) for f in sorted(CKPT.rglob("*")) if f.is_file()]
    plots=sorted((OUT/"figures").glob("*.png"))
    save("artifact_inventory.json",dict(checkpoints=checkpoints,reused_checkpoint_root=str(P3/"checkpoints"),
        projection_cache=str(CACHE.relative_to(HERE)),raw_subjects="results/subjects",frozen_package="results/checkpoints/inference",
        scanner_lookup="results/checkpoints/geometry_*.npz",preprocessing=["project.py","config.json"]))
    save("progress.json",dict(completed=completed,pending=pending,resources=resources,figures=[f.name for f in plots],
        cache_counts={f.name:len(list(f.glob("*.npz"))) for f in CACHE.iterdir() if f.is_dir()},
        training_checkpoints=len(list(CKPT.glob("*.pt"))),device="GPU 0",physical_timing=mode if physical else None))
    long=static("A6_scaled")
    expansion=(f"8,533-step 2,048-pose 모델은 median TRE {display(number(long,'median_tre'))} mm, "
               f"P95 {display(number(long,'p95_tre'))} mm, TRE ≤1 mm 비율 "
               f"{display(100*number(long,'tre_le1'),1)}%였습니다.") if long else ""
    populate=dict(pairs=pairs(),subjects=subjects(),resolutions=resolutions(),small=small_rotation(),tracks=track_table(),
        subject_tracks=track_subject_table(),aggregation=small_aggregation(),
        activity=activity_table(),deployment=deployment_summary(matched),
        expansion=expansion,
        physical=physical_table(physical),decisions="\n".join(f"{i}. **{d['judgment']}** · {d['question']}. {d['evidence']}"
            for i,d in enumerate(decisions,1)),images="\n".join(f"- [{f.stem.replace('_',' ')}](results/figures/{f.name})" for f in plots),
        a3=display(number(static("A3_fixed"),"p95_tre")),a4=display(number(static("A4_fixed"),"p95_tre")),
        a4_long=display(number(static("A4_scaled"),"p95_tre")),
        batch=display(number(items("runtime_memory.csv",model="geometric",kind="batch1"),"complete_ms")),
        pending="미완료 산출물은 "+", ".join(pending)+"입니다." if pending else "요청한 정량 산출물을 생성했습니다.",
        timing=("다른 Pilot 4 GPU 작업이 끝난 후 실행한 시간입니다." if mode=="isolated_acquisition_timing" else
                "초기 physical pilot이 다른 GPU 작업과 겹쳤습니다. 이 단계의 시간으로 속도 우위를 판단하지 않았습니다.") if physical else "",
        references=reference_table(physical),gates=decision_gates())
    (HERE/"report.md").write_text(REPORT.format(**populate),encoding="utf-8")


if __name__=="__main__":
    main()
