"""Write the comparative benchmark report from completed observations."""
from collections import defaultdict
import json
from statistics import median

from .common import HERE, OUT, read
from .comparison import aggregate, collect, statistic
from .figures import draw, primary, select, short


def fmt(x,n=3):
    return f"{float(x):.{n}f}" if x not in ("",None) else "—"


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]+
                     ["| "+" | ".join(map(str,r))+" |" for r in rows])


def seed_balanced(rows,metric):
    by_acquisition=defaultdict(list)
    for row in rows:
        by_acquisition[row["observation"]].append(float(row[metric]))
    return median(median(v) for v in by_acquisition.values()) if by_acquisition else ""


def main():
    rows,frames,_,ablation=collect()
    draw(rows,frames,ablation)
    combined=select(rows,arm="combined")
    proto=select(combined,model="Proposed")
    osem=select(combined,model="OSEM_NCC")
    m0,m1=(statistic(s,"p95_tre_mm") for s in (proto,osem))
    t0,t1=(statistic(s,"complete_s") for s in (proto,osem))
    headline=[]
    for name,test in (("Frozen",proto),("OSEM + NCC",osem),("Park fixed MI",select(combined,model="Park_projected_MI")),
                      ("DL-HMC fine-tuned",select(combined,cohort="DL_HMC finetune best")),
                      ("DL-HMC++ fine-tuned",select(combined,cohort="DL_HMC_plus finetune best"))):
        if test:
            headline.append([name,*[fmt(seed_balanced(test,k)) for k in ("p95_tre_mm","complete_s")]])
    delivery=[]
    resources=[]
    for model in dict.fromkeys(r["model"] for r in combined):
        f=select(combined,model=model)
        delivery.append([short(model),f[0]["track"],f[0]["scope"],len(f),fmt(statistic(f,"median_tre_mm")),
            fmt(statistic(f,"p95_tre_mm")),fmt(statistic(f,"tre_le1")*100,1)+"%",fmt(statistic(f,"complete_s"))])
        if f[0]["scope"] in ("matched","adaptive pipeline","validation selected","selected subset"):
            resources.append([short(model),fmt(statistic(f,"backprojection_s")),fmt(statistic(f,"warm_p95_s")),
                              fmt(statistic(f,"peak_device_sampled_mib",1),0),fmt(statistic(f,"peak_torch_mib",1),0)])
    worst=max(aggregate(proto,("scene",)),key=lambda r:r["p95_tre_mm"])
    subjects=aggregate(select(rows,model="Proposed"),("subject","arm"))
    dl=[r for r in primary(rows) if r.get("architecture") and r["arm"]=="combined"]
    dl_arms=aggregate(dl,("display","scope"))
    scene_table=[]
    for arm in ("true","combined"):
        for scene in ("stationary","sudden","gradual","complex"):
            view=select(rows,arm=arm,scene=scene)
            frozen=statistic(select(view,model="Proposed"),"p95_tre_mm")
            ncc=statistic(select(view,model="OSEM_NCC"),"p95_tre_mm")
            plus=statistic(select(view,architecture="DL_HMC_plus",protocol="finetune",budget="best"),"p95_tre_mm")
            scene_table.append([arm,scene,fmt(frozen),fmt(ncc),fmt(plus)])
    observed=len({r["model"] for r in rows if r.get("architecture")})
    training=defaultdict(list)
    for p in sorted(OUT.glob("trained_*.json")):
        run=json.loads(p.read_text())
        training[run["architecture"],run["protocol"]].append(run)
    corpus=sum(1 for p in (OUT/"training_data").glob("[0-9][0-9][0-9][0-9].npz"))
    lines=[
        "# V-01 · Frozen projection-domain estimator 비교 검증",
        "",
        "Vision 600 native fully 3D non-TOF 관측 48건을 사용했습니다. BrainWeb 04, 18, 20에서 네 trajectory와 두 Poisson seed를 각각 true-only 및 10% random + 20% scatter로 평가했습니다. 입력은 1초 단위, nominal true rate는 300k/s입니다. 동결 모델은 extended_range_184113과 첫 관측 1초 R0를 사용합니다.",
        "",
        f"Combined 24건의 acquisition별 P95 TRE 중앙값은 frozen {m0:.3f} mm 및 OSEM+NCC {m1:.3f} mm였습니다. 전체 처리 시간 중앙값은 {t0:.3f}초 및 {t1:.3f}초였습니다. Frozen 측정의 출처는 {proto[0]['runtime_source']}입니다.",
        "",
        table(["방법","P95 TRE (mm)","전체 시간 (s)"],headline),
        "",
        "Fine-tuned 행은 acquisition별로 세 training seed의 중앙값을 계산한 뒤 24건의 중앙값을 취했습니다. 두 architecture의 일반 scratch는 motion response가 약했고, DL-HMC는 fine-tuning 후에도 큰 움직임의 validation 오차가 컸습니다. 비교는 이 장비와 simulation에서 학습한 checkpoint의 결과입니다.",
        "",
        "## 평가 범위",
        "",
        "Track A는 같은 acquisition의 첫 관측 1초를 기준으로 같은 59개 moving frame과 같은 GM/WM 좌표를 평가합니다. Track B는 MAC segmentation과 Summing Tree가 선택한 reference를 사용합니다. Observed bridge는 관측 영상으로 첫 프레임 좌표에 연결한 Track B 변형입니다. Exact sparse는 04 Complex 두 seed의 true-only와 combined를 사용합니다.",
        "",
        "Exp. 15의 Local Fisher는 0.1초 Complex random+scatter에서 oracle 및 첫 1초 OSEM reference로 정렬 ROI RMSE 1.238 mm 및 4.009 mm를 기록했습니다. Reference별 pose proposal과 Jacobian을 사용한 기존 결과이며 아래 1초 P95 TRE 표의 비교 범위에는 포함하지 않았습니다. [Exp. 15 결과](../exp15_reference_dependency/report.md)",
        "",
        "Combined arm의 acquisition별 통계 중앙값입니다. 아래 n은 각 checkpoint가 평가한 Poisson acquisition 수입니다.",
        "",
        table(["방법","Track","범위","n","Median TRE (mm)","P95 TRE (mm)","TRE ≤1 mm","전체 시간 (s)"],delivery),
        "",
        "## DL-HMC 및 DL-HMC++",
        "",
        f"Native pose corpus는 {corpus:,}/3,070행 생성되었으며 공식 모델 조건 {observed}개의 독립 관측 결과가 포함되어 있습니다. 공식 checkpoint zero-shot, fine-tuning, scratch, 고정 800-step 및 validation-selected checkpoint에 각각 ID를 부여했습니다. 학습 및 sanity CSV는 동일 관측, 독립 정지 관측, 작은 이동과 회전, 큰 움직임, 순서 반전, 고정 시간차에서의 반응과 소규모 overfit을 기록합니다.",
        "",
    ]
    if training:
        lines.extend([table(["Architecture","학습","seed 수","실행 step 범위","Best validation P95 범위 (mm)"],
            ([short(arch),protocol,len(done),
              f"{min(r['steps'] for r in done)}–{max(r['steps'] for r in done)}",
              f"{min(r['best_validation_p95_mm'] for r in done):.3f}–{max(r['best_validation_p95_mm'] for r in done):.3f}"]
             for (arch,protocol),done in training.items())),""])
    if (OUT/"dl_diagnostic_curves.csv").exists():
        lines.extend(["DL-HMC의 validation 정체를 확인하기 위해 동일 pose bank와 MSE를 사용한 FP32·batch 32 scratch 진단을 seed 한 개에서 실행했습니다. Batch 크기와 수치 정밀도를 함께 바꾼 비교입니다. [진단 학습 곡선](results/dl_diagnostic_curves.csv)",""])
    if (OUT/"dl_staged_curves.csv").exists():
        lines.extend(["단계적 scratch 진단은 원래 2,048개 pose의 300k/s true-only 관측으로 1,600 step을 학습한 뒤, 확장 pose와 background를 포함한 전체 corpus로 1,600 step을 학습했습니다. 같은 공식 architecture와 MSE를 사용했습니다. 전체 corpus 단계의 validation에서 checkpoint를 선택했습니다. [단계적 학습 곡선](results/dl_staged_curves.csv)",""])
    if dl_arms:
        lines.extend([table(["학습 조건","상태","training seed 수","P95 TRE (mm)","전체 시간 (s)"],
            ([short(r["display"]),r["scope"],r["training_seeds"],fmt(r["p95_tre_mm"]),fmt(r["complete_s"])] for r in dl_arms)),
            "", "고정 시간차에서 출력 변화가 0.1 이하인 조건은 weak motion response로 표시했습니다. Large-motion validation에서 identity 대비 P95 TRE가 5% 이상 감소한 조건을 비교 요약에 포함했습니다. 마지막 600 step에서도 validation P95가 크게 줄어든 조건에는 budget-limited 표시를 유지했습니다.", ""])
        for r in dl_arms:
            ratio=r["complete_s"]/t0
            group=[x for x in dl if x["display"]==r["display"] and x["scope"]==r["scope"]]
            pci=statistic(group,"backprojection_s")
            lines.append(f"- {short(r['display'])}의 전체 처리 시간은 frozen의 {ratio:.2f}배였으며 PCI backprojection 중앙값은 {fmt(pci)}초였습니다. P95 TRE 차이는 비교 모델에서 frozen을 뺐을 때 {r['p95_tre_mm']-m0:+.3f} mm였습니다.")
        lines.append("")
    else:
        lines.extend(["학습된 DL-HMC/DL-HMC++의 독립 검증 결과는 아직 집계되지 않았습니다. 두 architecture에 대한 상대 정확도와 PCI backprojection 비용의 영향을 판단하려면 해당 검증 결과가 필요합니다.",""])
    lines.extend([
        "## 시간과 메모리",
        "",
        "전체 시간은 sparse native 관측 읽기, 관측 reference 구성, PCI 또는 재구성 및 pose 추정을 포함합니다. DL 기준법은 batch 8 전체 처리 시간과 batch 1 프레임 지연 시간을 각각 측정합니다. 중간 PCI cache 읽기는 별도로 기록합니다. PCI와 DL warm 단계는 acquisition별 세 번 반복했습니다. 기존 conventional 결과는 동일 GPU 0에서 수행한 acquisition별 1회 실행입니다. Torch allocator peak와 샘플링한 전체 GPU 사용량을 각각 기록합니다.",
        "",
        table(["방법","PCI 중앙값 (s)","Warm P95 중앙값 (s)","GPU 관측 peak (MiB)","Torch allocator peak (MiB)"],resources),
        "",
        "## 실패 조건과 일반화",
        "",
        f"Combined에서 frozen의 sequence P95가 가장 높은 trajectory는 {worst['scene']}였고 중앙값은 {worst['p95_tre_mm']:.3f} mm였습니다. Transition P95, 정지 jitter와 terminal error, 프레임 내 잔차, 5 mm 이상 움직임의 추정 크기 편향을 acquisition 단위로 기록했습니다.",
        "",
        table(["BrainWeb","Background","n","Frozen P95 TRE (mm)","TRE ≤1 mm"],
            ([r["subject"],r["arm"],r["acquisitions"],fmt(r["p95_tre_mm"]),fmt(r["tre_le1"]*100,1)+"%"] for r in subjects)),
        "",
        table(["Background","Trajectory","Frozen P95 (mm)","OSEM + NCC P95 (mm)","DL-HMC++ fine-tuned P95 (mm)"],scene_table),
        "",
        "Combined Stationary에서는 DL-HMC++ fine-tuning의 P95가 더 낮았고, Combined Sudden에서는 OSEM+NCC가 근소하게 앞섰습니다. Unseen BrainWeb 20은 BrainWeb 18보다 두 background 조건 모두에서 frozen 오차가 높았습니다.",
        "",
        "Sudden recovery는 마지막 transition frame 이후 TRE ≤1 mm가 두 frame 연속 유지되는 첫 시점으로 정의했습니다. 관측 종료까지 회복되지 않은 경우의 비율을 따로 기록했습니다. 작은 회전은 GT 회전 0.15–1° 및 GT 이동 ≤0.3 mm인 frame에서 실제 회전 방향으로 0.15° 이상 추정한 비율입니다. 300k/s가 유일한 confirmation true rate이며 frame의 관측 prompt 수를 함께 기록했습니다.",
        "",
        "Paired delta는 같은 acquisition별 frozen 값에서 comparator 값을 뺀 값입니다. 여러 training seed를 묶은 행은 acquisition 안에서 seed 중앙값을 계산한 후 쌍을 구성합니다. Subject 단위 bootstrap은 같은 subject의 trajectory와 Poisson seed를 함께 재표본화합니다. 독립 subject가 세 명이므로 구간은 기술 통계로 해석합니다.",
        "",
        "## 기존 ablation",
        "",
        "Direction separation, antisymmetric head, pose bank 크기, background replay, extended range 및 pooling 해상도는 각 pilot의 동일 관측 조건과 ROI로 비교했습니다.",
        "",
    ])
    groups=defaultdict(list)
    for r in ablation:
        groups[(r["component"],r["context"])].append(r)
    lines.extend([table(["구성","비교 조건","모델별 중앙값 (mm)"],(
        [component,context,", ".join(f"{m} {fmt(statistic(select(data,model=m),metric))}"
         for m in dict.fromkeys(r["model"] for r in data))]
        for (component,context),data in groups.items()
        for metric in ("p95_gain_mm" if component=="relative motion range" else "p95_tre_mm",))),
        "",
        "각 matched 실험에서 direction separation과 background replay가 P95 TRE를 줄였고, range extension은 Sudden·Gradual의 오차를 줄였습니다. Antisymmetric head에 따른 P95 차이는 작았고, pose bank 확대의 개선은 단조롭지 않았습니다. 해상도 비교에서는 coarse pooling의 P95가 가장 낮았습니다.",
        "",
        "## 다음 validation",
        "",
        "독립 simulation에서 관측 reference를 사용한 결과는 frozen pose estimator를 motion-compensated reconstruction 평가에 연결할 근거를 제공합니다. 실제 보정 영상 개선, attenuation 및 CT 정합, 임상 데이터 일반화는 후속 검증 항목입니다.",
        "",
    ])
    if (OUT/"frozen_reproduction.csv").exists():
        r=read("frozen_reproduction.csv")
        delta=max(float(x["absolute_delta_mm"]) for x in r)
        lines.extend([f"동결 패키지 48건 재실행의 acquisition P95 TRE 최대 절대 차이는 {delta:.6f} mm였습니다.",""])
    if (OUT/"dl_batched_equivalence.csv").exists():
        checks=read("dl_batched_equivalence.csv")
        compared=[r for r in checks if r["evaluation_batch"]=="8"]
        if compared:
            delta_t=max(float(r["max_translation_difference_mm"]) for r in compared)
            delta_r=max(float(r["max_rotation_difference_deg"]) for r in compared)
            lines.extend([f"DL checkpoint {len(compared)}개에서 batch 1과 batch 8의 최대 관측 차이는 {delta_t:.4f} mm와 {delta_r:.4f}°였습니다. 허용 오차를 넘는 조건은 batch 1로 평가하도록 지정했습니다. [Batch equivalence](results/dl_batched_equivalence.csv)",""])
    lines.extend(["## 결과 파일","",
        "[구현 감사](baseline_implementation_audit.md) · [획득별 결과](results/acquisition_level_results.csv) · [Paired 비교](results/paired_effect_sizes.csv) · [시간](results/runtime_breakdown.csv) · [메모리](results/memory_comparison.csv)",""])
    lines.extend(f"- [{p.stem}](results/figures/{p.name})" for p in sorted((OUT/"figures").glob("*.png")))
    (HERE/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
