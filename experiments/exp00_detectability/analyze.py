"""Verify, summarize and visualize the two completed Experiment 0 pilot shards."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import norm

from simulation_environment.common import CASES, read_json, write_csv, write_json
from .run import HERE, METHODS, REPRESENTATIONS
from .figures import render


METHOD_NAMES = dict(zip(METHODS, ('Count-normalized L2 distance', '1 − NCC', 'COD', 'LOR midpoint covariance difference', 'Radial first-order moment difference', 'Radial second-order moment difference', 'Poisson likelihood ratio', 'Total count difference'), strict=True))


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def wilson(k, n):
    z = norm.ppf(.975)
    p = k / n
    mid = (p + z*z/(2*n)) / (1+z*z/n)
    span = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return max(0., mid - span), min(1., mid + span)


def aggregate(root, cfg):
    parts = [root / "shards" / case for case in CASES]
    environments = {case: read_json(part / "environment.json") for case, part in zip(CASES, parts, strict=True)}
    for part in parts:
        assert read_json(part / "complete.json")["evaluated_motions"] == 36
    all_rows = {}
    for file in ("motion_scores.csv", "noise_free_scores.csv", "motion_displacement.csv",
                 "projection_statistics.csv", "runtime_memory.csv", "representation_benchmark.csv"):
        all_rows[file] = [row for part in parts for row in read_csv(part / file)]
        write_csv(root / file, all_rows[file])
    grouped = defaultdict(list)
    paired = {}
    seed_inputs = {}
    for row in all_rows["motion_scores.csv"]:
        key = (row["phantom"], int(row["expected_reference_count"]), row["representation"], row["metric"])
        grouped[key + (row["split"], row["pose"])].append(row)
        if row["metric"] == METHODS[0]:
            pair_key = (row["phantom"], row["split"], row["pose"], row["duration_s"], row["replicate"])
            trial = (row["pair_seed"], row["count_a"], row["count_b"])
            assert paired.setdefault(pair_key, trial) == trial
            assert seed_inputs.setdefault(row["pair_seed"], pair_key) == pair_key
    assert len(seed_inputs) == len(paired) == len(CASES)*4*(400+36*20)
    output = []
    for key, moving in grouped.items():
        phantom, count, rep, method, split, pose = key
        if split != "motion":
            continue
        null = grouped[key[:4] + ("calibration", "static")]
        test = grouped[key[:4] + ("static_test", "static")]
        ns, nt, nm = (cfg[k] for k in ("calibration_pairs", "test_pairs", "motion_repetitions"))
        assert [len(null), len(test), len(moving)] == [ns, nt, nm]
        assert len({row["pair_seed"] for row in null + test + moving}) == ns + nt + nm
        calibration, static, motion = (np.array([float(r["score"]) for r in sample])
                                       for sample in (null, test, moving))
        cutoff = np.quantile(calibration, cfg["threshold_quantile"])
        false_alarms = int(np.count_nonzero(static > cutoff))
        hits = int(np.count_nonzero(motion > cutoff))
        wins = (motion[:, None] > static).astype(np.float32)
        wins += .5 * (motion[:, None] == static)
        # Resampling is deterministic and independent of all Poisson seeds.
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 4009, len(output)]))
        nboot = cfg["bootstrap_repetitions"]
        w1 = rng.multinomial(nm, np.full(nm, 1/nm), nboot).astype(np.float32)
        w0 = rng.multinomial(nt, np.full(nt, 1/nt), nboot).astype(np.float32)
        bootstrap = np.sum((w1 @ wins) * w0, axis=1) / (nm * nt)
        auc_lo, auc_hi = np.percentile(bootstrap, [2.5,97.5])
        tpr_lo, tpr_hi = wilson(hits, nm)
        fpr_lo, fpr_hi = wilson(false_alarms, nt)
        row = moving[0]
        output.append({"phantom": phantom, "count": count, "duration_s": float(row["duration_s"]),
                       "representation": rep, "metric": method, "family": row["family"], "axis": row["axis"],
                       "amplitude": int(row["amplitude"]), "pose": pose, "calibration_pairs": ns,
                       "static_test_pairs": nt, "motion_pairs": nm, "threshold": float(cutoff),
                       "auroc": float(wins.mean()), "auroc_ci_low": float(auc_lo), "auroc_ci_high": float(auc_hi),
                       "sensitivity": hits/nm, "sensitivity_ci_low": tpr_lo, "sensitivity_ci_high": tpr_hi,
                       "test_fpr": false_alarms/nt, "test_fpr_ci_low": fpr_lo, "test_fpr_ci_high": fpr_hi,
                       "specificity": 1-false_alarms/nt, "specificity_ci_low": 1-fpr_hi,
                       "specificity_ci_high": 1-fpr_lo,
                       "static_score_median": float(np.median(static)), "motion_score_median": float(np.median(motion)),
                       "motion_zero_eligible_fraction": float(np.mean([int(r["eligible_profiles"]) == 0 for r in moving])),
                       "static_zero_eligible_fraction": float(np.mean([int(r["eligible_profiles"]) == 0 for r in test])),
                       "shared_pair_and_aggregation_seconds": float(row["shared_pair_and_aggregation_seconds"])})
    assert len(output) == len(CASES)*36*len(cfg["pilot_durations_s"])*2*len(METHODS)
    assert len(all_rows["motion_scores.csv"]) == len(CASES)*4*(400+36*20)*2*len(METHODS)
    assert len(all_rows["noise_free_scores.csv"]) == len(CASES)*37*2*len(METHODS)
    write_csv(root / "performance_summary.csv", output)
    write_json(root / "config.json", {"pilot": cfg, "environment_by_phantom": environments})
    return environments, output, all_rows


def make_report(root, environments, perf, data):
    sketches = data["projection_statistics.csv"]
    checkpoints = data["motion_displacement.csv"]
    timings = data["runtime_memory.csv"]
    noise = data["noise_free_scores.csv"]
    env = environments[CASES[0]]
    quality = read_json(root / "metric_check.json")
    assert quality["status"] == "PASS"
    lines = [
        "# Experiment 0 · Vision 600 projection-domain motion detectability pilot", "",
        "Shepp–Logan과 BrainWeb 04에서 정지 pair와 rigid-motion pair를 비교했다. "
        "각 phantom의 표준 RAS+ activity와 검증된 Vision 600 fully 3D non-TOF projector를 사용했다. "
        "부록의 수치는 4개 count와 축·부호를 분리한 36개 motion 조건의 pilot 결과다.", "",
        "## 환경과 설계", "",
        f"- 영상 shape {env['standard_configuration']['phantom']['image_shape']}, voxel {env['standard_configuration']['phantom']['voxel_size_mm']} mm, FOV 320³ mm, RAS+ 원점 기준 회전.",
        f"- VRP {tuple(env['geometry']['sinogram_shape'])}, 760 physical crystals/ring, 80 crystal rings, "
        f"평균 ring pitch {env['geometry']['ring_spacing_mm']:.4f} mm, MRD 79, span 1. [검증 환경](../../../simulation_environment/vision600/reports/simulation_environment.md)",
        "- 300,000 true coincidences/s. 0.1, 1, 5, 30초에서 각각 30k, 300k, 1.5M, 9M의 기대 reference count를 사용했다. "
        "각 phantom의 α는 reference projection 합계에서 정했고 motion pose에도 같은 α를 사용했다.",
        "- X/Y/Z에 대해 ±2, ±5, ±10 mm translation과 ±2°, ±5°, ±10° rotation을 독립적으로 적용했다. "
        "각 phantom·count에서 calibration H0 200 pairs, 독립 test H0 200 pairs, 각 H1 조건 20 pairs를 생성했다.",
        "- 감쇠·scatter·random 항이 없는 independent binwise Poisson 모델이다. "
        "누적 강도의 exponential arrival로 빈 bin을 건너뛰고, 점유된 bin의 count만 GPU에서 집계했다. "
        "같은 bin count를 R0와 R1에 사용하고 pair마다 합계 보존을 검사했다. Pose당 projection을 한 번 생성해 해당 조건에서 재사용했다.",
        "- 실행 범위는 pairwise pilot이다. Noise-free 점수는 line integral 단위의 (P x)에서 계산했다. "
        "Deviance와 total-count difference의 noise-free 절댓값은 line integral scale에 비례한다.", "",
        "## Metric과 통계", "",
        "| Metric | Score |", "|---|---|",
        "| Count-normalized L2 distance | 전체 count로 각각 정규화한 두 분포의 L2 거리 |",
        "| 1 − NCC | 전체 flatten VRP의 1 − Pearson NCC. Structural zero를 포함해 전체 길이를 사용 |",
        "| COD | Count-weighted LOR midpoint centroid 간 유클리드 거리 |",
        "| LOR midpoint covariance difference | 3D weighted population covariance 간 Frobenius 거리 |",
        "| Radial first-order moment difference | View·plane별 radial centroid 차이의 가중 RMS |",
        "| Radial second-order moment difference | View·plane별 radial 중앙 2차 모멘트 차이의 가중 RMS |",
        "| Poisson likelihood ratio | 동일 exposure pooled rate를 사용하는 Poisson deviance. 양의 관측 count 항만 합산 |",
        "| Total count difference | 두 pair의 전체 count 차이 절댓값 |", "",
        "R1은 view/radial 4×4 sum pooling이고 plane을 유지한다. "
        "COD, covariance, radial moment의 pooled 좌표는 해당 4×4 안의 물리적으로 유효한 constituent midpoint와 signed radial 좌표의 산술 평균이다. "
        "radial moment 지표은 양쪽 profile count가 모두 2 이상일 때만 사용하고, 가중치는 양쪽 count 중 작은 값이다. "
        "적격 profile이 없으면 score 0을 기록하고 빈도도 별도로 저장했다. Noise-free 평가에서 같은 규칙을 line integral에 적용했다.", "",
        "Calibration H0 score의 95th percentile을 초과하면 양성으로 판정했다. "
        "Test FPR과 specificity는 독립 H0에서 구했다. AUROC는 tie를 0.5로 세었다. "
        "AUROC CI는 test H0/H1 층화 bootstrap 300회 percentile이며, sensitivity·FPR·specificity에는 Wilson 95% CI를 사용했다. "
        "Calibration cutoff를 고정한 구간이다.", "",
        "## Count-dependent detectability", "",
        "표는 Poisson likelihood ratio, 원본 R0의 조건별 AUROC를 axis·부호·크기 18개 조건에서 각각 계산한 뒤 중앙값을 낸 것이다.", "",
        "| Phantom | Motion | 30k | 300k | 1.5M | 9M |", "|---|---|---:|---:|---:|---:|",
    ]
    for case in CASES:
        for family in ("translation", "rotation"):
            cells = [median([r["auroc"] for r in perf if (r["phantom"],r["family"],r["count"],r["representation"],r["metric"])
                             == (case,family,n,"original","poisson_deviance")]) for n in (30_000,300_000,1_500_000,9_000_000)]
            lines.append(f"| {case} | {family} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")
    lines += ["", "### 30k와 300k의 method별 성능", "",
              "아래 값은 두 phantom과 모든 signed pose에서 얻은 조건별 AUROC 및 5% nominal FPR sensitivity의 중앙값이다.", "",
              "| Metric | 30k original AUROC / sensitivity | 30k pooling AUROC / sensitivity | 300k original AUROC / sensitivity | 300k pooling AUROC / sensitivity |",
              "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        cells = []
        for count, rep in ((30_000, "original"), (30_000, "pooling"), (300_000, "original"), (300_000, "pooling")):
            candidates = [r for r in perf if (r["metric"], r["count"], r["representation"]) == (method, count, rep)]
            cells.append(f"{median(r['auroc'] for r in candidates):.3f} / {median(r['sensitivity'] for r in candidates):.3f}")
        lines.append(f"| {METHOD_NAMES[method]} | " + " | ".join(cells) + " |")
    lines += ["", "### Motion, phantom, pooling", "",
              "아래 pooling−original 값은 각 signed pose에서 짝지어 비교한 AUROC 차이의 중앙값이다.", "",
              "| Metric | 30k | 300k | 1.5M | 9M |", "|---|---:|---:|---:|---:|"]
    key = {(r["phantom"],r["pose"],r["count"],r["metric"],r["representation"]):r["auroc"] for r in perf}
    for method in METHODS:
        cells = [median(v - key[(*k[:4], "original")] for k,v in key.items() if k[2:]==(count,method,"pooling"))
                 for count in (30_000,300_000,1_500_000,9_000_000)]
        lines.append(f"| {METHOD_NAMES[method]} | " + " | ".join(f"{v:+.3f}" for v in cells) + " |")
    likelihood_results = [r for r in perf if r["metric"]=="poisson_deviance" and r["representation"]=="original"]
    for case in CASES:
        for family in ("translation", "rotation"):
            r = [v for v in likelihood_results if v["phantom"]==case and v["family"]==family
                 and v["count"]==300_000 and abs(v["amplitude"])==5]
            low, high = min(r, key=lambda v:v["auroc"]),max(r, key=lambda v:v["auroc"])
            lines += ["", f"- {case} {family}의 300k, |5| 조건에서 Poisson likelihood ratio AUROC 범위는 "
                      f"{low['auroc']:.3f} ({low['axis']} {low['amplitude']:+d})에서 "
                      f"{high['auroc']:.3f} ({high['axis']} {high['amplitude']:+d})였다."]
    lines += ["", "## Noise-free sensitivity, clipping과 불안정 조건", ""]
    for case in CASES:
        stats = [r for r in sketches if r["phantom"]==case and r["family"]!="static"]
        nums = [float(r["relative_count_change"]) for r in stats]
        sample = [float(r["score"]) for r in noise if r["phantom"]==case and r["family"]!="static"
                  and r["metric"]=="normalized_l2" and r["representation"]=="original"]
        moments = [r["motion_zero_eligible_fraction"] for r in perf if r["phantom"]==case and r["count"]==30_000
                   and r["metric"]=="radial_mean_mm" and r["representation"]=="original"]
        lines.append(f"- {case}의 noise-free normalized L2 범위는 {min(sample):.4g}–{max(sample):.4g}, "
                     f"동일 α에서 pose별 전체 기대 count 변화는 {min(nums):+.2%}–{max(nums):+.2%}였다. "
                     f"30k R0의 적격 radial profile이 없는 H1 pair 비율 중앙값은 {median(moments):.1%}였다.")
    lines += ["", f"Grid clipping으로 분류된 조건은 {sum(r['fov_clipped']=='True' for r in checkpoints)}개였다. "
              "Projection 합계와 물리 변위는 별도 CSV에 기록했다.",
              f"작은 dense 기준에서 CUDA metric 8개를 대조했고, 2,400 Poisson pair의 count 평균·분산, "
              f"pooling의 합계 보존, 대표 plane 재현을 검증했다. 관측된 pair member total count 상관은 "
              f"{quality['member_count_correlation']:+.4f}였다. [수치 검증](metric_check.json)",
              "", "## 계산 시간과 메모리", ""]
    for case in CASES:
        stamps = [r for r in timings if r["phantom"]==case]
        fore = [float(r["projection_or_load_seconds"]) for r in stamps if r["duration_s"]=="" and r["family"]!="static"]
        prep = [float(r["projection_cache_seconds"]) for r in stamps if r["duration_s"]=="" and r["family"]!="static"]
        scoring = sum(float(r["sampling_and_metrics_seconds"]) for r in stamps)
        gpu = max(int(r["gpu_pool_reserved_bytes"]) for r in stamps)/2**30
        rss = max(int(r["process_peak_rss_bytes"]) for r in stamps)/2**30
        lines.append(f"- {case}의 motion projection 중앙값 {median(fore):.2f}초, projection cache 전처리 중앙값 "
                     f"{median(prep):.2f}초/pose. Poisson과 metric 집계 합계 {scoring:.1f}초, "
                     f"기록된 GPU pool 예약 최대 {gpu:.2f} GiB, peak RSS {rss:.2f} GiB.")
    lines += ["", "GPU 동기화를 포함해 forward 중심 단계와 block cache 전처리를 구분했다. Forward 중심 단계에는 캐시 병합 비용도 포함된다. "
              "샘플링·pooling·metric 집계는 동일 CUDA kernel에서 융합해 측정했다. "
              "original과 pooling의 개별 replay benchmark는 각 representation의 샘플링과 GPU 집계를 측정한다. 독립 평가 pair와 분리했다.", "", "## Pilot 해석과 전체 실험 전 확인", "",
              "Signed pose마다 H1이 20쌍이므로 작은 감도 차이와 낮은 FPR은 불확실성이 크다. "
              "AUROC가 1인 bootstrap 구간의 퇴화는 이 표본의 분리를 뜻한다. "
              "최소 detectable motion은 이 pilot에서 확정하지 않았다. "
              "전체 실험에서는 낮은 count에서 radial moment 지표의 적격 profile 비율을 재검토하고, 더 많은 독립 H1 반복으로 구간을 갱신할 필요가 있다.", "",
              "## 그림과 결과", "",
              "[설정](config.json) · [Score CSV](motion_scores.csv) · [성능 및 CI](performance_summary.csv) · "
              "[Noise-free score](noise_free_scores.csv) · [Projection 통계](projection_statistics.csv) · "
              "[물리 변위](motion_displacement.csv) · [시간·메모리](runtime_memory.csv) · [Representation 시간](representation_benchmark.csv)", ""]
    lines.extend(f"- [{title}](figures/{i:02d}_{name}.png)" for i,(name,title) in enumerate(FIGURE_NAMES,1))
    lines.extend([
        "", "## 재현", "",
        "프로젝트 루트의 기존 Docker pet_motion에서 실행한다. 두 run shard는 서로 다른 CUDA 장치에서도 실행할 수 있다.", "",
        "```bash", "export CUDA_PATH=/usr/local/cuda-12.6", "export CUPY_ACCELERATORS=",
        "runner=experiments.exp00_detectability",
        "output=/tmp/pet-exp00-pilot",
        'python -m "$runner.check_metrics" --output "$output/metric_check.json"',
        'for phantom in shepp_logan brainweb; do',
        '  python -m "$runner.run" --phantom "$phantom" --output "$output/shards/$phantom"',
        '  python -m "$runner.diagnostics" --phantom "$phantom" --root "$output"',
        "done", 'python -m "$runner.analyze" --root "$output"', "```", "",
    ])
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


FIGURE_NAMES = (
    ("motion_phantoms", "Reference·translation·rotation 영상"),
    ("noise_free_projection", "Noise-free direct·oblique projection 차이"),
    ("motion_vs_poisson", "Motion과 Poisson 차이 비교"),
    ("score_distribution", "독립 H0·H1 score와 calibration cutoff"),
    ("translation", "축·부호별 translation"),
    ("rotation", "축·부호별 rotation"),
    ("count", "Method별 count 효과"),
    ("phantom", "동일 조건의 phantom 비교"),
    ("pooling", "original과 pooling의 성능 및 시간"),
    ("displacement", "RMS physical displacement와 detectability"),
)


def main(root):
    cfg = read_json(HERE / "config.json")
    env, perf, data = aggregate(root, cfg)
    render(root, env, perf, data, FIGURE_NAMES)
    make_report(root, env, perf, data)
    print(f"{root / 'report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    args = parser.parse_args()
    main(args.root)
