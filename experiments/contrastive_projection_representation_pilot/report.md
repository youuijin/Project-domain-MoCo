# Independent pilot · Geometry-aware contrastive projection representation

**Sparse PET projection에서 Poisson noise를 견디는 motion 신호를 학습할 수 있었다. 이번 pilot에서 contrastive objective의 추가 이점은 확인되지 않았다.** BrainWeb 04의 미관측 pose, nominal 300k/300k counts에서 13,824셀 contrastive encoder의 회전 AUROC는 **0.699**였다. 같은 pooled input·encoder·Poisson resampling의 직접 회귀는 **0.766**, 114,240셀에서 계산한 COD+covariance는 **0.635**였다. 동일한 native Poisson draw를 사용한 별도 소회전 대조에서는 contrastive pooling **0.667**, 정확한 native COD+covariance **0.569**였다.

## 데이터와 학습

- Vision 600 native fully 3D non-TOF projector와 BrainWeb 04의 기존 2 mm activity를 재사용했다. 기존 60초 true-only sparse acquisitions를 연속 평가에 사용했다. 표의 150k, 300k, 1.5M은 nominal stationary rate 300k/s에서 각각 0.5, 1, 5초에 해당하는 **기대 count 스케일**이다. Pose에 따른 scanner sensitivity와 실제 Poisson total 변동은 유지했다.
- BrainWeb 04의 underlying pose는 학습 96개, 검증 24개, 본 평가 80개로 분리했다. 본 평가의 80개에는 nonidentity reference 5개와 translation·rotation·combined별 0.25/0.5/1/2/5 mm 상대 변위가 포함된다. 학습에서 보지 않은 두 축 조합은 별도의 nonidentity reference 2개와 moving pose 8개로 평가했다. 국소 진단에는 별도 pose 13개를 사용했다. 저장된 Shepp–Logan activity가 없어 10개 타원체의 analytic modified Shepp–Logan을 공통 grid에 생성하고 phantom holdout으로 사용했다.
- Ground truth relative pose는 `T_moving @ inverse(T_reference)`다. Training pose label은 scanner translation과 rotation vector를 사용했다. 합성 pair의 크기와 TRE는 등방으로 배치한 반경 70 mm의 물리 점 6개에서 계산했다. 연속 acquisition의 TRE는 회백질·백질 voxel center에 대한 RMS 변위이며 reference pose로 점들을 변환한 뒤 계산했다.
- 학습에서는 각 pose의 disjoint physical cell 기대 rate를 저장하고, 배치에서 두 view를 독립적으로 Poisson sampling했다. 모든 학습 모델이 같은 sampling schedule을 사용했다. 처음 300 step은 동일 nominal count pair를 사용했고 이후에는 unequal count를 섞었다. Equal-only 대조도 별도로 수행했다. Contrastive negative는 같은 phantom의 다른 pose로 구성했다. M4는 매우 작은 pose 차이의 contrastive 경쟁을 줄이고 실제 RMS 변위에 비례하는 metric target을 추가했다.
- Exp. 7–8의 보관된 geometry table과 expected-rate cache는 현재 사본에 없었다. 동일한 angular·radial·axial·signed obliqueness bin 폭과 13,824/114,240셀 구조를 detector endpoint에서 재생성했다. Signed radial과 obliqueness는 canonical LOR 방향에 맞춰 함께 뒤집었다. Native projector 출력은 view slab 단위로 합산했고 전체 native VRP array는 할당하지 않았다. 각 layout의 rate 합은 scanner mass와 대조했다.
- R0은 fine physical cell 좌표에서 COD, covariance, direction의 짝수 차수, Plücker의 endpoint-reversal-invariant 항과 regional moments를 계산한 기준선이다. 정확한 LOR midpoint의 COD+covariance는 별도 native Poisson 대조에서 계산했다. R1은 물리 cell의 count를 그대로 입력한다. R2는 cell 대표 geometry에 작은 공유 MLP를 적용해 view별 weighted moment를 학습한다. 같은 cell 안의 LOR geometry 차이는 R2 입력에서 양자화된다. R3는 각 view의 radial·axial·obliqueness marginal을 물리 축별로 읽고 작은 view encoder로 집계한다.

## 1. Latent representation

BrainWeb 미관측 pose, nominal 300k/300k에서 회전은 0.25–5 mm를 합산했다. Sensitivity는 테스트 stationary pair에서 약 5% FPR로 맞춘 ROC operating point이며, 실제 배치 threshold는 별도 validation에서 고정했다. Moving TRE는 stationary pair를 제외한 frozen MLP probe의 median이다.

| 구성 | 전체 distance AUROC | 회전 distance AUROC | 회전 sensitivity | Moving TRE (mm) | 유효 rank |
|---|---:|---:|---:|---:|---:|
| R0 COD+covariance | 0.649 | 0.635 | 0.14 | 1.159 | 1.1 |
| R1 13,824 · M1 직접 회귀 | 0.858 | 0.766 | 0.47 | 1.295 | 3.3 |
| R1 13,824 · M4 contrastive | 0.820 | 0.699 | 0.33 | 1.140 | 5.6 |
| R1 114,240 · M1 직접 회귀 | 0.842 | 0.770 | 0.47 | 1.002 | 3.4 |
| R1 114,240 · M4 contrastive | 0.838 | 0.698 | 0.40 | 1.452 | 5.2 |
| R2 13,824 · M1 직접 회귀 | 0.832 | 0.650 | 0.21 | 1.390 | 2.5 |
| R2 13,824 · M3 contrastive | 0.787 | 0.604 | 0.12 | 1.718 | 5.2 |
| R2 13,824 · M4 magnitude-aware | 0.786 | 0.610 | 0.15 | 1.717 | 5.3 |
| R2 13,824 · M5 contrastive + pose | 0.808 | 0.624 | 0.14 | 1.383 | 3.3 |
| R3 13,824 · M4 contrastive | 0.794 | 0.588 | 0.18 | 1.667 | 4.4 |

13,824셀 R1/M4의 동일 pose latent 거리 중앙값은 0.052, 서로 다른 pose는 0.128이었다. 같은 모델의 그 비율은 0.407이고 R0 COD+covariance는 0.836이었다. 같은 input의 R1/M1은 0.338이었다. 거리 scale이 모델마다 다르므로 분리도, 비율, AUROC를 함께 읽었다.

R1/M4 coarse의 회전 AUROC는 150k/150k에서 0.666, 300k/300k에서 0.699, 1.5M/1.5M에서 0.867이었다. 150k/1.5M과 역방향은 각각 0.584와 0.610이었다. 300k/300k에서 학습 pose의 새 noise 표본은 0.698, 미관측 pose는 0.699, Shepp–Logan phantom holdout은 0.666이었다. 각 평가의 pose와 방향은 다르므로 이 수치 간 차이에는 pose sampling도 포함된다.

미관측 x-translation + z-rotation 조합을 방향을 바꿔 평가한 300k/300k 대조에서 R1 coarse M1/M4의 AUROC는 0.977/0.968이었다. 이 대조는 reference 두 개와 0.5–5 mm의 네 크기로 구성됐다.

R1/M4 coarse에서 회전 크기와 latent 거리의 Spearman 상관은 0.718이었다. 같은 구성의 covariance 유효 rank는 5.6, 국소 6축 sensitivity의 유효 rank는 3.10이었다. 국소 singular value 앞 네 개는 0.614, 0.432, 0.408, 0.146이고 마지막 두 개는 0.0173과 0.0040이었다. 출력 상수화는 관측되지 않았으며, 국소 pose 방향에는 강한 비등방성이 남았다. PCA에 사용한 표본에서 이 모델의 latent 분산 중 count 그룹 간 비율은 1.35%, phantom 그룹 간 비율은 4.22%였다. 이 분산 비율은 기술 통계이며 다른 해부학에 대한 보장은 없다.

Native Poisson 소회전 대조는 BrainWeb 미관측 reference 3개에서 0.25, 0.5, 1, 2 mm를 사용했다. 정확한 native COD+covariance의 전체 AUROC는 0.569, R1/M4 coarse는 0.667, fine은 0.719였다. 0.25 mm에서 R1/M4 coarse의 AUROC는 0.577, 약 5% FPR sensitivity는 0.056이었다. 동일 reference에서 만든 표본이 반복되므로 작은 효과를 확정하기에는 anchor 수가 제한적이다.

## 2. Frozen probes와 matched objective

동일 R2/64 encoder의 M1과 M5에서 frozen MLP detection AUROC는 각각 0.680과 0.694, moving-pair pose TRE는 1.390과 1.383 mm였다. 학습 중 함께 최적화된 pose head는 moving-pair TRE 0.608과 0.587 mm, 전체 pair의 P95 TRE 3.797과 3.846 mm였다. M5의 개선 폭은 일관된 검출·추정 우위로 이어지지 않았다. M3/M4의 frozen pose probe도 M1보다 오차가 컸다. Pilot은 각 구성당 한 번의 학습 seed를 사용했다.

R1/M4 coarse는 frozen MLP median moving TRE 1.140 mm, 모든 pair를 합한 median 0.904 mm, P95 3.815 mm였다. 동일 조건의 distance AUROC 0.820은 logistic 0.549와 MLP 0.690보다 높았다. Validation threshold를 그대로 적용한 전체 sensitivity는 distance 0.183, MLP 0.257이었다. AUROC가 높은 상황에서도 운용 threshold가 검출을 제한했다.

R2/M4의 32/64/128/256차원 frozen pose median moving TRE는 각각 1.656, 1.717, 2.151, 1.829 mm였다. 64차원에서 same-count-only 학습의 moving TRE는 1.926 mm였으며, 주요 unequal 회전 AUROC는 0.510–0.517이었다. unequal 학습의 대응 AUROC는 0.503–0.530이었다. 이 두 실행으로 unequal count 학습의 우위를 확인하기는 어렵다. 국소 진단에서 independent Poisson covariance를 regularize해 계산한 spectrum은 empirical sensitivity의 대조이며 projection Fisher와 별도 지표다.

## 3. 60초 acquisition 평가

미관측 synthetic pose에서 회전 distance AUROC가 COD+covariance와 0.55를 모두 넘은 contrastive encoder 중 R1/M4 coarse와 fine을 선택했다. Stationary·Sudden·Gradual·Complex의 observed 1초 인접 frame, 첫 5초 reference, 관측 COD+covariance 변동이 작은 초기 20초 내의 5초 reference를 비교했다. 5초 reference는 동일 acquisition에서만 얻었다. 안정 구간 선택에 GT가 들어가지 않았다. Reference 및 moving frame의 내부 midpoint 대비 변위가 0.25 mm를 넘는 구간을 별도 표기했다.

다음은 R1/M4 coarse, distance detector와 frozen pose MLP의 adjacent 결과다. Event label은 midpoint pair 간 물리 변위 0.25 mm 이상이다. Event matching 허용 범위는 1초이며 delay는 검출 시작과 GT event 시작의 차이다.

| 획득 | Detection AUROC | AUPRC | Median / P95 Brain TRE (mm) | TRE ≤ 1 mm | 마지막 누적 drift (mm) |
|---|---:|---:|---:|---:|---:|
| Stationary | 적용 불가 | 적용 불가 | 0.658 / 0.714 | 100% | 37.34 |
| Sudden | 1.000 | 1.000 | 0.672 / 4.197 | 64.4% | 84.40 |
| Gradual | 0.801 | 0.843 | 0.962 / 4.077 | 50.8% | 94.45 |
| Complex | 0.786 | 0.745 | 1.045 / 3.417 | 45.8% | 29.38 |

Stationary의 adjacent distance detector는 59개 비교에서 false alarm 0건이었다. Complex에서는 event recall 0.40, precision 1.00, matched event의 median delay 0초였지만, pure-rotation frame의 sensitivity는 0이었다. Complex 첫 5초 reference는 median TRE 5.551 mm, 관측 안정 구간 reference는 5.348 mm였다. 순차 누적에서는 매 pair의 상대 변환을 SE(3)로 합성했다. 작은 정지 bias가 60초 동안 누적되는 것을 확인했다.

Exp. 14의 random/scatter를 같은 Complex true event에 추가했다. 알고리즘이나 threshold를 재학습하지 않았다. nominal prompt 기준 random 10%, scatter 20%이며 60초 표본은 true 17,948,586, random 2,570,521, scatter 5,142,764개였다. Coarse adjacent의 AUROC는 0.786에서 0.849, median Brain TRE는 1.045에서 1.943 mm로 변했다. Event recall은 0.40, 순수 회전 sensitivity는 0으로 두 조건에서 같았다. 이 paired realization에서는 AUROC 증가가 pose 오차 감소와 함께 나타나지 않았다.

## 4. 추론 비용과 의존성

기존 0.1초 occupied-LOR record에서 batch 1로 0.5/1/5초 frame을 읽었다. GPU 경로는 GPU로 sparse count를 옮기고 scanner-only lookup과 scatter-add로 compact bin을 생성했다. 반복 LOR는 scatter-add에서 그대로 합산했다. CPU merge 경로와 GPU 경로의 compact counts가 일치했다. Table 생성과 모델 load는 scanner 및 checkpoint 재사용 비용으로 따로 집계했다.

1초 batch 1 latency의 중앙값은 R1/M4 coarse **2.73 ms**, fine **1.71 ms**, R2/M1 direct head **1.86 ms**였다. CPU에서 LOR를 merge한 경로는 약 15 ms였다. 동일 장비에서 exact native COD+covariance는 약 13 ms, 기존 OSEM+NCC는 약 100 ms였다. 5초 입력의 R1/M4 coarse는 19.00 ms였다. GPU 결과는 memory-mapped sparse observations를 읽는 지점부터 두 head 결과를 호스트로 반환할 때까지의 측정이다. Scanner list-mode 파일 디코딩은 이 측정 범위 밖이다. 64차원 latent는 FP32 256바이트이며 patient-specific model 준비 시간은 0이다.

R1/M4의 coarse encoder는 135만, fine encoder는 1,099만 parameter를 사용했다. 두 layout의 scanner lookup은 압축 전 약 1.88 MiB다. GPU 0에서 projector 실행의 샘플링 정점은 약 3.65 GiB, 학습의 Torch allocator 정점은 약 493 MiB, batch 1 benchmark의 allocator 정점은 약 202 MiB였다. OSEM+NCC의 관측 장치 사용량 정점은 약 3.90 GiB였다. 학습 encoder 13개와 R0 기준선 5개를 평가했다.

Standalone `serve`의 입력은 같은 획득에서 얻은 두 sparse frame과 각 exposure, scanner lookup, 저장된 frozen checkpoint다. 감사에서 허용된 workspace 파일 읽기를 확인하고 CPU/GPU grouping과 pose를 대조했다. 학습 expected-rate cache, ground-truth pose, activity, patient별 synthetic table·Jacobian, oracle-selected reference는 평가 또는 simulator 쪽에만 남겼다.

## 결론

| 질문 | 판단 | 관측 근거 |
|---|---|---|
| Poisson noise에 견디는 representation이 가능한가? | **Positive** | 미관측 BrainWeb pose에서 R1/M4의 same/different 분리가 남았다. Unequal count에서는 약해졌다. |
| Translation과 rotation이 보존되는가? | **Positive, 제한적** | Equal-count에서 회전·이동 크기 신호가 남았고 약한 회전축은 local rank와 작은 perturbation 실험에서 드러났다. |
| Contrastive가 직접 회귀보다 유용한가? | **Negative, 이번 matched 비교** | R1/M1의 회전 AUROC가 두 셀 해상도에서 높았고 R2/M5의 pose 오차 이득은 작았다. |
| Learnable physical moments가 sum pooling보다 유용한가? | **Negative, 이번 R2 구현** | 동일 13,824셀에서 R2/M4의 회전 AUROC 0.610, R1/M4는 0.699였다. R2는 cell 대표 geometry를 사용했다. |
| Latent로 lightweight detection이 가능한가? | **Positive, 오프라인 및 일부 연속 motion** | Native 소회전 대조에서 R1/M4가 COD+covariance보다 높은 AUROC를 냈다. 연속 Complex의 순수 회전 검출은 실패했다. |
| 같은 representation으로 relative 6-DOF estimation이 가능한가? | **Inconclusive** | 개별 pair에는 방향 정보가 남았고 약한 축, P95 오차, 누적 drift가 전체 6-DOF 유용성을 제한했다. |
| 환자별 준비 없이 충분히 빠른가? | **Positive, 측정한 1초 sparse 경로** | GPU scatter 기반 batch 1 model은 10 ms 목표 이내였고 scanner lookup만 재사용했다. |
| 독립 연구 방향으로 발전할 근거가 있는가? | **Inconclusive** | 물리 pooling과 효율성은 후속 비교를 지지한다. 현재 contrastive objective의 독립적 이점은 부족하다. |

BrainWeb 04 한 subject가 학습에 들어갔고 Shepp–Logan 한 phantom은 holdout이었다. 30k stress, R4 및 autoencoder·equivariance, 512 pose 확장, physical refinement, CT alignment, 최종 motion correction은 수행 범위에서 제외했다. Random/scatter robustness는 Complex의 단일 paired realization으로 제한했다. 이 실험은 simulation feasibility를 다루며 clinical generalization과 연구 novelty를 검증하지 않았다.

## 산출물과 재현

- [실험 설정](config.json), [진행 상태](results/progress.json), [pose와 Poisson 감사](results/data_split_audit.json), [추론 의존성 감사](results/inference_dependency_audit.json), [판정표](results/decision.csv)
- [표현 비교](results/representation_comparison.csv), [noise stability](results/latent_noise_stability.csv), [motion discriminability](results/motion_discriminability.csv), [latent 정보](results/latent_information.csv), [6축 국소 민감도](results/local_sensitivity.csv)
- [Detection probe](results/detection_probe.csv), [pose probe](results/pose_probe.csv), [목적함수 ablation](results/contrastive_ablation.csv), [native 소회전 검사](results/native_rotation_check.csv)
- [연속 평가](results/temporal_evaluation.csv), [프레임별 결과](results/temporal_frames.csv), [Random/scatter count 감사](results/background_audit.json), [처리 시간 및 메모리](results/runtime_memory.csv), [기존 방식 처리 시간](results/conventional_runtime.csv)
- [Noise와 motion 거리](results/figures/01_distance_distributions.png), [크기와 거리](results/figures/02_magnitude_vs_distance.png), [이동·회전 감도](results/figures/03_translation_rotation_sensitivity.png), [PCA](results/figures/04_latent_pca.png), [공분산 spectrum](results/figures/05_covariance_spectrum.png)
- [독립 Poisson 일반화](results/figures/06_poisson_generalization.png), [matched objective 비교](results/figures/07_matched_objectives.png), [latent dimension](results/figures/08_latent_dimension.png), [정확도와 latency](results/figures/09_accuracy_vs_latency.png), [6축 민감도](results/figures/10_local_axes.png)
- [Standalone 추론](serve.py), [scanner geometry](results/checkpoints/scanner_geometry.npz), [R1/M4 coarse encoder](results/checkpoints/R1_M4_coarse.pt), [동결 probe](results/checkpoints/R1_M4_coarse_probes.pt). `results/checkpoints/` 아래에 나머지 학습 모델과 probe도 저장했다. `results/training_cache/`에는 추론에서 사용하지 않는 normalized expected rate와 simulation truth를 저장했다.

저장소 루트의 PowerShell에서 실행한다. 이 PC의 `moco`는 CuPy/CUDA projector, `brain`은 CUDA PyTorch를 제공한다.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PROJECTION_MOCO_DEVICE = 'cuda'
$env:CUPY_CACHE_DIR = Join-Path (Get-Location) 'experiments/exp10_acquisition_motion_estimation/results/local_cache'
$env:MPLCONFIGDIR = $env:CUPY_CACHE_DIR
$pilot = 'experiments.contrastive_projection_representation_pilot'
conda run -n moco python -m "$pilot.prepare"
conda run -n brain python -m "$pilot.learn"
conda run -n brain python -m "$pilot.evaluate"
conda run -n moco python -m "$pilot.conventional_benchmark"
conda run -n moco python -m "$pilot.native_check" simulate
conda run -n brain python -m "$pilot.native_check" evaluate
conda run -n moco python -m "$pilot.prepare" --background-only
conda run -n brain python -m "$pilot.validate_acquisition"
conda run -n moco python -m "$pilot.figures"
conda run -n brain python -m "$pilot.audit"
```

Sparse reference와 moving 파일은 각각 `indices` 및 `counts` 배열을 담은 NPZ다. 각 exposure의 단위는 초다.

```powershell
conda run -n brain python -m "$pilot.serve" `
  --checkpoints experiments/contrastive_projection_representation_pilot/results/checkpoints `
  --model R1_M4_coarse --reference reference.npz --moving moving.npz `
  --ref-exposure 1 --moving-exposure 1
```
