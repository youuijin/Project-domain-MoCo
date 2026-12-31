# Independent Pilot 2 · Motion information preservation in lightweight PET projections

**물리 pooling과 기존 encoder·pose head 모두 약한 방향의 정보를 줄였다.** 같은 13,824셀 입력에서 방향 분리 loss를 추가한 M3는 직접 회귀 M0의 회전 AUROC **0.646 → 0.848**, moving P95 TRE **4.91 → 2.82 mm**를 기록했다. 세 seed 중앙값이다. 1초 batch-1 추론은 **1.72 ms**였다. 이 개선은 60초 누적 정지 drift를 해결하지는 않았다.

Vision 600 native fully 3D non-TOF와 BrainWeb 04의 기존 2 mm activity, Pilot 1 checkpoint와 60초 observed acquisition을 재사용했다. BrainWeb의 학습·검증·본 평가 pose는 기존 96/24/80개 분할을 유지했다. 학습용 perturbation anchor 6개는 학습 pose에서만 골랐다. Fisher 및 latent 평가의 nonidentity anchor 3개는 본 평가 split에 있다. Modified Shepp–Logan은 학습에 포함되지 않은 물리 진단 대조다.

Primary nominal count는 300k/300k다. Main learning 비교는 150k/150k, 1.5M/1.5M, 150k↔1.5M의 서로 다른 exposure도 평가했다. Rotation vector는 반경 70 mm의 등방 6개 점을 기준으로 1 rad에 57.155 mm-equivalent가 되도록 정규화했다. 상대 변환은 moving pose에 reference pose의 역변환을 오른쪽으로 합성했다. 합성 pair의 TRE는 6개 점, 연속 acquisition의 Brain TRE는 BrainWeb 회·백질 voxel center를 사용했다.

## A · 단계별 정보 손실

Native expected projection은 실제 LOR slab에서 중심 차분을 계산하고 Poisson Fisher 행렬을 누적했다. 전체 native VRP를 만들지 않았다. Coarse/fine grouping은 같은 slab에서 서로 겹치지 않는 cell의 기대 count를 합산했다. Positive-support 실험은 λ>0인 bin을 사용했다. 별도의 floor 실험에서는 기준 또는 perturbation에서 양의 rate가 있는 bin의 분모에 10⁻⁵/10⁻⁴/10⁻³ expected count 하한을 적용했다. Native와 grouped에 같은 수치 하한을 적용해도 같은 물리 noise 모형을 뜻하지 않는다.

아래는 0.25 mm perturbation, 10⁻⁴ expected count floor에서 최소 Fisher 고윳값이다. 괄호는 세 BrainWeb anchor의 범위다.

| Phantom | Native | 13,824셀 | 114,240셀 |
|---|---:|---:|---:|
| BrainWeb 04 | 176.86 (172.42–180.76) | 26.24 (25.89–26.42) | 52.22 (50.76–53.21) |
| Modified Shepp–Logan | 174.81 | 7.36 | 16.50 |

BrainWeb에서 generalized 최소 retention은 coarse 0.138–0.141, fine 0.283–0.288이었다. 첫 anchor의 native 최대 고윳값은 floor 0에서 약 310만, 10⁻⁴에서 855였다. 매우 작은 positive rate와 finite difference가 결합하면 최대 고윳값이 지배됐다. Floor에서 generalized ratio가 1을 넘는 경우가 있었으며, 이를 grouping의 정보 증가로 해석하지 않았다. 전체 6×6 matrix, 고유벡터, 축별 retention, zero-base support의 차분 크기를 저장했다.

같은 floor의 BrainWeb native 최약 방향은 세 기준 pose에서 **rz** 계수가 0.94–0.96, **ry**가 0.28–0.30이었다. Coarse pooling 뒤에는 **rz**가 0.996을 넘었고 나머지 계수가 줄었다. Shepp–Logan에서는 native의 **rx**가 0.98이고 **ty**가 약 −0.16이었다. 동일 scanner에서 phantom을 바꾸면 약한 조합도 달라졌다.

Noisy 실험에서는 각 perturbation과 기준 pose에서 독립 Poisson 표본을 사용했다. 0.25/0.5/1/2 mm에서 6축의 양·음 방향 변화를 측정했다. High-dimensional grouped input은 진단용 expected tangent에 맞춘 6차원 readout에서 empirical covariance를 추정했다. Latent와 head는 자체 좌표에서 covariance를 추정했다. 32/64/128 표본과 diagonal shrinkage 0.10/0.25/0.75를 비교했다. Head는 별도의 independent reference observation도 받으므로 moving latent와 noise 조건이 다르다.

0.25 mm에서 BrainWeb coarse raw readout의 empirical 최소값 중앙값은 21.03, total-normalized는 21.01, 기존 sqrt-normalized + observed total은 12.21이었다. Fine의 대응 값은 41.29, 41.26, 13.77이었다. Sqrt는 가역 변환이고 여기의 차이는 제한된 표본과 6차원 readout에서의 결과다. Positive-support Poisson 모형의 trace에서 total count 항이 차지하는 비율의 중앙값은 coarse 0.017%, fine 0.009%였다. Exposure-normalized count는 1초 equal-count 조건에서 raw count와 같았다.

같은 coarse 조건에서 empirical 최소값은 기존 R1/M1 latent 0.118, R1/M4 latent 0.438, M1 pose head 약 0.0002였다. Poisson Fisher와 empirical approximation은 직접 같은 척도의 추정량으로 간주할 수 없다. 각 단계에서 perturbation과 noise 조건을 함께 보면, 물리적 pooling와 함께 기존 learned encoder와 prediction head에서도 약한 방향의 감도가 추가로 줄었다.

## B–C · 학습 목표와 auxiliary reconstruction

13,824셀 R1과 64차원 latent를 사용했다. 주요 비교군은 800 step과 동일한 세 seed(184111/184113/184117)를 사용했다. M0은 이전 direct supervision 방식으로 재학습했다. M1은 같은 encoder에 contrastive term을 추가했다. M2는 이동·회전·복합, 상대 크기, stationary pair를 균형 있게 뽑고 학습 anchor에서 계산한 두 약한 방향을 추가했다. M3의 주 대조는 L2-normalized latent의 6×6 Gram log-det를 사용했다. Minimum-eigen 및 direction-separation은 한 seed 예비 대조였다. M4는 동일 pose의 독립 Poisson residual에서 얻은 shrinkage diagonal covariance를 활용했다. Local finite difference와 covariance 계산은 학습에만 적용했다.

AE는 같은 크기의 encoder를 사용했다. AE1은 입력 observed count, AE2는 independent Poisson view 또는 training-only expected counts, AE3는 pose loss와 expected-count reconstruction을 함께 사용했다. Decoder 출력은 positive log-rate이며 exposure를 곱해 Poisson 목적함수를 계산했다. Training mean rate를 decoder 초기값으로 사용했다. Regional weighting 변형은 한 seed를 평가했다. Reconstruction은 validation expected rate에 대한 prompt-normalized deviance다. Encoder와 pose head만 inference package에 넣었다.

미관측 BrainWeb 300k/300k에서 표의 pose 오차는 같이 학습한 head의 moving pair 기준이다. Weakest information은 0.5 mm local assay의 세 pose·세 seed 중앙값이며 normalize한 latent에 대한 empirical approximation이다.

| 학습 구성 | 회전 AUROC | 0.25/0.5 mm 회전 sensitivity @ 약 5% FPR | Moving median / P95 TRE (mm) | Weakest information |
|---|---:|---:|---:|---:|
| M0 직접 회귀 | 0.646 | 0.033 | 0.596 / 4.911 | 0.037 |
| M1 contrastive + pose | 0.710 | 0.083 | 0.605 / 4.082 | 0.355 |
| M2 motion-balanced | 0.780 | 0.117 | 0.804 / 4.488 | 0.097 |
| M3 log-det | 0.612 | 0.083 | 0.850 / 4.889 | 0.112 |
| M3 direction separation | 0.848 | 0.167 | 0.594 / 2.821 | 13.605 |
| M4 covariance-aware | 0.835 | 0.150 | 0.652 / 3.675 | 14.817 |
| AE3 M2 + reconstruction | 0.776 | 0.150 | 0.847 / 4.635 | 0.187 |
| AE4 M4 + reconstruction | 0.832 | 0.167 | 0.650 / 3.659 | 14.949 |

한 seed에서 유망했던 direction separation을 같은 세 seed로 확장했다. M4는 검증 split moving P95 TRE 1.353 mm로 M2의 1.949 mm보다 낮아 AE4 대조로 진행했다. M3 direction separation의 frozen linear probe moving median/P95 TRE는 0.863/1.882 mm였고 frozen MLP는 0.693/2.362 mm였다. M4는 같은 순서로 1.079/2.602 mm, 0.947/2.993 mm였다. Weakest information이 개선됐을 때 같은 pose의 normalized latent 거리 중앙값도 M0 0.0205에서 M4 0.0384로 증가했다. Local information은 이 noise covariance를 반영하며, matched ROC와 pose P95도 함께 개선됐다. M4의 150k/1.5M과 역방향 회전 AUROC는 0.742와 0.746이었다. 같은 count에서도 BrainWeb M4 moving P95 3.675 mm가 Shepp–Logan에서는 4.638 mm였다. 

처리 방식에 따른 차이도 별도로 재학습해 확인했다. M0에서 sqrt-normalized 입력, raw+exposure, observed-total-normalized의 회전 AUROC 중앙값은 0.646, 0.646, 0.638이었다. Moving P95는 4.911, 4.888, 4.838 mm였다. 300k/300k에서 normalization 변경만으로 얻은 차이는 observability loss를 바꾼 효과보다 작았다.

AE1, AE2 independent, AE2 expected의 validation deviance는 모두 약 0.003이었다. Frozen MLP의 moving P95는 각각 4.420, 4.477, 4.499 mm였다. AE4의 deviance는 0.00280이며 M4 대비 joint P95 차이는 약 0.016 mm였다. AE3는 M2보다 P95가 커졌다. 가장 낮은 reconstruction error만으로 motion 방향 보존을 고르기 어려웠다.

## D · 실제 LOR 좌표의 compact 집계

기존 split의 200개 BrainWeb pose에서 300k의 독립 native Poisson observation을 pose당 4개씩 생성했다. 각 D 방법은 동일 observation을 입력받았다. D0은 13,824셀 pooling, D1은 pooled cell 대표 좌표에 계산한 25개 basis 채널과 learned linear mixing, D2는 실제 endpoint의 고정 basis, D3는 D2에 학습한 25×25 basis mixing을 사용했다. 집계는 angular group 8개로 유지했다. Basis에는 midpoint, unit direction, signed radial distance, obliqueness, Plücker 항과 count가 포함된다. Canonical endpoint orientation을 써서 reversal을 부동소수점 허용 오차 내에서 확인했다. D1과 D3의 encoder는 각각 34,993 parameter, D0의 encoder는 1,348,576 parameter였다.

| 모델 | 회전 AUROC | 소회전 sensitivity @ 약 5% FPR | Moving median / P95 TRE (mm) |
|---|---:|---:|---:|
| D0 물리 pooling | 0.711 | 0.050 | 0.820 / 4.402 |
| D1 cell 대표 basis | 0.681 | 0.000 | 0.941 / 4.883 |
| D2 native 고정 basis | 0.659 | 0.025 | 0.969 / 4.815 |
| D3 native learned basis | 0.676 | 0.100 | 0.944 / 4.942 |

세 학습 seed 중앙값이다. D3는 소회전 sensitivity에서 D1보다 높았고 전체 회전 AUROC와 P95 TRE에서는 우위를 보이지 않았다. D1/D3 비교는 같은 capacity로 cell 대표 좌표의 효과를 분리한다. D0의 network capacity는 더 크며 D2/D3는 native 입력을 compact basis로 집계한다.

두 미관측 reference의 0.5 mm native Poisson 6축 대조에서 D0/D1/D2/D3의 weakest information 중앙값은 0.164/0.148/0.137/0.145였다. 이 진단의 표본 크기는 pose·perturbation당 32개였다. Native LOR 기반 basis가 실제 물리 좌표를 읽어도 이 compact 집계에서 최약 방향의 민감도가 높아지지는 않았다.

## E · Stationary bias와 연속 추적

Pilot 1의 R1/M4 coarse encoder를 동결하고 동일 frozen MLP head를 출발점으로 사용했다. T1은 동일 frame과 독립 Poisson stationary pair의 identity, T2는 forward/reverse, T3는 동일 triplet의 SE(3) composition loss를 추가했다. T4는 기존 simulation validation에서 고정한 latent distance threshold로 변위 출력을 identity로 바꿨다. Gate에 GT label은 들어가지 않았다.

정지 진단에는 동일 frame 쌍, independent noise 60-frame 반복 8개, unequal-count 쌍, archived stationary scan, reverse와 세 frame 합성을 사용했다. 실제 motion에서는 adjacent, adjacent 누적, 동일 acquisition 첫 5초 observed reference를 따로 계산했다. 비가환 GT transform 합성으로 구현의 순서를 검산했다. Random/scatter는 마지막에 재사용한 Complex 한 realization에서만 확인했다.

원래 T0의 동일 frame 재입력에서도 median 0.574 mm의 가짜 움직임이 나왔다. 독립 정지 표본의 adjacent bias는 translation에서 약 (−0.175, −0.184, −0.213) mm/frame이었다. Reverse composition error 중앙값은 1.138 mm, triplet error는 0.572 mm였다. 동일 frame 실험에 noise 차이가 없어 bias가 Poisson variance만으로 설명되지는 않는다.

| 방식 | 독립 정지 60초 drift (mm) | 기존 정지 scan 최종 Brain TRE (mm) | Complex adjacent median / P95 Brain TRE (mm) | 작은 회전에서 출력 <0.25 mm |
|---|---:|---:|---:|---:|
| T0 기존 frozen probe | 33.20 | 37.41 | 1.045 / 3.416 | 0% |
| 추가 pose loss만 학습 | 34.00 | 29.49 | 1.460 / 2.762 | 2.5% |
| T1 identity | 19.06 | 26.11 | 1.230 / 2.524 | 2.5% |
| T2 reverse | 24.46 | 22.04 | 1.081 / 3.039 | 2.5% |
| T3 composition | 20.02 | 20.09 | 0.837 / 2.763 | 0% |
| T4 detection gate | 0.00 | 0.00 | 0.000 / 3.416 | 100% |
| M0 end-to-end head | 4.52 | 2.88 | 0.233 / 1.319 | 72.5% |
| M3 direction separation | 4.86 | 4.33 | 0.413 / 1.636 | 5.0% |
| M4 covariance-aware | 4.38 | 2.89 | 0.327 / 1.857 | 20.0% |

작은 회전 열은 held-out 0.25/0.5 mm 회전에서 추정 총변위가 0.25 mm 미만인 비율이다. 방향 정확도를 대신하지 않는다. T4는 Complex의 pure-rotation pair를 모두 identity로 처리했다. Direction separation은 pair-level 개선에도 archived 정지에서 M0보다 drift가 컸다. Complex + random/scatter에서 direction separation의 adjacent P95는 1.59 mm, M0는 1.76 mm였다. Background가 없는 Complex에서는 반대로 1.64 mm와 1.32 mm였다. 연속 평가의 새 모델 seed는 각각 validation moving P95로 골랐다. 각 acquisition은 한 realization이므로 이 순위를 반복 검증 결과로 해석하지 않았다.

## 추론 속도와 범위

GPU 0에서 1초 memory-mapped sparse observations를 읽어 reference latent와 비교하고 6-DOF 결과를 host에 반환하는 batch-1 중앙값은 M0 **1.88 ms**, M3 direction separation **1.72 ms**, M4 **1.67 ms**, AE4 **1.79 ms**, D3 **3.77 ms**였다. Reference encoding과 모델 load는 별도로 측정했다. End-to-end latency는 list-mode 파일을 디코딩해 sparse record를 만드는 비용을 포함하지 않는다. 모두 patient-specific fitting 없이 64차원 latent를 사용했다. 1초 benchmark의 Torch allocator 관측 최대는 pooled 경로 약 54 MiB, native basis 경로 약 108 MiB였다. D용 native 데이터 생성의 장치 사용량 샘플 정점은 3,740 MiB였다.

Standalone 추론에서는 허용된 weights와 scanner lookup 파일 이외의 workspace 파일 읽기를 막고 CPU/GPU 결과를 대조했다. Pose label, expected rate, synthetic activity, patient-specific lookup, Jacobian, decoder는 deployment package에 없다.

## 결론

| 질문 | 판단 | 이번 pilot의 근거 |
|---|---|---|
| 정보 손실 위치를 구분했는가? | **Positive** | Native→coarse pooling에서 최약 방향 정보가 크게 줄었고 기존 latent·head에서도 empirical 감도가 추가로 떨어졌다. |
| 약한 motion 조합을 식별했는가? | **Positive** | BrainWeb에서는 주로 rz에 ry가 섞였고 Shepp–Logan에서는 주로 rx에 ty가 섞였다. |
| Motion-balanced training만으로 개선했는가? | **Positive, 일부** | 회전 AUROC와 P95는 개선됐고 moving median TRE는 악화됐다. |
| Observability objective가 추가 이점을 냈는가? | **Positive** | 방향 분리와 noise-aware objective는 세 seed에서 약한 방향 정보와 P95가 개선됐다. 단순 log-det에는 같은 효과가 없었다. |
| Auxiliary autoencoder가 더 잘 보존했는가? | **Inconclusive** | AE4의 deviance는 낮았으나 M4 대비 P95 차이는 0.016 mm였다. AE3의 P95는 M2보다 높았다. |
| 실제 native geometry가 더 유용했는가? | **Negative, 시험한 basis** | D3의 소회전 sensitivity는 높았으나 전체 회전 AUROC, 최약 정보, P95에서 pooled D0를 넘지 못했다. |
| Bias와 drift를 줄였는가? | **Positive, 일부** | T3가 frozen probe의 정지 누적을 줄였다. Hard gate는 작은 회전을 누락했으며 새 supervised head에도 누적 drift가 남았다. |
| 정확도와 lightweight inference를 함께 유지했는가? | **Positive, 평가한 sparse 경로** | 방향 분리 모델에서 P95 2.82 mm와 batch-1 1.72 ms를 측정했다. |
| 다음 representation/objective를 고를 근거가 있는가? | **Positive, offline pair 기준** | 기존 coarse pooling 위 방향 분리 또는 noise-aware supervision이 다음 비교의 근거다. 연속 추적에서는 이점이 acquisition마다 달라졌다. |

865,920셀, soft grouping, 256/512 pose 확장, 32/128/256차원 AE sweep, 다른 BrainWeb subject, CT alignment·physical refinement·최종 motion correction은 수행하지 않았다. 이번 비교는 96개 pose에서 개선 신호가 있는 경로를 우선했고, Shepp–Logan은 단일 phantom 대조다. Clinical generalization이나 novelty는 검증하지 않았다.

## 재현 및 산출물

- [설정](config.json), [실행 상태](results/progress.json), [추론 의존성](results/inference_dependency_audit.json), [판정](results/decision.csv)
- [단계별 정보](results/information_loss_by_stage.csv), [Fisher 전체 행렬](results/fisher_matrix_analysis.csv), [latent 및 head](results/latent_local_sensitivity.csv), [약한 방향](results/weak_motion_directions.csv), [정규화 대조](results/normalization_ablation.csv)
- [Observability 학습](results/observability_learning.csv), [학습 후 국소 민감도](results/trained_local_sensitivity.csv), [Autoencoder](results/autoencoder_comparison.csv), [Native geometry](results/native_geometry_comparison.csv), [Native geometry 6축](results/native_geometry_local_sensitivity.csv)
- [Stationary bias](results/stationary_bias.csv), [연속 추적](results/temporal_tracking.csv), [Latency 및 메모리](results/runtime_memory.csv), [독립 추론](deploy.py)
- [단계별 spectrum](results/figures/01_information_spectrum.png), [약한 방향](results/figures/02_weak_directions.png), [Pooling과 정규화](results/figures/03_native_grouping_normalization.png), [Noise와 observability](results/figures/04_noise_vs_observability.png), [학습 목표](results/figures/05_observability_objectives.png)
- [재구성과 motion 오차](results/figures/06_reconstruction_vs_motion.png), [실제 LOR 집계](results/figures/07_native_geometry.png), [Stationary drift](results/figures/08_stationary_bias_drift.png), [정확도와 latency](results/figures/09_accuracy_latency.png)

저장소 루트의 PowerShell에서 실행한다. `moco`의 CUDA projector와 `brain`의 CUDA PyTorch를 사용했다.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PROJECTION_MOCO_DEVICE = 'cuda'
$env:CUPY_CACHE_DIR = Join-Path (Get-Location) 'experiments/exp10_acquisition_motion_estimation/results/local_cache'
$env:MPLCONFIGDIR = $env:CUPY_CACHE_DIR
$p = 'experiments.motion_information_preservation_pilot'
conda run -n moco python -m "$p.project"
conda run -n moco python -m "$p.project" --development
conda run -n brain python -m "$p.information"
conda run -n moco python -m "$p.native_data"
conda run -n brain python -m "$p.native_comparison"
conda run -n brain python -m "$p.train" --phase observability
conda run -n brain python -m "$p.train" --phase autoencoder
conda run -n brain python -m "$p.evaluate"
conda run -n brain python -m "$p.train" --phase auxiliary
conda run -n brain python -m "$p.train" --phase separation
conda run -n brain python -m "$p.evaluate" --prefix AE4_ M3_separation_
conda run -n brain python -m "$p.temporal"
conda run -n moco python -m "$p.native_data" --local
conda run -n brain python -m "$p.native_comparison" --local
conda run -n brain python -m "$p.benchmark"
conda run -n moco python -m "$p.figures"
conda run -n brain python -m "$p.audit"
```

훈련·진단용 rate와 perturbation은 `results/training_cache/`에 저장했다. 모델 가중치와 probe는 `results/checkpoints/`, 독립 추론 artifact는 그 아래 `inference/`에 분리했다.
