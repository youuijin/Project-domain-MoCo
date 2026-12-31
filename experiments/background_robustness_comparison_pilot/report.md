# Independent Pilot 5 · Background Robustness and Comparative Benchmark

## 요약

Pilot 4의 확장 통합 모델로 BrainWeb 04 Complex의 P95 TRE를 재현했습니다. True-only는 **0.729 mm**, 10% random과 20% scatter를 추가한 관측은 **2.473 mm**였습니다. Variable background로 fine-tuning한 B4의 P95는 각각 **1.015 mm**, **1.253 mm**였습니다. 탐색용 true-only replay arm은 각각 **0.893 mm**, **1.180 mm**였습니다. 10개 정량·감사 산출물과 그림 7개를 확인했습니다.

## Background 학습과 robustness

2,048 pose, coarse 13,824 cells, latent 64, 기존 antisymmetric SE(3) head와 direction objective를 유지했습니다. Training seed는 184111, 184113, 184117입니다. Fine-tuning은 같은 seed의 Pilot 4 A6 checkpoint에서 800 step입니다. Scratch는 같은 800-step budget에서 무작위 초기화를 사용했으므로 8,533-step B0와 학습 노출이 다릅니다. B0_original은 Pilot 4 A6의 세 seed이며 B0는 Pilot 4에서 선택한 단일 checkpoint, B0_tuned는 true-only 추가 학습 대조군입니다. B1/B2/B3는 random/scatter/combined 고정 train fraction입니다. B4는 4×4 fraction grid에서 샘플링합니다. B5는 perturbation replicate마다 fraction까지 독립적으로 뽑습니다. B1–B4의 perturbation은 같은 조건에서 독립 Poisson realization을 사용합니다. B4_no_direction과 B4_direct는 B4_scratch에서 각각 direction loss 또는 head를 바꾼 대조군입니다. B4_replay는 최초 Complex 결과를 본 뒤 추가한 탐색 arm입니다. 학습 draw의 절반을 별도로 true-only로 전환하고 나머지에는 B4 grid를 사용했습니다.

| 모델 | True-only | Random-only | Scatter-only | Random + scatter |
| --- | --- | --- | --- | --- |
| B0 | 0.729 | 1.659 | 1.743 | 2.473 |
| B0_tuned | 0.772 | 1.511 | 1.747 | 2.442 |
| B1_tuned | 1.534 | 0.886 | 2.263 | 1.934 |
| B2_tuned | 1.381 | 1.794 | 0.936 | 1.363 |
| B3_tuned | 1.591 | 1.437 | 1.652 | 1.158 |
| B4_tuned | 1.015 | 1.005 | 1.050 | 1.253 |
| B5_tuned | 1.012 | 1.010 | 1.047 | 1.243 |
| B4_direct | 5.398 | 5.376 | 5.312 | 5.273 |
| B4_replay | 0.893 | 0.933 | 1.012 | 1.180 |
| B3_scratch | 3.036 | 2.258 | 1.305 | 1.573 |
| B4_scratch | 2.525 | 2.392 | 2.244 | 2.359 |
| B0_original | 0.815 | 1.659 | 1.743 | 2.473 |
| B4_no_direction | 5.960 | 5.948 | 5.945 | 5.955 |

표는 동일 04 Complex의 P95 TRE(mm)입니다. Arm별 숫자는 사용 가능한 training seed 중앙값입니다. 학습·평가 데이터에는 Exp. 10/Pilot 4와 동일한 accepted-LOR random 및 stationary event의 radial blur scatter 모델을 사용했습니다. Exp. 14는 같은 source template을 occupied-LOR-rate likelihood에 이용합니다. 이 실험의 시뮬레이션은 10%+20% fraction을 유지했고, 추론에는 prompt-only 입력을 사용했습니다. 측정 배경 추정치가 있는 scanner 자료는 제공되지 않아 correction 및 추가 입력 채널의 비교는 수행 범위 밖입니다.

### Background stress와 Poisson 반복

| Group-level stress | B0 | B3_tuned | B4_tuned | B5_tuned | B4_replay |
| --- | --- | --- | --- | --- | --- |
| unseen | 3.325 | 1.362 | 1.490 | 1.510 | 1.359 |
| high | 4.379 | 1.558 | 1.608 | 1.613 | 1.513 |
| low | 1.654 | 1.245 | 1.107 | 1.089 | 1.042 |
| mismatch | 2.135 | 1.914 | 2.380 | 2.378 | 2.238 |
| fixedprompt | 2.808 | 1.300 | 1.271 | 1.311 | 1.232 |
| 150k | 2.581 | 1.358 | 1.358 | 1.367 | 1.338 |
| 75k | 3.329 | 1.492 | 1.686 | 1.680 | 1.696 |

Stress 표는 P95 TRE(mm)입니다. unseen fraction은 15% random/25% scatter입니다. mismatch는 별도 stationary 구간의 template과 radial blur σ 8 bins를 사용합니다. fixedprompt는 총 nominal 300k prompts/s를 유지해 true events를 thinning합니다. 나머지는 nominal 300k true/s이며 150k·75k arms에서 true rate를 줄였습니다. 이 표는 grouped 평가입니다. 재구성 기반 native benchmark는 별도입니다.

| True acquisition | Input | B0 | B3_tuned | B4_tuned | B5_tuned | B4_replay |
| --- | --- | --- | --- | --- | --- | --- |
| archived | native | 2.473 | 1.158 | 1.253 | 1.243 | 1.180 |
| 192911 | grouped | 2.893 | 1.304 | 1.424 | 1.434 | 1.380 |
| 192913 | grouped | 2.116 | 1.392 | 1.503 | 1.468 | 1.366 |

| 모델 | True-only 민감도 | Random + scatter 민감도 |
| --- | --- | --- |
| B0 true-only | 0.250 | 0.200 |
| B3 combined | 0.200 | 0.200 |
| B4 variable | 0.250 | 0.100 |
| B5 direction | 0.225 | 0.150 |
| B4 replay | 0.250 | 0.100 |

작은 회전 평가에서 pure rotation 중 ≤0.5 mm-equivalent stratum의 경험적 5% FPR 민감도를 제시했습니다. CSV에는 0.25/0.5 mm strata, 1% FPR 민감도 및 pure translation 대조군도 기록합니다.

## 동일 native acquisition의 방법별 비교

| 방법 | Framing | Median TRE (mm) | P95 TRE (mm) | TRE ≤1 mm | 처리 (s) |
| --- | --- | --- | --- | --- | --- |
| B0 true-only | fixed_first1 | 1.607 | 2.473 | 0.153 | 0.947 |
| B3 combined | fixed_first1 | 0.790 | 1.158 | 0.763 | 0.577 |
| B4 variable | fixed_first1 | 0.876 | 1.253 | 0.644 | 0.575 |
| B5 direction | fixed_first1 | 0.899 | 1.243 | 0.627 | 0.560 |
| B4 replay | fixed_first1 | 0.750 | 1.180 | 0.831 | 0.566 |
| OSEM + NCC | fixed_first1 | 1.086 | 1.543 | 0.390 | 8.138 |
| Park projected MI | fixed_first1 | 1.897 | 2.838 | 0.153 | 29.265 |
| Park MAC + Tree | original_adaptive | 2.064 | 4.601 | 0.136 | 7.572 |
| Exact sparse | fixed_first1 | 6.372 | 9.273 | 0.136 | 18.926 |
| DL-HMC adapted | fixed_first1 | 5.953 | 9.696 | 0.000 | 5.387 |
| DL-HMC++ adapted | fixed_first1 | 8.953 | 12.167 | 0.000 | 3.817 |

표는 BrainWeb 04 Complex의 10% random + 20% scatter 관측입니다. Fixed-frame 행은 모두 첫 1초 관측을 reference로 사용했습니다. Park adaptive 행은 MAC가 선택한 첫 구간을 reference로 사용합니다. TRE는 각 방법의 실제 관측 reference에 상대적인 GM/WM displacement error로, 같은 1–59초 좌표에서 계산했습니다. Adaptive 구간 내에서는 해당 pose를 각 1초 index에 펼쳤습니다. 발행 논문의 임상 수치는 이 표에 포함되지 않습니다.

Park matched는 기존 projected MI를 각 1초 moving frame에 적용한 결과입니다. Park adaptive는 관측 COD로 구간을 검출한 뒤 해당 구간을 MLEM으로 재구성하고 기존 Summing Tree로 등록했습니다. 두 공식 DL-HMC 행은 저자가 배포한 checkpoint를 고정하고 Vision 600 PCI front-end를 적용한 zero-shot 결과입니다. 임상 scanner와 tracer 조건이 달라 이번 수치로 저자 방법의 일반적 우위를 판정할 수 없습니다. 세부 단계와 기존 실행 설정은 [구현 감사](baseline_implementation_audit.md)에 있습니다.

아래 표는 04 archived native의 trajectory별 P95 TRE(mm)입니다. 다음 표는 같은 prompt 관측별 B4의 우세 횟수입니다. Park adaptive에는 해당 방법이 관측으로 선택한 reference를 사용한 경우가 포함됩니다.

| Trajectory | Background | B0 true-only | B4 variable | B4 replay | OSEM + NCC | Park projected MI | Park MAC + Tree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stationary | true | 0.684 | 0.653 | 0.681 | 1.326 | 1.538 | 0.000 |
| stationary | combined | 0.948 | 0.695 | 0.795 | 1.376 | 0.000 | 0.000 |
| sudden | true | 2.355 | 2.962 | 2.843 | 1.343 | 1.836 | 0.789 |
| sudden | combined | 4.851 | 3.143 | 2.955 | 1.420 | 2.973 | 2.591 |
| gradual | true | 1.732 | 2.561 | 2.326 | 1.247 | 1.259 | 0.843 |
| gradual | combined | 4.297 | 2.609 | 2.456 | 1.352 | 2.658 | 2.318 |
| complex | true | 0.729 | 1.015 | 0.893 | 1.268 | 1.227 | 3.994 |
| complex | combined | 2.473 | 1.253 | 1.180 | 1.543 | 2.838 | 4.601 |

| 비교군 | 동일 관측 수 | B4 P95 우세 | B4 처리 시간 우세 |
| --- | --- | --- | --- |
| Park projected MI | 8 | 4 | 8 |
| Park MAC + Tree | 8 | 2 | 8 |
| OSEM + NCC | 8 | 4 | 8 |
| DL-HMC adapted | 8 | 8 | 8 |
| DL-HMC++ adapted | 8 | 8 | 8 |

### 공개 가중치의 PCI 스케일 민감도

| 모델 | PCI intensity | True-only P95 (mm) | Combined P95 (mm) | Combined pose 변동 |
| --- | --- | --- | --- | --- |
| DL-HMC adapted | 물리 PCI 스케일 | 9.696 | 9.696 | 0.1688 |
| DL-HMC adapted | Reference 99-percentile | 9.696 | 9.696 | 0.1688 |
| DL-HMC++ adapted | 물리 PCI 스케일 | 12.167 | 12.167 | 0.0000 |
| DL-HMC++ adapted | Reference 99-percentile | 12.167 | 12.167 | 0.0002 |

기본 물리 PCI의 intensity가 Vision과 HRRT 사이에서 달라질 수 있습니다. 04 Complex에서 기본 DL-HMC++의 pose는 frame 간 사실상 일정했습니다. 탐색 비교는 같은 획득의 첫 1초 PCI 99-percentile 하나로 reference와 모든 moving PCI를 같은 비율로 나눕니다. 이 값은 추정 pose나 정답에 맞춰 학습하지 않습니다. Pose 변동은 frame 간 rigid matrix 성분 표준편차 중 최댓값입니다. Official 모델의 메인 벤치마크와 입력 스케일 탐색 두 경로를 CSV에서 구별합니다.

### Unseen BrainWeb 18·20

| 방법 | 18 P95 (mm) | 20 P95 (mm) |
| --- | --- | --- |
| B0 true-only | 1.985 | 3.433 |
| B3 combined | 1.316 | 1.282 |
| B4 variable | 1.468 | 1.418 |
| B5 direction | 1.467 | 1.444 |
| B4 replay | 1.369 | 1.386 |
| OSEM + NCC | 1.931 | 1.686 |
| Park projected MI | 2.581 | 2.372 |
| Park MAC + Tree | 4.464 | 4.383 |
| DL-HMC adapted | 9.756 | 9.808 |
| DL-HMC++ adapted | 12.157 | 12.176 |

표는 네 trajectory별 두 native true realization 중 Complex random+scatter의 P95 TRE(mm) 중앙값입니다. 전통적·공식 PCI 기준법의 unseen 평가 범위는 Stationary와 Complex입니다. Neural CSV에는 다른 unseen trajectory도 있습니다. Native event가 없는 grouped-only 반복은 이 표에 포함되지 않습니다.

## 비용과 의존성

GPU 0에서 moco(CuPy/parallelproj)와 brain(PyTorch)을 사용했습니다. Runtime CSV는 공통 native sparse 파일 로딩, method-specific preprocessing, motion detection, interval aggregation, reference 및 moving reconstruction, registration, PCI backprojection, network inference와 scanner/model setup 비용을 기록합니다. 저장된 sparse bins에서 시작했으므로 raw list-mode decoding은 측정 범위 밖입니다. Adaptive segmentation은 acquisition 관측이 완료된 뒤의 offline 처리입니다. 처리 시간은 관측 대기 시간을 제외합니다.

| 관측 준비 단계 | 실제 경과 시간 (s) |
| --- | --- |
| profiles | 5.7 |
| archived | 142.5 |
| unseen | 586.3 |
| enrich | 58.9 |

동결 모델의 workspace 접근을 감사했습니다. 접근 범위는 acquisition prompt와 scanner lookup, frozen checkpoint입니다. 기존 Park 경로는 동일 관측으로 만든 segment reconstruction만 읽습니다. Paired CT alignment와 최종 motion-corrected image reconstruction은 평가 범위 밖입니다.

재실행 시 모듈 접두어는 experiments.background_robustness_comparison_pilot입니다. PowerShell에서 CUDA_VISIBLE_DEVICES를 0, PROJECTION_MOCO_DEVICE를 cuda로 설정합니다. moco의 prepare 단계는 profiles, archived, unseen, enrich 순서입니다. brain의 learn은 기본 800 step을 사용합니다. 기준법은 moco에서 benchmark와 pci, brain에서 official을 실행합니다. brain에서 evaluate temporal, direction, conventional을 실행한 뒤 report를 실행하면 CSV와 그림을 갱신합니다. DL-HMC와 DL-HMC++의 원본 clone과 설치한 MONAI는 results/external에 있습니다. 학습 optimizer와 loss metadata는 results/checkpoints에, 동결 forward 가중치는 그 아래 inference 폴더에 있습니다.

## 판단

- **학습과 true-only 보존.** B4는 archived Complex의 combined P95를 2.473에서 1.253 mm로 줄였고 true-only P95는 0.729에서 1.015 mm로 증가했습니다. 탐색용 replay가 true-only 오차 증가를 줄였지만 0.893 mm가 남았습니다.
- **Prompt-only 적용 범위.** 관측 prompt만으로 학습한 모델은 unseen fraction과 75k stress에서도 개선됐습니다. Scatter template과 폭을 바꾼 mismatch에서는 B0/B4 P95가 2.135/2.380 mm였습니다. Combined의 작은 회전 5% FPR 민감도는 B0/B4 각각 0.200/0.100로, 낮은 전체 TRE가 더 높은 작은 회전 민감도를 보장하지 않았습니다.
- **Park 구현과 비교.** 저장소 구현은 MAC에서 Summing Tree까지의 구조를 재사용했습니다. 비교한 Complex combined에서 replay DL은 0.566초, Park projected MI는 29.265초로 측정했습니다. 04 native 전체의 trajectory별 정확도 우세 범위와 임상 구현과의 차이는 위 표와 감사 문서를 참조합니다.
- **공식 DL-HMC 전이.** 두 공식 가중치의 추론을 실행했지만 Vision 600 PCI에서 frame 간 응답이 약했습니다. Reference 99-percentile 정규화도 이 조건의 P95를 회복시키지 못했습니다. 이 수치는 이 adapter의 frozen transfer 결과이며 Vision 재학습이나 원래 HRRT·mCT 파이프라인의 성능과 직접 비교할 수 없습니다.
- **확장 판단.** 현재 결과는 background-aware relative pose를 후속 재구성 실험에 전달할 근거가 됩니다. CT-referenced 보정에서는 scanner-to-CT 좌표계와 pose-dependent attenuation mismatch를 별도로 검증해야 합니다.

## 기록 및 그림

- [진행 기록](results/progress.json), [학습 비교](results/background_training_comparison.csv), [background generalization](results/background_generalization.csv), [direction sensitivity](results/direction_sensitivity.csv)
- [Park matched](results/park_matched_comparison.csv), [Park adaptive](results/park_original_pipeline.csv), [DL-HMC 비교](results/dl_hmc_comparison.csv), [동일 native 비교](results/matched_all_methods.csv)
- [Trajectory](results/temporal_evaluation.csv), [Runtime과 memory](results/runtime_memory.csv), [추론 감사](results/inference_dependency_audit.json)

- [01 background fraction](results/figures/01_background_fraction.png)
- [02 training comparison](results/figures/02_training_comparison.png)
- [03 matched methods](results/figures/03_matched_methods.png)
- [04 translation rotation trajectories](results/figures/04_translation_rotation_trajectories.png)
- [05 accuracy runtime](results/figures/05_accuracy_runtime.png)
- [06 computational cost](results/figures/06_computational_cost.png)
- [07 unseen subjects](results/figures/07_unseen_subjects.png)
