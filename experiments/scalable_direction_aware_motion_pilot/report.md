# Independent Pilot 4 · Scalable Direction-aware PET Motion Estimation

## 요약

BrainWeb 04의 300k 정적 pose holdout에서 동일한 800-step 예산으로 직접 head와 antisymmetric SE(3) head를 비교했습니다. P95 TRE는 각각 **1.535 mm**, **1.410 mm**였습니다. 4,267-step 통합 모델은 **1.243 mm**였습니다. 8,533-step 2,048-pose 모델은 median TRE 0.422 mm, P95 0.805 mm, TRE ≤1 mm 비율 98.0%였습니다. 각 지표는 세 training seed의 중앙값입니다. 요청한 정량 산출물을 생성했습니다.

Vision 600 native fully 3D non-TOF, 60초 acquisition, 기본 1초 frame, 정지 시 nominal 300,000 true events/s를 유지했습니다. 정적 평가에는 150k, 300k, 1.5M 및 불균등 exposure가 있습니다. 같은 pose와 Poisson draw schedule을 비교 모델에 적용했습니다. Training seed는 184111, 184113, 184117입니다. 정적 pose 비교 표의 TRE는 70 mm 표지점 6개의 RMS displacement error이고 연속 acquisition과 physical 비교의 TRE는 GM/WM ROI 기준입니다.

동일 Complex의 첫 1초 관측을 reference로 사용했을 때 확장 통합 DL의 P95는 0.729 mm, OSEM+NCC의 P95는 1.302 mm였습니다. 전체 처리 시간은 각각 0.181초와 6.645초였습니다. C4는 P95를 0.722 mm까지 낮추는 데 4.556초를 썼습니다. 첫 1초 reference에서는 확장 통합 DL을 기본 경로로 채택했습니다. Reference별 C4의 P95 감소량은 first5 0.243 mm, stable 0.252 mm입니다. 처리 시간 표는 scanner와 모델이 준비된 뒤의 결과입니다. 새 scanner 준비 비용과 reference가 관측될 때까지의 지연은 별도입니다.

## A · 통합 head와 pose 확장

| 모델 | Poses | Steps | Median TRE (mm) | P95 TRE (mm) | TRE ≤1 mm 비율 | 회전 오차 (°) |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 96 | 800 | 0.613 | 4.933 | 0.640 | 0.977 |
| A1 | 96 | 800 | 0.612 | 2.801 | 0.713 | 0.595 |
| A2 | 96 | 800 | 0.531 | 2.479 | 0.773 | 0.519 |
| A3_fixed | 512 | 800 | 0.536 | 1.535 | 0.880 | 0.533 |
| A4_fixed | 512 | 800 | 0.500 | 1.410 | 0.887 | 0.502 |
| A3_scaled | 512 | 4267 | 0.428 | 1.351 | 0.880 | 0.461 |
| A4_scaled | 512 | 4267 | 0.456 | 1.243 | 0.917 | 0.450 |
| A5_fixed | 1024 | 800 | 0.509 | 1.157 | 0.920 | 0.472 |
| A5_scaled | 1024 | 8533 | 0.420 | 1.036 | 0.947 | 0.410 |
| A6_fixed | 2048 | 800 | 0.494 | 1.051 | 0.937 | 0.457 |
| A6_scaled | 2048 | 8533 | 0.422 | 0.805 | 0.980 | 0.414 |

기존 shared encoder, 13,824개 coarse cells, 64차원 latent, 독립 Poisson draw, 균형화된 motion sampling, direction loss 가중치 0.15를 재사용했습니다. Head는 AB/BA 예측 차이의 절반을 정확한 SE(3) exponential map에 전달합니다. A0–A3는 보존된 Pilot 3 checkpoint입니다. A4–A6의 800-step 비교에서 pose bank를 중첩했습니다. 긴 예산은 512에서 4,267 step, 1,024와 2,048에서 8,533 step을 사용했습니다. 2,048 pose의 긴 예산은 pose당 step까지 일치하지 않습니다.

| Cells | P95 TRE (mm) | 회전 오차 (°) | 파라미터 | Torch peak (MiB) | Latent weakest information |
| --- | --- | --- | --- | --- | --- |
| 13824 | 1.441 | 0.517 | 1373830 | 66.3 | 18.350 |
| 41472 | 1.635 | 0.522 | 4028038 | 130.2 | 18.762 |
| 114240 | 2.214 | 0.619 | 11013766 | 299.3 | 12.033 |

세 해상도의 평가에서 네 native Poisson draw를 같은 LOR에서 집계합니다. 해상도 표의 Torch peak는 평가 루프 allocator 값이며 batch-1 처리 시간과 memory는 runtime CSV에 있습니다. Empirical information은 개발 anchor의 독립 Poisson latent covariance와 국소 차분에서 계산합니다.

## B · 해부학 다양성과 activity 변화

공개 BrainWeb 원본 05·06·18·20을 받아 04와 같은 tissue-to-activity mapping, RAS 격자 및 scanner에 적용했습니다. 04 pose holdout은 기존 분할을 보존했습니다. 다중 subject 학습은 04+05, cross-subject 검증은 06, unseen 시험은 18·20입니다. B0/B1은 04의 512/2,048 poses, B2/B3는 두 subject에 256/1,024 poses씩 할당했습니다. Direction regularizer의 개발 perturbation은 04에서 고정했습니다. Modified Shepp–Logan은 별도 phantom stress test입니다. [BrainWeb 20 anatomical models](https://brainweb.bic.mni.mcgill.ca/anatomic_normal_20.html)

| 설정 | 04 P95 (mm) | 18 P95 (mm) | 20 P95 (mm) |
| --- | --- | --- | --- |
| B0 | 1.410 | 1.463 | 1.600 |
| B1 | 1.051 | 1.095 | 1.358 |
| B2 | 1.635 | 1.694 | 1.771 |
| B3 | 1.103 | 1.149 | 1.326 |

Activity stress test는 WM 및 skin contrast와 국소 GM uptake를 변경합니다. 04는 activity 변화, 18은 anatomy와 activity 변화를 함께 평가하는 조건입니다. CSV에는 subject별 정적 pose 성능, 작은 회전 및 pure rotation 지표를 기록합니다. 이 실험의 holdout은 합성 anatomical model 두 개입니다.

| 모델 | 04 기존 | 04 activity 변화 | 18 기존 | 18 activity 변화 |
| --- | --- | --- | --- | --- |
| A4_fixed | 1.410 | 1.474 | 1.463 | 1.485 |
| A6_fixed | 1.051 | 1.153 | 1.095 | 1.161 |
| B2 | 1.635 | 1.731 | 1.694 | 1.725 |
| B3 | 1.103 | 1.168 | 1.149 | 1.139 |

## C · 관측 reference 기반 sparse refinement

First 1 s, first 5 s 및 causal stable reference를 관측 sparse LOR에서 한 번 재구성합니다. Stable 정책은 첫 12초에 관측 latent 차이가 동결 threshold 안에 들어오는 연속 4개 frame을 찾습니다. Stable 구간이 검출되지 않으면 첫 1초 reference로 돌아갑니다. 참 motion은 평가 point와 reference contamination을 정하는 데 사용합니다.

Poisson objective는 sparse occupied bins의 로그 항과 geometry-only sensitivity로 적분한 전체 예측 count를 사용합니다. 관측 합계와 exposure가 rate scale을 정하며 수치 안정화를 위한 고정 floor를 둡니다. C1–C3은 같은 analytic-gradient solve에서 수락된 1–3번째 update와 그때까지 소비한 objective calls를 기록합니다. C4는 검증 latent 거리 상위 사분위 threshold를 넘는 frame에 최대 3개 update를 적용합니다. Exact sparse 비교는 identity에서 최대 35 objective calls를 허용합니다.

| 방법 | Median TRE (mm) | P95 TRE (mm) | 처리 (s) | Objective calls | 수락 update | 적용률 |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 0.494 | 0.729 | 0.283 | 0.000 | 0.000 | 0.000 |
| C1 | 0.493 | 0.729 | 2.757 | 118.000 | 59.000 | 1.000 |
| C2 | 0.467 | 1.361 | 4.331 | 241.000 | 118.000 | 1.000 |
| C3 | 0.430 | 1.108 | 5.126 | 303.000 | 177.000 | 1.000 |
| C4_selective | 0.418 | 0.722 | 4.556 | 268.000 | 153.000 | 0.864 |
| OSEM_NCC | 0.800 | 1.302 | 6.645 | 0.000 | 0.000 | 0.000 |
| exact_sparse | 0.604 | 1.975 | 24.468 | 1833.000 | 1330.000 | 1.000 |

이 표는 같은 Complex의 첫 1초 reference 기준입니다. 다른 Pilot 4 GPU 작업이 끝난 후 실행한 시간입니다. Reference reconstruction, sparse loading 및 scanner initialization 비용은 CSV에서 확인할 수 있습니다. 배포용 경로는 scanner lookup, 동결 모델, 관측 sparse LOR 및 그 관측에서 파생한 reference를 사용합니다.

| Reference | Counts | 초 | 혼입 RMS (mm) | 재구성 (s) | C4 적용률 | C0 P95 | C4 P95 | NCC P95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first1 | 300422 | 1 | 0.000 | 0.038 | 0.864 | 0.729 | 0.722 | 1.302 |
| first5 | 1499472 | 5 | 0.000 | 0.193 | 0.927 | 0.689 | 0.446 | 1.206 |
| stable | 1199689 | 4 | 0.000 | 0.154 | 0.911 | 0.679 | 0.427 | 1.225 |

## D · 작은 회전과 count

아래 값은 BrainWeb 04에서 경험적 5% FPR threshold에 대응하는 pure rotation sensitivity입니다. 1% FPR, 실제 경험적 FPR, 부호 정확도, 크기 편향, 진폭 억제율과 translation 대조군은 CSV에서 확인할 수 있습니다. 각 stratum에서 stationary 표본을 재사용하므로 FPR은 계단형으로 측정됩니다.

| 모델 | 0.25 mm · 150k / 300k / 1.5M | 0.5 mm · 150k / 300k / 1.5M |
| --- | --- | --- |
| A4_fixed | 0.00 / 0.10 / 0.10 | 0.10 / 0.15 / 0.80 |
| small_oversample | 0.00 / 0.10 / 0.15 | 0.05 / 0.15 / 0.85 |
| small_multiscale | 0.00 / 0.05 / 0.20 | 0.10 / 0.25 / 0.85 |
| small_quarter | 0.00 / 0.00 / 0.10 | 0.10 / 0.15 / 0.50 |
| small_one | 0.00 / 0.05 / 0.15 | 0.05 / 0.15 / 0.80 |

동일한 800-step 예산에서 ≤0.5 mm rotation pair를 oversampling한 모델, 0.25 mm와 1 mm 단일 perturbation을 각각 사용한 모델, 세 perturbation 크기를 oversampling과 함께 사용한 모델을 평가합니다. 보조 CSV에는 perturbation 크기별 weakest-direction empirical information과 stationary latent noise가 있습니다. Causal aggregation은 최대 5개의 이미 관측된 frame을 latent 안정성으로 선택합니다. 이전 pose의 count 혼입과 검출 지연을 함께 기록합니다.

| 회전 (mm-eq.) | Policy | 6초 이내 탐지율 | 시작 전 frame 오탐률 | 이전 pose count 비율 |
| --- | --- | --- | --- | --- |
| 0.25 | single | 0.359 | 0.046 | 0.000 |
| 0.25 | observed_aggregate | 0.231 | 0.009 | 0.286 |
| 0.5 | single | 0.609 | 0.072 | 0.000 |
| 0.5 | observed_aggregate | 0.458 | 0.026 | 0.223 |

이 표의 6초 이내 탐지율은 여러 frame을 관찰하는 지표입니다. 위의 단일 frame 경험적 5% FPR 민감도와 평가 단위가 다릅니다.

## E · 연속 추적과 OSEM+NCC

| 모델 | Stationary | Sudden | Gradual | Complex | Complex + R/S |
| --- | --- | --- | --- | --- | --- |
| prior_direct_reference | 0.243 | 6.931 | 6.947 | 6.865 | 7.344 |
| prior_direction_reference | 0.638 | 6.645 | 6.391 | 5.459 | 5.815 |
| pilot3_geometric | 0.690 | 4.950 | 4.302 | 4.235 | 4.740 |
| geometric | 0.641 | 2.513 | 2.005 | 0.974 | 2.169 |
| expanded_integrated | 0.684 | 2.355 | 1.732 | 0.729 | 2.473 |
| multi_subject | 0.977 | 3.629 | 3.078 | 2.337 | 3.187 |

표의 값은 첫 1초 관측 reference에서의 고정 reference GM/WM ROI P95 TRE이고 단위는 mm입니다. Adjacent pair와 그 누적 경로, first 5 s, 관측 기반 stable reference 및 keyframe을 각각 평가합니다. Raw sparse LOR이 있는 04 acquisition의 NCC 비교는 같은 GPU와 같은 reference·moving frame을 사용합니다. Unseen 18·20의 네 trajectory에 대해 각 두 seed의 grouped Poisson observations를 생성하는 프로토콜을 사용했습니다. Unseen subject의 비교 범위는 grouped observation에서 실행할 수 있는 모델입니다.

| 모델 | 18 Complex P95 (mm) | 20 Complex P95 (mm) |
| --- | --- | --- |
| geometric | 1.154 | 1.490 |
| expanded_integrated | 0.812 | 1.253 |
| multi_subject | 1.811 | 2.553 |

기보존 04 Stationary와 Complex에는 독립 Poisson realization 두 개가 있습니다. 기존 random+scatter Complex는 true-only 관측과 true events를 공유하는 controlled background 조건입니다. 여기에 독립 true realization 두 개와 각각 독립적으로 생성한 background를 추가했습니다. Nominal prompt fraction은 random 10%, scatter 20%입니다. 연구 목표는 median ≤0.5 mm, P95 ≤1.5 mm, TRE ≤1 mm 비율 ≥95%, batch-1 ≤10 ms입니다. [Background seed 기록](results/background_replication.json)

| Gate | Moving pairs | ≤0.25 mm pairs | 실제 motion의 10% 미만 | ≤0.25 mm의 10% 미만 |
| --- | --- | --- | --- | --- |
| none | 59 | 28 | 0.0 | 0.0 |
| hard | 59 | 28 | 0.6779661016949152 | 0.8571428571428571 |
| soft | 59 | 28 | 0.0 | 0.0 |

## 실행 및 의존성 감사

GPU 0의 16 GB 환경에서 brain은 PyTorch 학습과 추론, moco는 CuPy/parallelproj 투영과 재구성에 사용했습니다. 512 통합 모델의 sparse batch-1 처리 시간 중앙값은 **2.641 ms**입니다. Timing은 sparse observation 로딩, geometry lookup, grouping, transfer, encoder, pose head 및 SE(3) 변환을 구분합니다. 원본 입력은 저장된 native sparse LOR이므로 raw list-mode decoding 비용은 측정 범위 밖입니다. 모델과 scanner lookup 저장량은 package inventory에 기록했습니다.

- 구성 및 실행 기록 [config.json](config.json), [progress.json](results/progress.json)
- 재사용 checkpoint와 preprocessing 경로 [artifact inventory](results/artifact_inventory.json)
- Track 및 inference [temporal tracking](results/temporal_tracking.csv), [runtime and memory](results/runtime_memory.csv), [dependency audit](results/inference_dependency_audit.json), [SE(3) check](results/se3_consistency_audit.json)
- 정량 비교 [integrated models](results/integrated_model_comparison.csv), [pose scaling](results/pose_scaling.csv), [subject generalization](results/subject_generalization.csv), [activity generalization](results/activity_generalization.csv)
- 해상도 및 작은 회전 [input resolution](results/input_resolution_comparison.csv), [small rotation](results/small_rotation_sensitivity.csv)
- 동일 acquisition의 기준법 비교 [matched OSEM+NCC](results/matched_osem_comparison.csv), [refinement budgets](results/refinement_budget.csv)

재실행할 때 모듈 접두어는 experiments.scalable_direction_aware_motion_pilot입니다. PowerShell에서 CUDA_VISIBLE_DEVICES를 0으로, PROJECTION_MOCO_DEVICE를 cuda로 설정합니다. moco에서 project subjects, extended, activity, resolution, resolution_test, small, subject_acq를 단계별로 실행합니다. brain에서 integrate와 learn의 subjects, expanded, resolution, small을 실행합니다. 정량 평가는 brain의 evaluate all, resolution_eval, small_motion, continuous final 순서이며, moco에서 refine을 실행한 뒤 summarize로 표와 그림을 갱신합니다. 이러한 단계는 기존 Pilot 1–3의 scanner geometry, expected-rate cache, 체크포인트와 native sparse acquisition을 재사용합니다.

## 판정

판정은 관측된 pilot의 기술 비교입니다. 작은 회전 민감도 2%p와 refinement P95 TRE 0.05 mm를 요약용 효과 크기로 사용했습니다. Seed 세 개를 이용한 통계적 유의성 판정은 수행하지 않았습니다.

1. **positive** · 통합 모델의 개선. 800-step A3/A4 P95 1.535/1.410 mm. A4 4,267-step P95 1.243 mm.
2. **positive** · 512 초과 pose 다양성. 800-step A5/A6 P95 1.157/1.051 mm. A4 1.410 mm.
3. **inconclusive** · Subject 다양성. 동일 총 poses와 800-step의 unseen P95 비교에서 1/4 개선.
4. **negative** · 높은 해상도의 실제 정확도. Matched native 세 해상도의 P95 1.441 / 1.635 / 2.214 mm.
5. **inconclusive** · 작은 회전 민감도. 0.25/0.5 mm별 경험적 5% FPR 민감도 변화 중앙값 0.000.
6. **positive** · 확장 모델의 정지 안정성. Direct / integrated 512 / expanded terminal TRE 1.646 / 0.306 / 0.281 mm.
7. **positive** · Sparse refinement 정확도. Complex C4의 C0 대비 P95 개선 first1 0.007 mm, first5 0.243 mm, stable 0.252 mm.
8. **positive** · Refinement 포함 속도. 같은 Complex에서 OSEM+NCC보다 짧게 측정된 refinement 경로 4개.
9. **positive** · OSEM+NCC 수준 정확도와 속도 동시 달성. Complex에서 OSEM+NCC의 median, P95와 전체 처리 시간을 동시에 충족한 경로 C0, C1, C3, C4_selective, geometric, expanded_integrated.
10. **positive** · 배포용 입력 제약. 동결 모델과 geometry-only physical 경로의 파일 접근 감사.
11. **positive** · 후속 연구 방향. 통합 모델의 Complex background에 따른 P95 차이 1.195 mm. 관측 background에서의 projection matching과 작은 회전에서의 count·FPR 의존성을 우선 검증.

## 그림

- [01 integrated model](results/figures/01_integrated_model.png)
- [02 pose scaling](results/figures/02_pose_scaling.png)
- [03 subject diversity](results/figures/03_subject_diversity.png)
- [04 input resolution](results/figures/04_input_resolution.png)
- [05 small rotation counts](results/figures/05_small_rotation_counts.png)
- [06 refinement budget](results/figures/06_refinement_budget.png)
- [07 stationary drift](results/figures/07_stationary_drift.png)
- [08 continuous trajectories](results/figures/08_continuous_trajectories.png)
- [08b continuous translation](results/figures/08b_continuous_translation.png)
- [09 subject performance](results/figures/09_subject_performance.png)
- [10 accuracy runtime](results/figures/10_accuracy_runtime.png)
