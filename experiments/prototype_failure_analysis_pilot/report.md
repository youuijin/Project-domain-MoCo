# Independent Pilot 6 · Failure Analysis and Prototype Finalization

## 결과 요약

BrainWeb 04에서 기존 2,048-pose 모델의 감독 학습 pair는 GM/WM RMS 변위 **5.114 mm**까지였습니다. 첫 관측 reference에 대한 Sudden, Gradual, Complex의 최대 상대 변위는 각각 **14.339**, **14.339**, **10.702 mm**였습니다. 2,048은 절대 학습 pose 수입니다. 실제 감독 대상은 그 pose에서 샘플링된 상대 변환입니다.

독립 평가 전에 고정한 후보는 **extended_range_184113 + R0**입니다. 독립 combined 조건에서 acquisition별 P95의 중앙값은 Sudden **1.773 mm**, Gradual **1.712 mm**, Complex **1.300 mm**였습니다. 요청한 정량 파일을 확인했습니다.

## A · Frame별 실패

아래 표는 B4_replay의 대표 checkpoint(seed 184113)입니다. Pilot 5의 세 training seed 중앙값과 구분합니다. Held >5 mm는 frame 간 실제 움직임이 거의 없지만 첫 관측에서 5 mm 이상 떨어진 frame입니다. 혼입은 0.1초 물리 pose를 원래 1초 midpoint와 비교한 GM/WM RMS입니다. Transition 판정에 평가용 GT를 쓰며 practical reference selection에는 공급하지 않습니다.

| Scene | Prompts | P95 (mm) | Held >5 mm P95 | Held mixing median | Transition P95 | Distance Spearman ρ |
| --- | --- | --- | --- | --- | --- | --- |
| sudden | true | 2.353 | 2.413 | 0.000 | 2.011 | 0.813 |
| sudden | combined | 2.486 | 2.521 | 0.000 | 2.386 | 0.825 |
| gradual | true | 1.682 | 1.789 | 0.002 | — | 0.830 |
| gradual | combined | 1.851 | 1.940 | 0.002 | — | 0.758 |
| complex | true | 0.893 | 0.932 | 0.000 | 0.888 | -0.086 |
| complex | combined | 1.180 | 1.192 | 0.000 | 1.166 | 0.064 |

Sudden은 움직임 종료 후에도 오차가 남는지를 먼저 확인했습니다. Gradual에서는 각 1초 내 물리 움직임이 작더라도 초기 reference까지 누적된 상대 변위가 큽니다. [Worst frames](results/worst_frame_analysis.csv)는 trajectory와 checkpoint별 상위 8개 frame, 실패 축과 크기 편향, 동일 true-only frame, 순간 midpoint 진단을 연결합니다. Relative rotation은 rotation vector이며 rotation error는 geodesic입니다.

| Scene | 59.5 s TRE | GT tz (mm) | Est tz (mm) | GT rx (°) | Est rx (°) |
| --- | --- | --- | --- | --- | --- |
| sudden | 2.158 | 13.000 | 11.932 | 6.000 | 4.424 |
| gradual | 1.745 | 13.000 | 12.064 | 6.000 | 4.710 |

| Model | Scene | Training seeds | True-only P95 (mm) | Held >5 mm P95 (mm) |
| --- | --- | --- | --- | --- |
| B3 | sudden | 3 | 2.649 | 2.707 |
| B3 | gradual | 3 | 2.215 | 2.257 |
| B4 | sudden | 3 | 2.962 | 3.070 |
| B4 | gradual | 3 | 2.561 | 2.656 |
| B4_replay | sudden | 3 | 2.843 | 2.863 |
| B4_replay | gradual | 3 | 2.326 | 2.432 |

이 표는 세 학습 seed에 걸친 sequence P95의 중앙값입니다. Held >5 mm에서도 오차가 지속되는 현상은 대표 seed에 한정되지 않았습니다.

Archived Sudden과 Gradual의 마지막 자세는 둘 다 z 이동 13 mm와 x 회전 6°를 포함합니다. 대표 B4_replay는 두 경우 모두 마지막 z 이동을 약 12 mm로 추정했습니다. 마지막 frame에는 실질적인 frame 내 변위가 거의 없었습니다. 같은 끝 자세에서 지속된 오차를 transition 자체의 관측 혼합으로 설명하기 어렵습니다.

## B · 학습 범위와 capture

실제 8,533-step pair sampler를 대표 seed로 재현해 양방향, stationary pair, 추가 local challenges와 각 draw 빈도를 기록했습니다. Nearest-neighbor는 mm translation과 70 mm 6-point ROI의 회전 스케일을 적용한 rotvec 좌표에서 구했습니다. 범위 비교와 TRE는 GM/WM moment를 사용했습니다.

| Prompts | GT mm | Est. 300k | Est. 1.5M | P95 300k | P95 1.5M |
| --- | --- | --- | --- | --- | --- |
| true | 5.0 | 4.826 | 4.815 | 0.813 | 0.623 |
| true | 10.0 | 9.300 | 9.401 | 1.510 | 1.370 |
| true | 15.0 | 13.100 | 12.884 | 3.225 | 3.036 |
| combined | 5.0 | 4.792 | 4.720 | 1.220 | 0.793 |
| combined | 10.0 | 9.158 | 9.149 | 1.883 | 1.632 |
| combined | 15.0 | 12.810 | 12.847 | 3.630 | 3.485 |

Capture에서는 nonidentity reference 두 개와 family별 여섯 signed direction을 시험했습니다. Est.는 case별 추정 진폭 중앙값을 방향·reference에 걸쳐 요약한 값입니다. P95 열은 case별 P95의 중앙값입니다. Operational capture 기준은 방향별 P95의 중앙값 ≤1.5 mm 및 signed accuracy 중앙값 ≥0.9입니다. 표의 값은 이 기준을 만족한 가장 큰 시험점입니다. 300k와 1.5M은 같은 1초 exposure의 true expected count를 맞춘 비교입니다.

| Family | Prompts | Counts | Largest sampled passing displacement (mm) |
| --- | --- | --- | --- |
| translation | true | 300000 | 10 |
| translation | true | 1500000 | 10 |
| translation | combined | 300000 | 10 |
| translation | combined | 1500000 | 10 |
| rotation | true | 300000 | 7.5 |
| rotation | true | 1500000 | 7.5 |
| rotation | combined | 300000 | 5 |
| rotation | combined | 1500000 | 7.5 |
| combined | true | 300000 | 7.5 |
| combined | true | 1500000 | 10 |
| combined | combined | 300000 | 5 |
| combined | combined | 1500000 | 7.5 |

고-count에서도 큰 motion의 크기 또는 성분 오차가 유지되는지를 이용해 noise-only 설명을 점검합니다. 범위 확장 후보에서는 04의 새 무작위 nonidentity anchors와 5–18 mm 변위 pair를 기존 training bank에 넣었습니다. Evaluation trajectory의 pose는 포함하지 않았습니다. B4_replay에서 800 additional steps를 학습한 matched control과 비교했습니다. Encoder, 13,824-cell pooling, 64 latent, direction objective, antisymmetric SE(3) head와 prompt replay 규칙은 동일합니다.

## C · Within-frame contamination

| Scene | Count protocol | C0 integrated1 P95 | C1 midpoint P95 | C2 centered 0.5 s P95 |
| --- | --- | --- | --- | --- |
| sudden | matched_expected_count | 2.283 | 2.307 | 2.314 |
| sudden | realistic_exposure | 2.283 | 2.307 | 2.484 |
| gradual | matched_expected_count | 1.749 | 1.758 | 1.761 |
| gradual | realistic_exposure | 1.749 | 1.758 | 1.904 |
| complex | matched_expected_count | 0.899 | 0.896 | 0.884 |
| complex | realistic_exposure | 0.899 | 0.896 | 1.051 |

C0의 archived 결과와 동일 모형에서 독립적으로 다시 샘플한 1초 integrated 관측을 저장했습니다. C1은 같은 midpoint에서 정지한 diagnostic oracle입니다. C2는 midpoint를 중심으로 적분한 0.5초입니다. Matched expected count에서는 노출 표기를 1초로 통일하고, realistic exposure에서는 0.5초 관측의 기대 count와 exposure를 절반으로 줄였습니다. 모든 경우 reference는 동일 archived acquisition의 첫 관측입니다. 0.2초 추가 비교는 이번 범위에 포함하지 않았습니다.

| Scene | Phase | C0 P95 | C1 P95 | C2 P95 |
| --- | --- | --- | --- | --- |
| sudden | transition | 2.215 | 2.283 | 2.144 |
| sudden | held_far | 2.363 | 2.401 | 2.433 |
| gradual | held_far | 1.884 | 1.900 | 1.953 |
| complex | transition | 0.913 | 0.882 | 0.916 |
| complex | held_far | 0.911 | 0.908 | 0.882 |

위 표는 expected count를 맞춘 true-only에서 transition과 기준 자세에서 5 mm 이상 떨어진 held frame을 분리한 값입니다.

전체 Sudden과 Gradual에서 C1은 C0보다 P95가 각각 0.024 mm와 0.009 mm 높았습니다. 특정 transition에는 물리적 혼합이 있었지만, 이 데이터에서 혼합을 제거해도 큰 오차가 남았습니다. C2는 기대 count를 절반으로 줄인 조건에서 두 trajectory 모두 P95가 올라갔습니다.

## D · 관측 reference와 좌표계

| Scene | R0 | R1 | R2 | R3 | R4 | R5 |
| --- | --- | --- | --- | --- | --- | --- |
| sudden | 2.498 | 2.501 | 2.500 | 2.469 | 2.458 | 2.501 |
| gradual | 1.928 | 1.942 | 1.928 | 2.023 | 2.028 | 1.935 |
| complex | 1.225 | 1.223 | 1.225 | 1.810 | 1.715 | 1.251 |

P95는 모든 정책에서 공통으로 비교 가능한 12–59초 결과입니다. R0 first1, R1 first5와 R2 causal stable은 모두 관측에서 구하며 R1과 R2의 pose는 추정한 bridge로 first1 좌표계에 놓았습니다. R2는 관측 latent 거리의 검증 기준을 넘지 않는 연속 구간을 찾습니다. R3는 인접 frame을 합성합니다. R4는 첫 anchor를 유지하는 최대 3개의 keyframe, R5는 같은 bank에 fixed/local consistency를 적용합니다. R4/R5에서 count와 이전 추정 변위로 교체를 결정합니다. Reference-distance 산점도는 **같은 45–59초 moving frame**을 0·10·20·30·40초의 관측 reference에서 직접 비교한 진단입니다. 이 진단과 운용용 causal policy를 구분했습니다.

아래 표의 각 TRE는 지정된 local reference를 기준으로 측정한 진단값입니다. 실제 first1 좌표계에 놓을 때는 이 reference 자체의 pose를 관측에서 추정해야 합니다.

| Scene | R0 distance (mm) | R0 P95 (mm) | 40 s ref distance (mm) | 40 s ref P95 (mm) |
| --- | --- | --- | --- | --- |
| sudden | — | — | — | — |
| gradual | — | — | — | — |
| complex | — | — | — | — |

First5의 추가 count로 큰 변위 오차가 해소되지 않았습니다. 가까운 관측 reference가 local pose에 도움이 되는 경우에도, first1으로 연결하는 추정 변환의 오차가 남습니다. R3와 R4의 일부 Complex 오차 증가가 이 제약을 보여줍니다.

## E·F · 최소 대응과 background

| Candidate | Policy | Sudden/Gradual gain | vs. step control | Complex loss | Stationary loss | Small rotation loss | Frame P95 (ms) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B4_replay | R0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3.262 | False |
| matched_steps_184113 | R0 | -0.073 | -0.073 | -0.002 | 0.005 | -0.008 | 4.752 | False |
| extended_range_184113 | R0 | 0.660 | 0.733 | -0.130 | 0.001 | -0.010 | 4.922 | True |
| B4_replay | R5 | 0.002 | 0.002 | 0.070 | 0.000 | 0.000 | 8.021 | False |

개선폭은 Sudden/Gradual의 true/combined P95 차이를 관측 조건별로 계산해 평균한 값입니다. Complex·Stationary 손실은 true/combined 중 가장 큰 악화입니다. 허용 기준은 configuration에 있으며 independent 결과를 열기 전에 후보와 함께 동결했습니다. 시간 필터는 held-pose의 지속 편향을 해결할 경로로 보지 않아 이 단계에서 검증하지 않았습니다. 단일 가장 유망한 keyframe 정책만 최종 후보 자격을 평가했습니다.

Random은 유효 native LOR에 균일하게 발생하며 scatter는 stationary template을 radial 방향으로 blur하는 근사입니다. Development에는 Pilot 5의 template/blur mismatch가 포함됩니다. 같은 frame의 true-only와 combined 결과, 그리고 같은 anchor의 pure rotation latent distance와 signed direction을 비교했습니다. Within-frame oracle과 시뮬레이터의 실제 background 성분은 배포용 모델의 입력이 아닙니다.

| Model | True-only P95 | Combined P95 | Mismatched background P95 |
| --- | --- | --- | --- |
| B0 | 0.729 | 2.473 | 2.171 |
| B3 | 1.591 | 1.061 | 1.849 |
| B4 | 0.925 | 1.048 | 2.217 |
| B4_replay | 0.893 | 1.180 | 2.205 |

표는 04 Complex 대표 checkpoint의 P95 TRE(mm)입니다. [Background interaction](results/background_interaction.csv)에 signed rotation axis와 latent distance를 따로 기록했습니다.

Background 학습이 true-only 실패를 없애지는 않았습니다. 대표 seed에서 B4는 true-only Sudden의 P95를 B0의 2.355 mm에서 2.787 mm로, Gradual은 1.732 mm에서 2.204 mm로 높였습니다. 같은 원래 pose 범위에서 noise 분포만 바꾸는 방법으로는 큰 상대변환을 충분히 보완하지 못했습니다.

## 독립 확인과 matched benchmark

| Subject | Scene | Prompts | B0 | B4 replay | Selected |
| --- | --- | --- | --- | --- | --- |
| 04 | stationary | true | 0.510 | 0.498 | 0.520 |
| 04 | stationary | combined | 0.761 | 0.649 | 0.685 |
| 04 | sudden | true | 1.383 | 1.372 | 0.814 |
| 04 | sudden | combined | 3.289 | 2.232 | 1.653 |
| 04 | gradual | true | 2.027 | 2.439 | 1.045 |
| 04 | gradual | combined | 4.036 | 2.707 | 1.527 |
| 04 | complex | true | 0.950 | 1.023 | 0.823 |
| 04 | complex | combined | 2.550 | 1.435 | 1.239 |
| 18 | stationary | true | 0.500 | 0.473 | 0.489 |
| 18 | stationary | combined | 0.980 | 0.782 | 0.829 |
| 18 | sudden | true | 1.948 | 1.997 | 1.504 |
| 18 | sudden | combined | 3.491 | 1.914 | 1.468 |
| 18 | gradual | true | 2.240 | 3.106 | 1.300 |
| 18 | gradual | combined | 3.361 | 3.007 | 1.712 |
| 18 | complex | true | 0.987 | 0.967 | 0.839 |
| 18 | complex | combined | 2.507 | 1.296 | 1.179 |
| 20 | stationary | true | 0.579 | 0.584 | 0.603 |
| 20 | stationary | combined | 1.086 | 0.873 | 0.893 |
| 20 | sudden | true | 1.597 | 1.818 | 1.326 |
| 20 | sudden | combined | 4.163 | 1.943 | 1.856 |
| 20 | gradual | true | 2.819 | 3.253 | 2.215 |
| 20 | gradual | combined | 4.463 | 3.214 | 2.374 |
| 20 | complex | true | 1.231 | 1.496 | 1.425 |
| 20 | complex | combined | 2.000 | 1.492 | 1.362 |

독립 true/combined 평가는 04와 unseen 18·20, 각각 4개 trajectory와 2개 Poisson seed입니다. Nonstationary trajectory는 기존 것과 다른 변위 성분·방향과 사건 시각으로 만들었습니다. 정지 조건은 새 독립 Poisson 관측입니다. 같은 true realization을 공유하는 paired true/combined 비교에서 combined에는 독립 random·scatter를 더했습니다. 결과는 seed별 acquisition P95를 낸 다음 subject 집합별 중앙값을 취합니다.

| Method | Acquisitions | Median sequence P95 (mm) | Median complete (s) |
| --- | --- | --- | --- |
| Original B0 | 24 | 2.927 | 0.657 |
| Original B4 replay | 24 | 1.527 | 0.650 |
| Locked prototype | 24 | 1.362 | 0.660 |
| OSEM + NCC | 24 | 1.618 | 7.231 |
| Park fixed MI | 24 | 2.394 | 18.296 |
| Park MAC + Tree | 24 | 2.819 | 3.391 |
| Park with observed bridge | 24 | 2.875 | 3.495 |

표는 combined 경로의 acquisition별 중앙값입니다. OSEM+NCC 및 Park projected MI는 first1, Park MAC+Tree는 자신이 관측으로 고른 adaptive reference를 사용합니다. Native Park 원 경로와 별개로, 첫 segment 영상 및 첫 1초 영상의 projected MI를 연결한 **observed bridge** 진단을 저장했습니다. 이는 GT alignment를 사용하지 않습니다. Neural pipeline은 저장된 sparse prompt에서 시작하고, reconstructed method 역시 같은 저장 관측에서 시작합니다. List-mode decoding, 관측 대기와 cold setup 비용은 warm 시간 표에 포함하지 않았습니다. Cold setup·per-frame latency·memory는 runtime CSV에 구분했습니다.

Neural memory는 Torch peak allocation이고 baseline memory는 주기적으로 샘플한 전체 CUDA 장치 사용량입니다. 두 열은 측정 경계가 다릅니다.

| Scene | Prompts | Selected | OSEM+NCC | Park fixed MI | Park observed bridge | Park adaptive native anchor |
| --- | --- | --- | --- | --- | --- | --- |
| stationary | true | 0.540 | 1.348 | 1.385 | 0.849 | 0.000 |
| stationary | combined | 0.776 | 1.521 | 0.000 | 0.000 | 0.000 |
| sudden | true | 1.218 | 1.325 | 1.671 | 1.037 | 0.761 |
| sudden | combined | 1.773 | 1.757 | 2.828 | 2.525 | 2.525 |
| gradual | true | 1.300 | 1.147 | 1.476 | 1.374 | 1.282 |
| gradual | combined | 1.712 | 1.933 | 2.949 | 3.159 | 3.019 |
| complex | true | 0.842 | 1.266 | 1.307 | 3.306 | 3.194 |
| complex | combined | 1.300 | 1.464 | 2.306 | 3.662 | 3.662 |

이 표는 동일 trajectory·background에서 04·18·20과 두 seed에 걸친 sequence P95의 중앙값(mm)입니다. Adaptive native anchor 열은 Park 자체 기준 자세의 결과이며, observed bridge 열은 첫 1초 관측 좌표로 연결한 결과입니다.

Combined 조건의 전체 처리 시간 중앙값은 선택 prototype 0.660초, OSEM+NCC 7.231초였습니다. 같은 기준의 Sudden P95는 각각 1.773 mm와 1.757 mm였습니다. 따라서 속도 차이가 모든 움직임에서의 정확도 우위를 의미하지는 않습니다.

## 판정

- Sudden과 Gradual에서 가장 먼저 의심할 요인은 학습 상대 변환 범위의 부족입니다. 높은 expected count의 capture test, 큰 변위의 held frame, 동일 moving frame의 reference 진단으로 count·혼입·거리 효과를 구분했습니다.
- Background-aware 학습은 combined 조건을 개선할 수 있지만 true-only의 모든 축과 크기에서 개선을 보장하지 않습니다. 조건별 비교는 frame CSV와 capture CSV에 남겼습니다.
- 독립 combined에서 원 B4_replay 대비 선택 후보의 P95 개선은 Sudden **0.241 mm**, Gradual **1.295 mm**, Complex **0.140 mm**였습니다. 음수는 선택 후보의 오차가 더 큰 경우입니다.
- 최종 architecture, training protocol, reference policy와 배포 입력은 [Prototype decision](prototype_decision.md)에 있습니다. Clinical generalization, attenuation-aware correction 및 CT-referenced correction은 아직 검증하지 않았습니다. DL-HMC/HMC++ 재학습은 별도 범위입니다.

## 산출물

재실행할 때 모듈 접두어는 experiments.prototype_failure_analysis_pilot입니다. CUDA_VISIBLE_DEVICES를 0, PROJECTION_MOCO_DEVICE를 cuda로 설정합니다. moco의 simulate에서 capture, mixing, fresh를 준비합니다. brain의 diagnose에서 localize, coverage, references, capture, mixing을 평가합니다. 범위 부족이 확인되면 moco에서 simulate extension, brain에서 mitigation을 차례로 실행합니다. brain에서 select가 후보를 고정한 뒤 confirm run을 실행합니다. 기준법은 moco의 baselines, 채점은 brain의 confirm baseline_scores, 보고서는 moco의 report로 갱신합니다.

- [Frame 오차](results/frame_level_errors.csv), [Worst frames](results/worst_frame_analysis.csv), [학습 범위](results/training_motion_coverage.csv), [Capture range](results/capture_range.csv)
- [혼입 진단](results/within_frame_motion.csv), [Reference 진단](results/reference_dependence.csv), [후보 선택](results/selected_mitigation.csv)
- [Independent confirmation](results/independent_confirmation.csv), [Matched baselines](results/matched_baselines.csv), [Runtime and memory](results/runtime_memory.csv)
- [설정](config.json), [사전 동결](results/locked_prototype.json), [추론 파일 접근 감사](results/inference_dependency_audit.json), [동결 배포 패키지](results/checkpoints/final), [CPU 독립 실행 수치 검증](results/deployment_check.json)

- [01 six dof trajectories](results/figures/01_six_dof_trajectories.png)
- [02 frame tre transitions](results/figures/02_frame_tre_transitions.png)
- [03 training motion coverage](results/figures/03_training_motion_coverage.png)
- [04 motion magnitude response](results/figures/04_motion_magnitude_response.png)
- [05 within frame contamination](results/figures/05_within_frame_contamination.png)
- [06 reference distance](results/figures/06_reference_distance.png)
- [07 independent prototype comparison](results/figures/07_independent_prototype_comparison.png)
- [08 accuracy runtime](results/figures/08_accuracy_runtime.png)
