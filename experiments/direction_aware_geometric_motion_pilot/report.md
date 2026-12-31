# Independent Pilot 3 · Motion direction-aware representation and geometrically consistent pose estimation

**방향 분리의 개선을 세 seed에서 재현했다.** 미관측 BrainWeb 300k/300k의 회전 AUROC는 0.597 → 0.850, moving P95 TRE는 4.93 → 2.80 mm였다. 동일한 800 step으로 512개 pose를 사용하면 P95가 1.54 mm까지 내려갔다. 선별한 geometric C2는 정지 누적 drift를 줄였으며 1초 batch-1 중앙값은 2.23 ms였다.

Vision 600 native fully 3D non-TOF, BrainWeb 04의 2 mm 활동 영상, Pilot 1의 96/24/80 pose split 및 60초 archived acquisitions를 재사용했다. 분할은 이전과 동일하며 새 pose는 학습에만 추가했다. Modified Shepp–Logan은 simulation phantom holdout이다. 작업공간의 BrainWeb 데이터에는 subject 04만 있어 subject-level 다중 학습과 unseen-BrainWeb 검증은 수행하지 않았다.

각 상대 행렬은 moving pose에 reference pose의 역변환을 오른쪽으로 곱했다. Translation 단위는 mm다. Rotation vector는 반경 70 mm 등방점의 RMS 변위로 정규화했다. 학습 비교에서 같은 seed와 같은 pose split을 사용했다. 300k/300k가 주 조건이고 150k/150k, 1.5M/1.5M, 150k↔1.5M은 별도 stress다.

## A · Direction separation 재현과 실제 방향 정확도

Pilot 2 구현의 loss는 같은 비항등 anchor에서 여섯 축의 양·음 perturbation을 각각 0.5 mm-equivalent로 생성한다. Projection에서 pose당 네 independent Poisson 표본을 얻는다. L2-normalized latent 평균의 양·음 차이를 만들고, 여섯 차분 벡터의 정규화된 Gram에서 축간 cosine 제곱을 벌점으로 준다. 여기에 비정규화 차분 에너지 보상항을 더한다. 동일 축의 ±를 별도 분류하는 loss는 아니다. [정확한 식과 구현 감사](direction_loss_audit.md)

300k equal-count 미관측 BrainWeb, 세 seed 중앙값이다. Signed direction은 실제 변위와 추정 변위의 mm-equivalent cosine이 양수인 비율이다. 최약 정보는 세 미관측 anchor, 0.5 mm perturbation의 empirical noise-weighted sensitivity에서 얻었다.

| 방법 | 회전 AUROC | 회전 signed accuracy | 0.25/0.5 mm 회전 sensitivity @ 약 5% FPR | Moving median / P95 TRE (mm) | 최약 정보 |
|---|---:|---:|---:|---:|---:|
| A0 직접 회귀 | 0.597 | 0.63 | 0.050 | 0.613 / 4.933 | 0.051 |
| A1 motion-balanced | 0.739 | 0.79 | 0.075 | 0.811 / 4.452 | 0.084 |
| A2 balanced + contrastive | 0.720 | 0.86 | 0.075 | 0.746 / 4.386 | 2.093 |
| A3 balanced + 방향 분리 | 0.850 | 0.94 | 0.075 | 0.612 / 2.801 | 10.728 |
| A4 balanced + noise-aware | 0.810 | 0.92 | 0.125 | 0.636 / 3.504 | 12.023 |

동일한 새 held-out noise draws에 Pilot 2의 기존 M0/M3 가중치를 다시 적용하면 회전 AUROC는 0.597/0.866, moving P95 TRE는 4.933/2.854 mm였다. 따라서 Pilot 2 보고서의 원래 AUROC와 새 값은 noise stream이 달라질 수 있으며, 새 matched 재학습의 개선 방향은 기존 가중치를 다시 평가한 결과와 일치했다. A3가 회전 신호를 전반적으로 구분하는 능력은 크게 향상됐지만 0.25/0.5 mm 구간 sensitivity는 여전히 낮았다.

0.5 mm의 혼합 `ry/rz` 최약 방향에서 signed accuracy 중앙값은 A0 0.516, A3 0.867, A3+C2 0.898이었다. A3의 median TRE는 0.535 → 0.424 mm로 감소했지만 P95는 0.616 → 0.679 mm로 증가했다. 다른 arbitrary translation–rotation 두 조합의 signed accuracy는 A0와 A3에서 이미 약 0.99–1.00이었다. 따라서 방향 보존 개선은 특히 약한 회전 조합에 나타났고, 임의의 모든 방향과 오차 분위수에서 우위를 뜻하지 않는다.

검증 set에서 계수 0.075/0.15/0.225의 moving P95 TRE 중앙값은 1.101/0.889/0.906 mm로 0.15를 고정했다. 학습 초기와 중간에 기록한 encoder gradient 관측치의 중앙값은 A3에서 pose term 0.259, 가중된 방향 term 0.161이었다. 가중 방향/pose 비율의 중앙값은 0.573이었다. A4에서 비율은 2.585였다. A3의 최약 empirical 정보는 A4보다 약간 낮았고 실제 회전 방향 cosine과 P95는 A3가 더 좋았다. 두 지표를 동일한 성능으로 보지 않았다.

## B · 동일 예산의 fixed pooling

기존 coarse 및 신규 여섯 레이아웃은 모두 13,824 disjoint cells를 사용했다. 실제 scanner-valid LOR를 끝 bin까지 매핑하고 채워지는 cell 수를 기록했다. Candidate는 기존 angular·radial·axial·signed obliqueness 좌표계에서 축별 해상도를 재배분했다. Fine 114,240셀은 예산이 다른 대조다.

Native와 grouped full 6×6 Fisher는 동일한 streamed expected projection에서 계산했다. 좌표당 0.25/0.5 mm 중심 차분과 count floor 0/10⁻⁴/10⁻³을 점검했다. Candidate 선택은 개발 anchor 3개의 0.25 mm 및 10⁻⁴ 조건 generalized 최소 retention 중앙값에서 고정했다. Native와 grouped에 공통 수치 floor를 쓰더라도 동일 noise 모형을 뜻하지 않으므로, ratio가 1인지를 일반적인 정보 증가의 기준으로 해석하지 않았다.

| 레이아웃 | Cells | 개발 최약 retention | 미관측 BrainWeb 최약 retention |
|---|---:|---:|---:|
| B0 기존 coarse | 13,824 | 0.140 | 0.140 |
| B3 axial-rich | 13,824 | 0.136 | 0.137 |
| B6 angular/axial-rich | 13,824 | 0.129 | 0.129 |
| 기존 fine | 114,240 | 0.293 | 0.288 |

B3와 B6는 동일 예산의 **신규** 후보 중 개발 점수가 높은 두 레이아웃이다. 기존 B0는 전체 개발 순위 1위였다. Noisy 대조에서 각 후보와 B0의 공통 세분 cell을 구성하고 동일한 세분 cell Poisson draw를 두 layout으로 각각 합쳤다. 동일 LOR geometry의 결과를 공유하므로 서로 다른 noise realization 때문에 layout 차이가 생기지 않는다.

| 동일 관측 대조 | 회전 AUROC, B0 → 후보 | Moving P95 TRE, B0 → 후보 (mm) |
|---|---:|---:|
| B3, 직접 회귀 | 0.665 → 0.767 | 4.898 → 4.479 |
| B3, 방향 분리 | 0.847 → 0.809 | 2.732 → 2.821 |
| B6, 직접 회귀 | 0.647 → 0.618 | 4.931 → 4.918 |
| B6, 방향 분리 | 0.830 → 0.829 | 2.950 → 3.043 |

B3의 축 해상도 재배분은 직접 회귀에서 유용했지만 방향 분리와 결합했을 때 추가 이득은 확인되지 않았다. B0의 물리적으로 채워지는 cell은 12,800개, B3·B6는 각각 12,288개였다. 저장하는 dense grouped vector의 예산은 셋 모두 FP32 기준 55,296바이트다.

## C · Geometric head

C0는 기존 concatenation head와 translation/rotation-vector 출력이다. C1은 bias-free tanh network에 signed difference를 입력한다. C2는 공유 head h에서 `ξ_ab = [h(z_a,z_b) − h(z_b,z_a)]/2`를 계산하고 정확한 SE(3) Exp를 적용한다. `Exp(ρ,ω)`의 translation은 그냥 ρ가 아니라 `V(ω)ρ`다. C3는 같은 pose의 independent Poisson pair를 추가로 지도했고, C4는 세 관측의 `T_bc @ T_ab`와 `T_ac` 일관성을 추가했다. C1–4는 같은 feature를 두 번 넣으면 identity, 역순에는 inverse를 구조적으로 만족시킨다. 독립 noisy stationary pair와 세 프레임 일관성은 수치 진단에서 따로 확인했다.

Frozen head 비교는 direct A0와 direction-aware A3의 학습된 encoder를 고정하고 새 head를 학습했다. End-to-end 비교는 같은 초기화와 상대 pose loss로 encoder와 head를 함께 최적화했다. Float64 Exp는 무작위 및 작은 angle twist에 대해 SciPy matrix exponential과 대조하고, noncommuting transform 순서도 별도로 확인했다.

141개 twist의 SciPy 대조에서 행렬 원소 최대 차이는 3.91×10⁻¹⁴였다. 아래는 A3 encoder 계열의 세 seed 중앙값이다. 정지 실험은 학습에 없는 nonidentity anchor 세 곳에서 independent Poisson frames를 사용했다.

| Head / 학습 | 동일 입력 TRE (mm) | 독립 정지 median TRE (mm) | Reverse TRE (mm) | Moving median / P95 TRE (mm) |
|---|---:|---:|---:|---:|
| C0 frozen | 0.1011 | 0.3474 | 0.1751 | 0.604 / 2.762 |
| C1 frozen | 0 | 0.4148 | 0.0000024 | 0.598 / 2.340 |
| C2 frozen | 0 | 0.2850 | 0.0000024 | 0.603 / 3.090 |
| C3 frozen | 0 | 0.2250 | 0.0000024 | 0.659 / 3.592 |
| C4 frozen | 0 | 0.2680 | 0.0000024 | 0.575 / 3.086 |
| C2 end-to-end | 0 | 0.3310 | 0.0000024 | 0.531 / 2.479 |
| C3 end-to-end | 0 | 0.2261 | 0.0000024 | 0.641 / 3.420 |
| C4 end-to-end | 0 | 0.2811 | 0.0000024 | 0.575 / 2.867 |

A3의 C3는 독립 정지 오차를 줄였지만 moving P95가 커졌다. C4의 triplet consistency 학습은 held-out composition error를 C2보다 일관되게 줄이지 않았다. 연속 추적의 구조 제약 비교에는 validation moving P95 중앙값이 가장 낮았던 end-to-end C2를 선택했다. Frozen A0에서는 C0와 C2의 moving P95가 4.864와 4.898 mm였고, end-to-end A0 C2는 3.629 mm였다. Frozen과 end-to-end의 효과를 분리해 읽어야 한다.

## D–E · Pose 확장과 continuous evaluation

96개 원래 pose를 그대로 두고 서로 다른 nonidentity reference를 추가한 nested 256/512 pose set을 만들었다. 추가 pose pair에는 translation-only, rotation-only, arbitrary combined motion과 0.25/0.5/1/2/5 mm 변위가 포함됐다. 매 step의 독립 Poisson resampling은 유지했다. 선택 모델의 800-step 고정 실험과 pose 수에 비례하는 step 실험을 분리했다.

확장 실험은 validation에서 고른 A3 계수와 coarse A3 direct head를 세 pose 수에서 고정했다. 기하 head 변경의 효과는 96개 pose 대조로 분리했다. 새 학습 pair에도 원래의 6개 development local anchor를 사용했다.

| Training poses / step | 미관측 BrainWeb moving median / P95 TRE (mm) | 미관측 복합 방향 P95 (mm) | Shepp–Logan P95 (mm) |
|---|---:|---:|---:|
| 96 / 800 | 0.612 / 2.801 | 2.468 | 4.371 |
| 256 / 800 | 0.551 / 1.861 | 1.082 | 4.369 |
| 256 / 2,133 | 0.490 / 1.986 | 0.991 | 4.407 |
| 512 / 800 | 0.536 / 1.535 | 1.195 | 4.377 |
| 512 / 4,267 | 0.428 / 1.351 | 1.005 | 4.299 |

세 seed의 300k/300k 중앙값이다. 800 step을 고정해도 미관측 BrainWeb P95 TRE는 2.80 → 1.54 mm로 감소했다. 512개의 비례 step에서는 1.35 mm였다. 확장 효과는 같은 BrainWeb phantom의 미관측 pose와 reference에서 뚜렷했고, Shepp–Logan에서 얻은 변화는 상대적으로 작았다. Pose bank 확대의 효과를 다른 BrainWeb subject로 일반화하지 않았다.

Archived Stationary·Sudden·Gradual·Complex, Complex + random/scatter, 두 independent Poisson seed의 Stationary·Complex를 비교했다. 재생성 acquisition은 같은 궤적을 0.1초 midpoint mixture로 1초에 적분하고, 동일한 disjoint common refinement에서 독립 Poisson draw를 생성했다. Reference는 인접 frame, 처음 관측한 1초, 처음 관측한 5초, 이전 관측만 검사한 stable window의 한 frame을 비교했다. Keyframe은 10초 간격으로 관측 latent 거리 threshold를 체크하고, 갱신 시 첫 관측에 다시 연결한다. 기존 Pilot 2 hard gate와 새 validation threshold의 hard/soft gate를 분리했다. Soft gate는 antisymmetric head의 twist를 Exp 전에 조절했다.

Adjacent pose의 상대 TRE, fixed reference, 누적 trajectory, within-frame residual displacement는 별도 열이다. Within-frame residual에는 midpoint 상대 변환의 추정 오차와 frame 중 움직임이 모두 포함된다. 같은 관측의 OSEM+NCC baseline은 archived 1초 첫-frame reference와 동일한 moving frames를 사용했다.

| 방법 | Archived 정지 누적 최종 TRE (mm) | Complex adjacent P95 (mm) | Complex 누적 P95 (mm) | Complex 첫 1초 reference P95 (mm) |
|---|---:|---:|---:|---:|
| A0 직접 회귀 | 2.88 | 1.32 | 6.67 | 6.86 |
| A3 방향 분리 | 1.65 | 1.64 | 6.34 | 5.46 |
| A3 + C2, gate 없음 | 0.58 | 1.33 | 4.38 | 4.23 |
| A3 + C2, hard gate | 0.71 | 1.33 | 4.78 | 4.23 |
| A3 + C2, soft gate | 0.26 | 1.33 | 4.73 | 4.23 |
| 확장, 256 pose / 2,133 step | 2.36 | 0.96 | 4.87 | 2.30 |
| OSEM + NCC, 첫 1초 reference | 적용 범위 밖 | 적용 범위 밖 | 적용 범위 밖 | 1.31 |

연속 평가 checkpoint는 해당 model family에서 validation moving P95로 골랐다. 확장 대표로 512가 아닌 **256 pose / 2,133 step**이 선택됐다. 독립 정지 두 seed의 최종 누적 drift는 A3가 1.87/1.64 mm, C2 gate 없음이 0.39/0.32 mm였다. 독립 Complex의 누적 P95는 A3 6.41/6.56 mm, C2 4.58/4.86 mm였다. A3 직접 head와 C2 end-to-end의 independent stationary pair TRE 중앙값은 각각 0.321과 0.331 mm였다. Pair의 평균 오차가 줄어드는 조건과 누적 bias가 줄어드는 조건은 달랐다.

Soft gate는 archived 정지 drift를 0.26 mm로 내렸다. 동시에 Complex의 순수 회전 두 pair에서 1/2였던 검출을 0/2로 낮췄고, Gradual 누적 P95는 gate 없음 4.31 mm에서 9.75 mm로 증가했다. 기존 Pilot 2 hard gate도 Complex 순수 회전이 0/2였다. 반면 A3와 확장 모델은 이 두 회전을 검출했지만 adjacent stationary 시 false-alarm frame 수가 분당 각각 48.8과 46.8개였다. 이 수치는 출력 변위 0.25 mm cutoff의 frame 단위 지표다. 같은 종류의 회전을 다른 acquisition에서 반복했어도 회전 사건 수는 적다.

확장 모델의 Complex 첫-1초 reference P95는 random/scatter가 추가되면 2.30 → 2.72 mm였다. Keyframe periodic anchoring은 같은 Complex에서 3회 갱신했고 P95 2.97 mm였다. C2의 Complex adjacent P95 1.33 mm와 within-frame residual P95 1.74 mm 사이에도 차이가 있었다. 첫-1초 fixed reference가 우수한 조건, C2의 누적 trajectory가 우수한 조건이 다르므로, reference policy와 encoder·head를 하나의 순위로 합치지 않았다.

## Runtime 및 inference audit

GPU 0에서 1초 memory-mapped sparse frame을 읽어 CPU/GPU transfer, scanner lookup, scatter grouping, moving encoder, head, 변환 구성 및 host 반환까지 측정했다. Batch-1 중앙값은 A0 **2.68 ms**, A3 **1.97 ms**, C2 **2.23 ms**, 확장 모델 **1.99 ms**였다. Antisymmetric C2의 head는 h 두 번을 포함해 약 0.164 ms였다. 이미 관측한 reference의 encoding은 별도 측정했다. List-mode 파일의 원시 이벤트 decoding은 이 경계에 포함되지 않는다.

동일 Complex 60초 acquisition의 fixed 첫-1초 reference 처리 시간은 확장 모델 **0.158초**, OSEM+NCC **5.710초**였다. 이 비교에서 P95 TRE는 각각 **2.30 mm**와 **1.31 mm**였다. 확장 모델은 약 36배 빨랐고 OSEM+NCC가 더 정확했다. 학습 모델은 64차원 FP32 reference latent(256바이트)를 사용한다. Scanner-specific model/lookup 초기화와 observed reference encoding을 분리했고 patient-specific fitting 시간은 0이다. 1초 inference에서 Torch allocator 정점은 최고 약 61 MiB였다. 프로젝터 screening 중 다른 GPU 작업과 데스크톱 사용량까지 포함한 샘플 정점은 약 9,968 MiB였다.

Standalone artifact는 frozen weights·scanner geometry만 workspace에서 읽도록 감사했다. CPU/GPU 비교와 C2의 역순 일관성이 모두 통과했다. 평가용 expected rate, synthetic activity, GT pose, patient-specific projection table 또는 Jacobian은 inference artifact에 없다.

## 결론

| 질문 | 판단 | 이번 pilot의 근거 |
|---|---|---|
| 방향 분리의 원리를 확인했는가? | **Positive** | 정규화한 signed central responses의 직교 벌점과 차분 에너지 보상으로 구현됐다. |
| 개선을 matched seeds에서 재현했는가? | **Positive** | A3의 회전 AUROC와 moving P95가 직접 회귀 및 motion-balanced 대조보다 개선됐다. |
| Arbitrary combined motion에서도 유용한가? | **Positive, 일부** | 기존 약한 ry/rz 조합의 부호 정확도와 median TRE가 개선됐다. 일반 조합의 모든 tail error가 개선되지는 않았다. |
| 동일 예산의 Fisher-guided pooling이 유용한가? | **Negative, 시험한 후보** | 최소 generalized 정보는 B0가 최대였다. B3의 직접 회귀 이득은 A3와 결합했을 때 유지되지 않았다. |
| 기하 head가 동일 입력의 가짜 움직임을 제거했는가? | **Positive** | 동일 입력의 TRE는 0이고 역순 곱은 부동소수점 오차 범위 내에서 identity였다. |
| 독립 stationary-pair bias와 drift가 감소했는가? | **Positive, 일부** | C3는 독립 정지 pair 오차를 낮췄고, 선택한 C2는 반복 acquisition drift를 낮췄다. C2의 독립 pair median 자체는 줄지 않았다. |
| 작은 회전을 유지하면서 temporal stability를 개선했는가? | **Inconclusive** | Gate 없는 C2는 drift를 낮췄지만 A3보다 순수 회전 검출이 줄었다. Soft gate는 회전을 더 억제했다. |
| Pose 및 subject diversity가 generalization을 개선했는가? | **Positive, pose** | Compute를 고정해도 96→512 pose에서 미관측 BrainWeb 오류가 감소했다. 다른 BrainWeb subject는 미실행이다. |
| Pair-level 이점이 전체 acquisition에서 유지됐는가? | **Positive, 조건부** | C2 누적과 확장 모델 fixed reference가 일부 궤적에서 개선됐다. 두 결과의 우위는 reference policy와 궤적에 따라 달랐다. |
| 환자별 준비 없이 경량 inference를 유지했는가? | **Positive** | 모든 측정 모델이 1초 batch-1 10 ms 목표를 만족했다. OSEM+NCC는 같은 관측에서 더 정확했다. |
| 후속 비교의 출발점을 확보했는가? | **Positive** | Coarse pooling과 방향 분리·pose 확장은 fixed reference에서, C2는 인접 누적의 bias 완화에서 비교할 근거가 있다. |

Overlapping multiscale pooling과 feature-coordinate head는 pilot의 후속 옵션으로 남았다. 기존 autoencoder 및 native basis aggregation 확장, CT alignment, physical refinement, 최종 motion correction은 실험 범위에 포함하지 않았다.

## 재현 및 산출물

- [설정](config.json), [진행 상태](results/progress.json), [판정표](results/decision.csv), [추론 의존성 감사](results/inference_dependency_audit.json)
- [방향 loss 구현](direction_loss_audit.md), [목적함수 대조](results/direction_objective_ablation.csv), [축 혼동](results/direction_confusion.csv), [임의 축 조합](results/arbitrary_motion_directions.csv), [Latent local sensitivity](results/local_direction_sensitivity.csv)
- [Pooling geometry](results/pooling_layout_comparison.csv), [Full Fisher](results/fisher_retention.csv), [Matched pooling 학습](results/pooling_learning_comparison.csv)
- [SE(3) 검산](results/geometry_head_validation.csv), [Frozen 및 end-to-end head](results/pose_head_comparison.csv), [정지 bias](results/stationary_bias.csv), [Pose 수 학습 곡선](results/learning_curve.csv), [Phantom 및 subject 범위](results/subject_generalization.csv)
- [연속 추적](results/temporal_tracking.csv), [Reference policy](results/reference_policy_comparison.csv), [처리 시간과 메모리](results/runtime_memory.csv), [Matched OSEM+NCC](results/osem_ncc_matched.csv)
- [방향 loss와 cosine](results/figures/01_direction_loss_mechanism.png), [방향 혼동 행렬](results/figures/02_direction_confusion.png), [Fisher spectrum](results/figures/03_fisher_spectrum.png), [셀 예산과 정보](results/figures/04_retention_vs_cell_budget.png), [학습 대조](results/figures/05_direction_objectives.png)
- [Identity와 inverse](results/figures/06_geometry_consistency.png), [Drift와 회전](results/figures/07_drift_vs_rotation.png), [Pose 확대](results/figures/08_pose_scaling.png), [연속 궤적](results/figures/09_continuous_trajectories.png), [정확도와 전체 처리 시간](results/figures/10_accuracy_vs_runtime.png)

저장소 루트의 PowerShell에서 실행한다. `moco`는 CUDA projector, `brain`은 CUDA PyTorch를 사용한다. 이미 생성한 projected cache와 checkpoint는 재사용할 수 있다.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PROJECTION_MOCO_DEVICE = 'cuda'
$env:CUPY_CACHE_DIR = Join-Path (Get-Location) 'experiments/exp10_acquisition_motion_estimation/results/local_cache'
$env:MPLCONFIGDIR = $env:CUPY_CACHE_DIR
$p = 'experiments.direction_aware_geometric_motion_pilot'
conda run -n moco python -m "$p.pooling" screen
conda run -n moco python -m "$p.pooling" cache
conda run -n brain python -m "$p.learn" objectives
conda run -n brain python -m "$p.learn" heads
conda run -n brain python -m "$p.evaluate" core
conda run -n brain python -m "$p.learn" layouts
conda run -n brain python -m "$p.evaluate" layouts
conda run -n moco python -m "$p.simulate" extension
conda run -n brain python -m "$p.learn" expansion
conda run -n brain python -m "$p.evaluate" expansion
conda run -n moco python -m "$p.simulate" acquisitions
conda run -n moco python -m "$p.simulate" directions
conda run -n brain python -m "$p.evaluate" directions
conda run -n brain python -m "$p.tracking"
conda run -n moco python -m "$p.conventional"
conda run -n moco python -m "$p.figures"
conda run -n brain python -m "$p.audit"
```

학습용 기대 rate와 perturbation은 `results/training_cache/`에 저장했다. 독립 [deploy](deploy.py)는 `results/checkpoints/inference/`에 있는 checkpoint와 scanner lookup을 사용한다. 같은 획득의 sparse NPZ에 `indices`와 `counts`를 넣고 두 frame의 exposure를 초 단위로 전달한다.
