"""Korean experiment report and released-prototype statement."""

REPORT = """# Independent Pilot 6 · Failure Analysis and Prototype Finalization

## 결과 요약

BrainWeb 04에서 기존 2,048-pose 모델의 감독 학습 pair는 GM/WM RMS 변위 **{trainedge} mm**까지였습니다. 첫 관측 reference에 대한 Sudden, Gradual, Complex의 최대 상대 변위는 각각 **{s_peak}**, **{g_peak}**, **{x_peak} mm**였습니다. 2,048은 절대 학습 pose 수입니다. 실제 감독 대상은 그 pose에서 샘플링된 상대 변환입니다.

독립 평가 전에 고정한 후보는 **{label}**입니다. 독립 combined 조건에서 acquisition별 P95의 중앙값은 Sudden **{s_gain} mm**, Gradual **{g_gain} mm**, Complex **{x_gain} mm**였습니다. {pending}

## A · Frame별 실패

아래 표는 B4_replay의 대표 checkpoint(seed 184113)입니다. Pilot 5의 세 training seed 중앙값과 구분합니다. Held >5 mm는 frame 간 실제 움직임이 거의 없지만 첫 관측에서 5 mm 이상 떨어진 frame입니다. 혼입은 0.1초 물리 pose를 원래 1초 midpoint와 비교한 GM/WM RMS입니다. Transition 판정에 평가용 GT를 쓰며 practical reference selection에는 공급하지 않습니다.

{phases}

Sudden은 움직임 종료 후에도 오차가 남는지를 먼저 확인했습니다. Gradual에서는 각 1초 내 물리 움직임이 작더라도 초기 reference까지 누적된 상대 변위가 큽니다. [Worst frames](results/worst_frame_analysis.csv)는 trajectory와 checkpoint별 상위 8개 frame, 실패 축과 크기 편향, 동일 true-only frame, 순간 midpoint 진단을 연결합니다. Relative rotation은 rotation vector이며 rotation error는 geodesic입니다.

{plateau}

{seed_check}

이 표는 세 학습 seed에 걸친 sequence P95의 중앙값입니다. Held >5 mm에서도 오차가 지속되는 현상은 대표 seed에 한정되지 않았습니다.

Archived Sudden과 Gradual의 마지막 자세는 둘 다 z 이동 13 mm와 x 회전 6°를 포함합니다. 대표 B4_replay는 두 경우 모두 마지막 z 이동을 약 12 mm로 추정했습니다. 마지막 frame에는 실질적인 frame 내 변위가 거의 없었습니다. 같은 끝 자세에서 지속된 오차를 transition 자체의 관측 혼합으로 설명하기 어렵습니다.

## B · 학습 범위와 capture

실제 8,533-step pair sampler를 대표 seed로 재현해 양방향, stationary pair, 추가 local challenges와 각 draw 빈도를 기록했습니다. Nearest-neighbor는 mm translation과 70 mm 6-point ROI의 회전 스케일을 적용한 rotvec 좌표에서 구했습니다. 범위 비교와 TRE는 GM/WM moment를 사용했습니다.

{capture}

Capture에서는 nonidentity reference 두 개와 family별 여섯 signed direction을 시험했습니다. Est.는 case별 추정 진폭 중앙값을 방향·reference에 걸쳐 요약한 값입니다. P95 열은 case별 P95의 중앙값입니다. Operational capture 기준은 방향별 P95의 중앙값 ≤1.5 mm 및 signed accuracy 중앙값 ≥0.9입니다. 표의 값은 이 기준을 만족한 가장 큰 시험점입니다. 300k와 1.5M은 같은 1초 exposure의 true expected count를 맞춘 비교입니다.

{capture_criterion}

고-count에서도 큰 motion의 크기 또는 성분 오차가 유지되는지를 이용해 noise-only 설명을 점검합니다. 범위 확장 후보에서는 04의 새 무작위 nonidentity anchors와 5–18 mm 변위 pair를 기존 training bank에 넣었습니다. Evaluation trajectory의 pose는 포함하지 않았습니다. B4_replay에서 800 additional steps를 학습한 matched control과 비교했습니다. Encoder, 13,824-cell pooling, 64 latent, direction objective, antisymmetric SE(3) head와 prompt replay 규칙은 동일합니다.

## C · Within-frame contamination

{mixing}

C0의 archived 결과와 동일 모형에서 독립적으로 다시 샘플한 1초 integrated 관측을 저장했습니다. C1은 같은 midpoint에서 정지한 diagnostic oracle입니다. C2는 midpoint를 중심으로 적분한 0.5초입니다. Matched expected count에서는 노출 표기를 1초로 통일하고, realistic exposure에서는 0.5초 관측의 기대 count와 exposure를 절반으로 줄였습니다. 모든 경우 reference는 동일 archived acquisition의 첫 관측입니다. 0.2초 추가 비교는 이번 범위에 포함하지 않았습니다.

{mixing_phases}

위 표는 expected count를 맞춘 true-only에서 transition과 기준 자세에서 5 mm 이상 떨어진 held frame을 분리한 값입니다.

전체 Sudden과 Gradual에서 C1은 C0보다 P95가 각각 0.024 mm와 0.009 mm 높았습니다. 특정 transition에는 물리적 혼합이 있었지만, 이 데이터에서 혼합을 제거해도 큰 오차가 남았습니다. C2는 기대 count를 절반으로 줄인 조건에서 두 trajectory 모두 P95가 올라갔습니다.

## D · 관측 reference와 좌표계

{references}

P95는 모든 정책에서 공통으로 비교 가능한 12–59초 결과입니다. R0 first1, R1 first5와 R2 causal stable은 모두 관측에서 구하며 R1과 R2의 pose는 추정한 bridge로 first1 좌표계에 놓았습니다. R2는 관측 latent 거리의 검증 기준을 넘지 않는 연속 구간을 찾습니다. R3는 인접 frame을 합성합니다. R4는 첫 anchor를 유지하는 최대 3개의 keyframe, R5는 같은 bank에 fixed/local consistency를 적용합니다. R4/R5에서 count와 이전 추정 변위로 교체를 결정합니다. Reference-distance 산점도는 **같은 45–59초 moving frame**을 0·10·20·30·40초의 관측 reference에서 직접 비교한 진단입니다. 이 진단과 운용용 causal policy를 구분했습니다.

아래 표의 각 TRE는 지정된 local reference를 기준으로 측정한 진단값입니다. 실제 first1 좌표계에 놓을 때는 이 reference 자체의 pose를 관측에서 추정해야 합니다.

{paired_reference}

First5의 추가 count로 큰 변위 오차가 해소되지 않았습니다. 가까운 관측 reference가 local pose에 도움이 되는 경우에도, first1으로 연결하는 추정 변환의 오차가 남습니다. R3와 R4의 일부 Complex 오차 증가가 이 제약을 보여줍니다.

## E·F · 최소 대응과 background

{rules}

개선폭은 Sudden/Gradual의 true/combined P95 차이를 관측 조건별로 계산해 평균한 값입니다. Complex·Stationary 손실은 true/combined 중 가장 큰 악화입니다. 허용 기준은 configuration에 있으며 independent 결과를 열기 전에 후보와 함께 동결했습니다. 시간 필터는 held-pose의 지속 편향을 해결할 경로로 보지 않아 이 단계에서 검증하지 않았습니다. 단일 가장 유망한 keyframe 정책만 최종 후보 자격을 평가했습니다.

Random은 유효 native LOR에 균일하게 발생하며 scatter는 stationary template을 radial 방향으로 blur하는 근사입니다. Development에는 Pilot 5의 template/blur mismatch가 포함됩니다. 같은 frame의 true-only와 combined 결과, 그리고 같은 anchor의 pure rotation latent distance와 signed direction을 비교했습니다. Within-frame oracle과 시뮬레이터의 실제 background 성분은 배포용 모델의 입력이 아닙니다.

{background}

표는 04 Complex 대표 checkpoint의 P95 TRE(mm)입니다. [Background interaction](results/background_interaction.csv)에 signed rotation axis와 latent distance를 따로 기록했습니다.

Background 학습이 true-only 실패를 없애지는 않았습니다. 대표 seed에서 B4는 true-only Sudden의 P95를 B0의 2.355 mm에서 2.787 mm로, Gradual은 1.732 mm에서 2.204 mm로 높였습니다. 같은 원래 pose 범위에서 noise 분포만 바꾸는 방법으로는 큰 상대변환을 충분히 보완하지 못했습니다.

## 독립 확인과 matched benchmark

{confirmation}

독립 true/combined 평가는 04와 unseen 18·20, 각각 4개 trajectory와 2개 Poisson seed입니다. Nonstationary trajectory는 기존 것과 다른 변위 성분·방향과 사건 시각으로 만들었습니다. 정지 조건은 새 독립 Poisson 관측입니다. 같은 true realization을 공유하는 paired true/combined 비교에서 combined에는 독립 random·scatter를 더했습니다. 결과는 seed별 acquisition P95를 낸 다음 subject 집합별 중앙값을 취합니다.

{runtime}

표는 combined 경로의 acquisition별 중앙값입니다. OSEM+NCC 및 Park projected MI는 first1, Park MAC+Tree는 자신이 관측으로 고른 adaptive reference를 사용합니다. Native Park 원 경로와 별개로, 첫 segment 영상 및 첫 1초 영상의 projected MI를 연결한 **observed bridge** 진단을 저장했습니다. 이는 GT alignment를 사용하지 않습니다. Neural pipeline은 저장된 sparse prompt에서 시작하고, reconstructed method 역시 같은 저장 관측에서 시작합니다. List-mode decoding, 관측 대기와 cold setup 비용은 warm 시간 표에 포함하지 않았습니다. Cold setup·per-frame latency·memory는 runtime CSV에 구분했습니다.

Neural memory는 Torch peak allocation이고 baseline memory는 주기적으로 샘플한 전체 CUDA 장치 사용량입니다. 두 열은 측정 경계가 다릅니다.

{baseline_by_scene}

이 표는 동일 trajectory·background에서 04·18·20과 두 seed에 걸친 sequence P95의 중앙값(mm)입니다. Adaptive native anchor 열은 Park 자체 기준 자세의 결과이며, observed bridge 열은 첫 1초 관측 좌표로 연결한 결과입니다.

Combined 조건의 전체 처리 시간 중앙값은 선택 prototype {selected_complete}초, OSEM+NCC {ncc_complete}초였습니다. 같은 기준의 Sudden P95는 각각 {selected_sudden} mm와 {ncc_sudden} mm였습니다. 따라서 속도 차이가 모든 움직임에서의 정확도 우위를 의미하지는 않습니다.

## 판정

- Sudden과 Gradual에서 가장 먼저 의심할 요인은 학습 상대 변환 범위의 부족입니다. 높은 expected count의 capture test, 큰 변위의 held frame, 동일 moving frame의 reference 진단으로 count·혼입·거리 효과를 구분했습니다.
- Background-aware 학습은 combined 조건을 개선할 수 있지만 true-only의 모든 축과 크기에서 개선을 보장하지 않습니다. 조건별 비교는 frame CSV와 capture CSV에 남겼습니다.
- 독립 combined에서 원 B4_replay 대비 선택 후보의 P95 개선은 Sudden **{delta_s} mm**, Gradual **{delta_g} mm**, Complex **{delta_x} mm**였습니다. 음수는 선택 후보의 오차가 더 큰 경우입니다.
- 최종 architecture, training protocol, reference policy와 배포 입력은 [Prototype decision](prototype_decision.md)에 있습니다. Clinical generalization, attenuation-aware correction 및 CT-referenced correction은 아직 검증하지 않았습니다. DL-HMC/HMC++ 재학습은 별도 범위입니다.

## 산출물

재실행할 때 모듈 접두어는 experiments.prototype_failure_analysis_pilot입니다. CUDA_VISIBLE_DEVICES를 0, PROJECTION_MOCO_DEVICE를 cuda로 설정합니다. moco의 simulate에서 capture, mixing, fresh를 준비합니다. brain의 diagnose에서 localize, coverage, references, capture, mixing을 평가합니다. 범위 부족이 확인되면 moco에서 simulate extension, brain에서 mitigation을 차례로 실행합니다. brain에서 select가 후보를 고정한 뒤 confirm run을 실행합니다. 기준법은 moco의 baselines, 채점은 brain의 confirm baseline_scores, 보고서는 moco의 report로 갱신합니다.

- [Frame 오차](results/frame_level_errors.csv), [Worst frames](results/worst_frame_analysis.csv), [학습 범위](results/training_motion_coverage.csv), [Capture range](results/capture_range.csv)
- [혼입 진단](results/within_frame_motion.csv), [Reference 진단](results/reference_dependence.csv), [후보 선택](results/selected_mitigation.csv)
- [Independent confirmation](results/independent_confirmation.csv), [Matched baselines](results/matched_baselines.csv), [Runtime and memory](results/runtime_memory.csv)
- [설정](config.json), [사전 동결](results/locked_prototype.json), [추론 파일 접근 감사](results/inference_dependency_audit.json), [동결 배포 패키지](results/checkpoints/final), [CPU 독립 실행 수치 검증](results/deployment_check.json)

{figure_links}
"""


DECISION = """# Recommended prototype

**선정 {label}.** 독립 평가 관측을 열기 전에 checkpoint **{source_checkpoint}**, policy, 허용 저하와 개선 기준을 고정했습니다.

{rules}

## 구현과 운용

13,824-cell physical sum pooling, shared 64-dimensional direction-aware encoder와 antisymmetric SE(3) exponential head를 사용합니다. 초기 checkpoint는 2,048-pose independent-Poisson 학습에서 시작한 Pilot 5 구성입니다. Range-adjusted arm은 새 training anchors·큰 상대 변환을 추가한 800 steps이며 기존 sampling matched-step control을 같은 예산으로 실행했습니다. 선택·보류 결과는 위 표와 [후보 기록](results/selected_mitigation.csv)에 있습니다.

배포 정책은 **{policy}**입니다. 저장된 1초 sparse prompt frame과 scanner lookup을 사용해 latent를 인코딩하고 관측 reference와 상대 pose를 계산합니다. 배포 입력은 관측 prompt이며 patient-specific fitting과 중간 영상 처리가 없는 경로입니다. [배포 entry point](deploy.py)와 [freeze package](results/checkpoints/final)를 재사용할 수 있습니다.

배포 입력 NPZ에는 정렬된 native LOR의 indices, 정수 counts, frame 경계를 가리키는 offsets가 들어갑니다. 출력 relative_transform의 각 행렬은 첫 관측 reference에서 해당 moving frame으로의 변환입니다. Brain 환경에서 deploy 모듈에 package, observation, output 경로를 넘기는 방식으로 독립 실행합니다.

Independent acquisition에서의 batch-1 latency 중앙값은 **{frame_ms} ms**, acquisition별 P95의 중앙값은 **{frame_p95_ms} ms**였습니다. 10 ms 목표와 비교하는 값은 sparse frame 처리 시간입니다. 저장 관측의 공통 loading과 모델 cold start는 별도로 기록했습니다. Stationary의 인접 출력 jitter 중앙값은 원래 replay **{jitter_base} mm**, 선택 후보 **{jitter_selected} mm**였습니다. Independent combined 오차는 Sudden **{s_gain} mm**, Gradual **{g_gain} mm**, Complex **{x_gain} mm**입니다. 원래 replay 대비 개선값은 각각 **{delta_s}**, **{delta_g}**, **{delta_x} mm**입니다.

검증 범위는 Vision 600 non-TOF, BrainWeb 04·18·20, 1초 frame, 300k true/s 부근과 제어된 10% random/20% scatter입니다. Clinical generalization, attenuation-aware correction 및 CT-referenced correction은 아직 검증하지 않았습니다.
"""
