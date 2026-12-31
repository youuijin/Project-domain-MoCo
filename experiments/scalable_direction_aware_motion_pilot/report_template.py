"""Korean report template for the reproducible results summary."""

REPORT = """# Independent Pilot 4 · Scalable Direction-aware PET Motion Estimation

## 요약

BrainWeb 04의 300k 정적 pose holdout에서 동일한 800-step 예산으로 직접 head와 antisymmetric SE(3) head를 비교했습니다. P95 TRE는 각각 **{a3} mm**, **{a4} mm**였습니다. 4,267-step 통합 모델은 **{a4_long} mm**였습니다. {expansion} 각 지표는 세 training seed의 중앙값입니다. {pending}

Vision 600 native fully 3D non-TOF, 60초 acquisition, 기본 1초 frame, 정지 시 nominal 300,000 true events/s를 유지했습니다. 정적 평가에는 150k, 300k, 1.5M 및 불균등 exposure가 있습니다. 같은 pose와 Poisson draw schedule을 비교 모델에 적용했습니다. Training seed는 184111, 184113, 184117입니다. 정적 pose 비교 표의 TRE는 70 mm 표지점 6개의 RMS displacement error이고 연속 acquisition과 physical 비교의 TRE는 GM/WM ROI 기준입니다.

{deployment}

## A · 통합 head와 pose 확장

{pairs}

기존 shared encoder, 13,824개 coarse cells, 64차원 latent, 독립 Poisson draw, 균형화된 motion sampling, direction loss 가중치 0.15를 재사용했습니다. Head는 AB/BA 예측 차이의 절반을 정확한 SE(3) exponential map에 전달합니다. A0–A3는 보존된 Pilot 3 checkpoint입니다. A4–A6의 800-step 비교에서 pose bank를 중첩했습니다. 긴 예산은 512에서 4,267 step, 1,024와 2,048에서 8,533 step을 사용했습니다. 2,048 pose의 긴 예산은 pose당 step까지 일치하지 않습니다.

{resolutions}

세 해상도의 평가에서 네 native Poisson draw를 같은 LOR에서 집계합니다. 해상도 표의 Torch peak는 평가 루프 allocator 값이며 batch-1 처리 시간과 memory는 runtime CSV에 있습니다. Empirical information은 개발 anchor의 독립 Poisson latent covariance와 국소 차분에서 계산합니다.

## B · 해부학 다양성과 activity 변화

공개 BrainWeb 원본 05·06·18·20을 받아 04와 같은 tissue-to-activity mapping, RAS 격자 및 scanner에 적용했습니다. 04 pose holdout은 기존 분할을 보존했습니다. 다중 subject 학습은 04+05, cross-subject 검증은 06, unseen 시험은 18·20입니다. B0/B1은 04의 512/2,048 poses, B2/B3는 두 subject에 256/1,024 poses씩 할당했습니다. Direction regularizer의 개발 perturbation은 04에서 고정했습니다. Modified Shepp–Logan은 별도 phantom stress test입니다. [BrainWeb 20 anatomical models](https://brainweb.bic.mni.mcgill.ca/anatomic_normal_20.html)

{subjects}

Activity stress test는 WM 및 skin contrast와 국소 GM uptake를 변경합니다. 04는 activity 변화, 18은 anatomy와 activity 변화를 함께 평가하는 조건입니다. CSV에는 subject별 정적 pose 성능, 작은 회전 및 pure rotation 지표를 기록합니다. 이 실험의 holdout은 합성 anatomical model 두 개입니다.

{activity}

## C · 관측 reference 기반 sparse refinement

First 1 s, first 5 s 및 causal stable reference를 관측 sparse LOR에서 한 번 재구성합니다. Stable 정책은 첫 12초에 관측 latent 차이가 동결 threshold 안에 들어오는 연속 4개 frame을 찾습니다. Stable 구간이 검출되지 않으면 첫 1초 reference로 돌아갑니다. 참 motion은 평가 point와 reference contamination을 정하는 데 사용합니다.

Poisson objective는 sparse occupied bins의 로그 항과 geometry-only sensitivity로 적분한 전체 예측 count를 사용합니다. 관측 합계와 exposure가 rate scale을 정하며 수치 안정화를 위한 고정 floor를 둡니다. C1–C3은 같은 analytic-gradient solve에서 수락된 1–3번째 update와 그때까지 소비한 objective calls를 기록합니다. C4는 검증 latent 거리 상위 사분위 threshold를 넘는 frame에 최대 3개 update를 적용합니다. Exact sparse 비교는 identity에서 최대 35 objective calls를 허용합니다.

{physical}

이 표는 같은 Complex의 첫 1초 reference 기준입니다. {timing} Reference reconstruction, sparse loading 및 scanner initialization 비용은 CSV에서 확인할 수 있습니다. 배포용 경로는 scanner lookup, 동결 모델, 관측 sparse LOR 및 그 관측에서 파생한 reference를 사용합니다.

{references}

## D · 작은 회전과 count

아래 값은 BrainWeb 04에서 경험적 5% FPR threshold에 대응하는 pure rotation sensitivity입니다. 1% FPR, 실제 경험적 FPR, 부호 정확도, 크기 편향, 진폭 억제율과 translation 대조군은 CSV에서 확인할 수 있습니다. 각 stratum에서 stationary 표본을 재사용하므로 FPR은 계단형으로 측정됩니다.

{small}

동일한 800-step 예산에서 ≤0.5 mm rotation pair를 oversampling한 모델, 0.25 mm와 1 mm 단일 perturbation을 각각 사용한 모델, 세 perturbation 크기를 oversampling과 함께 사용한 모델을 평가합니다. 보조 CSV에는 perturbation 크기별 weakest-direction empirical information과 stationary latent noise가 있습니다. Causal aggregation은 최대 5개의 이미 관측된 frame을 latent 안정성으로 선택합니다. 이전 pose의 count 혼입과 검출 지연을 함께 기록합니다.

{aggregation}

이 표의 6초 이내 탐지율은 여러 frame을 관찰하는 지표입니다. 위의 단일 frame 경험적 5% FPR 민감도와 평가 단위가 다릅니다.

## E · 연속 추적과 OSEM+NCC

{tracks}

표의 값은 첫 1초 관측 reference에서의 고정 reference GM/WM ROI P95 TRE이고 단위는 mm입니다. Adjacent pair와 그 누적 경로, first 5 s, 관측 기반 stable reference 및 keyframe을 각각 평가합니다. Raw sparse LOR이 있는 04 acquisition의 NCC 비교는 같은 GPU와 같은 reference·moving frame을 사용합니다. Unseen 18·20의 네 trajectory에 대해 각 두 seed의 grouped Poisson observations를 생성하는 프로토콜을 사용했습니다. Unseen subject의 비교 범위는 grouped observation에서 실행할 수 있는 모델입니다.

{subject_tracks}

기보존 04 Stationary와 Complex에는 독립 Poisson realization 두 개가 있습니다. 기존 random+scatter Complex는 true-only 관측과 true events를 공유하는 controlled background 조건입니다. 여기에 독립 true realization 두 개와 각각 독립적으로 생성한 background를 추가했습니다. Nominal prompt fraction은 random 10%, scatter 20%입니다. 연구 목표는 median ≤0.5 mm, P95 ≤1.5 mm, TRE ≤1 mm 비율 ≥95%, batch-1 ≤10 ms입니다. [Background seed 기록](results/background_replication.json)

{gates}

## 실행 및 의존성 감사

GPU 0의 16 GB 환경에서 brain은 PyTorch 학습과 추론, moco는 CuPy/parallelproj 투영과 재구성에 사용했습니다. 512 통합 모델의 sparse batch-1 처리 시간 중앙값은 **{batch} ms**입니다. Timing은 sparse observation 로딩, geometry lookup, grouping, transfer, encoder, pose head 및 SE(3) 변환을 구분합니다. 원본 입력은 저장된 native sparse LOR이므로 raw list-mode decoding 비용은 측정 범위 밖입니다. 모델과 scanner lookup 저장량은 package inventory에 기록했습니다.

- 구성 및 실행 기록 [config.json](config.json), [progress.json](results/progress.json)
- 재사용 checkpoint와 preprocessing 경로 [artifact inventory](results/artifact_inventory.json)
- Track 및 inference [temporal tracking](results/temporal_tracking.csv), [runtime and memory](results/runtime_memory.csv), [dependency audit](results/inference_dependency_audit.json), [SE(3) check](results/se3_consistency_audit.json)
- 정량 비교 [integrated models](results/integrated_model_comparison.csv), [pose scaling](results/pose_scaling.csv), [subject generalization](results/subject_generalization.csv), [activity generalization](results/activity_generalization.csv)
- 해상도 및 작은 회전 [input resolution](results/input_resolution_comparison.csv), [small rotation](results/small_rotation_sensitivity.csv)
- 동일 acquisition의 기준법 비교 [matched OSEM+NCC](results/matched_osem_comparison.csv), [refinement budgets](results/refinement_budget.csv)

재실행할 때 모듈 접두어는 experiments.scalable_direction_aware_motion_pilot입니다. PowerShell에서 CUDA_VISIBLE_DEVICES를 0으로, PROJECTION_MOCO_DEVICE를 cuda로 설정합니다. moco에서 project subjects, extended, activity, resolution, resolution_test, small, subject_acq를 단계별로 실행합니다. brain에서 integrate와 learn의 subjects, expanded, resolution, small을 실행합니다. 정량 평가는 brain의 evaluate all, resolution_eval, small_motion, continuous final 순서이며, moco에서 refine을 실행한 뒤 summarize로 표와 그림을 갱신합니다. 이러한 단계는 기존 Pilot 1–3의 scanner geometry, expected-rate cache, 체크포인트와 native sparse acquisition을 재사용합니다.

## 판정

판정은 관측된 pilot의 기술 비교입니다. 작은 회전 민감도 2%p와 refinement P95 TRE 0.05 mm를 요약용 효과 크기로 사용했습니다. Seed 세 개를 이용한 통계적 유의성 판정은 수행하지 않았습니다.

{decisions}

## 그림

{images}
"""
