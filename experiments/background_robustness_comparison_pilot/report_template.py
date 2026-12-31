"""Korean Pilot 5 report template."""

REPORT = """# Independent Pilot 5 · Background Robustness and Comparative Benchmark

## 요약

Pilot 4의 확장 통합 모델로 BrainWeb 04 Complex의 P95 TRE를 재현했습니다. True-only는 **{clean} mm**, 10% random과 20% scatter를 추가한 관측은 **{baseline} mm**였습니다. Variable background로 fine-tuning한 B4의 P95는 각각 **{tuned_clean} mm**, **{tuned} mm**였습니다. 탐색용 true-only replay arm은 각각 **{replay_clean} mm**, **{replay} mm**였습니다. {status}

## Background 학습과 robustness

2,048 pose, coarse 13,824 cells, latent 64, 기존 antisymmetric SE(3) head와 direction objective를 유지했습니다. Training seed는 184111, 184113, 184117입니다. Fine-tuning은 같은 seed의 Pilot 4 A6 checkpoint에서 800 step입니다. Scratch는 같은 800-step budget에서 무작위 초기화를 사용했으므로 8,533-step B0와 학습 노출이 다릅니다. B0_original은 Pilot 4 A6의 세 seed이며 B0는 Pilot 4에서 선택한 단일 checkpoint, B0_tuned는 true-only 추가 학습 대조군입니다. B1/B2/B3는 random/scatter/combined 고정 train fraction입니다. B4는 4×4 fraction grid에서 샘플링합니다. B5는 perturbation replicate마다 fraction까지 독립적으로 뽑습니다. B1–B4의 perturbation은 같은 조건에서 독립 Poisson realization을 사용합니다. B4_no_direction과 B4_direct는 B4_scratch에서 각각 direction loss 또는 head를 바꾼 대조군입니다. B4_replay는 최초 Complex 결과를 본 뒤 추가한 탐색 arm입니다. 학습 draw의 절반을 별도로 true-only로 전환하고 나머지에는 B4 grid를 사용했습니다.

{train_table}

표는 동일 04 Complex의 P95 TRE(mm)입니다. Arm별 숫자는 사용 가능한 training seed 중앙값입니다. 학습·평가 데이터에는 Exp. 10/Pilot 4와 동일한 accepted-LOR random 및 stationary event의 radial blur scatter 모델을 사용했습니다. Exp. 14는 같은 source template을 occupied-LOR-rate likelihood에 이용합니다. 이 실험의 시뮬레이션은 10%+20% fraction을 유지했고, 추론에는 prompt-only 입력을 사용했습니다. 측정 배경 추정치가 있는 scanner 자료는 제공되지 않아 correction 및 추가 입력 채널의 비교는 수행 범위 밖입니다.

### Background stress와 Poisson 반복

{stress_table}

Stress 표는 P95 TRE(mm)입니다. unseen fraction은 15% random/25% scatter입니다. mismatch는 별도 stationary 구간의 template과 radial blur σ 8 bins를 사용합니다. fixedprompt는 총 nominal 300k prompts/s를 유지해 true events를 thinning합니다. 나머지는 nominal 300k true/s이며 150k·75k arms에서 true rate를 줄였습니다. 이 표는 grouped 평가입니다. 재구성 기반 native benchmark는 별도입니다.

{replication_table}

{rotation_table}

작은 회전 평가에서 pure rotation 중 ≤0.5 mm-equivalent stratum의 경험적 5% FPR 민감도를 제시했습니다. CSV에는 0.25/0.5 mm strata, 1% FPR 민감도 및 pure translation 대조군도 기록합니다.

## 동일 native acquisition의 방법별 비교

{method_table}

표는 BrainWeb 04 Complex의 10% random + 20% scatter 관측입니다. Fixed-frame 행은 모두 첫 1초 관측을 reference로 사용했습니다. Park adaptive 행은 MAC가 선택한 첫 구간을 reference로 사용합니다. TRE는 각 방법의 실제 관측 reference에 상대적인 GM/WM displacement error로, 같은 1–59초 좌표에서 계산했습니다. Adaptive 구간 내에서는 해당 pose를 각 1초 index에 펼쳤습니다. 발행 논문의 임상 수치는 이 표에 포함되지 않습니다.

Park matched는 기존 projected MI를 각 1초 moving frame에 적용한 결과입니다. Park adaptive는 관측 COD로 구간을 검출한 뒤 해당 구간을 MLEM으로 재구성하고 기존 Summing Tree로 등록했습니다. 두 공식 DL-HMC 행은 저자가 배포한 checkpoint를 고정하고 Vision 600 PCI front-end를 적용한 zero-shot 결과입니다. 임상 scanner와 tracer 조건이 달라 이번 수치로 저자 방법의 일반적 우위를 판정할 수 없습니다. 세부 단계와 기존 실행 설정은 [구현 감사](baseline_implementation_audit.md)에 있습니다.

아래 표는 04 archived native의 trajectory별 P95 TRE(mm)입니다. 다음 표는 같은 prompt 관측별 B4의 우세 횟수입니다. Park adaptive에는 해당 방법이 관측으로 선택한 reference를 사용한 경우가 포함됩니다.

{by_motion}

{comparisons_table}

### 공개 가중치의 PCI 스케일 민감도

{pci_scale}

기본 물리 PCI의 intensity가 Vision과 HRRT 사이에서 달라질 수 있습니다. 04 Complex에서 기본 DL-HMC++의 pose는 frame 간 사실상 일정했습니다. 탐색 비교는 같은 획득의 첫 1초 PCI 99-percentile 하나로 reference와 모든 moving PCI를 같은 비율로 나눕니다. 이 값은 추정 pose나 정답에 맞춰 학습하지 않습니다. Pose 변동은 frame 간 rigid matrix 성분 표준편차 중 최댓값입니다. Official 모델의 메인 벤치마크와 입력 스케일 탐색 두 경로를 CSV에서 구별합니다.

### Unseen BrainWeb 18·20

{subjects_table}

표는 네 trajectory별 두 native true realization 중 Complex random+scatter의 P95 TRE(mm) 중앙값입니다. 전통적·공식 PCI 기준법의 unseen 평가 범위는 Stationary와 Complex입니다. Neural CSV에는 다른 unseen trajectory도 있습니다. Native event가 없는 grouped-only 반복은 이 표에 포함되지 않습니다.

## 비용과 의존성

GPU 0에서 moco(CuPy/parallelproj)와 brain(PyTorch)을 사용했습니다. Runtime CSV는 공통 native sparse 파일 로딩, method-specific preprocessing, motion detection, interval aggregation, reference 및 moving reconstruction, registration, PCI backprojection, network inference와 scanner/model setup 비용을 기록합니다. 저장된 sparse bins에서 시작했으므로 raw list-mode decoding은 측정 범위 밖입니다. Adaptive segmentation은 acquisition 관측이 완료된 뒤의 offline 처리입니다. 처리 시간은 관측 대기 시간을 제외합니다.

{prep_table}

동결 모델의 workspace 접근을 감사했습니다. 접근 범위는 acquisition prompt와 scanner lookup, frozen checkpoint입니다. 기존 Park 경로는 동일 관측으로 만든 segment reconstruction만 읽습니다. Paired CT alignment와 최종 motion-corrected image reconstruction은 평가 범위 밖입니다.

재실행 시 모듈 접두어는 experiments.background_robustness_comparison_pilot입니다. PowerShell에서 CUDA_VISIBLE_DEVICES를 0, PROJECTION_MOCO_DEVICE를 cuda로 설정합니다. moco의 prepare 단계는 profiles, archived, unseen, enrich 순서입니다. brain의 learn은 기본 800 step을 사용합니다. 기준법은 moco에서 benchmark와 pci, brain에서 official을 실행합니다. brain에서 evaluate temporal, direction, conventional을 실행한 뒤 report를 실행하면 CSV와 그림을 갱신합니다. DL-HMC와 DL-HMC++의 원본 clone과 설치한 MONAI는 results/external에 있습니다. 학습 optimizer와 loss metadata는 results/checkpoints에, 동결 forward 가중치는 그 아래 inference 폴더에 있습니다.

## 판단

- **학습과 true-only 보존.** B4는 archived Complex의 combined P95를 {baseline}에서 {tuned} mm로 줄였고 true-only P95는 {clean}에서 {tuned_clean} mm로 증가했습니다. 탐색용 replay가 true-only 오차 증가를 줄였지만 {replay_clean} mm가 남았습니다.
- **Prompt-only 적용 범위.** 관측 prompt만으로 학습한 모델은 unseen fraction과 75k stress에서도 개선됐습니다. Scatter template과 폭을 바꾼 mismatch에서는 B0/B4 P95가 {mismatch_base}/{mismatch_b4} mm였습니다. Combined의 작은 회전 5% FPR 민감도는 B0/B4 각각 {rotation_b0}/{rotation_b4}로, 낮은 전체 TRE가 더 높은 작은 회전 민감도를 보장하지 않았습니다.
- **Park 구현과 비교.** 저장소 구현은 MAC에서 Summing Tree까지의 구조를 재사용했습니다. 비교한 Complex combined에서 replay DL은 {replay_time}초, Park projected MI는 {park_time}초로 측정했습니다. 04 native 전체의 trajectory별 정확도 우세 범위와 임상 구현과의 차이는 위 표와 감사 문서를 참조합니다.
- **공식 DL-HMC 전이.** 두 공식 가중치의 추론을 실행했지만 Vision 600 PCI에서 frame 간 응답이 약했습니다. Reference 99-percentile 정규화도 이 조건의 P95를 회복시키지 못했습니다. 이 수치는 이 adapter의 frozen transfer 결과이며 Vision 재학습이나 원래 HRRT·mCT 파이프라인의 성능과 직접 비교할 수 없습니다.
- **확장 판단.** 현재 결과는 background-aware relative pose를 후속 재구성 실험에 전달할 근거가 됩니다. CT-referenced 보정에서는 scanner-to-CT 좌표계와 pose-dependent attenuation mismatch를 별도로 검증해야 합니다.

## 기록 및 그림

- [진행 기록](results/progress.json), [학습 비교](results/background_training_comparison.csv), [background generalization](results/background_generalization.csv), [direction sensitivity](results/direction_sensitivity.csv)
- [Park matched](results/park_matched_comparison.csv), [Park adaptive](results/park_original_pipeline.csv), [DL-HMC 비교](results/dl_hmc_comparison.csv), [동일 native 비교](results/matched_all_methods.csv)
- [Trajectory](results/temporal_evaluation.csv), [Runtime과 memory](results/runtime_memory.csv), [추론 감사](results/inference_dependency_audit.json)

{figures}
"""
