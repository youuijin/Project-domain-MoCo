# V-01 · Baseline 구현 감사

## DL-HMC 및 DL-HMC++

| 항목 | DL-HMC | DL-HMC++ | Vision 600 적용 |
|---|---|---|---|
| 공식 네트워크 | PETRegNet, MONAI DenseNet과 시간차 기반 feature-wise transformation | Cross-attention, self-gating 및 6-DOF regression | 공식 notebook의 inference class와 layer를 로드하고 Lightning trainer는 이 실험의 loop로 교체 |
| 논문 및 checkpoint | MICCAI HRRT, 공식 분할 ZIP | 공개 HRRT FDG Best_FDG | 공식 state dict strict load. Scratch는 같은 constructor로 초기화 |
| 입력 | Reference PCI, moving PCI, 시간차 | Reference PCI, moving PCI | 같은 native 관측 bin을 동일 순서로 공급. V-01 acquisition에서 DL-HMC 시간차는 frame index 차이와 동일한 초 단위 |
| PCI | Sensitivity-normalized prompt backprojection | Sensitivity-normalized prompt backprojection | Vision 600 관측 LOR의 sparse adjoint와 geometry-only sensitivity. 32×32×32 물리 FOV 체적 평균 |
| Voxel / FOV | HRRT native 256×256×207, 1.22×1.22×1.23 mm | 공개 HRRT FDG 경로 | HRRT 중심 FOV 312.32×312.32×254.61 mm를 Vision grid에서 다시 샘플링 |
| PCI 스케일 | 공개 임상 입력과 checkpoint | 공개 임상 입력과 checkpoint | Zero-shot은 Pilot 5의 물리 PCI 스케일. Scratch와 fine-tuning은 train view 99% 분위수의 중앙값을 공통 분모로 사용 |
| Output | Moving→reference 3 mm 성분과 XYZ Euler 3 degree 성분 | 동일 convention | Native pose label은 ref @ inv(moving). Scoring 시 model output을 역변환하여 reference→moving으로 평가 |
| Loss | 6개 출력의 MSE | 6개 출력의 MSE | Weight 없는 평균 MSE. 16 GB GPU 기준 batch 8, Adam 5e-4, architecture별 공식 StepLR 간격과 감쇠율, 학습 및 추론 BF16 autocast |

DL-HMC는 `a2bd7f37ad16f96f2169d983788a36d7275f4863`, DL-HMC++는 `43cda0f18e431ab7a8085ccaba48605185c51ecb`를 사용합니다. 고정 intensity scale은 count 차이를 PCI에 유지합니다. Simulation에서 임상 tracer decay나 시간 의존성을 모델링하지 않았으며 학습용 DL-HMC 시간차는 1–59초에서 표본화합니다. 이 설정의 정확도는 Vision 600의 BrainWeb 조건을 나타냅니다. [DL-HMC 공식 코드](https://github.com/OnofreyLab/dl-hmc_miccai2022), [DL-HMC 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC10725740/), [DL-HMC++ 공식 코드](https://github.com/maxxxxxxcai/DL-HMC-TMI), [DL-HMC++ 논문](https://arxiv.org/html/2510.12758v1)

## Training 기록 및 데이터 대응

동결 모델은 Pilot 4의 A6_scaled, Pilot 5의 B4_replay, Pilot 6의 extended_range_184113 순서로 학습했습니다. 원래 2,048 pose와 추가 5–18 mm 384 pair, translation/rotation/combined 작은 크기와 큰 크기의 균형, nonidentity anchor, 정지 독립 view 및 local supervised pair를 사용합니다. 원래 모델의 grouped expected rate는 학습 중 Poisson resampling합니다. V-01은 pose마다 저장한 5개의 native Poisson 관측에서 고정 300k true-only 2개, 300k combined 2개, rate와 background가 다를 수 있는 1개를 뽑습니다. Grouped 13,824와 PCI 32³는 같은 native draw에서 생성합니다. 따라서 underlying pose/pair는 공유하며 샘플링 신선도와 노출 분포에는 차이가 있습니다. 동결 모델은 다시 학습하지 않습니다.

## Conventional 방법

| 방법 | 구현 및 관측 의존성 |
|---|---|
| C1 OSEM+NCC | 관측된 첫 1초와 각 moving frame의 OSEM 영상, 6-DOF NCC registration |
| C2 Park fixed projected MI | 관측된 첫 1초 및 moving frame의 4 mm 비감쇠 보정 MLEM과 axial·sagittal summed MI |
| C3 MAC + Summing Tree | 1초 count-weighted LOR-midpoint COD, 시간 bilateral smoothing, 인접 Ward-style 병합, segment MLEM, fan-in 3 tree와 adaptive reference |
| C4 Observed bridge | 동일 native MAC+Tree와 추가 관측 first-frame registration |
| C5 Exact sparse Poisson | 관측 첫 1초 OSEM, identity 시작, frame당 35 calls budget, occupied-bin Poisson likelihood. 04 Complex 두 seed와 두 noise arm으로 표본 비교 |
| C6 Local Fisher | Exp. 15 기존 Complex random+scatter 수치를 별도로 인용. 0.1초 frame, reference별 synthetic pose proposal과 Jacobian, simulation background model, 사후 global rigid alignment를 사용 |

Park 코드는 Siemens 임상 prototype의 공개된 주요 단계를 BrainWeb Vision 600 non-TOF로 옮긴 구현입니다. TOF 위치 대신 LOR midpoint를 사용합니다. 2초 smoothing scale, 3 noise-unit range, MAD noise scale, 3초 minimum segment, χ²(3) 0.999 정지 기준, 4 mm 5-iteration MLEM, 32-bin MI 및 220-evaluation Powell은 현재 저장소 설정입니다. [Pilot 5 구현 감사](../background_robustness_comparison_pilot/baseline_implementation_audit.md), [Park et al. 2024](https://link.springer.com/article/10.1186/s40658-024-00653-z)

Author notebook loader는 Pilot 5와 공유합니다. 모든 inference는 관측 prompt, scanner geometry, 배포 가중치와 설정을 사용합니다. ROI 및 GT trajectory는 평가 단계에서 읽습니다.

Exp. 15의 Independent Local Fisher는 oracle reference에서 정렬 ROI RMSE 1.238 mm, 초기 1초 OSEM reference에서 4.009 mm였습니다. 준비를 포함한 시간은 각각 32.816초와 30.749초였습니다. 여기에 사용한 0.1초 acquisition과 aligned RMSE의 정의는 V-01의 1초 독립 acquisition 및 P95 TRE와 다릅니다. [Exp. 15 oracle](../exp15_reference_dependency/results/complex_random_scatter_R0_independent_metrics.json), [Exp. 15 초기 1초 OSEM](../exp15_reference_dependency/results/complex_random_scatter_R1_1s_independent_metrics.json)
