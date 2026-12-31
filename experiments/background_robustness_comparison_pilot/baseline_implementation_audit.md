# Pilot 5 · 기존 기준법 구현 감사

## Park 기반 코드

실제 entry point는 [experiments.motion_correction_baselines.run](../motion_correction_baselines/run.py)입니다. `clustering`은 1초 단위 count-weighted 3D COD, bilateral smoothing, 인접 Ward-style merging을 사용합니다. `projected_mi`는 RAS 격자에서 floating image를 6-DOF로 resample해 axial·sagittal summed projections의 MI를 최대화합니다. `tree`는 연대순 fan-in 3으로 영상과 강체 변환을 합칩니다. 원래 entry point의 `motion_em`은 최종 보정 MLEM에 변환을 적용합니다. [기존 설정](../motion_correction_baselines/config.json), [기존 validation](../motion_correction_baselines/report.md)

Park 논문의 Siemens prototype과 공유하는 단계는 1초 분포 중심, 시간축 bilateral smoothing, 인접 클러스터 병합, 비감쇠 보정 segment 영상, 투영 MI 및 Summing Tree입니다. Vision 600의 구현은 non-TOF LOR midpoint, 2초 smoothing scale, 3 noise-unit range, MAD noise scale, 3초 minimum segment, χ²(3) 0.999 정지 기준, 4 mm 5-iteration MLEM, 32-bin MI 및 220-evaluation Powell을 사용합니다. 이는 저장소의 adapted implementation입니다. 임상 prototype의 세부 파라미터와 검출 위치 추정은 공개 논문에서 모두 확인되지 않습니다. [Park et al. 2024](https://link.springer.com/article/10.1186/s40658-024-00653-z)

기존 BrainWeb Complex validation에서 Park 기반 보정 영상의 truth NRMSE/NCC는 0.337/0.882였고, 보정 없는 영상은 0.447/0.783이었습니다. 이전 보고서의 runtime에는 최종 재구성이 포함됩니다. Pilot 5는 같은 native prompt에 이 구현의 motion-estimation 단계를 연결했습니다. Track A는 첫 1초의 4 mm reference에 직접 projected MI를 적용합니다. Track B는 원래 코드의 MAC와 Summing Tree를 사용하며 segment pose를 공통 1초 축에 펼칩니다. 양쪽의 TRE는 1–59초에서 평가합니다. OSEM+NCC는 별도 기준법입니다.

## DL-HMC 계열

DL-HMC는 1초 PCI pair와 시간차를 받아 DenseNet 및 feature-wise transformation으로 6-DOF를 추정합니다. 공식 `miccai_testing.ipynb`의 추론 모듈과 분할 ZIP의 공개 checkpoint를 사용합니다. DL-HMC++는 1초 PCI pair의 cross-attention과 self-gating을 사용합니다. 공식 `Evaluation.ipynb`의 추론 모듈과 공개 HRRT FDG `Best_FDG.ckpt`를 사용합니다. 두 모델에서 공개 checkpoint의 strict state-dict load와 GPU forward를 확인했습니다. [DL-HMC 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC10725740/), [공식 DL-HMC 코드](https://github.com/OnofreyLab/dl-hmc_miccai2022), [DL-HMC++ 논문](https://arxiv.org/html/2510.12758v1), [공식 DL-HMC++ 코드](https://github.com/maxxxxxxcai/DL-HMC-TMI)

Vision 600에서 native 관측 prompt를 sensitivity-normalized backprojection하고 HRRT 물리 FOV를 32³ 셀로 평균 집계했습니다. 저자 notebook의 추론 정의를 사용하면서 Lightning trainer와 임상 데이터로부터 입력을 읽는 부분은 이 adapter로 대체했습니다. 저자의 moving-to-reference 출력을 역변환해 공통 TRE convention에 맞췄습니다. DS에 모사한 임상 preprocessing이나 scanner-adapted retraining은 이 arm의 범위에 포함되지 않습니다. 비교는 `frozen Vision adaptation`입니다. 두 모델의 결과는 이 scanner와 데이터에서의 zero-shot transfer를 나타내며 저자 임상 test cohort의 재현 수치는 아닙니다.

DL-HMC 소스 commit은 `a2bd7f37ad16f96f2169d983788a36d7275f4863`, DL-HMC++는 `43cda0f18e431ab7a8085ccaba48605185c51ecb`입니다. 가중치는 `weights_only`와 strict key matching으로 로드했습니다. Pilot 5에서 PCI backprojection과 neural inference가 서로 다른 conda 환경에서 실행되므로 중간 PCI 파일을 교환합니다. 이 실험 전용 cache reload는 별도로 기록하며 end-to-end 알고리즘 처리 시간에는 입력 LOR 읽기, PCI 생성과 network inference를 합합니다.

기본 물리 PCI 스케일에서 04 Complex의 DL-HMC++ 출력은 frame 간 사실상 일정했습니다. `_ref_norm`은 관측 첫 PCI의 99-percentile을 고정 분모로 사용하는 탐색용 sensitivity arm입니다. 장비·세기 domain shift가 있어 수치만으로 원본 HRRT 경로의 성능을 판단하지 않습니다.

## Sparse Poisson과 Local Fisher

Exact sparse 기준법은 동일 acquisition에서 관측된 첫 1초 OSEM reference, identity 시작점, 최대 35 objective calls를 사용합니다. Prompt 처리 경로에 시뮬레이터의 실제 background 성분을 주입하지 않습니다. Exp. 14와 Exp. 10의 기존 Local Fisher는 reference 기반 synthetic proposal과 회전·이동 방향의 rate Jacobian을 필요로 하므로 이 파일럿의 환자별 projection table·Jacobian 제외 조건에서 실행할 수 없습니다. [Exp. 14 projection model](../exp14_segmentation_free/model.py), [Exp. 10 estimator](../exp10_acquisition_motion_estimation/estimation.py)
