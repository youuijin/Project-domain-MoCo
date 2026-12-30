# Projection_MoCo 리팩터링 보고서

이번 변경은 공통 알고리즘의 소유 모듈과 실행 경로를 정리했다. Phase 1의 160³ RAS+ 격자, scanner, count rate, physics 설정은 이전 검증과 동일하다. 원본 phantom, Phase 0 결과, Phase 1 결과, 300k 복원 미리보기, 이전 Exp. 0 결과와 Conda 명세를 보존했다. Exp. 0–5와 motion 검출·추정·보정 실험은 실행하지 않았다.

## 리팩터링 전후

| 구분 | 전 | 후 |
|---|---|---|
| 공통 I/O | `simulate_listmode.py`, `frames_to_listmode.py`, `compare_motion_reconstruction.py`에 event 생성·프레임 변환·binning이 분산 | `listmode.py`에 통합. 저장 버전과 shape을 검사하는 projector 복원은 `projection.py` |
| Acquisition | 정적·동적·frame 시뮬레이션 명령이 별도 root 스크립트 | `simulation.py`의 `sinogram`, `static`, `dynamic` 명령 |
| Phantom | Alias, Shepp 준비, BrainWeb 다운로드, 표준화 helper가 개별 파일 및 Phase 1 스크립트에 분산 | `phantom.py`와 `nifti_io.py`가 처리하고 `simulation_environment.prepare`가 표준화 순서를 구성 |
| Reconstruction | MLEM/OSEM, known-pose LOR 복원, FBP가 root의 별도 진입점 | `reconstruction.py`에 반복 복원 및 FBP. 영상 정합은 `registration.py` |
| 공통 설정 / 검증 | `simulation_environment/config/*_config.json`, `simulation_environment/scripts/*.py` | `configs/*.json`, `simulation_environment.prepare`, `validate`, `visualize` |
| 실험과 기록 | 비교·검출 스크립트와 공통 모듈이 root에 혼재 | 실험 스크립트는 `experiments/`, Phase 0 검증은 `reports/phase0/`, 역사적 코드는 `archive/` |

기존 `data/brainweb/`, `data/shepp_logan/`, `simulation_environment/phantoms/` 경로를 유지했다. 저장 acquisition의 phantom 경로 및 기존 결과의 링크가 이 경로를 사용한다. 활성 모듈은 archive를 import하지 않으며 root에서 module 방식으로 실행된다. [원본 Python 파일별 주요 함수·class, import 및 현재 사용 여부](refactoring_inventory.csv)

## 기존 파일 매핑

| 기존 파일 | 활성 위치 및 처리 |
|---|---|
| `datasets.py`, `prepare_shepp_logan.py`, `download_brainweb.py` | `phantom.py`의 alias, 원본 준비, μ-map export 및 grouped CLI. 원본 entry는 보관 |
| `export_frames_nifti.py` | `nifti_io.py`의 writer 및 export CLI. Reference volume 읽기는 `phantom.load_reference()` |
| `projection.py` | 유지. `projector_from_metadata()`, `build_standard_projector()`, `make_lor_projector()`, `sensitivity_fov()` 통합 |
| `motion.py` | 유지. LOR endpoint 변환, 저장 trajectory 읽기, 물리적 motion envelope 통합 |
| `simulate.py`, `simulate_listmode.py`, `simulate_dynamic_listmode.py` | `simulation.py`에 acquisition, `listmode.py`에 event dtype/변환/시간창. 기존 entry 보관 |
| `frames_to_listmode.py`, `bin_dynamic_listmode.py` | `listmode.py`의 `from-frames` / `bin`. 기존 entry 보관 |
| `pet_physics.py` | `physics.py`. Prompt model 및 `frame_prompt_corrections()` |
| `reconstruction.py`, `reconstruct_motion_lors.py`, `reconstruct_listmode_fbp.py` | `reconstruction.py`의 MLEM/OSEM, conditional/calibrated MLEM, known-pose LOR 복원, FBP. Event grouping은 `listmode.py`, slab rebinning은 `preprocessing.py` |
| `compare_motion_reconstruction.py` | `experiments/compare_motion_reconstruction.py`. Bin·정합·플롯·simulation truth를 각각 공통 모듈에서 가져옴 |
| `compare_ab_motion.py` | `experiments/compare_ab_motion.py`. `group_bins()`는 `preprocessing.py`, `difference_score()`는 `metrics.py` |
| `distribution_metrics.py` | `metrics.py`에 그대로 옮기고 분포 benchmark 요약과 LOR-PCA 지표 통합 |
| `compare_distribution_methods.py`, `detect_projection_motion.py`, `detect_lor_pca.py`, `preview_detection_motion.py` | 동일한 이름으로 `experiments/`에 이동. 알고리즘, 시나리오 및 plot 정의 유지 |
| `preview_motion.py` | 공통 GIF와 slicing 구현을 `visualization.py`로 통합 |
| `check.py` | CUDA 진단 명령 유지 |
| `simulation_environment/scripts/common.py` | `configuration.py`에 설정, `phantom.py`에 Grid/영상 통계, `motion.py`에 coverage bound. Phase 1 출력 I/O만 `simulation_environment/common.py` |
| `simulation_environment/scripts/prepare_phantoms.py` | `simulation_environment/prepare.py`. Physical resampling과 조직 라벨 decoder는 `phantom.py` |
| `simulation_environment/scripts/validate_geometry.py`, `validate_projections.py` | `simulation_environment/validate.py`의 두 검증 단계. 표준 projector 생성은 `projection.py` |
| `simulation_environment/scripts/visualize_environment.py`, `reconstruct_preview.py` | `simulation_environment/visualize.py`, `reconstruct_preview.py`. 공통 축 표시·sinogram 렌더링은 `visualization.py` |
| `reports/phase0/smoke.py` | 보존. 새 공통 모듈을 import하고 프로젝트 루트에서 실행 |
| `archive/exp00_previous/{run_experiment,metrics,visualize}.py` | 기존 archive 유지. 공유 pooling 경로와 root 기반 모듈 import만 갱신. 실험은 실행하지 않음 |

이전 root entry **20개**와 Phase 1의 이전 스크립트·config는 [archive/refactoring_previous](../../archive/refactoring_previous/README.md)에 보존했다. [이전 CLI 사용 기록](../../archive/refactoring_previous/legacy_usage.md)도 포함된다. Archive 사본은 과거 구현 확인용이며 현재 명령은 아래 표를 사용한다.

## 통합과 중복 제거

- 정적 counts의 endpoint/timestamp 생성과 dynamic frame 변환이 하나의 list-mode 모듈을 공유한다. 과거에는 sinogram binning 또는 scanner 복원을 쓰려면 복원 비교 entry나 frame converter를 import해야 했다.
- Phase 1 count 통계와 300k 미리보기는 `simulation.poisson_view_blocks()`를 공유한다. 기존 eight-view block, float64 Poisson mean 및 seed 순서를 유지했다.
- 표준 detector 구축, saved geometry 검증, arbitrary LOR 생성, sensitivity support는 projection 계층에서 사용한다. Motion의 image interpolation 및 LOR endpoint 변환은 같은 pose 방향을 사용한다.
- BrainWeb과 Phase 1의 phantom export가 공통 affine과 NIfTI writer를 사용한다. Phase 1의 원본 RAS+ 재정렬과 legacy BrainWeb NPZ의 저장 방향 의미는 각각 보존했다.
- View/radial pooling과 slab rebinning은 공통화했다. 기존 분포 benchmark의 normalization, covariance 표본 정의 및 threshold는 유지했다. Archived Exp. 0의 equal-exposure Poisson LRT 및 moment 구현은 수학적으로 달라 별도로 유지했다.
- 표준 검증의 고정 synthetic activity와 조건부 dynamic event sampling 방식은 별개의 모델이다. Count scale을 계산하는 식은 공통이지만 draw 순서나 normalization은 임의로 합치지 않았다. 두 경로의 확률 모형이나 correction 수식은 변경하지 않았다.

## 실행 명령

| 과거 entry | Root의 새 명령 |
|---|---|
| `python download_brainweb.py` / `python prepare_shepp_logan.py` | `python -m phantom brainweb` / `python -m phantom shepp-logan` |
| `python simulate.py` / `python simulate_listmode.py` / `python simulate_dynamic_listmode.py` | `python -m simulation sinogram` / `python -m simulation static` / `python -m simulation dynamic` |
| `python frames_to_listmode.py` / `python bin_dynamic_listmode.py` | `python -m listmode from-frames` / `python -m listmode bin` |
| `python reconstruct_listmode_fbp.py` / `python reconstruct_motion_lors.py` | `python -m reconstruction fbp` / `python -m reconstruction known-motion` |
| `python export_frames_nifti.py` / `python preview_motion.py` | `python -m nifti_io` / `python -m visualization` |
| `python compare_*.py`, `python detect_*.py`, `python preview_detection_motion.py` | `python -m experiments.<같은_파일명>` |
| `python -m simulation_environment.scripts.prepare_phantoms` | `python -m simulation_environment.prepare` |
| `python -m simulation_environment.scripts.validate_geometry` / `validate_projections` | `python -m simulation_environment.validate geometry` / `python -m simulation_environment.validate projections`. 기본은 두 단계 실행 |
| `python -m simulation_environment.scripts.visualize_environment` | `python -m simulation_environment.visualize` |
| `python -m simulation_environment.scripts.reconstruct_preview` | `python -m simulation_environment.reconstruct_preview` |
| `python reports/phase0/smoke.py <output>` | `python -m reports.phase0.smoke <output>` |

## 검증

[실행 및 비교 수치 기록](refactoring_validation.json)

- **동일 입력·seed 전후 비교 PASS.** Docker `pet_motion`, parallelproj 3.0.0에서 기존 entry와 새 모듈을 각각 실행했다. NumPy 및 CUDA에서 기준/이동 projection, rigid warp, Poisson 배열, static 3,528 events와 dynamic 1,199 events, 시간 offset, LOR endpoint, round-trip counts, pooled counts가 배열 단위로 일치했다. Distribution metrics도 허용오차 내에서 일치했다.
- **Adjoint / MLEM / OSEM / FBP PASS.** Adjoint의 최대 절대 차이는 NumPy 경로 0.001953125, CUDA 경로 0.0009765625였다. MLEM/OSEM의 최대 차이는 두 장치에서 \(1.05\times10^{-7}\) 미만, FBP는 \(5.73\times10^{-6}\) 미만이었다. 비교 기준은 `rtol=1e-4, atol=1e-5`였다. 병렬 adjoint의 부동소수점 합산으로 비트 단위 일치는 기대하지 않았다.
- **Phantom PASS.** 기존 Shepp–Logan 준비와 BrainWeb 캐시의 NIfTI 재출력은 기존 voxel 값 및 affine과 정확히 일치했다. 별도 출력 디렉터리에서 표준 activity·μ-map·support 배열과 affine도 기존 Phase 1 결과와 정확히 일치했다.
- **Phase 1 PASS.** 새 실행 경로로 공통 scanner, sensitivity, 기준 VRP projection, 10개 seeded count 통계 및 300 dpi PNG 15개를 재생성했다. 두 기준 projection의 기존 결과 대비 최대 절대 차이는 0이었고, 실행시간을 제외한 count CSV는 정확히 일치했다. 기존 시뮬레이션 환경 parameter를 변경하지 않았다.
- **Phase 0 smoke PASS.** CPU/GPU non-TOF 및 TOF, arbitrary LOR, sinogram↔list-mode, rigid motion, pooling·axial span, minimal reconstruction을 검증했다. 현재 PyTorch는 CPU 빌드라 PyTorch GPU 항목은 전과 동일하게 NOT TESTED다. 기존 Phase 0 결과는 덮어쓰지 않았다.
- **실행 경로 및 회귀 테스트 PASS.** 새 CLI 21개 도움말, 집중 회귀 테스트 3개, CUDA sinogram → list-mode → 재binning → FBP 경로를 확인했다. 이 소형 검사에서 3,981개 이벤트를 보존했으며 별도 동적 acquisition도 설정과 같은 1,000개 이벤트를 기록했다.

## 남은 제한

Legacy 1.10.2 설치 명세는 보존했지만 이번 실행 검증은 설치된 3.0.0에서 수행했다. CUDA core가 들어간 현재 Docker 환경에서는 NumPy 비교에도 GPU가 보이는 상태에서 `PROJECTION_MOCO_DEVICE=cpu`를 선택했다. 기존 projection-domain motion operator, CT 정합 또는 detector resolution model을 새로 구현하지 않았다. 실험별 시각화와 이미 검증된 Phase 1 보고서를 그리는 layout은 각 용도에 맞게 별도 유지한다.
