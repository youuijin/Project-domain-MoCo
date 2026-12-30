# Projection_MoCo

Projection_MoCo는 두 PET phantom에서 알려진 rigid head motion이 projection과 list-mode 데이터에 만드는 변화를 연구합니다. 동일한 물리 좌표계에서 기준 영상, detector/LOR geometry, acquisition 설정과 반복 복원을 재현할 수 있도록 공통 기능을 구성했습니다.

[표준 시뮬레이션 환경](simulation_environment/reports/simulation_environment.md) · [좌표 및 수학 표기](simulation_environment/reports/mathematical_notation.md) · [리팩터링 보고서](simulation_environment/reports/refactoring_report.md)

## 구조와 모듈

| 모듈 / 디렉터리 | 역할 |
|---|---|
| `phantom.py`, `nifti_io.py` | Phantom alias, Shepp–Logan 준비, BrainWeb 합성 PET와 μ-map, 물리 격자 및 NIfTI I/O |
| `projection.py` | Scanner, VRP projector, metadata 기반 geometry 재생성, 임의 LOR projector, sensitivity support |
| `motion.py` | Rigid pose와 trajectory, image warp, LOR endpoint 변환, 물리적 coverage bound |
| `simulation.py`, `listmode.py` | 정적·동적 acquisition, count scaling, Poisson sampling, event timestamps, sinogram 양방향 변환 및 시간 binning |
| `physics.py` | 기존 감쇠, 합성 scatter·random, prompt rates 및 frame별 correction |
| `reconstruction.py`, `registration.py` | MLEM/OSEM, known-pose LOR MLEM, 누적 2D FBP 및 기존 영상 정합 |
| `preprocessing.py`, `metrics.py` | View/radial pooling, 축 방향 slab rebinning, 분포 통계 및 LOR-PCA 지표 |
| `visualization.py` | 물리 좌표 단면, sinogram 표시, 복원 비교와 motion GIF |
| `configs/`, `configuration.py` | 공통 설정과 override API |
| `simulation_environment/` | 표준 phantom, projection, 검증 스크립트 및 보고서·그림 |
| `experiments/` | 연구용 비교·검출·검토 스크립트 |
| `reports/`, `tests/`, `archive/` | Phase 0 기록, 회귀 검사, 이전 코드 및 결과 |

## 환경과 공통 설정

프로젝트 루트에서 Docker의 기존 `pet_motion` 환경을 활성화합니다. **표준 Vision 600 환경**은 Python 3.12, `parallelproj` 3.0.0과 CUDA가 활성화된 `parallelproj-core`, CuPy로 검증했습니다. NumPy, SciPy, nibabel, Pillow, Matplotlib 및 array-api-compat는 배열과 I/O 및 그림 작업에 쓰입니다. BrainWeb 다운로드 패키지는 새 subject 준비 시에만 필요하며 기존 캐시로 표준화할 때는 필요하지 않습니다. `environment.yml`은 Python 3.10 및 parallelproj 1.10.2를 쓰던 legacy 환경 명세로 보관합니다. [Phase 0 환경 확인](reports/environment_validation.md)

- [configs/phantom.json](configs/phantom.json)은 소스, 공통 160³ 격자와 2 mm 간격, voxel-center origin 규약, RAS+, rotation center를 정의합니다.
- [configs/scanner.json](configs/scanner.json)은 760 physical crystals/ring, 80 crystal rings, MRD 79, span 1, VRP 및 non-TOF를 정의합니다.
- [configs/simulation.json](configs/simulation.json)은 초당 300,000 true coincidence 가정, 노출 시간, seed와 physics 플래그를 묶습니다. 기준 검증에는 attenuation, scatter, random, TOF, detector resolution을 적용하지 않습니다.

`configuration.config("scanner", overrides={"inner_radius_mm": 410})`은 공통 파일을 수정하지 않고 해당 호출의 설정을 덮어씁니다. 후속 실험의 parameter는 각 실험 폴더에 보관하고 실제 적용한 parameter를 결과에 함께 저장합니다. 표준 검증은 설정 snapshot을 검증 JSON에 기록합니다. Acquisition CLI 기본값은 Vision 600이며 `--scanner phase1`로 이전 표준을 선택할 수 있습니다. 공통 RAS+ 격자의 표준 projector는 `projection.build_standard_projector()`로 생성합니다.

## GitHub 체크아웃에서 시작하기

공통 Python 모듈, `configs/`, `tests/`, 시뮬레이션과 실험의 실행 코드, CUDA 커널 및 motion keyframes를 저장소에 포함합니다. Phantom, 표준 projection, 실험 CSV·그림·checkpoint는 로컬에서 생성합니다. 보존한 실험 보고서가 가리키는 결과 파일은 해당 단계를 다시 돌린 후 확인할 수 있습니다.

새 체크아웃에서는 위의 `pet_motion` 환경 설명을 기준으로 환경을 구성하고, 아래 Phantom 준비부터 진행합니다. 기본 경로를 참조하는 실험을 실행하려면 `python -m simulation_environment.prepare`와 필요한 검증 단계를 기본 출력 경로로 실행합니다. 아래의 `/tmp/pet-vision600` 예시는 별도 검증용입니다. CUDA/CuPy를 직접 사용하는 실험에는 호환되는 NVIDIA 환경이 필요하며, 학습 모듈에는 PyTorch도 필요합니다.

## Phantom 준비와 표준 환경 실행

기존 원본은 `data/shepp_logan/` 및 `data/brainweb/`에 있습니다. 표준화는 해당 원본을 읽습니다. 필요할 때만 원본 준비 명령을 사용합니다.

```bash
python -m phantom shepp-logan --padding-mm 20
python -m phantom brainweb --subjects 4
```

표준 환경을 다시 검증하려면 새로운 출력 경로를 사용합니다.

```bash
conda activate pet_motion
export CUDA_PATH=/usr/local/cuda-12.6
export CUPY_ACCELERATORS=
CUDA_VISIBLE_DEVICES=0 PROJECTION_MOCO_DEVICE=cuda python -m check
python -m simulation_environment.prepare --output /tmp/pet-vision600
CUDA_VISIBLE_DEVICES=0 python -m simulation_environment.validate --output /tmp/pet-vision600
python -m simulation_environment.visualize --output /tmp/pet-vision600
```

`validate geometry`와 `validate projections`로 검증 단계를 따로 실행할 수 있습니다. [Vision 1초 및 600초 MLEM 미리보기](simulation_environment/README.md)는 `simulation_environment.reconstruct_preview`로 재현합니다.

## 결과와 좌표계

| 결과 디렉터리 | 내용 |
|---|---|
| `simulation_environment/vision600/phantoms/` | 공통 2 mm RAS+ activity, support, tissue labels, μ-map, sensitivity |
| `simulation_environment/vision600/projections/` | Reference VRP NPY와 count별 profile 및 display planes |
| `simulation_environment/vision600/reports/`, `figures/` | Detector/ring-pair table, 설정과 count 통계, 좌표 규약 및 검증 그림 |
| `archive/exp00_previous/` | 이전 Exp. 0 코드와 결과 |
| `archive/refactoring_previous/` | 전환 전 root 스크립트, Phase 1 코드/설정 및 상세 사용 기록 |

배열 `x[ix,iy,iz]`는 첫 voxel 중심 `o`를 기준으로 각 축의 spacing을 적용합니다. 표준 영상은 RAS+이고 +X/+Y/+Z는 Right/Anterior/Superior입니다. 원본 legacy BrainWeb NPZ의 y-flip을 표준 NIfTI에 다시 적용하지 않습니다. Rigid pose는 reference-to-scanner 물리 변환이며 resampling은 역방향 좌표를 조회합니다. Sinogram은 `(view, radial, plane)` 순서이고 plane은 z 인덱스 대신 ring pair를 나타냅니다. [수학 및 축 규약](simulation_environment/reports/mathematical_notation.md)

## Root에서 실행하는 acquisition과 실험

```bash
python -m simulation sinogram Shepp --output /tmp/pet-sino --expected-counts 300000
python -m simulation static Shepp --output /tmp/pet-static --expected-counts 300000
python -m simulation dynamic Shepp --output /tmp/pet-dynamic --acquisition short
python -m listmode bin /tmp/pet-dynamic --output /tmp/pet-windows --window-s 0.5
python -m reconstruction fbp /tmp/pet-static --output /tmp/pet-fbp
python -m unittest discover -s tests
```

`python -m listmode from-frames --help`, `python -m reconstruction known-motion --help`, `python -m nifti_io --help`, `python -m visualization --help`에서 나머지 입력 옵션을 확인할 수 있습니다. 새 실험은 `experiments/<experiment>/`에 실험 전용 실행·분석 코드와 parameter를 모으고 프로젝트 루트에서 `python -m experiments.<experiment>.<module>`로 실행합니다. 기존 비교·검출 CLI 이름은 [명령 매핑](simulation_environment/reports/refactoring_report.md#실행-명령)에 정리했습니다.
