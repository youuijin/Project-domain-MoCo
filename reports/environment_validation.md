# PET Projection-domain Motion Estimation · Phase 0

**전체 판정 · PASS** — Docker의 `pet_motion`에서 소규모 CPU/CUDA 검증을 수행했다. 기존 연구 코드와 환경은 수정하지 않았다. 아래의 **FAIL**은 해당 import 또는 gradient 경로에서의 관측 결과이며, **PARTIAL**은 기능의 일부만 확인했거나 구현되어 있음을 의미한다. **NOT TESTED**는 검증 범위 밖이다. Exp. 0–5와 GATE는 실행하지 않았다.

## 1. 환경 사양 · PASS

| 항목 | 확인 결과 |
|---|---|
| 작업 디렉터리 | 호스트 `/home/euijin/project/Projection_MoCo`, Docker `euijin_docker2:/workspace/Projection_MoCo` |
| 운영체제 | Ubuntu 20.04.6 LTS, Linux 5.15.0-163-generic, x86_64 |
| Python / 환경 | Python 3.12.16, Conda 24.1.2, `/opt/conda/envs/pet_motion` |
| CPU / RAM | Intel Xeon W7-3565X, 32코어 / 64 논리 CPU, 컨테이너에서 보이는 RAM 1.0 TiB. cgroup CPU·메모리 한도 없음 |
| GPU / VRAM | NVIDIA RTX A6000 4장, 각 49,140 MiB. 이번 검증은 GPU 0 한 장 사용 |
| NVIDIA 드라이버 | 560.35.05. `nvidia-smi`의 CUDA 표시는 12.6 |
| CUDA 런타임 | conda-forge의 `libparallelproj`는 `cuda129` 빌드. 실제 CuPy 런타임과 PyTorch 빌드는 아래 실측값 참조 |
| PyTorch CUDA | FAIL · `torch.cuda.is_available() = False`, `torch.version.cuda = None` (CPU 빌드). CuPy의 실제 CUDA runtime API 버전은 `12090` (12.9), `parallelproj_core.cuda_enabled = True`. |

## 2. 패키지 및 import · PARTIAL

`environment.yml`은 Python 3.10 / `parallelproj` 1.10.2 예제를 정의한다. 이 보고서는 기존 **`pet_motion`의 3.0.0**에서 실행한 결과다. 기록된 버전과 scanner binning 규약을 보존하려면 한 acquisition의 생성과 재구성에 같은 `parallelproj` 버전을 사용한다. [프로젝트 환경 파일](../environment.yml), [parallelproj 변경 이력](https://parallelproj.readthedocs.io/en/stable/changelog.html)

| 패키지 | 버전 | Import | 용도 |
|---|---|---|---|
| parallelproj | 3.0.0 | PASS | 필수 · projector와 TOF/list-mode API |
| parallelproj-core | 3.1.0 | PASS | 필수 · 네이티브 CPU/CUDA 커널 |
| numpy | 2.5.5 | PASS | 필수 · 배열과 count sampling |
| scipy | 1.18.1 | PASS | 필수 · rigid warping, 정합, endpoint 조회 |
| array-api-compat | 1.16.0 | PASS | 필수 · NumPy/CuPy backend |
| cupy | 14.3.0 | PASS | CUDA 실행에 필수 · CPU 경로에는 선택 |
| torch | 2.15.0 | PASS | 선택 · Tensor 및 autograd 검증, 현 빌드는 CPU |
| matplotlib | 3.11.2 | PASS | 시각화 및 이번 Phase 0 figure에 필요 |
| nibabel | 5.5.0 | PASS | NIfTI I/O 경로에 필수 |
| Pillow | 13.0.0 | PASS | 기존 GIF/PNG 저장 경로에 필요 |
| TomoPhantom | — | FAIL · 미설치 | 선택 · 추가 phantom 생성 |
| SimpleITK | — | FAIL · 미설치 | 선택 · 향후 CT 정합 후보 |
| h5py | — | FAIL · 미설치 | 선택 · HDF5 데이터가 필요할 때 |
| scikit-image | — | FAIL · 미설치 | 선택 · 영상처리 및 추가 지표 |
| scikit-learn | — | FAIL · 미설치 | 선택 · 추가 분석 도구 |
| brainweb | — | FAIL · 미설치 | 선택 · 새 BrainWeb subject 다운로드 |

[전체 Python 패키지 목록](phase0/results/pip_packages.txt) · [실측 JSON](phase0/results/results.json)

## 3. 기존 프로젝트 구조 · PASS

- `projection.py`, `reconstruction.py`, `motion.py`에 projector, 반복 복원, rigid transform 공통 기능이 있다.
- `prepare_shepp_logan.py`, `download_brainweb.py`, `datasets.py`, `data/`에서 phantom과 acquisition 입력을 준비한다.
- `simulate*.py`, `pet_physics.py`, `frames_to_listmode.py`, `bin_dynamic_listmode.py`는 simulation, sinogram, list-mode I/O에 사용된다.
- `compare_*_motion.py`, `compare_motion_reconstruction.py`, `reconstruct_motion_lors.py`, `detect_*.py`, `distribution_metrics.py`에 비교·복원·검출 도구가 있다.

## 4. 재사용할 구현 · PARTIAL

| 기능 | 상태 | 파일 및 진입점 |
|---|---|---|
| 2D / 3D digital phantom | PARTIAL | 기존 3D Modified Shepp–Logan을 준비하고 BrainWeb label을 변환한다. 독립 2D phantom 생성기는 찾지 못했다. 이번 64³ 기하 phantom은 검증 스크립트에만 있다. [prepare_shepp_logan()](../archive/refactoring_previous/prepare_shepp_logan.py#L15), [download_subject()](../archive/refactoring_previous/download_brainweb.py#L14) |
| PET geometry, forward, backprojection, sinogram | PASS | `ScannerConfig`, `make_projector()`, `forward_project()`, `projector.adjoint()`, `simulate_motion()`. [projection.py](../projection.py#L70), [simulate.py](../archive/refactoring_previous/simulate.py#L17) |
| List-mode 변환 | PASS | `counts_to_endpoints()`, `expand_counts_to_events()`, `make_listmode_projector()`, `bin_listmode_frames()`, `convert_frames()`. [simulate_listmode.py](../archive/refactoring_previous/simulate_listmode.py#L43), [compare_motion_reconstruction.py](../archive/refactoring_previous/compare_motion_reconstruction.py#L26), [frames_to_listmode.py](../archive/refactoring_previous/frames_to_listmode.py#L30) |
| TOF / non-TOF | PARTIAL | 프로젝트 simulation 및 복원은 non-TOF 중심이며 저장 이벤트에는 TOF 필드가 없다. 설치된 라이브러리의 TOF API는 §5에서 별도로 실행했다. [simulate_listmode.py](../archive/refactoring_previous/simulate_listmode.py#L18), [reconstruct_motion_lors.py](../archive/refactoring_previous/reconstruct_motion_lors.py#L190) |
| Poisson noise / count scaling | PASS | `scale_for_expected_counts()`, `simulate_motion()`, `simulate_static_listmode()`, `simulate_dynamic_events()`. 동적 simulation의 `fixed`와 `poisson` count 모드를 구분한다. [projection.py](../projection.py#L138), [simulate_dynamic_listmode.py](../archive/refactoring_previous/simulate_dynamic_listmode.py#L34) |
| 3D rigid transform | PASS | `RigidPose.matrix()`, `warp_volume_transform()`, `transform_endpoints()`; scanner-to-reference 보정에는 inverse pose 사용. [motion.py](../motion.py#L11), [reconstruct_motion_lors.py](../archive/refactoring_previous/reconstruct_motion_lors.py#L28) |
| MLEM / OSEM | PASS | `mlem()`, `osem()`, `conditional_mlem()`, `calibrated_mlem()`. [reconstruction.py](../reconstruction.py#L80), [reconstruct_motion_lors.py](../archive/refactoring_previous/reconstruct_motion_lors.py#L124) |
| Image registration | PASS | 구현 확인. `register_frame()`은 SciPy 기반 translation / rigid 영상 정합이다. 이번 Phase 0의 정합 정확도는 NOT TESTED. [compare_motion_reconstruction.py](../archive/refactoring_previous/compare_motion_reconstruction.py#L68) |
| Sinogram preprocessing | PASS | `group_bins()`가 view·radial 이웃 bin을 합산하고 plane을 유지한다. `DistributionGeometry`는 grouped bin의 LOR 좌표와 moments를 추적한다. [compare_ab_motion.py](../archive/refactoring_previous/compare_ab_motion.py#L16), [distribution_metrics.py](../archive/refactoring_previous/distribution_metrics.py#L29) |
| Motion detection | PASS | 구현 확인. `compare_distributions()`와 `window_measurements()`, `find_alerts()`가 분포 기반 검출을 지원하며 `midpoint_covariance()`와 `principal_axes()`가 LOR-PCA 경로를 구성한다. 검출 성능은 NOT TESTED. [distribution_metrics.py](../archive/refactoring_previous/distribution_metrics.py#L73), [detect_projection_motion.py](../archive/refactoring_previous/detect_projection_motion.py#L24), [detect_lor_pca.py](../archive/refactoring_previous/detect_lor_pca.py#L24) |
| 감쇠·prompt correction | PASS | 구현 확인. `SyntheticPromptModel`이 변환된 μ-map을 투영하여 `exp(-Pμ)`를 적용하고 합성 scatter·random을 계산한다. 이 물리 모델의 정량 검증은 NOT TESTED. [pet_physics.py](../archive/refactoring_previous/pet_physics.py#L22) |

## 5. `parallelproj` API와 좌표계 · PARTIAL

| 검증 항목 | 상태 | 실제 실행 결과 |
|---|---|---|
| Regular polygon, fully 3D non-TOF, direct/oblique LOR | PASS | 반경 120 mm, 16 sides × 4 crystals, 5 rings, 최대 ring difference 2. VRP `(32, 55, 19)`; direct와 oblique 양쪽에 양의 신호가 있었다. |
| 임의 LOR의 forward/adjoint | PASS | scanner 격자 밖의 임의 endpoint 좌표 3쌍을 `ListmodePETProjector`에 전달하여 CPU/GPU에서 모두 검사했다. |
| Sinogram forward/back, CPU/GPU | PASS | NumPy CPU와 CuPy CUDA에서 shape·유한성·adjointness·CPU/GPU 수치 일치를 확인했다. 상대 내적 오차는 CPU 1.07e-07, GPU 1.25e-08. |
| Non-TOF list-mode 왕복 | PASS | CPU/GPU에서 3,026 events. crystal index와 timestamp가 붙은 endpoint 경로 모두 원 sinogram과 bin 단위로 일치했다. |
| TOF sinogram 및 list-mode | PASS | CPU/GPU `(32, 55, 19, 13)`; TOF bin 합과 non-TOF의 최대 차이는 CPU 1.91e-05, GPU 2.29e-05. 각 1,000 events를 정확히 재binning했고 TOF list-mode forward/adjoint를 sinogram 결과와 대조했다. |
| PyTorch Tensor | PARTIAL | CPU Tensor forward/back PASS. NumPy reference 대비 forward 상대 L2 오차 7.32e-05. 현재 환경의 PyTorch CUDA 가용성은 FAIL, GPU Tensor 실행은 NOT TESTED. |
| Native image autograd | FAIL | 고정 기하에서 `projector(x.requires_grad_())`의 출력에 gradient graph가 없었다. |
| 고정 LOR의 image gradient | PASS | `torch.autograd.Function`의 backward에서 adjoint를 호출한 CPU wrapper를 검증했다. 방향 미분의 중앙 차분 대비 상대 오차 1.07e-05. |
| LOR start/end 및 motion gradient | FAIL | start/end와 양 끝점을 이동시키는 scalar에 `requires_grad=True`를 주었지만 세 gradient 모두 얻을 수 없었다. Endpoint를 perturb했을 때 투영값은 3.000만큼 변했다. 기존 NumPy/SciPy rigid warp도 PyTorch graph를 만들지 않는다. |

고정 기하의 custom backward는 adjoint로 image VJP를 정의한다. 이 검증 결과를 좌표나 motion parameter의 VJP로 적용할 수 없다. [PyTorch projection layer 예제](https://parallelproj.readthedocs.io/en/stable/auto_examples/06_torch/01_run_projection_layer.html)

### Sinogram 및 detector 규약

- **VRP**는 `(view, radial, plane)`이다. `view`는 횡단 방향의 detector pair view 인덱스, `radial`은 그 view 안의 tangential detector pair bin이다. 실제 radial 거리나 LOR 각도가 필요하면 `get_lor_coordinates()`와 endpoint를 사용한다. TOF를 켜면 맨 뒤에 `tof` 축이 추가된다.
- **Plane**은 `Michelogram`으로 정의한다. span 1, STANDARD, POSITIVE_FIRST에서 signed ring difference `end_ring - start_ring` 순서는 `0, +1, -1, +2, -2`였고, 각 그룹은 ring index 합이 증가하는 순서다. 5개 ring, 최대 차이 2에서 direct 5개, oblique 14개였다. ring 위치는 `[-24, -12, 0, 12, 24]` mm. 모든 plane의 ring pair는 [실측 JSON](phase0/results/results.json)에 있다.
- **Detector 좌표**는 scanner world의 `(x, y, z)` mm다. `symmetry_axis=2`에서 ring 축은 +z, 횡단면은 x–y이고 기본 `phi0=0`에서 side 0은 −y 쪽이다. 양의 `phi0`는 +z 주위 오른손 회전이다. 3.x의 절대 endpoint 규약은 이전 버전과 다를 수 있다. [Projectors](https://parallelproj.readthedocs.io/en/stable/api_projectors.html), [변경 이력](https://parallelproj.readthedocs.io/en/stable/changelog.html)
- **Image 좌표**는 배열 `image[ix, iy, iz]`에서 `origin + spacing * [ix, iy, iz]`로 계산한다. origin은 첫 voxel의 **중심**이다. 이번 64³ 격자는 3 mm isotropic, origin `(-94.5, -94.5, -94.5)` mm로, 물리적 영상 중심은 `(0, 0, 0)`이다. RAS/LPS 방향은 외부 데이터의 affine으로 확인해야 한다.
- **TOF**는 0부터 시작하는 bin index를 사용한다. 0번 bin이 `xstart` 쪽이며, endpoint 순서를 뒤집으면 bin 순서도 뒤집힌다. 이번 offset 0, 13 bins, 폭 20 mm에서 중앙 bin은 6이다. Canonical start를 red로 두면 양의 `t_blue - t_red`는 start 쪽이다. `detection_times_to_tof_bin()`에서 `+40/c, 0, -40/c` ns를 넣어 `[5, 6, 7]`을 확인했다. 공간 변위 크기는 `(c/2) × |Δt|`다. [TOF kernels](https://parallelproj.readthedocs.io/en/stable/auto_examples/02_pet_sinogram_projections/06_run_tof_kernels.html), [Projectors](https://parallelproj.readthedocs.io/en/stable/api_projectors.html)
- **List-mode** `convert_sinogram_to_listmode()`는 `(start[N,3], end[N,3], tof_bins)`을 반환한다. non-TOF는 세 번째 값이 `None`, TOF는 이벤트별 `int16` bin이다. `convert_sinogram_to_crystal_index_events()`는 start crystal, start ring, end crystal, end ring 및 TOF 모드의 bin 열을 반환한다. 두 API 모두 개별 이벤트 timestamp를 제공하지 않는다. 프로젝트는 시간창 안에 synthetic `time_s`를 배정한다. count 보존 판정은 유효 detector pair의 정수 counts에 해당한다. [Projectors](https://parallelproj.readthedocs.io/en/stable/api_projectors.html), [expand_counts_to_events()](../archive/refactoring_previous/simulate_listmode.py#L55)

## 6. Smoke test A–G

| 테스트 | 상태 | 확인 결과 |
|---|---|---|
| A · Phantom | PASS | 비음수 비대칭 3D ellipsoid phantom, 64³, 3 mm isotropic, nonzero 8,229 voxels. |
| B · 3D non-TOF forward | PASS | VRP `(32, 55, 19)`. Direct 5 planes, oblique 14 planes. Attenuation·scatter·random을 제외했다. |
| C · Backprojection | PASS | CPU/GPU 모두 `(64, 64, 64)`, CPU 값 범위 [0, 5807.91]. 독립 signed sinogram probe로 adjoint inner product를 비교했다. |
| D · Count scaling / Poisson | PASS | 5개 목표 count를 정규화하고 각 목표에서 독립 seed 2개로 샘플링했다. 아래 표 참조. |
| E · Rigid motion | PASS | X/Y/Z +6 mm와 X/Y/Z +5°를 각각 적용했다. Translation은 정확히 2 voxels 이동했으며 회전의 최대 축별 centroid 오차는 0.0006 mm였다. |
| F · List-mode | PASS | non-TOF 3,026 events, TOF 1,000 events. CPU와 GPU 모두 exact round-trip, library timestamp 없음. |
| G · Minimal reconstruction | PASS | Noise-free sinogram으로 MLEM 3회 및 OSEM 1회(2 subsets). 초기 projection 상대 residual 7.991 → MLEM 0.197, OSEM 0.324. CPU/GPU 양쪽에서 확인했다. |
| Pooling / axial span | PASS | view/radial sum pooling `(11, 19, 19)`, library span-3 합산 `(32, 55, 15)`. 두 경우 모두 전체 count 보존. |

| 목표 count | Poisson 샘플 1 | Poisson 샘플 2 |
|---:|---:|---:|
| 30,000 | 30,288 | 30,098 |
| 150,000 | 150,358 | 150,313 |
| 300,000 | 300,483 | 300,488 |
| 600,000 | 600,314 | 600,200 |
| 1,500,000 | 1,499,829 | 1,500,417 |

![64³ phantom axial, coronal, sagittal slices](phase0/results/phantom_slices.png)

Rigid pose는 reference → scanner frame인 능동 변환이며, 원점 `(0,0,0)` mm 주위로 오른손 회전 후 mm 단위 translation을 적용했다. 영상 resampling은 역변환으로 source voxel을 조회하며 SciPy의 선형 보간과 범위 밖 0을 사용한다. +6 mm는 각 축에서 정확히 +2 voxel이다. 세 +5° 회전은 독립적으로 계산한 centroid 위치와 비교했다. [motion.py](../motion.py#L270)

## 7. 시간과 GPU 메모리 · PASS

| 연산 | CPU (ms) | CUDA (ms) |
|---|---:|---:|
| Forward 첫 호출 | 3490.493 | 191.472 |
| Forward 워밍업 후 중앙값 | 4.654 | 2.350 |
| Adjoint 첫 호출 | 7.588 | 2.376 |
| Adjoint 워밍업 후 중앙값 | 4.605 | 2.360 |
| MLEM 3회, 입력 준비 및 NumPy 결과 반환 포함 | 33.218 | 84.142 |

- **GPU B/C CuPy pool** · reserved 4.93 MiB, live 0.80 MiB.
- **CPU↔GPU 최대 절대 차이** · forward 1.41e-04, adjoint 2.51e-02.

GPU 각 반복은 CUDA를 동기화했다. 첫 호출과 워밍업 후 5회 중앙값을 분리했고, CPU는 `OMP_NUM_THREADS=4`였다. 워밍업 projection 시간에는 host↔device I/O와 초기 projector 생성이 빠져 있다. GPU 메모리는 전용 CuPy allocator가 B/C 종료 시점까지 확보한 pool과 해당 시점 live allocation이다. CUDA context, 다른 프로세스, pool 밖의 native allocation은 포함하지 않아 전체 GPU peak의 대용으로 해석할 수 없다. 이 geometry는 작은 기능 검사이며 speedup이나 임상 데이터의 VRAM 요구량을 일반화할 수 없다.

## 8. 누락 의존성과 기능 · PARTIAL

Phase 0의 필수 의존성은 모두 import되었다. TomoPhantom, SimpleITK, h5py, scikit-image, scikit-learn, BrainWeb 다운로드 패키지는 해당 기능이 필요할 때 설치한다. 아래는 별도 Conda 환경 `pet_motion_extra`를 만들고 필요한 항목만 설치하는 예다. 실행하지 않았다. [TomoPhantom 설치 가이드](https://dkazanc.github.io/TomoPhantom/howto/installation.html), [SimpleITK 설치 가이드](https://simpleitk.readthedocs.io/en/release/gettingStarted.html)

```bash
conda create -n pet_motion_extra --clone pet_motion
conda install -n pet_motion_extra -c httomo -c conda-forge tomophantom
conda install -n pet_motion_extra -c conda-forge simpleitk h5py scikit-image scikit-learn
conda run -n pet_motion_extra python -m pip install brainweb==1.7.0
```

PyTorch CUDA Tensor가 필요한 경우에만 별도 환경에서 CUDA wheel로 교체한 뒤 Phase 0 스크립트를 재실행한다. 다음 조합은 이번 Phase 0에서 NOT TESTED다. [PyTorch CUDA 12.6 설치 예](https://pytorch.org/get-started/previous-versions/)

```bash
conda run -n pet_motion_extra python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
```

프로젝트에서 직접 사용하는 projection-domain motion operator `Mφ`, VRP sinogram pose interpolation, 일반 SSRB, motion Jacobian, 실제 CT-to-PET alignment가 비어 있다. §5의 고정 기하 image gradient는 `∂(Px)/∂x`이며 pose나 LOR endpoint에 대한 gradient는 따로 필요하다.

## 9. 향후 실험 준비도

| 실험 | 상태 | 준비 항목과 추가 작업 |
|---|---|---|
| Exp. 0 · Detectability | PASS | Rigid motion, count scaling, Poisson 생성, 분포 유사도와 threshold 코드가 있다. 본 실험의 평가 지표와 대조군은 NOT TESTED. |
| Exp. 1 · Modeling Accuracy | PARTIAL | Reference 경로 `PWφx`, 물리 좌표 LOR 변환과 임의 endpoint 투영이 준비됐다. 비교할 `Mφ`, sinogram interpolation, FOV 경계 규칙이 필요하다. |
| Exp. 2 · Compression | PARTIAL | view/radial sum pooling과 span-3 axial compression을 소형 데이터에서 실행하고 count 보존을 확인했다. 중앙 단면 slab FBP는 구현되어 있다. 전체 SSRB와 압축 후 검출·모델링 평가는 남아 있다. |
| Exp. 3 · Optimization | PARTIAL | Poisson rate·likelihood 구성, MLEM/OSEM, known-pose 보정, image registration이 있다. Projection residual로 pose를 추정하는 목적 함수와 optimizer의 통합이 필요하다. |
| Exp. 4 · Jacobian | PARTIAL | 고정 LOR의 image gradient를 검증했다. Rigid pose 또는 endpoint에 대한 finite-difference Jacobian과 step-size 검증이 필요하다. |
| Exp. 5 · CT-reference | PARTIAL | Synthetic activity·μ-map과 attenuation-aware prompt 경로가 있다. 실제 CT의 affine, HU-to-μ 변환 규약, CT→PET 정합 및 실측 확인이 필요하다. |

## 10. 다음 단계 · NOT TESTED

1. Exp. 0에서 기존 `compare_distribution_methods.py`와 `detect_projection_motion.py`를 재사용해 static 대조와 independent Poisson 반복을 고정한다.
2. Exp. 1에 앞서 `PWφx`를 기준 출력으로 보관하고, VRP 축·detector endpoint·ring pair·FOV 경계 규칙을 `Mφ` 검증 케이스에 명시한다.
3. Exp. 4의 첫 pose-gradient 기준은 ± perturbation의 중앙 차분으로 두고, translation과 rotation의 step-size 민감도를 따로 확인한다.

Phase 0 재실행은 Docker 안의 프로젝트 루트에서 다음 명령을 사용한다. [검증 스크립트](phase0/smoke.py)

```bash
conda activate pet_motion
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python -m reports.phase0.smoke reports/phase0/results
```
