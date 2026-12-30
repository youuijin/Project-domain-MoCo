# Phase 1 · 공통 PET 시뮬레이션 환경

**검증 결과 · PASS.** Shepp–Logan과 BrainWeb subject 04를 공통 **160 × 160 × 160, 2 mm RAS+** 격자에 구성했다. 두 phantom의 기준 projection은 동일한 **256 detectors/ring, 32 rings, MRD 31** scanner에서 실행했다. 기준 영상과 36개 stress pose에서 양의 activity voxel 전체가 양의 기하학적 sensitivity를 보였다. 5개 노출 시간에서 phantom별 count scaling과 Poisson 추출 10건을 검증했다.

기존 Exp. 0 전용 코드와 결과를 [archive/exp00_previous](../../archive/exp00_previous/report.md)로 이동했다. [Phase 0 환경 검증](../../reports/environment_validation.md), 공통 projection·motion·physics·복원 모듈, 원본 phantom 데이터는 보존했다. 이번 검증에는 GATE, AI 학습, list-mode 전개, 복원 및 motion 검출·추정·보정 평가를 포함하지 않았다.

## 1. 하드웨어와 소프트웨어

| 항목 | 실제 환경 |
|---|---|
| Docker / OS | `euijin_docker2`, Ubuntu 20.04.6 LTS, Linux 5.15.0-163-generic |
| CPU / RAM | Intel Xeon W7-3565X, 32 cores / 64 logical CPUs, 컨테이너에서 보이는 RAM 1.0 TiB |
| GPU | NVIDIA RTX A6000 4장 중 device 0 한 장. 장당 49,140 MiB |
| CUDA | NVIDIA driver 560.35.05, CUDA driver API 12.6, CuPy runtime 12.9 |
| 환경 | 기존 Conda `pet_motion`, Python 3.12.16, CuPy 14.3.0, `parallelproj` 3.0.0 / core 3.1.0 |
| 수치 및 I/O | NumPy 2.5.5, SciPy 1.18.1, nibabel 5.5.0. 새 패키지 설치 없음 |

[장치·패키지·실행 기록](environment_validation.json)

## 2. Phantom 원본과 선택 기준

- **Shepp–Logan**은 `data/shepp_logan/shepp_logan_3d_activity.nii.gz`와 대응하는 `shepp_logan_3d_mu_per_mm.nii.gz`를 사용했다. 이 파일은 기존 [prepare_shepp_logan.py](../../phantom.py)의 로컬 3D 준비 경로에서 만들어진 padded geometric phantom이다. 기존 비대칭 구조를 보존하고 voxel matrix 확대 대신 물리 좌표를 **0.63911배** 등방 축소해 목표 activity support 약 1,200 mL에 맞췄다.
- **BrainWeb**은 로컬에 있는 subjects 04·05·06·18 중 **04**의 `data/brainweb/subject_04.bin.gz`, `subject_04_activity.nii.gz`, `subject_04_mu_per_mm.nii.gz`를 사용했다. Raw는 headerless little-endian uint16의 **crisp anatomical label map**이다. `(z,y,x)=(362,434,362)`, 0.5 mm isotropic, 물리 FOV를 x/y/z로 쓰면 **181 × 217 × 181 mm**다. 조직 ID는 packed 값의 상위 nibble을 사용한다(`raw >> 4`; 예를 들어 145는 class 9). 이 subject의 로컬 입력에는 MRI intensity와 fuzzy membership volumes가 없다. [BrainWeb 조직 정의](https://brainweb.bic.mni.mcgill.ca/anatomic_normal_20.html), [BrainWeb mMR 변환](https://pet-mr.github.io/brainweb/), [패키지 label decoder 및 FDG 정의](https://github.com/casperdcl/brainweb/blob/f2b110fbfdb8b7d4dbc4f40368a93b239d71355a/brainweb/utils.py)

BrainWeb의 원본 label 파일에는 NIfTI affine이 없어 기존 activity export affine과 legacy resize의 embedded ROI 중심으로 native label의 scanner-local affine을 복원했다. Legacy FDG tissue 값을 label에 매핑하고 해당 ROI의 resampling을 재현한 결과 로컬 activity와 상대 L2 차이 **0.0**이었다. Native label은 원래 0.5 mm 간격을 유지하고, 표준 label은 해당 좌표에서 nearest neighbor로 옮겼다. 기존 activity와 μ-map은 RPS 저장 축을 NIfTI affine으로 RAS+로 재배열한 뒤 선형 보간했다. [BrainWeb 파일 provenance와 affine](../phantoms/brainweb/metadata.json), [전체 12개 조직의 용적](brainweb_tissue_volumes.csv)

## 3. BrainWeb activity와 attenuation

기존 BrainWeb 준비 경로인 `phantom.download_subject()`는 crisp label에 `brainweb.FDG` 및 `brainweb.Mu`를 적용하고 mMR 격자로 resize 및 padding한다. 기존 synthetic PET activity를 그대로 입력으로 사용했다. Nominal uptake는 gray matter **128**, white matter **32**, muscle/skin class **16**, CSF 및 나머지 조직 **0**이다. 즉 GM:WM:muscle/skin은 **1:0.25:0.125**다. 기존 μ-map은 패키지의 soft tissue/bone coefficient map을 mm⁻¹로 변환한 값이다. 이번 단계에서는 μ-map을 보존한다. [기존 변환 코드](../../phantom.py), [FDG 및 μ class 정의](https://github.com/casperdcl/brainweb/blob/f2b110fbfdb8b7d4dbc4f40368a93b239d71355a/brainweb/utils.py)

각 phantom은 원본 activity peak로 나눴다. Peak 1은 phantom 내부의 상대 단위이며 서로 같은 tracer 농도를 뜻하지 않는다. 보간 후 적분량을 원래 값에 맞춰 재정규화하지 않았다. BrainWeb의 FDG-like 설정은 실측 tracer 분포가 아닌 합성 가정이다.

![BrainWeb native 및 standardized label, masks, 합성 activity 및 μ-map](../figures/phantom/03_brainweb_tissue_maps.png)

## 4. 두 Phantom의 통합 물리 파라미터

| 파라미터 | Shepp–Logan 원본 → 표준 | BrainWeb 기존 PET → 표준 |
|---|---|---|
| Image matrix | 148³ → 160³ | 344 × 344 × 127 → 160³ |
| Voxel spacing (mm) | 2 × 2 × 2 → 2 × 2 × 2 | 2.0863 × 2.0863 × 2.0312 → 2 × 2 × 2 |
| 전체 image FOV (mm) | 296³ → 320³ | 717.69 × 717.69 × 257.96 → 320³ |
| 원본 저장 axis orientation | RAS → RAS | RPS → RAS |
| Origin (첫 voxel 중심, mm) | (−147, −147, −147) → (−159, −159, −159) | RAS로 읽은 원본 (−357.80, −357.80, −127.97) → (−159, −159, −159) |
| 물리 스케일 / 배치 | 등방 0.63911배, 원점 유지 | **1.0배**, +14 mm Superior 평행이동 |
| Activity bounding extent (mm) | 176 × 204 × 232 → **112 × 132 × 148** | 181.51 × 216.98 × 174.68 → **182 × 220 × 178** |
| 표준 support voxel edge 범위 (mm) | x [−56,56], y [−66,66], z [−74,74] | x [−92,90], y [−110,110], z [−78,100] |
| Activity-positive support (mL) | 4,410.72 → **1,202.24** | 2,883.83 → **3,683.66** |
| 양의 activity voxels | 551,340 → 150,280 | 326,185 → 460,457 |
| Intensity 범위 / 평균, 원본 peak 기준 | [0,1] → [0,1]; grid 평균 0.02970 → 0.00614, support 평균 0.17461 → 0.16737 | [0,1] → [0,1]; grid 평균 0.00937 → 0.03797, support 평균 0.43154 → 0.33778 |
| Integrated activity (a.u.·mL) | 770.16 → 201.22 | 1,244.48 → 1,244.28 |
| Activity-weighted centroid (RAS mm) | (−2.12, 6.15, −0.73) → (−1.35, 3.93, −0.47) | (−1.30, −1.14, −11.82) → (−1.30, −1.15, 2.17) |
| 해부학적 GM+WM (mL, raw label → 표준 label) | 해당 없음 | **1,610.51 → 1,611.38** |
| 해부학적 head, 달리 말해 non-background tissue (mL) | 해당 없음 | **3,877.46 → 3,862.15** |
| 표준 rotation center (mm) | (0, 0, 0) | (0, 0, 0) |

Shepp–Logan의 물리적 축소에 따른 적분량 감소를 \(s^3\)으로 계산한 뒤 보간 편차는 **+0.081%**였다. BrainWeb의 물리 크기는 유지했고 적분량 편차는 **−0.016%**였다. BrainWeb의 activity-positive support는 두 번의 해상도 격자(legacy mMR → 2 mm) 사이에서 선형 보간하면서 작은 양의 경계값이 추가되는 strict \(x>0\) 정의에 민감하다. GM+WM 및 head 부피는 최근접 라벨로 별도로 집계했다. 전체 image FOV, 해부학적 조직 용적, 양의 activity support를 서로 구분한다. [전체 phantom 표](phantom_parameters.csv), [Shepp–Logan 상세](../phantoms/shepp_logan/metadata.json), [BrainWeb 상세](../phantoms/brainweb/metadata.json)

![공통 물리 스케일에서 비교한 표준 Phantom](../figures/phantom/02_common_space_comparison.png)

## 5. 공통 좌표, clipping 및 coverage

| 목표/가정 | 적용 및 실제 검사 |
|---|---|
| 목표 128³, 256 mm FOV | **160³, 320 mm**로 변경. BrainWeb의 기준 배치에서 최대 이동·회전을 합친 y 범위는 약 −144.18~+145.50 mm였으므로 128³의 ±128 mm로는 부족하다. |
| 목표 2 mm isotropic, voxel-center origin | 적용. Grid center 0, origin (−159, −159, −159) mm, voxel edges ±160 mm. 두 volume의 NIfTI는 같은 RAS+ affine이다. |
| 목표 최대 translation 20 mm, 최대 rotation 15° | 이동 벡터 norm ≤20 mm와 net rotation angle ≤15°를 동시에 허용했다. 모든 축의 Euler 각이 각각 15°인 합성 회전은 이 범위에 포함된다고 가정하지 않았다. |
| 배치 선택 | BrainWeb에 +14 mm Superior 이동을 적용해 비대칭 z 지지 영역과 최대 motion의 양 끝 범위를 axial scanner 중심에 배치했다. Anatomy 자체에는 scaling을 적용하지 않았다. |
| Analytic object envelope | 두 phantom의 양의 activity voxel 중심들을 원점 기준 cone bound로 묶고 축별 ±20 mm 이동을 더했다. 영상 voxel-center 경계까지 최소 여유는 Shepp–Logan **63.99 mm**, BrainWeb **13.50 mm**다. 두 값 모두 2 mm voxel 대각선 3.46 mm보다 크다. |
| Sampled imaging 및 sensitivity coverage | Phantom당 12개 순수 최대 자세와 envelope를 실현하는 축별 6개 combined stress 자세를 resample했다. 전부 activity clipping이 없었고 최소 6 voxel의 이미지 경계 여유가 있었다. Reference와 36개 stress pose 모두에서 activity support의 **100%**가 양의 \(P^\top1_{\mathrm{valid}}\)를 보였다. |

BrainWeb의 analytic z envelope 중심 범위는 약 −122.79~+122.85 mm이고 scanner ring-center 범위는 −124~+124 mm다. 감도는 위치마다 달랐다. BrainWeb 기준 support에서 sensitivity 1백분위수는 507.27, 중앙값은 1,242.20이고 stress test의 가장 낮은 voxel sensitivity는 26.58이었다. Analytic bound는 영상 clipping을 평가한다. Sensitivity는 명시된 표본 자세에서 검증했으며 모든 연속 자세에서의 균일 감도를 뜻하지 않는다. [Stress 표본별 coverage](motion_stress_coverage.csv), [Phantom–scanner 배치 그림](../figures/scanner/06_phantom_scanner_configuration.png)

![기하학적 sensitivity 위에 그린 두 기준 activity support](../figures/scanner/08_sensitivity_coverage.png)

## 6. Scanner geometry

| 파라미터 | 목표 | 실제 / 해석 |
|---|---:|---|
| \(R_{\mathrm{det}}\) | 400 mm | regular polygon의 side 중심에서 400 mm (apothem). 실제 endpoint 중심에서 반경 400.03–401.48 mm |
| \(N_{\mathrm{side}}\times N_c\) | 256 detectors/ring | 32 × 8 = 256, 총 8,192 endpoints |
| Detector 중심 pitch | endpoint로 실측 | side 내 평균 9.849 mm, seam 평균 9.802 mm, 이웃 간 범위 9.802–9.849 mm |
| \(N_{\mathrm{ring}},\Delta z_{\mathrm{ring}},L_{\mathrm{axial}}\) | 32, 8 mm, 248 mm | 32, 8 mm, ring center −124~+124 mm |
| MRD, span, mashing | 31, 1, 1 | 모두 적용. 모든 1,024 ring pairs 수용 |
| TOF | Disabled | non-TOF |
| Transaxial detector 형상 | clinical-scale 단순 scanner | polygon across-flats 800 mm, endpoint로 정의한 signed radial 범위 −401.45~+401.45 mm |
| View sampling | endpoint로 실측 | 128 views, central normal 각도 간격 최소 1.3988°, 평균 1.40625°, 최대 1.4107° |

Radial 범위와 detector polygon 크기는 기하학적 수용 범위다. 감도와 공간 해상도를 대신하지 않는다. 이 실험의 약 9.8 mm detector-center pitch는 이 simplified geometry의 샘플링에 해당한다. 모델은 실제 Siemens Biograph Vision 600의 detector 배열, 응답 또는 calibration을 재현하지 않는다. [Scanner 실측 표](scanner_parameters.csv), [실제 endpoint 좌표](detector_and_vrp_coordinates.npz)

![Transaxial, axial, 3D scanner geometry](../figures/scanner/05_scanner_geometry.png)

## 7. Sinogram과 forward model

| 기호 | 실제 |
|---|---|
| \(N_{\mathrm{view}},N_{\mathrm{radial}},N_{\mathrm{plane}}\) | **128, 255, 1,024**, 순서 VRP |
| \(N_{\mathrm{TOF}}\) | 해당 없음. TOF 차원 없음 |
| \(N_{\mathrm{bin}},N_{\mathrm{valid}}\) | 모두 **33,423,360**. 사용한 descriptor는 동일 transaxial crystal pair를 포함하지 않았고 기하학적 invalid는 0 |
| \(N_{\mathrm{direct}},N_{\mathrm{oblique}}\) | **32**, **992** |
| 저장 형식 / 비용 | Noise-free float32, dense 배열당 **133,693,440 bytes (127.5 MiB)** |
| 유효하지만 noise-free에서 0 | Shepp–Logan 31,023,884 bins, BrainWeb 28,859,364 bins |

\(x_\phi=W_\phi x_{\mathrm{ref}},\ p_\phi=Px_\phi,\ \lambda_\phi=\alpha p_\phi,\ y_\phi\sim\mathrm{Poisson}(\lambda_\phi)\). 동일한 fully 3D non-TOF (P)를 두 phantom에 적용했다. Oblique LOR를 사용하고 attenuation, scatter, random, detector resolution model은 껐다. Noise-free projection 합은 Shepp–Logan **33,447,246** 및 BrainWeb **203,207,875** a.u.였으며 oblique contribution은 각각 **98.04%**, **98.00%**였다.

Plane은 z 단일 인덱스가 아니라 ordered ring pair다. Span 1의 순서는 signed ring difference \(0,+1,-1,\dots,+31,-31\), 각 그룹 안에서는 ring 합 증가 순이다. 예를 들어 선별한 direct plane 15의 axial midpoint는 −4 mm이며, +1 plane 47의 axial midpoint는 0 mm다. VR radial 값은 transaxial LOR의 signed perpendicular distance를 사용한다. View angle은 중앙 LOR 법선 방향이고, bin별 azimuth도 별도 배열로 제공한다. [공통 표기](mathematical_notation.md), [Sinogram 표](sinogram_parameters.csv), [Plane ↔ ring pair ↔ midpoint](ring_pair_planes.csv), [Reference NPY](../projections/)

![실제 detector endpoints, direct/oblique LOR, plane 순서](../figures/scanner/07_lor_and_plane_geometry.png)

![두 phantom의 noise-free VRP sinogram](../figures/projection/09_reference_sinograms.png)

## 8. 시간 해상도와 count statistics

\(R_{\mathrm{true}}=300,000\) counts/s는 **가정**이다. Injected activity나 물리 scanner sensitivity에서 도출한 보정값이 아니다. Phantom마다 \(\alpha=N_{\mathrm{target}}/\sum p_{\mathrm{ref}}\)를 별도로 계산했다. 향후 같은 phantom과 노출의 motion pose에는 그 reference의 \(\alpha\)를 유지한다.

| 노출 (s) | 기대 합계 | Shepp–Logan 관측 합계 | BrainWeb 관측 합계 | Shepp–Logan / BrainWeb zero bin |
|---:|---:|---:|---:|---:|
| 0.1 | 30,000 | 30,039 | 30,020 | 99.911% / 99.911% |
| 0.5 | 150,000 | 149,852 | 150,147 | 99.570% / 99.562% |
| 1 | 300,000 | 299,614 | 299,963 | 99.176% / 99.148% |
| 2 | 600,000 | 600,170 | 600,222 | 98.477% / 98.380% |
| 5 | 1,500,000 | 1,500,904 | 1,502,018 | 96.917% / 96.499% |

10개 독립 seed에서 기대 합계와 실현 count를 확인했고, 최대 절대 Poisson 표준편차 단위 오차는 1.65였다. 예를 들어 1초 Shepp–Logan의 zero bins는 geometry-invalid **0**, valid noise-free zero **31,023,884**, positive mean이지만 Poisson 0 **2,124,011**이다. 나머지 275,465 bins가 occupied였다. 각 level에서 all/valid/occupied bin당 평균, occupied bins, zero fraction, count histogram을 저장했고, physical radial·angular·axial midpoint profiles의 count 합이 관측 합계와 일치했다. Dense noisy 전체 배열은 생성 즉시 view block에서 집계하고 같은 central direct plane만 보존했다. [Count statistics](count_statistics.csv), [Histogram 및 profiles](../projections/)

![Count에 따른 비점유 bin과 expected/observed density](../figures/count_statistics/11_count_distribution_and_sparsity.png)

## 9. Motion convention 검사

Reference-to-scanner 행렬은 X/Y/Z 오른손 회전이며, 기존 extrinsic `xyz` 순서와 mm/degree 단위를 사용한다. Rotation pivot은 phantom별 centroid가 아닌 scanner 원점이다. 이미지는 inverse transform으로 resample한다. 두 phantom의 X/Y/Z +6 mm translation이 정확히 각 축의 +3 voxel로 동작함을 확인했고, X/Y/Z +5° 회전의 resampled centroid를 오른손 회전으로 독립 계산한 값과 대조했다. 14개 검증 자세에서 최대 centroid 오차는 **0.00013 mm**였다. Motion sinusoid나 검출 성능에 대한 실험은 수행하지 않았다. [자세 및 centroid 검사 표](motion_convention.csv), [수학 규약](mathematical_notation.md)

## 10. 계산 시간, 메모리 및 적용 범위

| 실행 | 측정 |
|---|---:|
| Phantom 표준화 | 9.17 s |
| Scanner metadata + sensitivity + motion coverage | 25.41 s |
| Geometric adjoint 1회와 device-to-host copy | 3.09 s |
| Shepp–Logan / BrainWeb forward 1회와 transfers | 3.785 s / 0.089 s |
| 두 기준 투영, 저장 및 10개 count/profile 검사 | 10.69 s |
| CUDA pool reserved, adjoint/forward 단계의 샘플 최대 | 908.8 MiB |
| Projection 검증 프로세스 최대 RSS | 868.2 MiB |

첫 forward와 두 번째 forward의 조건이 다르다. 첫 호출은 LOR endpoint cache를 구성하며 두 번째 phantom은 같은 projector/cache를 재사용했다. 이 숫자는 phantom 간 속도 비교가 아니다. Pool 값은 측정 시점의 CuPy 예약 메모리이며, 전체 GPU process peak나 CUDA context를 포함한 VRAM 사용량이 아니다. 이번 결과는 기하 및 상대 count 검증에 해당한다. Clinical detector response, attenuation 적용 시의 count 분포, TOF, scatter, random, 장비 calibration은 이후 검증 범위다.

## 11. 재사용과 그림 목록

공통 [phantom 설정](../../configs/phantom.json), [scanner 설정](../../configs/scanner.json), [simulation 설정](../../configs/simulation.json)을 사용한다. 이후 실험의 기준 입력은 공통 NIfTI, phantom별 reference VRP NPY, ring-pair table이다.  `projection.build_standard_projector()`는 기존 `projection.make_projector()`를 호출한다. [Phase 1 실행 방법](../README.md), [표준 Phantom](../phantoms/), [Reference projection](../projections/)

| 그림 | PNG | 주요 벡터 출력 |
|---|---|---|
| 1 · 원본 및 표준 Phantom | [PNG](../figures/phantom/01_original_and_standardized.png) | [PDF](../figures/phantom/01_original_and_standardized.pdf) |
| 2 · 동일 물리 스케일의 Phantom | [PNG](../figures/phantom/02_common_space_comparison.png) | [PDF](../figures/phantom/02_common_space_comparison.pdf) |
| 3 · BrainWeb tissue와 activity | [PNG](../figures/phantom/03_brainweb_tissue_maps.png) | |
| 4 · 물리적 범위와 용적 | [PNG](../figures/phantom/04_physical_dimensions.png) | [PDF](../figures/phantom/04_physical_dimensions.pdf) |
| 5 · Scanner geometry | [PNG](../figures/scanner/05_scanner_geometry.png) | [PDF](../figures/scanner/05_scanner_geometry.pdf) |
| 6 · Phantom–scanner 배치 | [PNG](../figures/scanner/06_phantom_scanner_configuration.png) | |
| 7 · LOR 및 plane index | [PNG](../figures/scanner/07_lor_and_plane_geometry.png) | [PDF](../figures/scanner/07_lor_and_plane_geometry.pdf) |
| 8 · Sensitivity | [PNG](../figures/scanner/08_sensitivity_coverage.png) | [PDF](../figures/scanner/08_sensitivity_coverage.pdf) |
| 9 · Noise-free sinograms | [PNG](../figures/projection/09_reference_sinograms.png), [ring-difference 그룹](../figures/projection/09b_ring_difference_groups.png) | [그룹 PDF](../figures/projection/09b_ring_difference_groups.pdf) |
| 10 · Count별 sinogram | [PNG](../figures/projection/10_count_dependent_sinograms.png) | |
| 11 · Count sparsity | [PNG](../figures/count_statistics/11_count_distribution_and_sparsity.png) | [PDF](../figures/count_statistics/11_count_distribution_and_sparsity.pdf) |
| 12 · Motion convention | [Shepp–Logan](../figures/motion_convention/12_motion_convention_shepp_logan.png), [BrainWeb](../figures/motion_convention/12_motion_convention_brainweb.png) | |
| 추가 · Count profiles | [PNG](../figures/count_statistics/13_count_profiles.png) | [PDF](../figures/count_statistics/13_count_profiles.pdf) |

Figure 1–4의 연속 영상은 원본 및 표준 NIfTI/label, Figure 5–8은 endpoint NPZ와 sensitivity NIfTI를 사용한다. Figure 9–11은 동일 VRP 축으로 저장한 reference NPY, count statistics 및 `display_planes.npz`에서 그렸다. 동일 count의 두 phantom에서 같은 color scale을 사용한다. Figure 12는 각 pose의 중앙 검사 단면과 물리 centroid로 만든다. 모든 PNG는 300 dpi로 저장했다.
