# 표준 PET 시뮬레이션 환경

**Siemens Biograph Vision 600**을 기준으로 한 검출기 배열은 [scanner 설정](../configs/scanner.json)에 있다. [검증 보고서](vision600/reports/simulation_environment.md)와 [검출기·LOR 좌표](vision600/reports/detector_and_vrp_coordinates.npz)는 같은 설정에서 생성했다.

| 항목 | 결과 |
|---|---|
| Scanner geometry | [검출기 배열](vision600/figures/scanner/05_scanner_geometry.png) · [phantom 배치](vision600/figures/scanner/06_phantom_scanner_configuration.png) · [LOR와 plane](vision600/figures/scanner/07_lor_and_plane_geometry.png) · [3D sensitivity](vision600/figures/scanner/08_sensitivity_coverage.png) |
| Projection | [noise-free 시각화](vision600/figures/projection/09_reference_sinograms.png) · [ring difference별 비교](vision600/figures/projection/09b_ring_difference_groups.png) · [count 조건별 sinogram](vision600/figures/projection/10_count_dependent_sinograms.png) |
| Count validation | [0.1–600초 보고서](vision600/count_validation/count_validation.md) · [조건별 CSV](vision600/count_validation/count_statistics.csv) · [plane별 CSV](vision600/count_validation/plane_counts.csv) |
| MLEM | [1초](vision600/reconstruction_preview/1s/mlem_comparison.png) · [1초와 600초 비교](vision600/reconstruction_preview/600s/mlem_comparison.png) · [Phase 1과 600초 비교](vision600/reconstruction_preview/600s/phase1_vs_vision600.png) · [2D noise-free 진단](vision600/reconstruction_preview/direct_plane/direct_plane_comparison.png) |

## 재현

Docker `euijin_docker2`의 기존 `pet_motion` 환경에서 실행한다. 각 셀은 동일한 작업 디렉터리와 생성 경로를 사용한다.

```bash
conda activate pet_motion
export CUDA_PATH=/usr/local/cuda-12.6
export CUPY_ACCELERATORS=
python -m simulation_environment.prepare --output /tmp/pet-vision600
python -m simulation_environment.validate --output /tmp/pet-vision600
python -m simulation_environment.visualize --output /tmp/pet-vision600
python -m simulation_environment.count_validation --root /tmp/pet-vision600 --output /tmp/pet-vision600/count_validation
python -m simulation_environment.reconstruct_preview --root /tmp/pet-vision600 --duration-s 1
python -m simulation_environment.reconstruct_preview --root /tmp/pet-vision600 --duration-s 600 --compare-with /tmp/pet-vision600/reconstruction_preview/1s
```

`validate geometry`와 `validate projections`를 따로 실행할 수 있다. Projection과 reconstruction은 GPU에서 LOR를 view batch로 나눠 계산한다. Float32 기준 VRP 한 개는 약 5.31 GB다. Count 검증과 600초 미리보기는 bin 단위 Poisson draw를 사용한다.

`simulation.py`의 `sinogram`, `static`, `dynamic`은 Vision을 기본 scanner로 사용한다. `shepp`와 `brainweb`은 각각 표준 Shepp–Logan과 BrainWeb 04를 읽는다. `static`과 `dynamic`의 기본 기대 count는 300,000/s × 노출 시간이다. 별도로 count를 넘기면 해당 실험 값을 사용한다. `--scanner phase1`로 예전 Phase 1 검출기와 phantom 입력 규약을 선택할 수 있다.

[이전 256/ring 결과](reports/phase1_simulation_environment.md)에는 기존 geometry, projection, count validation, reconstruction preview의 링크가 있다.
