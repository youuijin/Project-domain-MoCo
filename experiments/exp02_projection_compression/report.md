# Experiment 2 · Motion-sensitive projection compression

The experiment reuses the validated Vision 600 non-TOF geometry, the two standard phantoms and representative poses from the archived 60-second Sudden, Gradual and Complex motion. It includes six single-axis conditions and three independently seeded static combined poses. Ground truth is used for data generation and scoring. Reconstruction and learning are outside this experiment.

## A. Exact sparse continuous baseline

The sparse objective uses a full sensitivity inner product and projects only the occupied LORs of the warped image. One optimization unit is 1 mm along an axis or 1 degree about a fixed axis (extrinsic XYZ). Bounded L-BFGS-B uses 0.04-unit numerical differences, with a deterministic feasibility poll if the starting point has infinite likelihood. The pure model preserves positive-observed/zero-expected conflicts. The controlled model allocates 0.2% of expected stationary counts uniformly over valid LORs and includes it in draws and predictions. All estimates retain the best finite candidate seen, including when the optimizer stops by evaluation budget. Convergence counts below use the optimizer's stop criterion. Feature initialization uses the corresponding Exp. 1 phantom calibration and stationary feature baseline.

| Background | Initialization | Converged / trials | Finite / trials | Median TRE (mm) | Median evaluations | Median optimization (s) |
|---:|---|---:|---:|---:|---:|---:|
| 0% | identity | 3/24 | 14/24 | 1.374 | 77.5 | 0.322 |
| 0% | cod | 6/24 | 21/24 | 0.227 | 141 | 0.621 |
| 0% | jacobian | 4/24 | 24/24 | 0.101 | 155 | 0.675 |
| 0.2% | identity | 2/24 | 24/24 | 0.130 | 113 | 0.559 |
| 0.2% | cod | 3/24 | 24/24 | 0.081 | 148 | 0.742 |
| 0.2% | jacobian | 1/24 | 24/24 | 0.100 | 162 | 0.746 |

## B/C. Geometry-aware sums and information

Adjacent radial and angular pooling aligns with the calibrated detector-pair table. Angular sums use native view blocks inside one half-turn and never wrap across the seam. The signed radial convention and endpoint orientation stay those of the calibrated descriptor. The lists exclude virtual detector slots from valid-bin and background counts. The native grid has 1,327,872,000 slots and 1,204,448,000 valid LORs. Adjacent valid radial samples are nonuniform (about 0.74–1.60 mm apart), and axial ring spacing spans about 3.20–4.23 mm. Axial midpoint uses an 8 mm physical bucket with exact signed ring difference retained. Signed-ring grouping preserves measured midpoint coordinates to 0.001 mm and groups four adjacent ring differences on each side of zero; the direct class remains separate. Midpoint SSRB sums oblique and direct LORs at their nearest 4 mm midpoint, with unit weight. It provides a disjoint axial aggregation and does not include obliquity correction. Combined uses 4×4 angular/radial, 8 mm midpoint and signed groups of 8. Combined strong uses 8×8, 16 mm and signed groups of 16.

Central differences use 0.5 mm/degree around the stationary pose. The full native Jacobian is streamed in eight-view slabs. The nominal information matrix is for 300k counts with the same 0.2% positive background. Strict numerical rank uses 1e-8 of the largest eigenvalue, and effective rank uses 1e-3. CRLB entries are in scaled parameter units and are blank when full rank is lost. Pure zero bins and pure zero bins with a nonzero central derivative are listed separately. Occupancy is the model expectation $\sum_i (1-e^{-\lambda_i})$, including virtual slots only as structural zeros. COD + covariance uses the Exp. 1 feature Jacobian and independent H0 noise covariance, and is listed as a feature-information approximation rather than a Poisson partition.

| Phantom | Coarsening | Bin compression | Mean translation retention | Mean rotation retention | Effective rank |
|---|---|---:|---:|---:|---:|
| Shepp–Logan | radial_x8 | 7.26× | 0.323 | 0.164 | 6 |
| Shepp–Logan | angular_x8 | 7.24× | 0.807 | 0.794 | 6 |
| Shepp–Logan | axial_midpoint | 2.35× | 0.501 | 0.468 | 6 |
| Shepp–Logan | signed_ring_difference | 1.68× | 0.995 | 0.997 | 6 |
| Shepp–Logan | midpoint_ssrb | 96.97× | 0.488 | 0.469 | 6 |
| Shepp–Logan | combined | 233.37× | 0.143 | 0.124 | 6 |
| Shepp–Logan | combined_strong | 3114.28× | 0.061 | 0.056 | 6 |
| BrainWeb 04 | radial_x8 | 7.26× | 0.553 | 0.503 | 6 |
| BrainWeb 04 | angular_x8 | 7.24× | 0.956 | 0.913 | 6 |
| BrainWeb 04 | axial_midpoint | 2.35× | 0.790 | 0.665 | 6 |
| BrainWeb 04 | signed_ring_difference | 1.68× | 0.993 | 0.989 | 6 |
| BrainWeb 04 | midpoint_ssrb | 96.97× | 0.732 | 0.464 | 6 |
| BrainWeb 04 | combined | 233.37× | 0.581 | 0.437 | 6 |
| BrainWeb 04 | combined_strong | 3114.28× | 0.370 | 0.188 | 6 |

## D. Matched compressed estimation

At each count level all representations derive from the same noisy observation. The compressed preservation benchmark evaluates exact aggregated rates for a common bank of 33 candidates. That bank is declared independently of the GT poses; its finite resolution limits the achieved TRE. These evaluations still use forward projection. The original baseline uses continuous sparse optimization. The finite bank gives a controlled contrast across all compression levels at identical candidate poses. It does not give a like-for-like continuous optimization speed comparison. Exact continuous compressed optimization is evaluated for the selected representation in E.

| Phantom | Target counts | Exact sparse Jacobian-initialized median TRE | Combined grid median TRE | Strong grid median TRE | Feature median TRE |
|---|---:|---:|---:|---:|---:|
| Shepp–Logan | 30,000 | 0.399 | 1.364 | 1.364 | 3.608 |
| Shepp–Logan | 300,000 | 0.104 | 1.364 | 1.364 | 5.087 |
| Shepp–Logan | 1,500,000 | 0.053 | 1.274 | 1.274 | 1.966 |
| BrainWeb 04 | 30,000 | 0.436 | 1.678 | 1.999 | 3.989 |
| BrainWeb 04 | 300,000 | 0.110 | 1.510 | 1.510 | 5.169 |
| BrainWeb 04 | 1,500,000 | 0.081 | 1.510 | 1.510 | 4.029 |

## E. Local rate approximation and acceleration

The local representation is selected by largest worst-axis information retention among cached compressions with at least 160× bin reduction. The unconstrained linear approximation is evaluated as a diagnostic and never used where it gives negative Poisson means. The accelerated objective uses $\lambda_0\exp[\mathrm{asinh}((J\delta)/\lambda_0)]$ on valid bins. It is positive and matches the precomputed value and derivative at identity. The local optimization uses a box of ±2 units, and applies the same direct-search budget, initialization and bounds to exact sparse, exact compressed and the local objective. The controlled comparison uses the first independent combined pose and 300k events for each phantom. The ±0.5, ±1, ±2 and ±5 probes characterize extrapolation even outside this trust region.

| Phantom | Representation | Method | TRE (mm) | Seconds | Evaluations |
|---|---|---|---:|---:|---:|
| Shepp–Logan | original | exact_sparse_trust_region | 1.196 | 0.163 | 37 |
| Shepp–Logan | combined | exact_compressed_continuous | 1.196 | 9.103 | 37 |
| Shepp–Logan | combined | local_positive_jacobian | 1.600 | 0.173 | 37 |
| BrainWeb 04 | original | exact_sparse_trust_region | 2.035 | 0.171 | 37 |
| BrainWeb 04 | combined | exact_compressed_continuous | 2.035 | 13.849 | 37 |
| BrainWeb 04 | combined | local_positive_jacobian | 2.035 | 0.176 | 37 |

| Phantom | Comparator | Break-even frames | Shared precomputation (s) | Cached local model (GiB) |
|---|---|---:|---:|---:|
| Shepp–Logan | exact_compressed_continuous | 6 | 45.819 | 0.135 |
| Shepp–Logan | exact_sparse_trust_region | none | 45.819 | 0.135 |
| BrainWeb 04 | exact_compressed_continuous | 4 | 46.385 | 0.135 |
| BrainWeb 04 | exact_sparse_trust_region | none | 46.385 | 0.135 |

Break-even uses the full measured shared Fisher/local precomputation as a conservative one-time cost. Projected cumulative values use measured single-frame timings per method. They describe this hardware and budget and do not imply that changing the image-domain reference costs nothing. Persistent local memory is the selected reference/Jacobian buffer; runtime CSV memory records are checkpoints and not a device peak trace.

## Files

- [Compression and occupancy](compression_statistics.csv)
- [Fisher matrices, rank, CRLB and worst direction](information_analysis.csv)
- [Motion estimates](motion_estimation.csv)
- [Optimization and GPU memory](optimization_runtime.csv)
- [Local approximation probes](jacobian_approximation.csv)
- [Break-even calculation](break_even.csv)
- [Pilot validation](pilot_verified/pilot_validation.json)

- [01 physical grouping](figures/01_physical_grouping.png)
- [02 count density](figures/02_count_density.png)
- [03 sensitivity maps](figures/03_sensitivity_maps.png)
- [04 fisher matrices](figures/04_fisher_matrices.png)
- [04b fisher values](figures/04b_fisher_values.png)
- [05 information spectra](figures/05_information_spectra.png)
- [06 information retention](figures/06_information_retention.png)
- [07 compression vs tre](figures/07_compression_vs_tre.png)
- [08 initialization](figures/08_initialization.png)
- [09 convergence](figures/09_convergence.png)
- [10 runtime](figures/10_runtime.png)
- [11 local model accuracy](figures/11_local_model_accuracy.png)
- [12 break even](figures/12_break_even.png)
