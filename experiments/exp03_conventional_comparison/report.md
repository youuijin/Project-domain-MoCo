# Experiment 3 · Conventional and projection-domain motion estimation

At 300k moving counts with a reconstructed PET reference, exact sparse optimization took 0.451 s/frame at 0.211 mm median TRE, compared with 0.058 s/frame and 0.623 mm for development-selected MLEM plus registration. Additional median time/error pairs were OSEM 0.060 s / 0.551 mm, LowRes 0.050 s / 0.876 mm, Backprojection 0.051 s / 2.993 mm.

This pilot summary covers 2 completed phantom shards on the unchanged Vision 600 non-TOF geometry. The main true-only experiment uses eight static conditions and five independent draws per count and phantom. A separate test across translation, rotation and combined motion uses 0.2% uniform synthetic background. Three archived trajectory poses are evaluated as held poses at 300k, one draw per phantom, and excluded from the main summaries. R0 uses the simulated image as an oracle. R1 uses an independent stationary 9M expected-count MLEM reference. Each comparison uses the same moving observation in every eligible method and both reference conditions.

The R1 sparse model uses the measured reference image in its reconstructed count scale and rescales by the nominal reference and moving exposures. It does not use the GT intensity or a GT reference mask. The Jacobian is recomputed from that reference. The Oracle feature Jacobian is reused from Exp. 1. Background is a support-control condition and is not a physical contamination study. No attenuation, scatter, random coincidence, TOF or final motion-corrected reconstruction is included.

## Method selection and timing

Two held-out controlled-background BrainWeb development samples selected NCC with centroid initialization, GPU registration at two resolutions and lbfgs for the exact sparse objective. The B1 display configuration uses 2 iterations, OSEM uses 2 interleaved subsets × 2 iterations, and low-resolution MLEM uses 2 iterations (primary 3 mm nominal). The independent pilot retains the entire B1 checkpoint curve and all three nominal low resolutions.

Low-resolution grids keep the exact 320 mm FOV. The 3, 4 and 6 mm nominal spacings become approximately 2.991, 4.000 and 5.926 mm. OSEM uses a separate full valid-LOR sensitivity for each subset. The timing benchmark runs the existing EM updates with a GPU-resident occupied-bin numerator and cached sensitivities for both MLEM and OSEM. Registration samples fixed physical reference points and directly maps reference coordinates to the moving scanner. The same GPU registration is used for B1–B4. Registration uses trilinear interpolation, a fixed-reference mask above 5.5% of smoothed peak intensity, up to 9,000 samples per level, 3.5 and 1.8 mm Gaussian scales, and bounds of ±18 mm and ±18°. L-BFGS-B uses a 0.05 mm/degree finite-difference step, relative objective tolerance 1e-10, projected gradient tolerance 2e-6, and up to seven line-search steps. Registration budgets are 43 and 57 objective evaluations at the two levels. The projected likelihood uses a 100-evaluation budget, with a 22-evaluation matched dense/sparse benchmark.

The scanner sensitivity is loaded from the validated environment. Reference pyramids and subset sensitivities are reused and their setup costs are listed separately.

Repeated timings use GPU 2 sequentially, float32 image/projector data, float64 count totals and CUDA synchronization at measured boundaries. SciPy optimizer logic runs on CPU with OMP/OpenBLAS limited to two threads. CUDA projectors were warmed before measurement. Runtime components include any transfer intrinsic to the call. The transfer column is reserved for standalone transfers. The reconstruction and registration images stay on the GPU. CPU model is Intel Xeon w7-3565X. GPU model and checkpoint allocation are stored separately. GPU utilization was checked for card selection and is not a per-trial profile. Per-frame times sum the timed algorithm components from a common occupied-bin input. Acquisition binning, pilot disk I/O and one-time setup are outside those times. In these pilot runs, EM support-mask and denominator allocation fell between the preprocessing and iterative timing intervals. The runner now includes these allocations in preprocessing. Setup is included in the cumulative figures. Simulation and reference sampling are independently timed.

## R1 true-only comparison and robustness

| Count | Method | Median TRE (mm) | P95 TRE (mm) | Median frame (s) | Finite / total | ≤1 mm |
|---:|---|---:|---:|---:|---:|---:|
| 30,000 | B1_MLEM · i2 | 1.571 | 3.220 | 0.046 | 80/80 | 11% |
| 30,000 | B2_OSEM · s2_i2 | 1.290 | 2.944 | 0.047 | 80/80 | 14% |
| 30,000 | B3_LowRes · 3mm_i2 | 1.764 | 3.181 | 0.042 | 80/80 | 9% |
| 30,000 | B4_Backprojection · normalized | 3.063 | 5.710 | 0.045 | 80/80 | 29% |
| 30,000 | B5_Feature · regularized_ls | 2.483 | 6.152 | 0.001 | 80/80 | 9% |
| 30,000 | B7_Sparse · identity | 0.463 | 1.356 | 0.374 | 80/80 | 91% |
| 30,000 | B8_FeatureSparse · jacobian | 0.481 | 0.980 | 0.376 | 80/80 | 95% |
| 300,000 | B1_MLEM · i2 | 0.623 | 3.388 | 0.058 | 80/80 | 69% |
| 300,000 | B2_OSEM · s2_i2 | 0.551 | 1.725 | 0.060 | 80/80 | 85% |
| 300,000 | B3_LowRes · 3mm_i2 | 0.876 | 3.577 | 0.050 | 80/80 | 61% |
| 300,000 | B4_Backprojection · normalized | 2.993 | 5.692 | 0.051 | 80/80 | 35% |
| 300,000 | B5_Feature · regularized_ls | 1.025 | 2.402 | 0.002 | 80/80 | 49% |
| 300,000 | B7_Sparse · identity | 0.211 | 0.933 | 0.451 | 80/80 | 95% |
| 300,000 | B8_FeatureSparse · jacobian | 0.193 | 0.385 | 0.451 | 80/80 | 100% |
| 1,500,000 | B1_MLEM · i2 | 0.544 | 3.453 | 0.101 | 80/80 | 68% |
| 1,500,000 | B2_OSEM · s2_i2 | 0.212 | 3.734 | 0.105 | 80/80 | 79% |
| 1,500,000 | B3_LowRes · 3mm_i2 | 0.862 | 3.685 | 0.084 | 80/80 | 60% |
| 1,500,000 | B4_Backprojection · normalized | 2.792 | 5.701 | 0.079 | 80/80 | 36% |
| 1,500,000 | B5_Feature · regularized_ls | 0.708 | 1.800 | 0.012 | 80/80 | 70% |
| 1,500,000 | B7_Sparse · identity | 0.165 | 0.860 | 0.703 | 80/80 | 96% |
| 1,500,000 | B8_FeatureSparse · jacobian | 0.111 | 0.273 | 0.711 | 80/80 | 100% |

Median and tail errors summarize finite estimates. Success fractions keep failed trials in their denominator. The 0.5/1/2 mm TRE operating points are research thresholds. Matched timing compares fastest observed configurations when both method classes reach at least 80% success. Configuration sweeps and Pareto fronts are descriptive. The primary rows above were chosen from development settings.

At 30,000 counts, one or both classes fell below 80% success at 1 mm TRE.
At 300,000 counts and the 1 mm operating point, the fastest eligible image configuration was B2_OSEM / s2_i2 at 0.060 s and the projection configuration was B8_FeatureSparse / jacobian at 0.451 s (image/projection 0.13×).
At 1,500,000 counts and the 1 mm operating point, the fastest eligible image configuration was B1_MLEM / i5 at 0.140 s and the projection configuration was B7_Sparse / identity at 0.703 s (image/projection 0.20×).
At 300,000 counts and 2 mm, B2_OSEM reached 95.0% success in 0.060 s and B5_Feature reached 87.5% in 0.002 s.
At 1,500,000 counts and 0.5 mm, B1_MLEM reached 86.2% success in 0.201 s and B7_Sparse reached 87.5% in 0.703 s.

At 30k, B8_FeatureSparse/jacobian had the highest observed ≤1 mm success among the development-selected configurations (95%).

## Reference fidelity and computational bottlenecks

B1_MLEM at 300k had finite-estimate median TRE 0.607 mm with R0 and 0.623 mm with R1. The finite-trial rates were 100% and 100%.
B4_Backprojection at 300k had finite-estimate median TRE 3.249 mm with R0 and 2.993 mm with R1. The finite-trial rates were 100% and 100%.
B5_Feature at 300k had finite-estimate median TRE 0.860 mm with R0 and 1.025 mm with R1. The finite-trial rates were 100% and 100%.
B7_Sparse at 300k had finite-estimate median TRE 0.139 mm with R0 and 0.211 mm with R1. The finite-trial rates were 41% and 100%.
B8_FeatureSparse at 300k had finite-estimate median TRE 0.114 mm with R0 and 0.193 mm with R1. The finite-trial rates were 100% and 100%.
The largest median component of B1_MLEM at R1 300k was registration (0.043 s).
The largest median component of B3_LowRes at R1 300k was registration (0.041 s).
The largest median component of B4_Backprojection at R1 300k was registration (0.043 s).
The largest median component of B7_Sparse at R1 300k was optimization (0.446 s).
The largest median component of B8_FeatureSparse at R1 300k was optimization (0.444 s).

| R1 true-only reference | Measured counts | Forward-projected counts | 20 MLEM updates (s) | Jacobian (s) |
|---|---:|---:|---:|---:|
| shepp_logan | 8,997,550 | 8,997,549.9 | 1.334 | 16.778 |
| brainweb | 9,000,974 | 9,000,974.5 | 1.438 | 16.781 |

| Mixed counts, R1 | Method | 120 frames, measured sum (s) | 600 frames, estimated (s) |
|---|---|---:|---:|
| shepp_logan | B1_MLEM | 9.82 | 42.57 |
| shepp_logan | B2_OSEM | 12.17 | 46.02 |
| shepp_logan | B5_Feature | 22.90 | 25.47 |
| shepp_logan | B7_Sparse | 59.25 | 289.71 |
| shepp_logan | B8_FeatureSparse | 83.68 | 329.39 |
| brainweb | B1_MLEM | 10.12 | 43.60 |
| brainweb | B2_OSEM | 12.42 | 46.84 |
| brainweb | B5_Feature | 23.02 | 25.58 |
| brainweb | B7_Sparse | 63.47 | 310.35 |
| brainweb | B8_FeatureSparse | 81.12 | 316.09 |

## Optimization and follow-up hypotheses

At R0 300k and 0% uniform background, B7_Sparse/identity had 41% finite outcomes, 12% formal convergence, 24% evaluation-budget exits, 52.4% non-finite objective evaluations, and 0.165 s median runtime at 0.139 mm median TRE.
At R0 300k and 0% uniform background, B8_FeatureSparse/cod had 84% finite outcomes, 21% formal convergence, 62% evaluation-budget exits, 19.7% non-finite objective evaluations, and 0.450 s median runtime at 0.140 mm median TRE.
At R0 300k and 0% uniform background, B8_FeatureSparse/jacobian had 100% finite outcomes, 11% formal convergence, 89% evaluation-budget exits, 2.0% non-finite objective evaluations, and 0.452 s median runtime at 0.114 mm median TRE.
At R1 300k and 0% uniform background, B7_Sparse/identity had 100% finite outcomes, 2% formal convergence, 91% evaluation-budget exits, 0.0% non-finite objective evaluations, and 0.451 s median runtime at 0.211 mm median TRE.
At R1 300k and 0% uniform background, B8_FeatureSparse/cod had 100% finite outcomes, 8% formal convergence, 89% evaluation-budget exits, 0.0% non-finite objective evaluations, and 0.451 s median runtime at 0.175 mm median TRE.
At R1 300k and 0% uniform background, B8_FeatureSparse/jacobian had 100% finite outcomes, 16% formal convergence, 84% evaluation-budget exits, 0.0% non-finite objective evaluations, and 0.451 s median runtime at 0.193 mm median TRE.
At R1 300k and 0.2% uniform background, B7_Sparse/identity had 100% finite outcomes, 0% formal convergence, 100% evaluation-budget exits, 0.0% non-finite objective evaluations, and 0.454 s median runtime at 0.197 mm median TRE.
At R1 300k and 0.2% uniform background, B8_FeatureSparse/cod had 100% finite outcomes, 0% formal convergence, 100% evaluation-budget exits, 0.0% non-finite objective evaluations, and 0.456 s median runtime at 0.160 mm median TRE.
At R1 300k and 0.2% uniform background, B8_FeatureSparse/jacobian had 100% finite outcomes, 0% formal convergence, 100% evaluation-budget exits, 0.0% non-finite objective evaluations, and 0.455 s median runtime at 0.193 mm median TRE.

The dense representative and its matched sparse control use the same identity start, optimizer, bounds, objective definition and strict evaluation budget. The sparse implementation substitutes a sensitivity dot product for the full expected-mass term and evaluates only observed bins. Dense timing includes streaming full forward projection. Sparse budget exits are reported separately from absent finite solutions. The controlled background changes the forward model consistently and supplies positive rates across valid LORs.

| Reference | Method | Trials | Median runtime (s) | Median TRE (mm) |
|---|---|---:|---:|---:|
| R0 | B6_Dense | 2 | 25.819 | 1.911 |
| R0 | B7_MatchedDenseBudget | 2 | 0.102 | 1.911 |
| R1 | B6_Dense | 2 | 30.819 | 1.780 |
| R1 | B7_MatchedDenseBudget | 2 | 0.103 | 1.780 |

Future learned initialization or a learned proposal could be judged by finite-start rate and downstream evaluation count. A learned optimizer is a separate hypothesis. More informative comparisons would check a reference uncertainty model and derivative-free or support-aware steps under the pure likelihood. Extending to attenuation requires consistent pose-dependent attenuation factors and sensitivity. Scatter and randoms require explicitly validated additive models and rates. CT integration requires a verified CT-to-PET physical mapping and validation of which reference structures remain informative under these models.

## Scope and reproducibility

The analysis includes 240 main true-only observations, 90 controlled-background observations, and 6 additional true-only held-trajectory observations. The optional 1.5M and 180M reference reconstructions were kept outside the primary 9M reference comparison. Dense optimization is limited to representative combined draws in the controlled-background pilot. The smoke run tested dense optimization on the BrainWeb 300k translation, rotation and combined arms. Dense/sparse matched-budget estimates are kept out of the main Pareto comparison.

Run `python -m experiments.exp03_conventional_comparison.run` from the project root with a stage, phantom and output directory. Then run `python -m experiments.exp03_conventional_comparison.analyze` to assemble the report. The reported CuPy values are pool checkpoints. The 600-frame cost uses the measured per-frame mean and setup cost. The mixed-count pilot supplies measured points through 120 frames per phantom.

## Results and figures

- [Development settings and comparisons](development/development.csv)
- [Frame-level estimates and optimizer status](results/motion_estimation.csv)
- [Accuracy–efficiency and Pareto data](results/accuracy_efficiency.csv)
- [Accuracy by phantom and motion family](results/accuracy_by_phantom_and_motion.csv)
- [Matched accuracy](results/matched_accuracy.csv)
- [Matched time budget](results/matched_budget.csv)
- [Reference comparison](results/reference_comparison.csv)
- [Runtime components](results/runtime_breakdown.csv)
- [Cumulative timings](results/cumulative_runtime.csv)
- [Optimizer status](results/optimizer_analysis.csv)
- [Matched dense/sparse short budget](results/dense_sparse_same_budget.csv)
- [Optimization traces with evaluation-only TRE](results/optimization_traces.csv)
- [Reconstruction settings and iteration timing](results/reconstruction_statistics.csv)

- [shepp_logan hardware and warm-up](results/shards/shepp_logan/environment.json)
- [shepp_logan sensitivity setup and retained bytes](results/shards/shepp_logan/sensitivity_setup.csv)
- [brainweb hardware and warm-up](results/shards/brainweb/environment.json)
- [brainweb sensitivity setup and retained bytes](results/shards/brainweb/sensitivity_setup.csv)
- [01 frame reconstruction 1500000](figures/01_frame_reconstruction_1500000.png)
- [01 frame reconstruction 30000](figures/01_frame_reconstruction_30000.png)
- [01 frame reconstruction 300000](figures/01_frame_reconstruction_300000.png)
- [02 registration](figures/02_registration.png)
- [03 mlem effort](figures/03_mlem_effort.png)
- [03 osem development](figures/03_osem_development.png)
- [04 count accuracy](figures/04_count_accuracy.png)
- [05 pareto](figures/05_pareto.png)
- [06 runtime breakdown](figures/06_runtime_breakdown.png)
- [07 matched accuracy](figures/07_matched_accuracy.png)
- [08 reference robustness](figures/08_reference_robustness.png)
- [09 optimization](figures/09_optimization.png)
- [10 cumulative runtime](figures/10_cumulative_runtime.png)
