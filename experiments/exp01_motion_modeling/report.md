# Experiment 1 · Projection-domain motion modeling and estimation

The experiment uses the validated Vision 600 non-TOF VRP geometry, 160³ at 2 mm isotropic, CuPy and parallelproj 3.0.0. It uses the existing Shepp–Logan and BrainWeb 04 phantoms and true-only stationary calibration at 300,000 counts/s. Temporal evaluation uses the natural 60-second Sudden, Gradual and Complex keyframes at their saved timestamps. Six degrees of freedom use RAS+ with mm and extrinsic fixed-axis XYZ degrees. GT is used to generate and score observations. The candidate grids are fixed and sparse refinement starts from the feature estimate or identity.

## A. Forward model

A warps the source image and applies the scanner projector. B applies the inverse rigid matrix to both LOR endpoints and projects the original activity. The small fixture covers identity, integer and subvoxel Z shifts, rotation, combined rigid motion, endpoint reversal, rotation center and loss at the image boundary. Maximum endpoint reversal relative error was 4.72e-07. For the combined fixture the correct inverse gave relative L2 0.0087 and the forward transform gave 0.4012. A and B represent different discretizations, including trilinear image interpolation and Joseph ray sampling.

The Vision comparison uses 300,000 valid uniformly sampled LORs per pose and displays the full matched direct plane. Grouped errors below are for the representative sample. The [full-geometry check](full_geometry_comparison.csv) tests the archived final Sudden pose on every physical LOR, including ring-difference strata. Count-weighted L1 is the absolute residual mass divided by the A mass, and peak NRMSE divides RMSE by the maximum A bin value. Positive A bins mapping to zero in B are recorded.

| Phantom | Motion | Median relative L2 | Maximum relative L2 |
|---|---|---:|---:|
| shepp_logan | translation | 0.00000 | 0.01602 |
| shepp_logan | rotation | 0.01524 | 0.01651 |
| shepp_logan | trajectory | 0.01464 | 0.01984 |
| brainweb | translation | 0.00000 | 0.01201 |
| brainweb | rotation | 0.01074 | 0.01115 |
| brainweb | trajectory | 0.01109 | 0.01328 |

Full-geometry relative L2 at the archived combined endpoint is shepp_logan 0.0146, brainweb 0.0111.

The measured full-geometry times (A including warp, B including endpoint transforms) were shepp_logan 0.608 s and 0.982 s, brainweb 0.609 s and 0.988 s. On this implementation, the transformed geometry does not accelerate full projection.

The continuous anisotropic Gaussian fixture measured A/B relative L2 versus an analytic line integral at 2 mm (0.0246, 0.0122) and 1 mm (0.0061, 0.0031). This is a separate discretization check on a smooth target.


Method C was deferred. Native plane indices enumerate detector ring pairs, so axial midpoint and obliqueness are coupled. An arbitrary inverse-transformed endpoint pair often lies between native ring-pair samples or outside their support. A defensible interpolator needs signed radial/angular orientation handling at the angular seam, physical midpoint and obliqueness neighborhoods, and a coverage test that respects virtual detector slots. C coverage and C error are unmeasured.

## B. Poisson objective

The exact sparse objective projects only the observed occupied LORs on the warped image and obtains the full rate from the stored sensitivity inner product. Dense validation streams the full geometry and looks up occupied bins. A conservative transverse bound skips rays guaranteed to miss the interpolation support, which retain zero expectation. At the five tested full-geometry candidate points the maximum finite dense–sparse difference was 0.1241, or 8.28e-08 per target event. The hybrid objective uses B for the observed LORs and A's sensitivity total. It mixes discretizations.

The controlled background generates independent uniform Poisson counts on all physical LORs. It uses 0.2% of the stationary target and scales foreground to 99.8%. For each candidate its expected total includes all uniform background counts. No epsilon is used for pure or background calculations. Infinite values propagate to the candidate-grid results.

| Model | Fraction of infinite pure objectives | Fraction with 0.2% background |
|---|---:|---:|
| Exact sparse | 0.871 | 0.000 |
| Hybrid | 0.960 | 0.000 |

B dense streaming median candidate wall time was 1.301 s. Each scored candidate shares a batch across the phantom's observation sets. The shared likelihood scoring time is included in each reported method. Memory reports operation-checkpoint pool reservation and device occupancy. The sensitivity is precomputed and reused from the verified simulation. Its file load is timed with scanner and reference initialization.

B exact sparse median candidate wall time was 0.063 s. Each scored candidate shares a batch across the phantom's observation sets. The shared likelihood scoring time is included in each reported method. Memory reports operation-checkpoint pool reservation and device occupancy. The sensitivity is precomputed and reused from the verified simulation. Its file load is timed with scanner and reference initialization.

B hybrid sparse median candidate wall time was 0.068 s. Each scored candidate shares a batch across the phantom's observation sets. The shared likelihood scoring time is included in each reported method. Memory reports operation-checkpoint pool reservation and device occupancy. The sensitivity is precomputed and reused from the verified simulation. Its file load is timed with scanner and reference initialization.

At 300k with controlled background, 16/16 grid minima recovered both declared GT coordinates exactly, pooling the two models and phantoms. These minima are on a finite grid that contains the test poses and do not constitute continuous 6-DOF recovery.

Candidate axes use Z translation and X rotation. The combined truth is (Z +5 mm, X +5°), evaluated on the union of independent axis scans and the fixed 5×5 Z/Rx grid. With pure observations many candidate curves have discontinuous finite support. The background curves provide a controlled finite comparison. The landscape CSV gives the minimum and number of finite candidates for each declared grid and count.

## C. Feature Jacobian and estimation

Features are COD and the six independent covariance components. Feature scaling uses 1 mm and 100 mm². Parameter scaling uses 1 mm and 1 degree. The 0.5 mm/degree calibration is used for estimation, with symmetric 0.25, 0.5 and 1.0 perturbations reported. Noise-weighted fits use 64 independent H0 calibration pairs per count and phantom. Covariance uses 5% shrinkage toward the diagonal and a numerical eigenvalue floor of 1e-12 in scaled units. Noise-free data use the 1.5M H0 covariance as an error metric. Ridge uses 5% of the largest whitened singular value. Axis-wise COD estimates translation and reports a zero rotation component. The cross-phantom test transfers the Shepp–Logan Jacobian and weights onto BrainWeb with a BrainWeb stationary feature baseline.

| Phantom | Step | Rank | Condition number | Relative difference from 0.5 |
|---|---:|---:|---:|---:|
| shepp_logan | 0.25 | 6 | 91.12 | 4.56e-05 |
| shepp_logan | 0.5 | 6 | 91.14 | 0.00e+00 |
| shepp_logan | 1.0 | 6 | 91.16 | 9.03e-05 |
| brainweb | 0.25 | 6 | 86.80 | 3.60e-05 |
| brainweb | 0.5 | 6 | 86.75 | 0.00e+00 |
| brainweb | 1.0 | 6 | 86.62 | 7.31e-05 |

The error tables report translation Euclidean error, rotation geodesic error, and RMS TRE on a fixed set of 8,192 activity-support voxel centers per phantom. The repeated single-axis observations come from the original Exp. 0 projection data. Independent combined poses and held-trajectory poses use newly sampled data. The noise-free reference is kept separate from independent noisy reference observations.

| Phantom | Calibration | 300k independent combined translation median error (mm) | Rotation median error (°) | Median TRE (mm) |
|---|---|---:|---:|---:|
| shepp_logan | shepp_logan | 0.147 | 1.115 | 0.788 |
| brainweb | brainweb | 0.167 | 1.070 | 1.202 |
| brainweb | shepp_logan | 0.524 | 5.941 | 6.877 |

## D. Temporal feasibility

D1 presents held-constant acquisitions at representative times. D2 performs exposure-weighted image-warp integration before forward projection for three widths around one moving interval per trajectory. Linear projection makes this equivalent to integrating the sub-frame projection rates. Keyframes and frame edges are preserved. The target is the exposure-weighted translation and weighted mean rotation. The CSV also stores the frame-center pose, the RMS TRE across integrated poses and the largest sampled intra-frame TRE to the mean pose. A single rigid transform has limited ability to represent a frame with intra-frame motion. These prescribed windows depend on GT timing and are solely for evaluation.

Exact-sparse local refinement tests 14 poses for the first Poisson draw per integrated frame. It uses the regularized feature estimate, identity and ±1 in each of six coordinates. An all-infinite candidate set is reported as an unsuccessful refinement and retains the initializer. A separate controlled version adds an independent uniform Poisson background with mean 0.2% of the target count on all valid LORs to the measured frame. It adds precisely that background to the candidate means and total term. The foreground scale is retained.

| Trajectory | Exposure (s) | Median translation error (mm) | Median geodesic rotation error (°) | Median TRE (mm) | Median intra-frame RMS TRE (mm) |
|---|---:|---:|---:|---:|---:|
| sudden | 0.1 | 0.449 | 2.112 | 1.995 | 0.324 |
| sudden | 1 | 0.173 | 0.947 | 0.712 | 3.115 |
| sudden | 5 | 0.239 | 1.485 | 1.328 | 6.607 |
| gradual | 0.1 | 0.592 | 1.864 | 1.907 | 0.013 |
| gradual | 1 | 0.124 | 0.721 | 0.769 | 0.133 |
| gradual | 5 | 0.065 | 0.412 | 0.354 | 0.668 |
| complex | 0.1 | 0.560 | 2.815 | 2.661 | 0.251 |
| complex | 1 | 0.111 | 0.915 | 0.743 | 2.319 |
| complex | 5 | 0.148 | 1.613 | 1.503 | 4.312 |

*Translation column is the median Euclidean pose error. The temporal summary CSV supplies RMSE across replicates and the maximum pose error.

- [Forward accuracy](modeling_accuracy.csv)
- [Likelihood comparisons](likelihood_comparison.csv)
- [Objective grid minima](objective_landscape.csv)
- [Combined grid curvature and local minima](objective_grid_diagnostics.csv)
- [Feature Jacobian](feature_jacobian.csv)
- [Rank, singular values and condition numbers](jacobian_analysis.csv)
- [Held-out motion estimates](motion_estimation.csv)
- [Temporal estimates](temporal_estimation.csv)
- [Temporal aggregate errors](temporal_summary.csv)
- [Sparse refinement support](refinement_zero_support.csv)
- [Runtime and memory](runtime_memory.csv)

## Figures

- [01 phantoms](figures/01_phantoms.png)
- [02 A B direct plane](figures/02_A_B_direct_plane.png)
- [03 projection difference](figures/03_projection_difference.png)
- [04 error magnitude](figures/04_error_magnitude.png)
- [05 error geometry](figures/05_error_geometry.png)
- [06 likelihood curves](figures/06_likelihood_curves.png)
- [06b combined landscape](figures/06b_combined_landscape.png)
- [07 objective minima](figures/07_objective_minima.png)
- [08 zero support](figures/08_zero_support.png)
- [09 runtime breakdown](figures/09_runtime_breakdown.png)
- [10 gpu memory](figures/10_gpu_memory.png)
- [11 jacobian](figures/11_jacobian.png)
- [12 singular values](figures/12_singular_values.png)
- [13 translation estimates](figures/13_translation_estimates.png)
- [14 rotation estimates](figures/14_rotation_estimates.png)
- [15 parameter coupling](figures/15_parameter_coupling.png)
- [16 cross phantom](figures/16_cross_phantom.png)
- [17 sudden trajectory](figures/17_sudden_trajectory.png)
- [18 gradual trajectory](figures/18_gradual_trajectory.png)
- [19 complex trajectory](figures/19_complex_trajectory.png)
- [20 temporal tre](figures/20_temporal_tre.png)
- [21 duration error](figures/21_duration_error.png)

## Integrated-frame exact sparse refinement

| Score model | Finite grid found | Median TRE before refinement (mm) | Median TRE after refinement (mm) | Median refinement time (s) |
|---|---:|---:|---:|---:|
| exact_sparse_local | 9/18 | 1.306 | 1.089 | 0.060 |
| exact_sparse_local_background | 18/18 | 4.126 | 3.341 | 0.062 |

## Reproducing the experiment

Run `python -m experiments.exp01_motion_modeling.run --phantom CASE --output PATH` for each case into `shards/shepp_logan` and `shards/brainweb` under a fresh result directory. Then run `python -m experiments.exp01_motion_modeling.analyze --output RESULT_DIR` in the verified Docker environment. The small fixture is available as `fixture()` in the experiment runner.
