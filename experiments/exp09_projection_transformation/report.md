# Experiment 9 · Physical projection-domain rigid motion transformation

We evaluate inverse-transformed lines using angle modulo π, signed transverse radius, axial intercept at the closest transverse point, and axial slope per millimetre of transverse distance. Reversal at the angular seam changes the signs of radius and slope. The Plücker check independently applies the inverse rigid rotation and translation to the line direction and moment. The Vision 600 experiment queries archived physical detector endpoints and excludes structural invalid pairs.

The maximum endpoint reconstruction moment error was 0.000122 mm. The maximum independent Plücker moment error was 0.000103 mm. The checks included all six motion axes, combined motion, near-seam lines, gap-adjacent detector pairs, and the axial edges.

## Forward projection and interpolation

A projects a warped image. B projects inverse-transformed arbitrary LORs into the unchanged voxel reference. C interpolates a precomputed physical-coordinate table or nearby physical native samples. A and B differ due to image resampling and numerical ray integration. B is the numerical teacher for C. Values use 100,000 common Vision 600 native LORs per pose. The structured grid includes synthetic LORs and therefore requires precomputation; native scattered IDW uses exact values on 260,000 sampled valid scanner LORs. The nearest, linear and cubic methods use the same structured ray table.

| Grid | Method | Median value L2 | Median directional derivative L2 | Positive teacher bins suppressed | Teacher-zero bins assigned positive rates |
|---|---|---:|---:|---:|---:|
| Vision600 | image_warp_vs_inverse | 1.65% | 34.44% | 0 / 61115 | 2002 |
| Vision600 | nearest | 5.30% | 218.34% | 407 / 61115 | 347 |
| Vision600 | linear | 2.38% | 43.43% | 0 / 61115 | 1936 |
| Vision600 | cubic | 1.48% | 33.83% | 941 / 61115 | 15397 |
| Vision600 | scattered | 10.97% | 100.17% | 3 / 61115 | 6880 |
| Vision600_fine | image_warp_vs_inverse | 1.65% | 34.44% | 0 / 61115 | 2002 |
| Vision600_fine | nearest | 2.69% | 146.93% | 194 / 61115 | 178 |
| Vision600_fine | linear | 0.81% | 24.33% | 0 / 61115 | 980 |
| Vision600_fine | cubic | 0.47% | 18.67% | 312 / 61115 | 15033 |

The fine linear validation had 0 teacher-positive unsupported samples and 0 unsupported samples overall across 600000 queries. Outside-grid lines receive a zero only when they miss the padded reference support box. Other outside-grid queries remain unsupported. Band-specific gap, seam, obliqueness and axial coverage are in the CSV.

| Stage | Construction | One-time reference table setup s | Table storage GB |
|---|---|---:|---:|
| small | reference_table | 1.066 | 0.066 |
| Vision600 | reference_table | 0.331 | 0.412 |
| Vision600_fine | reference_table | 5.185 | 6.337 |
| R1 | fine_linear_central_only_reference_table | 6.129 | 7.828 |
| R1 | fine_linear_two_level_reference_table | 7.648 | 9.710 |
The fused route's median measured setup time was 14.35 s including R1 reconstruction, physical table construction and mass fitting. The reused feature recipe had 20.63 s median archived precomputation across the two phantoms, reported separately from the pure likelihood and per-frame initialization.

The working memory CSV includes CUDA allocations for the spline coefficients and queries. The study builds only the active reference's physical grids and does not persist full dense VRP arrays.

## Sparse likelihood and total expected counts

The sparse evaluation interpolates occupied LORs and forms a Poisson negative log likelihood with a separate expected-mass term. The pure inference path uses a quadratic total-count approximation fitted on independent synthetic poses with a common uniform native LOR sample. It is anchored to the stationary total measured once from the reference. The full sum streams physical native LORs and prunes only lines outside a conservative transverse support bound. A hybrid diagnostic uses interpolated occupied rates and image warping for total mass. The exact inverse occupied diagnostic also uses hybrid mass. A single central grid left unsupported R1 queries and yielded a non-finite mass in the first pass. The extended evaluation queries a broader and coarser table only when the fine central table cannot cover a line. Both tables are built from the same reconstructed reference. Unsupported LORs remain non-finite if both tables miss.

| Mass method | n | Median abs. relative error versus A | Worst abs. error | Median time ms |
|---|---:|---:|---:|---:|
| A_sensitivity_warp | 10 | 0.000% | 0.000% | 3.41 |
| quadratic_mass | 10 | 0.026% | 0.614% | 0.08 |
| sampled_262144 | 10 | 0.015% | 0.229% | 5.04 |
| sampled_1048576 | 10 | 0.025% | 0.094% | 13.42 |
| full_interpolated_native_sum | 2 | 0.004% | 0.006% | 19483.54 |
| wide_quartic_mass | 12 | 0.045% | 0.160% | 0.05 |

| Condition | Likelihood | Finite delta NLL | Median absolute NLL error per count | Zero occupied bins |
|---|---|---:|---:|---:|
| 0.0 | A_exact | 12/12 | 0.00000 | 0 |
| 0.0 | B_exact_occupied_hybrid_mass | 12/12 | 0.00017 | 0 |
| 0.0 | C_interpolated_occupied_hybrid_mass | 12/12 | 0.00004 | 0 |
| 0.0 | C_pure | 12/12 | 0.00016 | 0 |
| 0.002 | A_exact | 12/12 | 0.00000 | 0 |
| 0.002 | B_exact_occupied_hybrid_mass | 12/12 | 0.00019 | 0 |
| 0.002 | C_interpolated_occupied_hybrid_mass | 12/12 | 0.00006 | 0 |
| 0.002 | C_pure | 12/12 | 0.00014 | 0 |
| 0.0 | C_pure_quartic_mass | 12/12 | 0.00004 | 0 |
| 0.002 | C_pure_quartic_mass | 12/12 | 0.00008 | 0 |

## Blind motion estimation

Exact sparse and three-step Local Fisher use the same observations, reconstructed references and initializers as the interpolation methods when their gates pass. OSEM timings are historical replays on matching seeds. OSEM used the archived background-matched R1 for controlled observations. The other methods keep the true-only R1 for both background conditions. A separate two-frame BrainWeb gradual acquisition uses an exact estimate of the previous observed window. No supplied ground truth enters an initialization. Motion estimates are scored against ground truth after fitting. The CSV records individual translation and rotation errors, starting TRE, finite status, evaluation counts, and reference setup time.

| Background | Method | Initializer | n | Median/P95 TRE mm | ≤1 mm | Failed | Median/P95 ms |
|---|---|---|---:|---:|---:|---:|---:|
| 0.0 | exact_sparse | identity | 13 | 0.351/3.514 | 92.3% | 0 | 350.09/1042.67 |
| 0.0 | local_fisher_3 | identity | 13 | 3.707/15.342 | 23.1% | 3 | 56.89/104.90 |
| 0.0 | exact_sparse | feature | 13 | 0.206/0.552 | 100.0% | 0 | 359.27/867.82 |
| 0.0 | local_fisher_3 | feature | 13 | 0.363/0.878 | 100.0% | 0 | 64.03/121.49 |
| 0.0 | archived_osem_registration | archive | 12 | 0.985/4.675 | 50.0% | 0 | 60.54/109.95 |
| 0.002 | exact_sparse | identity | 12 | 0.152/0.488 | 100.0% | 0 | 352.71/911.43 |
| 0.002 | local_fisher_3 | identity | 12 | 1.111/6.456 | 41.7% | 0 | 60.10/111.78 |
| 0.002 | exact_sparse | feature | 12 | 0.157/0.483 | 100.0% | 0 | 364.47/1165.64 |
| 0.002 | local_fisher_3 | feature | 12 | 1.130/8.257 | 41.7% | 0 | 62.81/123.21 |
| 0.002 | archived_osem_registration | archive | 12 | 0.859/3.656 | 58.3% | 0 | 60.81/109.51 |
| 0.0 | exact_sparse | previous_estimate | 1 | 0.186/0.186 | 100.0% | 0 | 171.86/171.86 |
| 0.0 | local_fisher_3 | previous_estimate | 1 | 0.202/0.202 | 100.0% | 0 | 61.80/61.80 |
| 0.0 | interpolated | identity | 6 | 0.588/0.922 | 83.3% | 0 | 540.51/3309.03 |
| 0.0 | interpolated_few_step | identity | 6 | 1.481/2.389 | 50.0% | 0 | 91.81/327.83 |
| 0.0 | interpolated | feature | 6 | 0.500/0.912 | 83.3% | 0 | 444.79/1361.42 |
| 0.0 | interpolated_few_step | feature | 6 | 0.458/1.011 | 83.3% | 0 | 94.55/344.24 |
| 0.002 | interpolated | identity | 6 | 0.582/0.830 | 100.0% | 0 | 990.46/1849.55 |
| 0.002 | interpolated_few_step | identity | 6 | 1.296/2.130 | 50.0% | 0 | 132.73/370.44 |
| 0.002 | interpolated | feature | 6 | 0.630/0.851 | 100.0% | 0 | 904.95/2002.46 |
| 0.002 | interpolated_few_step | feature | 6 | 2.413/3.516 | 0.0% | 0 | 135.63/385.50 |
| 0.0 | fused_interpolated | feature | 13 | 0.341/0.803 | 100.0% | 0 | 51.85/180.05 |
| 0.0 | fused_few_step | feature | 13 | 0.304/1.099 | 84.6% | 0 | 19.21/65.75 |
| 0.002 | fused_interpolated | feature | 12 | 0.243/0.621 | 100.0% | 0 | 852.00/5853.49 |
| 0.002 | fused_few_step | feature | 12 | 2.160/8.625 | 16.7% | 0 | 171.13/483.31 |
| 0.0 | fused_interpolated | previous_estimate | 1 | 0.332/0.332 | 100.0% | 0 | 28.35/28.35 |
| 0.0 | fused_few_step | previous_estimate | 1 | 0.295/0.295 | 100.0% | 0 | 17.38/17.38 |
| 0.0 | fused_interpolated | identity | 1 | 0.322/0.322 | 100.0% | 0 | 31.65/31.65 |
| 0.0 | fused_few_step | identity | 1 | 5.994/5.994 | 0.0% | 0 | 17.43/17.43 |
| 0.0 | tiled_fused_interpolated | feature | 13 | 0.271/0.685 | 100.0% | 0 | 54.13/185.26 |
| 0.0 | tiled_fused_few_step | feature | 13 | 0.304/1.094 | 84.6% | 0 | 20.38/69.84 |
| 0.002 | tiled_fused_interpolated | feature | 12 | 0.276/0.901 | 100.0% | 0 | 62.59/246.10 |
| 0.002 | tiled_fused_few_step | feature | 12 | 2.234/8.997 | 16.7% | 0 | 24.07/74.81 |
| 0.0 | tiled_fused_interpolated | previous_estimate | 1 | 0.323/0.323 | 100.0% | 0 | 28.80/28.80 |
| 0.0 | tiled_fused_few_step | previous_estimate | 1 | 0.300/0.300 | 100.0% | 0 | 18.16/18.16 |
| 0.0 | tiled_fused_interpolated | identity | 1 | 0.322/0.322 | 100.0% | 0 | 33.21/33.21 |
| 0.0 | tiled_fused_few_step | identity | 1 | 5.994/5.994 | 0.0% | 0 | 17.93/17.93 |

The fused CUDA implementation evaluates the same 16-point linear interpolant and differentiates the four physical coordinates. It uses the regular lookup on lines that require the outer grid. Numerical validation used an independent development pose.

| Phantom | Relative rate L2 | Relative small-step derivative L2 | Fused value + gradient ms | Standard value-only ms |
|---|---:|---:|---:|---:|
| brainweb | 0.0001% | 2.72% | 0.758 | 1.727 |
| shepp_logan | 0.0001% | 2.31% | 0.712 | 1.703 |

The fused pilot fits a wider quartic mass model using the 1,048,576-LOR common quadrature and an independent pose sample. Its finite support and count accuracy are evaluated before blind fitting. The configured bound is reduced if any held-out wide mass probe misses the accuracy tolerances.


The subset-fused CUDA variant gathers only lines outside the central grid and evaluates those lines on the outer grid in another kernel. Rays inside the central grid retain their original lookup and derivatives. This variant was verified with the matched uniform-background condition.

- brainweb · 0.0001% rate L2 against the standard lookup, 2.72% derivative L2 against a small-step finite difference.
- shepp_logan · 0.0001% rate L2 against the standard lookup, 2.31% derivative L2 against a small-step finite difference.

The capture probe uses a fixed observed 300k combined-motion frame per qualifying phantom. Random direction offsets were imposed on the feature estimate at native scales of 0, 3, 6 and 9 mm/degree. Initial TRE is measured after defining the candidates. The sampled starts give an empirical sensitivity check.

- fused_few_step succeeded on 4/14 starts. The largest successful measured initial TRE was 3.52 mm.
- exact_sparse succeeded on 14/14 starts. The largest successful measured initial TRE was 9.11 mm.

### Fixed 300k confirmation

All optimizer settings were frozen before the confirmation. It uses archived repetitions 1–3 at X rotation, Z translation and combined motion, shared by the five methods. The earlier multi-count pilot used repetition 0.

| Background | Method | n | Median/P95 TRE mm | ≤1 mm | Median/P95 ms |
|---|---|---:|---:|---:|---:|
| 0.0 | exact_sparse | 18 | 0.110/0.237 | 100.0% | 292.11/890.57 |
| 0.0 | local_fisher_3 | 18 | 0.215/0.797 | 100.0% | 63.16/64.95 |
| 0.0 | tiled_fused_interpolated | 18 | 0.309/0.496 | 100.0% | 39.51/55.58 |
| 0.0 | tiled_fused_few_step | 18 | 0.267/0.657 | 94.4% | 20.51/21.11 |
| 0.0 | archived_osem_registration | 18 | 0.531/2.972 | 77.8% | 59.47/62.22 |
| 0.002 | exact_sparse | 18 | 0.133/0.268 | 100.0% | 255.14/975.42 |
| 0.002 | local_fisher_3 | 18 | 0.696/1.636 | 50.0% | 62.54/64.57 |
| 0.002 | tiled_fused_interpolated | 18 | 0.228/0.500 | 100.0% | 50.92/77.40 |
| 0.002 | tiled_fused_few_step | 18 | 1.289/2.832 | 50.0% | 24.10/24.41 |
| 0.002 | archived_osem_registration | 18 | 0.662/2.981 | 77.8% | 59.98/63.04 |

The static validation has two held-out poses per phantom and condition. A continuous capture-volume boundary cannot be inferred from these observations.

## Conclusions and gates

1. Discrete projection accuracy. On the combined and boundary poses, fine linear interpolation had 0.81% median projection L2 error against the inverse-LOR teacher. Image warping and reprojection differed from that teacher by 1.65%.
2. Error source. Refinement reduced linear interpolation error from 2.38% to 0.81%, whereas the sampled native scattered method reached 10.97%. Coverage was a separate total-count failure in the central-grid R1 trial. The extended physical table resolves the sampled support problem without changing the scanner geometry.
3. Image operations. The pure inference path uses table interpolation and a projection-derived mass model. The synthetic tables and their one-time stationary calibration use the reconstructed reference. Feature initialization also reuses an archived image-based setup. Exact sparse, Local Fisher and hybrid diagnostics retain voxel operations.
4. Speed and accuracy. The matched 300k tables compare frame latency and TRE. Reference precomputation, mass fitting, active GPU memory and archive timing are accounted for separately.
5. Optional DL residual. The measurements isolate support errors and derivative errors, especially at coarser grids. The conventional refinement and kernel provide the reference for any future correction. This pilot deferred learned correction and did not fit a pose-regression network.

The 300k true-only feature-initialized timing comparison below uses two common archived static poses per phantom.
- exact_sparse · 4 observations, 272.34 ms median runtime, 0.250 mm median TRE.
- local_fisher_3 · 4 observations, 62.58 ms median runtime, 0.282 mm median TRE.
- archived_osem_registration · 4 observations, 60.54 ms median runtime, 0.539 mm median TRE.
- interpolated · 2 observations, 540.76 ms median runtime, 0.552 mm median TRE.
- interpolated_few_step · 2 observations, 94.55 ms median runtime, 0.650 mm median TRE.
- fused_interpolated · 4 observations, 40.60 ms median runtime, 0.305 mm median TRE.
- fused_few_step · 4 observations, 19.20 ms median runtime, 0.287 mm median TRE.
- tiled_fused_interpolated · 4 observations, 45.18 ms median runtime, 0.353 mm median TRE.
- tiled_fused_few_step · 4 observations, 20.33 ms median runtime, 0.286 mm median TRE.

The 300k matched controlled background feature-initialized timing comparison below uses two common archived static poses per phantom.
- exact_sparse · 4 observations, 219.36 ms median runtime, 0.133 mm median TRE.
- local_fisher_3 · 4 observations, 62.81 ms median runtime, 0.655 mm median TRE.
- archived_osem_registration · 4 observations, 60.81 ms median runtime, 0.679 mm median TRE.
- interpolated · 2 observations, 864.96 ms median runtime, 0.588 mm median TRE.
- interpolated_few_step · 2 observations, 135.63 ms median runtime, 2.413 mm median TRE.
- fused_interpolated · 4 observations, 602.17 ms median runtime, 0.290 mm median TRE.
- fused_few_step · 4 observations, 171.13 ms median runtime, 1.458 mm median TRE.
- tiled_fused_interpolated · 4 observations, 52.43 ms median runtime, 0.287 mm median TRE.
- tiled_fused_few_step · 4 observations, 24.07 ms median runtime, 1.332 mm median TRE.

- brainweb · geometry pass, mass fail, true_only_likelihood pass, controlled_background_likelihood pass
- shepp_logan · geometry pass, mass pass, true_only_likelihood pass, controlled_background_likelihood pass
- brainweb fused · {"kernel_pass": true, "quartic_mass_pass": true, "pose_box": 14.0, "mass_checks": {"novel_tilt": true, "novel_axial": true, "novel_small": true, "novel_small_edge": true, "novel_rot_y": true, "novel_z": true}, "true_only_likelihood": true, "controlled_background_likelihood": true}
- shepp_logan fused · {"kernel_pass": true, "quartic_mass_pass": true, "pose_box": 14.0, "mass_checks": {"novel_tilt": true, "novel_axial": true, "novel_small": true, "novel_small_edge": true, "novel_rot_y": true, "novel_z": true}, "true_only_likelihood": true, "controlled_background_likelihood": true}
- brainweb subset-fused · {"kernel_pass": true, "quartic_mass_pass": true, "pose_box": 14.0, "mass_checks": {"novel_tilt": true, "novel_axial": true, "novel_small": true, "novel_small_edge": true, "novel_rot_y": true, "novel_z": true}, "true_only_likelihood": true, "controlled_background_likelihood": true}
- shepp_logan subset-fused · {"kernel_pass": true, "quartic_mass_pass": true, "pose_box": 14.0, "mass_checks": {"novel_tilt": true, "novel_axial": true, "novel_small": true, "novel_small_edge": true, "novel_rot_y": true, "novel_z": true}, "true_only_likelihood": true, "controlled_background_likelihood": true}
- small · completed
- vision · completed
- fine · completed
- likelihood · completed
- fused · completed
- tiled_fused · completed
- confirm · completed

The controlled-background cases use a known uniform term at 0.2% of nominal frame counts. This study uses non-TOF true-coincidence simulations and excludes attenuation, scatter, physical randoms and CT alignment.

## Files

- [capture_range](capture_range.csv)
- [derivative_validation](derivative_validation.csv)
- [fused_validation](fused_validation.csv)
- [geometry_validation](geometry_validation.csv)
- [interpolation_accuracy](interpolation_accuracy.csv)
- [likelihood_comparison](likelihood_comparison.csv)
- [matched_300k_extension](matched_300k_extension.csv)
- [motion_estimation](motion_estimation.csv)
- [runtime_memory](runtime_memory.csv)
- [support_coverage](support_coverage.csv)
- [tiled_validation](tiled_validation.csv)
- [01_projection_comparison](figures/01_projection_comparison.png)
- [02_interpolation_and_derivatives](figures/02_interpolation_and_derivatives.png)
- [03_expected_count](figures/03_expected_count.png)
- [04_motion_estimation](figures/04_motion_estimation.png)
- [05_capture_sensitivity](figures/05_capture_sensitivity.png)
- [06_matched_300k_confirmation](figures/06_matched_300k_confirmation.png)
