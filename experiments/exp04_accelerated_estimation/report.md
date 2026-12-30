# Experiment 4 · Accelerated projection-based motion estimation

The paired pilot used 70 seed-replayed observations for the image-versus-projection summary (8 at 30k, 54 at 300k, 8 at 1.5M). All were regenerated with the archived Exp. 3 seeds and checked against their archived total counts. The original occupied-bin arrays were unavailable for a bitwise check. Within this pilot the paired methods used the same occupied-bin arrays. The refiner and feature family were selected before evaluating the held-out repetitions. Development poses were different from the test poses. Gradient comparison used repeats 0 and 1, and the selective-refinement pilot used repeats 2 through 4 for the static conditions. The sudden, gradual and complex trajectories were represented by one archived pose each per phantom.

The common environment was Vision 600 fully 3D non-TOF and independent stationary 9M PET reference per phantom. Oracle comparisons and 0.2% numerical background support checks are tabulated independently. The background model is spatially uniform across valid LORs. Attenuation, scatter, randoms and CT alignment were omitted.

## Target operating point

The research targets were median time ≤60 ms, median TRE ≤0.5 mm and ≥95% of frames at ≤1 mm TRE. No tested 300k configuration met all three targets together.

| 300k method | Frames | Median time (ms) | P95 time (ms) | Median TRE (mm) | P95 TRE (mm) | ≤1 mm | Refined |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLEM | 54 | 58.34 | 61.42 | 0.686 | 3.342 | 66.7% | — |
| OSEM | 54 | 60.68 | 63.41 | 0.566 | 2.162 | 79.6% | — |
| low_resolution | 54 | 50.50 | 53.44 | 0.864 | 3.504 | 61.1% | — |
| backprojection | 54 | 51.83 | 54.80 | 2.589 | 5.690 | 33.3% | — |
| feature_only | 54 | 1.38 | 1.48 | 0.945 | 2.355 | 53.7% | 0% |
| fixed_refinement | 54 | 65.54 | 71.89 | 0.344 | 1.645 | 85.2% | 100% |
| adaptive_refinement | 54 | 1.48 | 184.73 | 0.477 | 2.261 | 74.1% | 46% |

## Evaluation budgets and gradients

Exp. 3 saved traces that first reached 1 mm TRE had a median 84 later objective calls when pooled over the archived trace conditions. That is a retrospective TRE diagnostic. Evaluation-budget prefix comparisons retained the best finite objective actually evaluated. The separate deadline replay stopped at the next evaluation boundary and recorded the overshoot. Optimizer-accepted iterations and numerical gradient calls are counted independently. Relative objective change, parameter update, gradient norm, consecutive small changes and their combined rule were compared on independent development poses. The combined fixed rule used two successive small relative improvements plus a small update or gradient norm.

A 7-evaluation ceiling produced 31.6 ms median optimizer time and 0.828 mm median TRE on the 300k Jacobian-initialized subset.
A 21-evaluation ceiling produced 94.6 ms median optimizer time and 0.396 mm median TRE on the 300k Jacobian-initialized subset.
A 50-evaluation ceiling produced 225.4 ms median optimizer time and 0.146 mm median TRE on the 300k Jacobian-initialized subset.
A 100-evaluation ceiling produced 444.2 ms median optimizer time and 0.146 mm median TRE on the 300k Jacobian-initialized subset.
A 200-evaluation ceiling produced 747.6 ms median optimizer time and 0.146 mm median TRE on the 300k Jacobian-initialized subset.
The 10 ms numerical optimizer deadline had 3.6 ms median overrun and 4.0 ms P95 overrun across replayed initializers.
The 60 ms numerical optimizer deadline had 2.4 ms median overrun and 3.8 ms P95 overrun across replayed initializers.

At a 0.05 mm/degree central difference step, the maximum relative component-vector error was 0.67% for the analytic toy checks and 4.18% for the full-geometry checks. These include positive-background and pure model comparisons. Directions, translations, rotations, combined poses and multiple finite-difference steps are in the validation table. The trilinear derivative uses symmetric slopes at interior knots, zero outside support and one-sided slopes at the outer in-grid edge. The derivative is undefined at a discontinuous padding edge and is left undefined for non-finite likelihood. Both adjoint methods use one occupied-LOR forward projection and one occupied-LOR backprojection per finite evaluation. The image finite difference variant uses twelve additional warps.

| R1 300k · 60 ms optimizer cap | Median end-to-end (ms) | Median TRE (mm) | Median evals | Median overrun (ms) |
|---|---:|---:|---:|---:|
| numerical | 67.47 | 0.906 | 14 | 2.88 |
| image_fd | 88.11 | 0.956 | 3 | 23.46 |
| analytic | 72.19 | 0.448 | 6 | 7.41 |

With the full 200-evaluation ceiling, numerical and analytic median elapsed times were 700.1 and 280.0 ms. Their corresponding median TREs were 0.135 and 0.091 mm.

## Features and adaptive refinement

The 3D midpoint moments were computed directly on the measured occupied LORs. Exp. 2 retained 92–98% of Ry information under angular ×4 pooling and 99–100% when retaining signed ring difference. Its axial-midpoint-only representation retained 44–62% of Ry information. The ablation kept separate angular sectors, axial midpoint bands and geometry regions based on physical transverse line distance and signed ring difference. Regional blocks use count fraction, centroid and covariance. Third-order moments are centralized globally.

Noise covariance was fit from 64 parametric Poisson samples around each reconstructed reference, standardized with 15% correlation shrinkage, and scaled by exposure for residual and uncertainty. Three ridge strengths, weighted least squares and a local quadratic model were compared. Reference projections were streamed exactly, and their global moments were checked against the original scanner implementation. The fixed variant uses a 60 ms deadline. The adaptive variant chooses its trigger and one of 60, 100 or 200 ms on development data. Both variants reuse the first scored pose in the optimizer and use the same gradient method. Likelihood improvement and final update are diagnostics of an already-running refinement. They were measured on development frames and incur an objective call if used as a pre-refinement trigger.

brainweb selected third_order/ridge_005 and analytic on independent data. Its frozen trigger used combined at 1.452175640137548 with a 200 ms cap. Reference feature model construction took 20.10 s and noise calibration took 0.76 s. Reference reconstruction took 1.43 s.
With the same ridge setting at 300k, brainweb's global covariance had 1.355 mm median TRE. third_order had the lowest ablation median (0.897 mm).
shepp_logan selected axial/ridge_005 and analytic on independent data. Its frozen trigger used combined at 1.0964012421594205 with a 200 ms cap. Reference feature model construction took 19.20 s and noise calibration took 0.37 s. Reference reconstruction took 1.32 s.
With the same ridge setting at 300k, shepp_logan's global covariance had 1.432 mm median TRE. angular_axial had the lowest ablation median (1.293 mm).
Development Spearman correlations with refinement TRE improvement were residual 0.01, uncertainty -0.22, condition 0.18, likelihood_improvement 0.80, last_update 0.32.

The separate oracle refinement yielded finite objective solutions on 6/6 representative frames. All TRE threshold success rates keep failed frames in the denominator. Median and P95 TRE are computed among finite pose estimates. The held-out sample is a pilot and does not establish a clinical tolerance or a population-level guarantee.

## Baseline remeasurement and total cost

Conventional methods used Exp. 3's development-selected settings. The remeasurement included EM support mask and denominator allocation in preprocessing and rebuilt the reference registration caches. The archived paired timings are available alongside the new measurements. Runtime summaries include projection preparation and feature extraction at the relevant stage. Common scanner setup and reference and method-specific precomputations are separately listed in the cumulative table.

At 300k, MLEM had archived median 58.42 ms and current median 58.34 ms on the same observations. This is a fresh run with current GPU timing.
At 300k, OSEM had archived median 59.57 ms and current median 60.68 ms on the same observations. This is a fresh run with current GPU timing.
At 300k, low_resolution had archived median 50.25 ms and current median 50.50 ms on the same observations. This is a fresh run with current GPU timing.
At 300k, backprojection had archived median 51.33 ms and current median 51.83 ms on the same observations. This is a fresh run with current GPU timing.
The pilot did not supply an eligible method from both classes at the 300k, 1 mm and 80% operating point.
At a matched median budget of 60 ms, MLEM was the most accurate eligible method in its class at 0.686 mm median TRE.
At a matched median budget of 60 ms, adaptive_refinement was the most accurate eligible method in its class at 0.477 mm median TRE.
For brainweb, adaptive refinement projects to 57.5 s over 600 frames with a reusable reference-specific model, and 12552.2 s when rebuilding it per frame.
For shepp_logan, adaptive refinement projects to 79.1 s over 600 frames with a reusable reference-specific model, and 11801.6 s when rebuilding it per frame.

Cumulative observed values sum measured components for the available paired workload. Larger workloads are extrapolated with the measured mixed-count frame mean. The no-reuse scenario rebuilds method precomputation for each frame and retains the common reconstructed PET reference. The cold-native-sensitivity column includes a separate 2.03 s GPU measurement of the full native sensitivity backprojection. Baseline subset and grid-specific sensitivities are already part of method setup.

## Implications

The gradient timing table identifies whether the savings in objective evaluations offset backprojection and warp-derivative work in actual wall time. The held-out comparative tables expose any accuracy loss from finite budgets, early stopping and skipped refinement. A future learned initializer can be evaluated by initial TRE, calibrated failure detection and the number of subsequent exact objective calls. A feature surrogate can be evaluated on cross-phantom residual calibration before using it to decide when to skip refinement.

The 300k adaptive pilot missed the 1 mm operating point on 3 brainweb independent_combined frames.
The 300k adaptive pilot missed the 1 mm operating point on 3 brainweb rotation frames.
The 300k adaptive pilot missed the 1 mm operating point on 1 brainweb stationary frames.
The 300k adaptive pilot missed the 1 mm operating point on 1 brainweb translation frames.
The 300k adaptive pilot missed the 1 mm operating point on 3 shepp_logan independent_combined frames.
The 300k adaptive pilot missed the 1 mm operating point on 2 shepp_logan rotation frames.
The 300k adaptive pilot missed the 1 mm operating point on 1 shepp_logan trajectory frames.

## Data and figures

- [budget analysis](budget_analysis.csv)
- [deadline replay](deadline_replay.csv)
- [exp03 trace audit](exp03_trace_audit.csv)
- [gradient validation](gradient_validation.csv)
- [gradient runtime](gradient_runtime.csv)
- [feature validation](feature_validation.csv)
- [feature ablation](feature_ablation.csv)
- [decision calibration](decision_calibration.csv)
- [selective refinement](selective_refinement.csv)
- [oracle comparison](oracle_comparison.csv)
- [conventional remeasurement](conventional_remeasurement.csv)
- [accuracy efficiency](accuracy_efficiency.csv)
- [matched accuracy](matched_accuracy.csv)
- [matched runtime](matched_runtime.csv)
- [cumulative runtime](cumulative_runtime.csv)
- [Native sensitivity timing and cache validation](native_sensitivity.json)
- [01 evaluation budget](figures/01_evaluation_budget.png)
- [02 elapsed time](figures/02_elapsed_time.png)
- [03 early stopping](figures/03_early_stopping.png)
- [04 gradient comparison](figures/04_gradient_comparison.png)
- [05 gradient runtime](figures/05_gradient_runtime.png)
- [06 feature ablation](figures/06_feature_ablation.png)
- [07 feature dimension](figures/07_feature_dimension.png)
- [08 motion error](figures/08_motion_error.png)
- [09 selective refinement](figures/09_selective_refinement.png)
- [10 accuracy runtime](figures/10_accuracy_runtime.png)
- [11 matched accuracy](figures/11_matched_accuracy.png)
- [12 cumulative runtime](figures/12_cumulative_runtime.png)
