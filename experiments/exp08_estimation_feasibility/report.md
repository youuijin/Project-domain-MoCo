# Experiment 8 · Motion information and estimation feasibility

The pilot uses the existing Vision 600 non-TOF scanner and independent stationary reconstructed PET references. The comparisons below use shared observations within each stage. The native and grouped ceiling uses 4 archived frames at 300k across two phantoms. Temporal tracking uses the BrainWeb simulation over all three archived 60 s scenarios. Training audits are phantom-specific. No clinical or population-level conclusions are drawn.

## A · Representation ceiling

The native method is exact sparse Poisson. Each grouped method sums expected counts over the same physical bins as its observed counts, and uses the adjoint of that same grouping. The positive-count term and complete expected-mass term are both evaluated. Forward mass, adjoint dot products and directional gradients were checked. The 6-DOF solver uses the same data-derived feature-Jacobian start and 85-evaluation limit. It does not receive the injected direction. Grouped timing includes full streamed projection and backprojection and is a feasibility cost.

| Layout | n | Median TRE mm | P95 TRE mm | ≤1 mm | Median time s |
|---|---:|---:|---:|---:|---:|
| native | 4 | 0.242 | 0.307 | 100.0% | 0.349 |
| 8x8x16x3 | 4 | 0.272 | 0.434 | 100.0% | 32.891 |
| 16x6x8x5 | 4 | 0.232 | 0.404 | 100.0% | 48.525 |
| 32x3x4x5 | 4 | 0.243 | 0.293 | 100.0% | 38.740 |
| 16x3x4x5 | 4 | 0.179 | 0.377 | 100.0% | 44.571 |
The largest tested grouped directional-derivative relative error was 0.08%.

## B · Audit of the existing correspondence network

The worker used the existing CUDA PyTorch environment and Exp. 7 architecture. Training inputs retained the original count normalization. Independent-repeat tests drew Poisson counts at the same training poses, so their difference probes noise rather than unseen motion. A second reconstructed reference was then substituted for the same repeat. A clean single-example test verifies that the code can transmit supervision and memorize a pose. It cannot establish input discriminability by itself.

| Phantom | Condition | n | Median TRE mm | P95 TRE mm | Translation prediction SD mm |
|---|---|---:|---:|---:|---:|
| brainweb | train | 96 | 6.757 | 9.563 | 0.000 |
| brainweb | validation | 16 | 6.519 | 8.519 | 0.000 |
| brainweb | test | 7 | 5.638 | 7.658 | 0.000 |
| brainweb | noise_free_single | 1 | 0.311 | 0.311 | 0.000 |
| brainweb | small_training | 12 | 0.045 | 0.644 | 4.714 |
| brainweb | independent_Poisson | 12 | 4.911 | 6.252 | 4.723 |
| brainweb | independent_reference | 12 | 4.807 | 6.278 | 4.730 |
| shepp_logan | train | 96 | 5.373 | 7.685 | 0.000 |
| shepp_logan | validation | 16 | 5.660 | 7.294 | 0.000 |
| shepp_logan | test | 7 | 4.989 | 7.151 | 0.000 |
| shepp_logan | noise_free_single | 1 | 0.406 | 0.406 | 0.000 |
| shepp_logan | small_training | 12 | 0.275 | 1.399 | 4.082 |
| shepp_logan | independent_Poisson | 12 | 0.937 | 2.776 | 3.977 |
| shepp_logan | independent_reference | 12 | 0.936 | 2.808 | 3.978 |
Encoder gradient norms on the first step ranged from 0.000676 to 0.00294 across the clean and small-set controls.
The audit checked factor-of-two exposure invariance of normalized input, a known +90° rotation, physical translation scaling and left composition on a probe point. The CSV records input norms and the encoded reference–moving difference for the overfitting controls.

The learning-curve table includes the recorded 48- and 96-pose validation runs. Larger pose counts were deferred while the small-set and independent-reference failures remained unresolved.

## E · One underlying acquisition for all causal policies

Each one-second interval uses the motion engine's keyframe boundaries and midpoint quadrature at a maximum 0.25 s moving step. Warped activity is exposure averaged before one linear projection and one Poisson draw. None of the initializers sees previous ground truth. The reset threshold is the stationary 95th percentile of changes in the feature pose. The midpoint TRE and RMS residual over the acquisition interval are both recorded. Per-method total time sums its measured frame costs and excludes the shared simulation.

| Initialization | Updates | Median TRE mm | Interval RMS mm | ≤1 mm | Median ms | P95 ms | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|
| independent | 1 | 0.543 | 0.789 | 86.1% | 26.42 | 27.00 | 4.77 |
| independent | 2 | 0.308 | 0.506 | 99.4% | 45.49 | 46.25 | 8.19 |
| independent | 3 | 0.252 | 0.433 | 100.0% | 64.79 | 65.49 | 11.64 |
| previous | 1 | 0.268 | 1.217 | 91.7% | 23.97 | 24.38 | 4.32 |
| previous | 2 | 0.213 | 0.890 | 97.2% | 43.23 | 43.85 | 7.78 |
| previous | 3 | 0.221 | 0.520 | 98.9% | 62.50 | 63.36 | 11.25 |
| velocity | 1 | 0.231 | 1.045 | 88.9% | 24.32 | 24.74 | 4.39 |
| velocity | 2 | 0.208 | 0.836 | 96.7% | 43.56 | 44.33 | 7.85 |
| velocity | 3 | 0.222 | 0.483 | 98.9% | 62.79 | 63.70 | 11.31 |
| reset | 1 | 0.272 | 0.524 | 96.7% | 26.47 | 26.93 | 4.77 |
| reset | 2 | 0.216 | 0.435 | 99.4% | 45.73 | 46.44 | 8.24 |
| reset | 3 | 0.223 | 0.419 | 100.0% | 64.98 | 65.87 | 11.71 |

The recovery table starts at the largest adjacent midpoint-pose change and requires two consecutive frames within 1 mm. It records terminal TRE and signed excess length of the estimated translation path as drift diagnostics.
- Sudden, one-update independent recovered in 0 s and ended at 0.508 mm TRE.
- Sudden, one-update previous recovered in 6 s and ended at 0.127 mm TRE.
- Sudden, one-update velocity recovered in 6 s and ended at 0.060 mm TRE.
- Sudden, one-update reset recovered in 0 s and ended at 0.151 mm TRE.
- The common reconstructed reference took 1.42 s and Fisher proposal setup took 2.44 s.
- sudden full comparative replay took 42.4 s, of which 13.3 s was shared simulation.
- gradual full comparative replay took 109.0 s, of which 79.6 s was shared simulation.
- complex full comparative replay took 79.7 s, of which 50.7 s was shared simulation.

The image comparison uses the same 300k moving MLEM volume at the largest sudden midpoint jump. Each pose is applied once after reconstruction for display. The moving and aligned panels share the same display scale.

## C · Low-dimensional nonlinear response

The reference-specific models share exact grouped teacher projections. All predicted cells are clipped to nonnegative rates and their full sum enters the Poisson objective. Unsupported positive observations produce infinite objective values. The PCA models use 16 modes with quadratic or compact RBF coefficient regression. Directional derivatives use the same finite difference points for the exact and approximate projections.

| Method | Projection rel. L2 | Derivative rel. L2 | Finite candidate NLL | Rank vs exact NLL | Exact projection ms | Prediction ms |
|---|---:|---:|---:|---:|---:|---:|
| linear | 0.018 | 0.270 | 0/44 | — | 1447.49 | 0.116 |
| quadratic | 0.007 | 0.157 | 0/44 | — | 1447.49 | 0.285 |
| pca_quadratic | 0.009 | 0.198 | 0/44 | — | 1447.49 | 0.267 |
| pca_rbf | 0.026 | 0.478 | 14/44 | 0.593 | 1447.49 | 0.256 |
Median reference teacher setup and fitting times were 94.23 s and 0.41 s. The separate reference reconstruction took 1.38 s. Finite support and total mass error are recorded per frame.

## D · Learned matching cost

Candidates surround the data-derived feature estimate; the injected pose is excluded. All candidate templates are exact grouped projections. Learned scores use physical marginals and global rate discrepancy, and predict relative NLL, pairwise order, or whether a training hypothesis generated the observation. This separates ranking accuracy from the cost of generating the bank. GPU batch scoring times exclude the explicitly measured bank construction, so the cached score is not an end-to-end acceleration claim.

| Method | n | Rank vs exact | Median TRE mm | ≤1 mm | Cached score ms |
|---|---:|---:|---:|---:|---:|
| exact_bank | 4 | 1.000 | 1.149 | 25.0% | 0.553 |
| relative_nll | 4 | 0.891 | 1.149 | 25.0% | 1.164 |
| pairwise_ranking | 4 | 0.950 | 1.149 | 25.0% | 1.164 |
| compatibility_classifier | 4 | 0.891 | 1.149 | 25.0% | 1.164 |
| native_sparse_continuous | 4 | — | 0.233 | 100.0% | 182.488 |
| Exp7 direct same-reference | 4 | — | 5.117 | 0.0% | 2.073 |
The median bank construction time was 15.96 s per frame.

## Interpretation and priority

The temporal configurations did not meet all three pilot operating criteria together.
One reset-enabled Fisher update gave 0.272 mm median TRE, 96.7% success and 26.47 ms median frame time. Two independent Fisher updates gave 0.308 mm, 99.4% and 45.49 ms under the same replay. The median frame-time reduction was 41.8%.
On the same 4 replay frames with the same reference and 114,240-cell layout, the frozen Exp. 7 direct head had 5.264 mm median TRE and exact grouped optimization had 0.232 mm. The learned encoder pools the grid internally.
Comparing an exact optimization with the earlier network at the same grid size separates the information ceiling from learned readout error. The audit assesses gradients, memorization and two specific distribution shifts, and cannot identify a unique architecture or data cause from two phantoms.
The frozen brainweb checkpoint had 3.6e-06 mm translation prediction standard deviation on its training set. Retraining on 12 examples gave 0.045 mm median TRE on the fitted counts, 4.911 mm after resampling only the photons, and 4.807 mm after also changing reconstructed reference. In this controlled check, the resampled observations account for the main increase in error.
The frozen shepp_logan checkpoint had 1e-06 mm translation prediction standard deviation on its training set. Retraining on 12 examples gave 0.275 mm median TRE on the fitted counts, 0.937 mm after resampling only the photons, and 0.936 mm after also changing reconstructed reference. In this controlled check, the resampled observations account for the main increase in error.
The lowest projection error came from quadratic (0.7%). The lowest derivative error came from quadratic (15.7%). Derivative and candidate ordering errors constrain use in a continuous optimizer.
The lowest learned bank-selection TRE was 1.149 mm for relative_nll. Reranking the same bank by exact NLL gave 1.149 mm. These estimates share the candidate proposal coverage and the cost of building exact projection templates.

The next priority is independent validation of causal physical warm starts with explicit reset and recovery analysis. Attenuation, scatter, randoms and CT alignment were outside this pilot. Earlier compact PCI results are for a simplified baseline. A full DL-HMC++ reproduction was outside the pilot scope.

## Stage completion

- representation · complete
- audit · complete
- temporal · complete
- nonlinear · complete
- matching · complete

## Files

- [accuracy_efficiency](accuracy_efficiency.csv)
- [audit_optimization_trace](audit_optimization_trace.csv)
- [learning_curve](learning_curve.csv)
- [matching_cost](matching_cost.csv)
- [matching_regression](matching_regression.csv)
- [nonlinear_projection](nonlinear_projection.csv)
- [representation_ceiling](representation_ceiling.csv)
- [temporal_tracking](temporal_tracking.csv)
- [tracking_recovery_and_drift](tracking_recovery_and_drift.csv)
- [training_audit](training_audit.csv)
- [01_representation_ceiling](figures/01_representation_ceiling.png)
- [02_training_audit](figures/02_training_audit.png)
- [03_temporal_tracking](figures/03_temporal_tracking.png)
- [04_nonlinear_projection](figures/04_nonlinear_projection.png)
- [05_matching_cost](figures/05_matching_cost.png)
- [06_temporal_image_alignment](figures/06_temporal_image_alignment.png)
