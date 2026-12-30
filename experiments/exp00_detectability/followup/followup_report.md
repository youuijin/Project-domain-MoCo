# Experiment 0 follow-up

The follow-up uses the existing Vision 600 simulation and the Shepp–Logan and BrainWeb 04 phantoms. It covers signed ±2, ±5, ±10 mm translations and ±2°, ±5°, ±10° rotations around each axis. The pilot inputs, seed 20261229, and results were preserved. Original and 4×4 view/radial sum pooling use the same sampled counts. The endpoint is motion detectability and feature behavior.

The nominal stationary rate is 300,000 true coincidences/s. Within each trial, the same exposure-to-rate scale applies to the stationary and moved phantom. This preserves motion-associated sensitivity changes in the expected moving-frame total. All reported AUROCs compare one motion pose with its matched independent H0 test set. AUROC summarizes ranking using the fixed score direction. Detection sensitivity uses the 95th percentile of the matched independent H0 calibration scores with a strict greater-than rule. Repeated motion conditions share the appropriate H0 cohort.

## A. Sparse Poisson LRT

For equal exposures and observed totals $N_1,N_2$, the gap below the bound $2\log(2)(N_1+N_2)$ is $2\sum_{i:a_i b_i>0}[a_i\log(1+b_i/a_i)+b_i\log(1+a_i/b_i)]$. This gives equality for disjoint occupied supports. When the overlap loss is small, motions that lower the total can lower the original deviance as well. The following table shows matched Z shifts on the original sinogram at 1.5M expected counts per window. Jaccard and bound ratio are medians of the moving-pair replicates. H0 values are shown for comparison.

| Phantom | Z shift | Expected count change | Median Jaccard | Median deviance / bound | Original AUROC | Normalized AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Shepp–Logan | +0 mm | +0.000% | 0.00838 | 0.98338 | — | — |
| Shepp–Logan | -2 mm | -0.094% | 0.00833 | 0.98349 | 0.315 | 0.816 |
| Shepp–Logan | +2 mm | -0.005% | 0.00833 | 0.98348 | 0.525 | 0.709 |
| Shepp–Logan | -5 mm | -0.421% | 0.00819 | 0.98376 | 0.026 | 1.000 |
| Shepp–Logan | +5 mm | -0.199% | 0.00817 | 0.98380 | 0.397 | 0.997 |
| Shepp–Logan | -10 mm | -1.370% | 0.00789 | 0.98434 | 0.000 | 1.000 |
| Shepp–Logan | +10 mm | -0.942% | 0.00787 | 0.98440 | 0.000 | 1.000 |
| BrainWeb 04 | +0 mm | +0.000% | 0.00512 | 0.98983 | — | — |
| BrainWeb 04 | -2 mm | +0.015% | 0.00511 | 0.98984 | 0.495 | 0.530 |
| BrainWeb 04 | +2 mm | -0.093% | 0.00513 | 0.98980 | 0.270 | 0.490 |
| BrainWeb 04 | -5 mm | -0.117% | 0.00504 | 0.98998 | 0.353 | 0.921 |
| BrainWeb 04 | +5 mm | -0.384% | 0.00503 | 0.99000 | 0.006 | 0.880 |
| BrainWeb 04 | -10 mm | -0.686% | 0.00493 | 0.99019 | 0.000 | 1.000 |
| BrainWeb 04 | +10 mm | -1.220% | 0.00493 | 0.99020 | 0.000 | 1.000 |

The weakest fixed-direction original LRT result for each phantom and motion family is shown below. The change in original deviance and bound compares median H1 with median H0. A motion can reduce the bound through count loss and increase deviance through reduced overlap. The two effects can oppose each other.

| Phantom | Motion | Expected counts | Expected count change | Δ median bound | Δ median deviance | Original AUROC | Normalized AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| Shepp–Logan | translation Z -10mm | 300,000 | -1.370% | -5,823 | -5,555 | 0.000 | 0.947 |
| Shepp–Logan | rotation Z -5° | 30,000 | +0.001% | -214 | -200 | 0.381 | 0.570 |
| BrainWeb 04 | translation Z +10mm | 1,500,000 | -1.220% | -25,211 | -23,421 | 0.000 | 1.000 |
| BrainWeb 04 | rotation X +10° | 9,000,000 | -0.451% | -54,342 | -24,235 | 0.000 | 1.000 |

Every method uses larger scores as stronger motion evidence. Count-normalized deviance is $D/(N_1+N_2)$. Total-count variation uses $|N_1-N_2|$, and occupied-bin dissimilarity uses $1-\mathrm{Jaccard}$. The full-bin conditional deviance removes the marginal count-imbalance term and uses an empirical H0 threshold. The conditional Monte Carlo test conditions on both observed frame totals and the combined counts in a fixed 3×3×3 view/radial/axial partition. A multivariate hypergeometric draw reallocates the counts given those margins, with 399 random reallocations, a plus-one p-value, and $-\log p$ as the score. Both representations induce the same 27 groups. Ties at the minimum Monte Carlo p-value can limit AUROC resolution. Both conditional analyses use simulation or empirical calibration in the sparse regime.

A and B reuse the pilot's 30k, 300k, 1.5M, and 9M expected counts and its independent 200 calibration and 200 static-test pairs per phantom and count, with 20 H1 pairs per pose. The six A methods are compared below. Values are medians across both phantoms and all signed poses within each motion family at 1.5M.

| Metric | Original translation | Original rotation | Pooling translation | Pooling rotation |
|---|---:|---:|---:|---:|
| Original LRT | 0.524 | 0.537 | 0.929 | 0.730 |
| Count-normalized LRT | 0.941 | 0.680 | 1.000 | 0.835 |
| Total-count difference | 0.537 | 0.514 | 0.537 | 0.514 |
| 1 − occupied Jaccard | 0.939 | 0.683 | 1.000 | 0.837 |
| Conditional MC · 27 cells | 0.998 | 0.907 | 0.998 | 0.907 |
| Conditional full-bin deviance | 0.524 | 0.537 | 0.929 | 0.730 |

## B. LOR midpoint features

Each occupied bin contributes its count to a 3D LOR midpoint. In pooling the representative midpoint is the 4×4 block coordinate and the axial plane stays fixed. The weighted population covariance records six independent components. The Frobenius norm includes symmetric off-diagonals twice. The standardized score divides the combined nine-dimensional signed difference by independent H0 standard deviations, then takes its Euclidean norm. Mahalanobis centers with the H0 mean and uses the inverse of the H0 feature covariance after standardizing. The first 100 independent H0 calibration pairs fit center, scale, and covariance. The other 100 set the cutoff. Standard deviations have a floor of $10^{-8}$ in their respective units and the standardized covariance has 5% shrinkage toward the identity.

Across 16 fits, the maximum matrix condition number changed from 3.9 to 3.6.

| Moving counts | Representation | Motion | COD | Covariance | Standardized combination | Mahalanobis |
|---:|---|---|---:|---:|---:|---:|
| 30,000 | original | translation | 1.000 | 0.569 | 1.000 | 1.000 |
| 30,000 | original | rotation | 0.614 | 0.623 | 0.722 | 0.713 |
| 30,000 | pooling | translation | 1.000 | 0.569 | 1.000 | 1.000 |
| 30,000 | pooling | rotation | 0.609 | 0.631 | 0.721 | 0.705 |
| 300,000 | original | translation | 1.000 | 0.634 | 1.000 | 1.000 |
| 300,000 | original | rotation | 0.713 | 0.992 | 0.996 | 0.996 |
| 300,000 | pooling | translation | 1.000 | 0.636 | 1.000 | 1.000 |
| 300,000 | pooling | rotation | 0.712 | 0.991 | 0.996 | 0.996 |
| 1,500,000 | original | translation | 1.000 | 0.909 | 1.000 | 1.000 |
| 1,500,000 | original | rotation | 0.979 | 1.000 | 1.000 | 1.000 |
| 1,500,000 | pooling | translation | 1.000 | 0.911 | 1.000 | 1.000 |
| 1,500,000 | pooling | rotation | 0.979 | 1.000 | 1.000 | 1.000 |
| 9,000,000 | original | translation | 1.000 | 1.000 | 1.000 | 1.000 |
| 9,000,000 | original | rotation | 1.000 | 1.000 | 1.000 | 1.000 |
| 9,000,000 | pooling | translation | 1.000 | 1.000 | 1.000 | 1.000 |
| 9,000,000 | pooling | rotation | 1.000 | 1.000 | 1.000 | 1.000 |

For each phantom and representation, regress each signed ΔCOD component separately against the six signed GT shifts along each axis. The table shows slopes on the original sinogram. The companion CSV includes every cross-axis slope, intercept, $R^2$, and maximum absolute residual, including pooling.

| Phantom | GT shift axis | ΔCOD_x slope | ΔCOD_y slope | ΔCOD_z slope | Matched-axis R² |
|---|---|---:|---:|---:|---:|
| Shepp–Logan | X | +0.5015 | -0.0001 | +0.0001 | 1.0000 |
| Shepp–Logan | Y | -0.0001 | +0.5024 | +0.0005 | 1.0000 |
| Shepp–Logan | Z | -0.0011 | +0.0033 | +0.7398 | 1.0000 |
| BrainWeb 04 | X | +0.5054 | -0.0000 | -0.0000 | 1.0000 |
| BrainWeb 04 | Y | -0.0002 | +0.5049 | +0.0000 | 1.0000 |
| BrainWeb 04 | Z | -0.0001 | -0.0059 | +0.7192 | 1.0000 |

For rotation, eigenvectors are ordered by descending eigenvalue and their stored sign makes the largest absolute component positive. The comparison angle uses $\arccos|v^\top w|$, so axes equivalent up to sign have zero discrepancy. The reference axis is also transformed by the known 3D rotation for comparison. A pair is flagged when either covariance has a minimum adjacent relative eigengap below 5%. Small gaps can make ordered eigenvectors unstable. The leading-axis residual compares the corresponding measured axis to the GT-rotated stationary axis.

| Phantom | Representation | Flagged noise-free rotations | Median raw leading-axis change | Median residual to GT-rotated axis |
|---|---|---:|---:|---:|
| Shepp–Logan | original | 0/18 | 0.69° | 1.54° |
| Shepp–Logan | pooling | 0/18 | 0.69° | 1.54° |
| BrainWeb 04 | original | 1/18 | 2.32° | 5.52° |
| BrainWeb 04 | pooling | 1/18 | 2.33° | 5.49° |

## C. Accumulated stationary reference

Each finite-reference ratio has 120 calibration and 120 independent H0 test pairs per phantom and moving-frame target. H1 uses 20 independent pairs per pose. The common H0 rate is $\hat r_i=(y_{1i}+y_{2i})/(\tau_1+\tau_2)$ with expected counts $m_{1i}=\tau_1\hat r_i$ and $m_{2i}=\tau_2\hat r_i$. The equal-rate vs separate-rate Poisson deviance uses these exposure-dependent expectations. The known-reference score is the one-sample Poisson deviance against the fixed stationary expected counts at the moving exposure. If an observed event has zero reference expectation, the score is infinite under the simulation model. These cases are retained in the CSV, given tied ranks, and quantified below. For the known-reference rows `count_a` is the deterministic expected count at the moving exposure.

| Moving counts | Representation | Motion | 1× | 5× | 10× | 30× | Known reference |
|---:|---|---|---:|---:|---:|---:|---:|
| 30,000 | original | translation | 0.474 | 0.483 | 0.504 | 0.469 | 1.000 |
| 30,000 | original | rotation | 0.490 | 0.536 | 0.513 | 0.520 | 0.963 |
| 30,000 | pooling | translation | 0.471 | 0.491 | 0.513 | 0.510 | 1.000 |
| 30,000 | pooling | rotation | 0.486 | 0.536 | 0.508 | 0.529 | 0.843 |
| 300,000 | original | translation | 0.489 | 0.497 | 0.468 | 0.490 | 1.000 |
| 300,000 | original | rotation | 0.513 | 0.494 | 0.451 | 0.513 | 1.000 |
| 300,000 | pooling | translation | 0.534 | 0.620 | 0.635 | 0.849 | 1.000 |
| 300,000 | pooling | rotation | 0.518 | 0.562 | 0.563 | 0.636 | 1.000 |
| 1,500,000 | original | translation | 0.538 | 0.600 | 0.644 | 0.798 | 1.000 |
| 1,500,000 | original | rotation | 0.555 | 0.550 | 0.585 | 0.684 | 1.000 |
| 1,500,000 | pooling | translation | 0.936 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1,500,000 | pooling | rotation | 0.731 | 0.890 | 0.978 | 1.000 | 1.000 |

| Moving counts | Representation | Infinite H0 test scores | Infinite translation scores | Infinite rotation scores |
|---:|---|---:|---:|---:|
| 30,000 | original | 0/240 | 625/720 | 581/720 |
| 30,000 | pooling | 0/240 | 562/720 | 441/720 |
| 300,000 | original | 0/240 | 700/720 | 707/720 |
| 300,000 | pooling | 0/240 | 648/720 | 666/720 |
| 1,500,000 | original | 0/240 | 720/720 | 719/720 |
| 1,500,000 | pooling | 0/240 | 693/720 | 688/720 |

## Figures

- [Actual LRT and total-count approximation](figures/01_lrt_count_approximation.png)
- [LRT and occupied-bin overlap](figures/02_lrt_overlap.png)
- [Z shift and expected count change](figures/03_z_shift_total_count.png)
- [Original, normalized, and conditional LRT comparisons](figures/04_lrt_auroc.png)
- [Signed COD versus ground-truth translation](figures/05_signed_cod.png)
- [Covariance and eigenvectors versus rotation](figures/06_rotation_covariance.png)
- [COD, covariance, and combined-feature AUROC](figures/07_feature_auroc.png)
- [Reference exposure versus AUROC](figures/08_reference_count_auroc.png)
- [Noise-free and Poisson differences with separate and exposure-normalized scales](figures/09_difference_intensity_scales.png)

## Tables and reproducibility

- [Per-pair LRT and overlap](lrt_analysis.csv)
- [Per-pair features and noise-free feature differences](feature_analysis.csv)
- [Per-pair accumulated and known reference scores](reference_count_analysis.csv)
- [Per-pose AUROC, cutoff, sensitivity, and observed H0 false-positive rate](performance_summary.csv)
- [Feature calibration and regularization](feature_calibration.csv)
- [Signed COD regressions](noise_free_cod_linearity.csv)
- [Rotation eigenvector residuals by eigengap](noise_free_rotation_axes.csv)
- [Noise-free projection totals](projection_totals.csv)
- [GPU and runtime measurements](runtime.csv)
- [Small-subset numerical and runtime validation](subset_validation.json)

Shepp–Logan · 37 poses including stationary. Measured GPU worker wall time was 9.3 minutes across poses, with a maximum end-of-pose CuPy memory-pool reservation of 6.37 GiB.

BrainWeb 04 · 37 poses including stationary. Measured GPU worker wall time was 9.3 minutes across poses, with a maximum end-of-pose CuPy memory-pool reservation of 10.05 GiB.
