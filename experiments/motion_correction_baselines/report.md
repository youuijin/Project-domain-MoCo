# Motion-correction baselines

Matched Vision 600 non-TOF pilot. The acquisition is 60 seconds at a nominal 300,000 true coincidences per second. Existing Sudden, Gradual and Complex trajectories are integrated within each one-second window using the archived motion engine and midpoint intervals of at most 0.25 seconds. Each baseline receives the same sampled events. No attenuation, scatter, random coincidence background or CT registration was added.

## Definitions

- **B0** merges all observations and runs 10 MLEM iterations on the standard 2 mm grid.
- **B1** reconstructs six consecutive 10-second frames at 2 mm. It estimates a rigid transform to the first frame by GPU multiscale NCC registration, resamples each floating image once, and sums integrated activities. The primary comparison uses 10 MLEM iterations per frame to match B0. The first pilot used five per frame and is listed separately.
- **B2** is a Park-based implementation. It computes a one-second, count-weighted LOR-midpoint COD in three dimensions and smooths it with a bilateral filter. An adjacent-only Ward-style merge yields variable-length intervals. The registration images use five MLEM iterations at approximately 4 mm. A chronological Summing Tree aligns each floating node by iterative 3D resampling and mutual information of two orthogonal summed projections. It propagates composed transforms from the first interval. The final 10-iteration 2 mm MLEM uses each interval’s estimated transform in the forward model and the transpose trilinear warp in the backprojection and sensitivity. The tree sum serves as a registration target.

## What the attachment specifies

Park et al. (2024), pp. 3–4 and Fig. 1, describe the one-second 3D distribution center, adaptive bilateral smoothing, Merging Adjacent Clustering, non-attenuation-corrected interval reconstructions, projection mutual information, Summing Tree Structure and correction within iterative reconstruction. Their clinical acquisition uses TOF and a different reconstruction schedule.

The paper does not specify enough detail to reproduce the Siemens prototype. It does not give the exact list-mode COD localization rule, bilateral kernel and adaptation rules, adjacent merge distance and stopping thresholds, minimum segment duration, production tree ordering and weighting, MI histogram/mask and optimizer schedule, or the implementation of motion-aware sensitivity and correction effects. The text describes two projections and Fig. 1A depicts three orthogonal views. This implementation uses two (axial and sagittal). The chosen 2 s temporal scale and 3 noise-unit range, robust MAD noise scale, adjacent Ward cost, χ²(3) 0.999 threshold, 3 s minimum segment, chronological fan-in three, 32 MI bins and bounded Powell optimizer (220 evaluations per registration) are pilot implementation choices. LOR midpoints are a geometric proxy for event location. The original clustering and tree references are the conference works cited as [13] and [14] in the attachment.

## Results

Image comparisons use the common first-second midpoint pose as the evaluation frame. The first ten-second reconstruction in B1 and the first cluster in B2 can average motion, especially under the Gradual trajectory. NRMSE is calculated within the known phantom support after a single fitted activity scale. The stationary reference is an independent equal-duration no-motion MLEM. Runtime excludes the shared acquisition simulation, image-quality metrics and file I/O. The first 4 mm frame reconstruction includes sensitivity preparation; later cases reuse it. The CSV records segmentation, aggregation, frame reconstruction, registration/merging, final reconstruction and operator setup separately. In the segmentation figures, shading shows simulated transition intervals for evaluation only and red lines show estimated cluster boundaries. A cluster can span more than one motion transition, as BrainWeb Complex does from 10 to 38 seconds.

| Phantom | Trajectory | Method | Frames | Relative NRMSE to truth | NCC to truth | Relative NRMSE to stationary | Runtime s |
|---|---|---|---:|---:|---:|---:|---:|
| brainweb | sudden | baseline_0 | 1 | 0.389 | 0.839 | 0.224 | 1.92 |
| brainweb | sudden | baseline_1 | 6 | 0.391 | 0.838 | 0.180 | 1.41 |
| brainweb | sudden | baseline_2_park_based | 4 | 0.326 | 0.891 | 0.142 | 7.41 |
| brainweb | gradual | baseline_0 | 1 | 0.482 | 0.767 | 0.327 | 1.56 |
| brainweb | gradual | baseline_1 | 6 | 0.413 | 0.838 | 0.188 | 1.38 |
| brainweb | gradual | baseline_2_park_based | 12 | 0.344 | 0.890 | 0.135 | 5.11 |
| brainweb | complex | baseline_0 | 1 | 0.447 | 0.783 | 0.285 | 1.57 |
| brainweb | complex | baseline_1 | 6 | 0.398 | 0.832 | 0.185 | 1.36 |
| brainweb | complex | baseline_2_park_based | 6 | 0.337 | 0.882 | 0.134 | 3.56 |
| shepp_logan | sudden | baseline_0 | 1 | 0.388 | 0.832 | 0.233 | 1.51 |
| shepp_logan | sudden | baseline_1 | 6 | 0.410 | 0.809 | 0.204 | 1.29 |
| shepp_logan | sudden | baseline_2_park_based | 4 | 0.291 | 0.912 | 0.105 | 4.71 |
| shepp_logan | gradual | baseline_0 | 1 | 0.519 | 0.691 | 0.386 | 1.48 |
| shepp_logan | gradual | baseline_1 | 6 | 0.432 | 0.803 | 0.222 | 1.28 |
| shepp_logan | gradual | baseline_2_park_based | 13 | 0.317 | 0.902 | 0.113 | 4.72 |
| shepp_logan | complex | baseline_0 | 1 | 0.492 | 0.708 | 0.358 | 1.48 |
| shepp_logan | complex | baseline_1 | 6 | 0.426 | 0.792 | 0.219 | 1.28 |
| shepp_logan | complex | baseline_2_park_based | 6 | 0.312 | 0.896 | 0.112 | 3.50 |
| brainweb | sudden | baseline_1_10iter | 6 | 0.328 | 0.890 | 0.136 | 2.33 |
| brainweb | gradual | baseline_1_10iter | 6 | 0.348 | 0.888 | 0.135 | 2.05 |
| brainweb | complex | baseline_1_10iter | 6 | 0.339 | 0.881 | 0.136 | 2.06 |
| shepp_logan | sudden | baseline_1_10iter | 6 | 0.296 | 0.909 | 0.104 | 1.91 |
| shepp_logan | gradual | baseline_1_10iter | 6 | 0.327 | 0.896 | 0.120 | 1.81 |
| shepp_logan | complex | baseline_1_10iter | 6 | 0.321 | 0.891 | 0.118 | 1.82 |

| Primary method | Cases | Median NRMSE to truth | Median NRMSE to stationary | Median runtime s |
|---|---:|---:|---:|---:|
| baseline_0 | 6 | 0.464 | 0.306 | 1.54 |
| baseline_1_10iter | 6 | 0.327 | 0.127 | 1.98 |
| baseline_2_park_based | 6 | 0.321 | 0.123 | 4.72 |

Run the baseline module for each phantom from the project root in the existing PET CUDA environment. The main module produces both B1 iteration settings. The iteration_check module can replay B1 with ten iterations on observations from an earlier run.

    python -m experiments.motion_correction_baselines.run brainweb
    python -m experiments.motion_correction_baselines.run shepp_logan
    python -m experiments.motion_correction_baselines.report

## Files

- [Configuration](config.json)
- [Metrics and runtime breakdown](metrics.csv)
- [B1 matched 10-iteration results and timing](iteration_check.csv)
- [brainweb_complex_images](figures/brainweb_complex_images.png)
- [brainweb_complex_segmentation](figures/brainweb_complex_segmentation.png)
- [brainweb_gradual_images](figures/brainweb_gradual_images.png)
- [brainweb_gradual_segmentation](figures/brainweb_gradual_segmentation.png)
- [brainweb_sudden_images](figures/brainweb_sudden_images.png)
- [brainweb_sudden_segmentation](figures/brainweb_sudden_segmentation.png)
- [quality_runtime](figures/quality_runtime.png)
- [shepp_logan_complex_images](figures/shepp_logan_complex_images.png)
- [shepp_logan_complex_segmentation](figures/shepp_logan_complex_segmentation.png)
- [shepp_logan_gradual_images](figures/shepp_logan_gradual_images.png)
- [shepp_logan_gradual_segmentation](figures/shepp_logan_gradual_segmentation.png)
- [shepp_logan_sudden_images](figures/shepp_logan_sudden_images.png)
- [shepp_logan_sudden_segmentation](figures/shepp_logan_sudden_segmentation.png)
