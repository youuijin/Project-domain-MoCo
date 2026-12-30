# Experiment 6 · Physics-guided learned motion updates

The fixed Exp. 5 Local Fisher configuration uses three updates, a 16k importance proposal and the original damping. The independent benchmark uses repeat 4 from X translation, Z rotation and two combined poses per phantom. Repeats 0 and 1 were added at 300k for the frozen configuration. Initialization and proposal ablations use repeat 4 only. Their medians are descriptive.

| Method | Counts | Config | Reference | n | Median ms | P95 ms | Median TRE | P95 TRE | ≤1 mm |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Local Fisher | 30000 | jacobian/16000 | archived reference | 8 | 46.99 | 48.08 | 0.745 | 1.888 | 75.0% |
| Local Fisher | 300000 | jacobian/16000 | archived reference | 24 | 62.50 | 65.02 | 0.320 | 0.529 | 100.0% |
| Local Fisher | 1500000 | jacobian/16000 | archived reference | 8 | 117.15 | 123.16 | 0.216 | 0.491 | 100.0% |
| Exp3 B2_OSEM | 30000 | archived | archived reference | 8 | 47.79 | 50.43 | 1.741 | 4.252 | 12.5% |
| Exp3 B2_OSEM | 300000 | archived | archived reference | 24 | 59.24 | 62.73 | 0.623 | 0.910 | 95.8% |
| Exp3 B2_OSEM | 1500000 | archived | archived reference | 8 | 102.81 | 108.96 | 0.264 | 2.471 | 75.0% |
| Exp4 feature_only | 300000 | archived | archived reference | 8 | 1.38 | 1.46 | 1.353 | 2.378 | 37.5% |
| Exp4 fixed_refinement | 300000 | archived | archived reference | 8 | 67.52 | 71.27 | 0.445 | 1.642 | 75.0% |
| Local Fisher independent | 300000 | archived | independent reference | 14 | 62.28 | 67.39 | 0.209 | 0.486 | 100.0% |
| OSEM + registration independent | 300000 | archived | independent reference | 14 | 61.42 | 63.86 | 0.667 | 1.600 | 85.7% |
| Exp4 feature independent | 300000 | archived | independent reference | 14 | 1.71 | 2.08 | 1.265 | 2.413 | 35.7% |
| Exp4 refinement independent | 300000 | archived | independent reference | 14 | 67.78 | 70.83 | 0.820 | 1.767 | 57.1% |
| direct | 300000 | 64 | independent reference | 14 | 26.96 | 27.49 | 3.625 | 6.231 | 0.0% |
| residual | 300000 | 64 | independent reference | 14 | 26.97 | 27.48 | 1.187 | 2.082 | 42.9% |
| distilled_update | 300000 | 64 | independent reference | 14 | 26.96 | 27.48 | 1.139 | 1.952 | 21.4% |
| frozen compact PCI | 300000 | archived | independent reference | 14 | 77.07 | 83.67 | 4.228 | 8.151 | 0.0% |

The three joint 300k targets were met by none of the tested configurations.

## Profile

Warp and FP columns include the exact objective and sampled Fisher work. Matrix time measures reduction and transfer after the derivative projections. The exact score keeps the original true-only model. The positive floor applies only to the Fisher metric.

- warp_s median 14.05 ms
- fp_s median 5.53 ms
- bp_s median 10.57 ms
- gradient_derivative_s median 12.59 ms
- matrix_s median 0.44 ms
- update_s median 0.11 ms
- setup_s median 2444.29 ms
- reference_s median 1366.65 ms
- Sampled Fisher derivative warps median 12.92 ms on the additional 300k repeats.
- Sampled Fisher forward calls median 3.53 ms on the additional 300k repeats.
- Exact Poisson objective and score median 35.88 ms on the additional 300k repeats.

## Cache and inference

The PET process streamed projections and cached reference/moving grouped LOR features and teacher values. The separate CUDA PyTorch process used those arrays with no PET dependencies. Training used 48 generated poses per phantom with independent validation poses. Validation and held-out learning estimates used a second independently reconstructed 9M stationary reference. Reference LOR tokens were sampled at 300k from each reconstructed activity model. OSEM, feature-only and fixed refinement were also rerun with the same independent reference and observations as the learned methods. Archived rows use the original reference.

The shared encoder takes weighted midpoint/direction/Plücker-moment tokens at 16, 64 or 128 groups. The residual head composes relative rigid transforms about the common image center. The score head was trained with Fisher whitening. Distilled updates predict one physical step. Network methods omit projections during inference. The preprocessing column charges the full shared token extraction and initialization. Neural frame time sums staged preprocessing and CUDA inference, including tensor upload and output transfer. Process IPC and cache reads are excluded. The setup column includes all three sampled operators. Image previews use one display scale for all versions of each moving frame and MLEM is used for visualization.

- 16 tokens median score cosine -0.090, relative magnitude error 1.449.
- 64 tokens median score cosine 0.076, relative magnitude error 1.012.
- 128 tokens median score cosine 0.185, relative magnitude error 0.788.

## Independent-reference diagnostics

- direct missed 1 mm on 14/14 frames. Failed poses were tx_plus5, rz_plus5, combined_2, combined_3, sudden, gradual, complex, tx_plus5, rz_plus5, combined_2, combined_3, sudden, gradual, complex.
- residual missed 1 mm on 8/14 frames. Failed poses were rz_plus5, combined_3, sudden, gradual, complex, rz_plus5, combined_2, gradual.
- distilled_update missed 1 mm on 11/14 frames. Failed poses were tx_plus5, rz_plus5, combined_2, combined_3, sudden, gradual, complex, combined_2, combined_3, sudden, gradual.
- frozen compact PCI missed 1 mm on 14/14 frames. Failed poses were tx_plus5, rz_plus5, combined_2, combined_3, sudden, gradual, complex, tx_plus5, rz_plus5, combined_2, combined_3, sudden, gradual, complex.
- direct improved finite exact likelihood relative to the feature initializer on 0/14 frames.
- residual improved finite exact likelihood relative to the feature initializer on 6/14 frames.
- distilled_update improved finite exact likelihood relative to the feature initializer on 0/14 frames.
- brainweb teacher evaluations took 1.60 s, excluding simulation, token generation and reference setup.
- shepp_logan teacher evaluations took 1.53 s, excluding simulation, token generation and reference setup.

Learned Fisher and joint updates were deferred. The frozen compact PCI is a simplified Exp. 5 model evaluated on these observations. Exact NLL checks are evaluation-only and excluded from inference timing. Iterative learned rollout was not performed. The study covers two phantom-specific feasibility cases.

## Single-layout preprocessing check

The main table conservatively charges extraction of all three layouts. This check replays the same held-out arrays with only one layout and verifies equality against extracting all layouts from that replay observation. Differences from the original training cache are recorded separately. Inference times are unchanged. The direct path omits Jacobian initialization. Interprocess handoff remains outside the measured total.

| Model | Tokens | Median ms | P95 ms | Median TRE mm | ≤1 mm |
|---|---:|---:|---:|---:|---:|
| direct | 16 | 12.76 | 13.93 | 4.853 | 0.0% |
| residual | 16 | 15.16 | 15.64 | 1.039 | 42.9% |
| distilled_update | 16 | 15.19 | 15.64 | 1.214 | 42.9% |
| direct | 64 | 11.44 | 11.61 | 3.625 | 0.0% |
| residual | 64 | 13.86 | 14.17 | 1.187 | 42.9% |
| distilled_update | 64 | 13.84 | 14.15 | 1.139 | 21.4% |
| direct | 128 | 10.50 | 10.75 | 5.470 | 0.0% |
| residual | 128 | 12.91 | 13.31 | 1.083 | 35.7% |
| distilled_update | 128 | 12.91 | 13.31 | 1.088 | 35.7% |

- [Single-layout measurements](single_layout_timing.csv)
- [Single-layout latency figure](figures/single_layout_runtime.png)

## Files

- [accuracy_efficiency](accuracy_efficiency.csv)
- [fisher_component_audit](fisher_component_audit.csv)
- [fisher_profile](fisher_profile.csv)
- [independent_fisher](independent_fisher.csv)
- [learning_results](learning_results.csv)
- [likelihood_validation](likelihood_validation.csv)
- [predictions](predictions.csv)
- [score_validation](score_validation.csv)
- [accuracy_runtime](figures/accuracy_runtime.png)
- [fisher_profile](figures/fisher_profile.png)
- [image_level_alignment](figures/image_level_alignment.png)
- [learning_objectives](figures/learning_objectives.png)
