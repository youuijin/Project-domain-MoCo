# Experiment 7 · Geometry-guided recurrent projection registration

The pilot uses fully 3D non-TOF Vision 600 replay. The grid receives occupied LOR counts directly and the network never receives a native dense VRP tensor. A streamed expected projection is used for reference construction and physics diagnostics. There are two phantom-specific models and no subject-level generalization claim.

Angular sectors use physical normal directions. Signed radial and signed ring difference are flipped consistently to the canonical angular half-turn. Axial position uses the physical ring midpoint in millimetres. Count conservation includes the overflow bins. Network encoding crops overflows after aggregation and retains three signed obliqueness groups. Fisher retention is measured against the same native reconstructed-reference model with a common 0.2% positive support floor for information estimation. Correlation and neural replay are true-only.

| Phantom | Angular × radial mm × axial mm × obliqueness | Grid cells | Min Fisher diagonal | Aggregation ms | Count error |
|---|---|---:|---:|---:|---:|
| brainweb | 8x8x16x3 | 13824 | 17.6% | 0.763 | 0.0 |
| brainweb | 16x6x8x5 | 114240 | 34.2% | 0.632 | 0.0 |
| brainweb | 32x3x4x5 | 865920 | 56.3% | 0.618 | 0.0 |
| shepp_logan | 8x8x16x3 | 13824 | 3.1% | 0.730 | 0.0 |
| shepp_logan | 16x6x8x5 | 114240 | 6.6% | 0.633 | 0.0 |
| shepp_logan | 32x3x4x5 | 865920 | 22.4% | 0.632 | 0.0 |

## Non-learned correspondence

The candidate bank is an exact reprojected reference along three declared injection directions. It supplies an oracle-direction landscape and does not measure blind 6-DOF capture range. A general 3D rotation cannot be modeled with one sinogram shift. Multi-view mean NCC, windowed NCC and physical count-distribution overlap are recorded for expected and independently sampled inputs. Zero-padded phase correlation is reported only for the Z-translation marginal, where a shift approximation is geometrically interpretable.

| Counts | Multi-view NCC hit | Local NCC hit | Physical match hit |
|---:|---:|---:|---:|
| Expected | 100.0% | 100.0% | 100.0% |
| 30000 | 100.0% | 94.4% | 94.4% |
| 300000 | 100.0% | 100.0% | 100.0% |
| 1500000 | 100.0% | 88.9% | 100.0% |
For an injected +5 mm axial shift, brainweb phase correlation returned 1.09 mm median. The single axial marginal was biased under this geometry.
For an injected +5 mm axial shift, shepp_logan phase correlation returned 0.15 mm median. The single axial marginal was biased under this geometry.

A hit means the peak is within half of the injected amplitude on the restricted ray. The declared network gate passed on these physics checks if marked true. Gate passed = True.

## Learned correspondence and pose feedback

The same compact encoder and pose loss are used in direct, global cross-attention and local cosine matching heads. The recurrent runs compare a shared block, a width-reduced untied block with a similar parameter budget, pose feedback with static neighbors, and pose feedback with geometry-guided neighbors. Intermediate outputs are supervised in mm displacement. The validation gate requires a one-shot model to reduce mean squared displacement by 10% relative to identity. Training uses 96 generated poses with a 48-pose correlation ablation. Sixteen separate validation poses and archived test poses use an independent reconstructed reference. Trajectories are excluded from training.

Reference features are cached. The recurrent worker left-composes SE(3) exponential updates without invoking a projector. For guided lookup the forward pose is inverted, then the direction and moment of representative moving lines are transformed. Distances minimize over both Plücker signs across the angular seam. The coarse local atlas does not model exact scanner coverage or detector sensitivity at off-grid transformed lines. Tokens are neighborhoods of measured LOR distributions and have no event-level correspondences.

| 300k method | Loops | Trained poses | Frames | Median ms | P95 ms | Median TRE mm | P95 TRE mm | ≤1 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 1 | 96 | 14 | 2.21 | 2.25 | 5.413 | 7.526 | 0.0% |
| global | 1 | 96 | 14 | 2.30 | 2.32 | 5.343 | 7.613 | 0.0% |
| correlation | 1 | 96 | 14 | 2.48 | 2.55 | 5.309 | 7.658 | 0.0% |
| shared | 1 | 96 | 7 | 2.36 | 2.38 | 4.971 | 7.172 | 0.0% |
| shared | 2 | 96 | 7 | 3.11 | 3.12 | 4.993 | 7.141 | 0.0% |
| shared | 3 | 96 | 7 | 3.82 | 3.95 | 5.021 | 7.106 | 0.0% |
| shared | 4 | 96 | 7 | 4.51 | 4.53 | 5.054 | 7.072 | 0.0% |
| untied | 1 | 96 | 7 | 2.36 | 2.37 | 4.972 | 7.170 | 0.0% |
| untied | 2 | 96 | 7 | 3.12 | 3.13 | 4.976 | 7.123 | 0.0% |
| untied | 3 | 96 | 7 | 3.77 | 3.78 | 4.973 | 7.076 | 0.0% |
| untied | 4 | 96 | 7 | 4.49 | 4.73 | 4.976 | 7.039 | 0.0% |
| feedback | 1 | 96 | 7 | 2.49 | 2.52 | 4.454 | 6.454 | 0.0% |
| feedback | 2 | 96 | 7 | 3.28 | 3.35 | 4.481 | 6.355 | 0.0% |
| feedback | 3 | 96 | 7 | 4.00 | 4.14 | 4.452 | 6.196 | 0.0% |
| feedback | 4 | 96 | 7 | 4.79 | 4.91 | 4.691 | 6.254 | 0.0% |
| guided | 1 | 96 | 7 | 2.64 | 2.65 | 4.957 | 7.148 | 0.0% |
| guided | 2 | 96 | 7 | 3.66 | 3.68 | 4.958 | 7.086 | 0.0% |
| guided | 3 | 96 | 7 | 4.64 | 4.66 | 4.964 | 7.018 | 0.0% |
| guided | 4 | 96 | 7 | 5.63 | 5.63 | 5.077 | 6.950 | 0.0% |
| Local Fisher independent | — | — | 14 | 62.28 | 67.39 | 0.209 | 0.486 | 100.0% |
| OSEM + registration independent | — | — | 14 | 61.42 | 63.86 | 0.667 | 1.600 | 85.7% |
| Exp4 feature independent | — | — | 14 | 1.71 | 2.08 | 1.265 | 2.413 | 35.7% |
| Exp4 refinement independent | — | — | 14 | 67.78 | 70.83 | 0.820 | 1.767 | 57.1% |
| MLEM + registration | — | — | 14 | 60.18 | 61.93 | 0.911 | 3.289 | 57.1% |
| Exp6 direct | — | — | 14 | 11.44 | 11.61 | 3.625 | 6.231 | 0.0% |
| Exp6 residual | — | — | 14 | 13.86 | 14.17 | 1.187 | 2.082 | 42.9% |
| Exp6 distilled_update | — | — | 14 | 13.84 | 14.15 | 1.139 | 1.952 | 21.4% |
| Exp6 residual · 16 | — | — | 14 | 15.16 | 15.64 | 1.039 | 2.213 | 42.9% |
| frozen compact PCI | — | — | 14 | 77.07 | 83.67 | 4.228 | 8.151 | 0.0% |

No measured neural configuration met all three 300k research targets.

The table uses seed-replayed inputs shared with Exp. 6 baselines and its independent 9M reference. Recurrent rows can have fewer samples if the validation gate admits only one phantom. Reference projection and encoding are one-time costs. Frame latency sums GPU projection-grid aggregation and standalone CUDA inference including transfer. Process IPC is outside the timing. The compact PCI baseline is the frozen simplified Exp. 5 model and does not reproduce DL-HMC++.

## Evidence and limitations


Matched recurrent cohort including the zero-recurrence controls

| Method | Loops | Frames | Median ms | Median TRE mm | ≤1 mm |
|---|---:|---:|---:|---:|---:|
| direct | 1 | 7 | 2.22 | 4.968 | 0.0% |
| global | 1 | 7 | 2.30 | 4.949 | 0.0% |
| correlation | 1 | 7 | 2.48 | 4.989 | 0.0% |
| shared | 1 | 7 | 2.36 | 4.971 | 0.0% |
| shared | 4 | 7 | 4.51 | 5.054 | 0.0% |
| untied | 1 | 7 | 2.36 | 4.972 | 0.0% |
| untied | 4 | 7 | 4.49 | 4.976 | 0.0% |
| feedback | 1 | 7 | 2.49 | 4.454 | 0.0% |
| feedback | 4 | 7 | 4.79 | 4.691 | 0.0% |
| guided | 1 | 7 | 2.64 | 4.957 | 0.0% |
| guided | 4 | 7 | 5.63 | 5.077 | 0.0% |
| Local Fisher independent | baseline | 7 | 60.97 | 0.204 | 100.0% |
| OSEM + registration independent | baseline | 7 | 59.53 | 0.714 | 71.4% |
| Exp4 feature independent | baseline | 7 | 2.00 | 1.450 | 28.6% |
| Exp4 refinement independent | baseline | 7 | 65.21 | 1.195 | 42.9% |
| MLEM + registration | baseline | 7 | 60.04 | 2.054 | 14.3% |
| Exp6 direct | baseline | 7 | 11.43 | 3.576 | 0.0% |
| Exp6 residual | baseline | 7 | 13.84 | 0.844 | 57.1% |
| Exp6 distilled_update | baseline | 7 | 13.81 | 1.053 | 42.9% |
| Exp6 residual · 16 | baseline | 7 | 15.16 | 0.799 | 71.4% |
| frozen compact PCI | baseline | 7 | 74.01 | 3.270 | 0.0% |
In the shepp_logan recurrent cohort, Local Fisher independent had 0.204 mm median TRE, 60.97 ms median time and 100.0% success over 7 frames.
In the shepp_logan recurrent cohort, OSEM + registration independent had 0.714 mm median TRE, 59.53 ms median time and 71.4% success over 7 frames.
brainweb's lowest descriptive median was 5.560 mm at direct loop 1. This is a held-out descriptive comparison across the tested variants.
shepp_logan's lowest descriptive median was 4.452 mm at feedback loop 3. This is a held-out descriptive comparison across the tested variants.
shepp_logan shared-weight median TRE moved from 4.971 mm at one update to 5.054 mm at four. At four loops the untied, static pose-feedback, and geometry-guided medians were 4.976, 4.691, and 5.077 mm.

## Model cost and learning curve

| Method | Parameters | Cached encoding ms | Incremental CUDA peak MiB |
|---|---:|---:|---:|
| direct | 29586 | 0.37 | 1.74 |
| global | 29586 | 0.37 | 4.98 |
| correlation | 29586 | 0.37 | 3.97 |
| shared | 29586 | 0.36 | 3.66 |
| untied | 30924 | 0.36 | 3.66 |
| feedback | 29586 | 0.36 | 3.66 |
| guided | 29586 | 0.37 | 13.01 |
brainweb correlation validation RMS at 48 and 96 generated training poses was 6.559 mm, 6.560 mm.
shepp_logan correlation validation RMS at 48 and 96 generated training poses was 5.336 mm, 5.356 mm.

The image comparison transforms the same noisy 300k MLEM frame using learned, MLEM-registration and GT poses. The stationary reference uses its own display scale. Every version of a moving frame within an anatomical plane shares one scale.

The results support a separation between recoverable physical spatial patterns and a learned network's ability to recover an unknown 6-DOF pose from them. Model variants and loop ablations are small feasibility tests. A calibration-aware treatment of off-grid LOR coverage and detector sensitivity would be needed before attenuation, scatter, randoms or CT conditioning. Those effects were outside the forward model here. No research novelty is established.

## References

- Recurrent correlation lookup informed the bounded local search. [RAFT](https://arxiv.org/abs/2003.12039) · [Recurrent Dynamic Correlation](https://pubmed.ncbi.nlm.nih.gov/41201925/)
- Geometry-aware neighborhood matching motivated Plücker line distances. [GeoTransformer](https://arxiv.org/abs/2202.06688)
- Latent bottlenecks and weight sharing motivated the compact repeated updater. [Perceiver](https://arxiv.org/abs/2103.03206) · [Tiny Recursive Model](https://arxiv.org/abs/2510.04871)
- The paired PCI comparison is conceptually related to supervised PET motion estimation. [DL-HMC++](https://pubmed.ncbi.nlm.nih.gov/41082441/)

## Reproduction

Use the existing PET environment for spatial physics, dataset generation, image comparison and report generation. Use the separate CUDA PyTorch environment for the cached network worker. The stages are shown below in order.

```bash
python -m experiments.exp07_recurrent_projection_registration.spatial physics
python -m experiments.exp07_recurrent_projection_registration.spatial dataset
/opt/conda/envs/pytorch/bin/python -m experiments.exp07_recurrent_projection_registration.network
python -m experiments.exp07_recurrent_projection_registration.compare
python -m experiments.exp07_recurrent_projection_registration.analyze
```

## Files

- [accuracy_efficiency](accuracy_efficiency.csv)
- [correlation_analysis](correlation_analysis.csv)
- [geometry_attention_ablation](geometry_attention_ablation.csv)
- [learning_curve](learning_curve.csv)
- [learning_results](learning_results.csv)
- [loop_ablation](loop_ablation.csv)
- [mlem_results](mlem_results.csv)
- [neural_predictions](neural_predictions.csv)
- [paired_recurrent_cohort](paired_recurrent_cohort.csv)
- [representation_analysis](representation_analysis.csv)
- [restricted_capture](restricted_capture.csv)
- [01_fisher_retention](figures/01_fisher_retention.png)
- [02_correspondence_landscape](figures/02_correspondence_landscape.png)
- [03_spatial_patterns](figures/03_spatial_patterns.png)
- [04_learning_curve](figures/04_learning_curve.png)
- [05_accuracy_runtime](figures/05_accuracy_runtime.png)
- [06_loop_ablation](figures/06_loop_ablation.png)
- [image_alignment](figures/image_alignment.png)
