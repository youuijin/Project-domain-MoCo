# Experiment 5 · Methodology exploration

The 300k comparison uses 16 replay frames shared by the physical and learned routes. The simulator and arbitrary-LOR projector used CUDA. Compact networks and field fitting used the installed CPU PyTorch. The alternate preinstalled CUDA PyTorch environment lacked CuPy. Training used 34 generated poses per phantom, validation used 10 separate generated poses, and archived test trajectories were held out. Only BrainWeb 04 and Modified Shepp–Logan were available in the common environment. This is phantom-specific feasibility.

| Method | Frames | Median ms | Median TRE mm | ≤1 mm |
|---|---:|---:|---:|---:|
| gradient_descent/jacobian/5 | 16 | 67.56 | 0.895 | 62.5% |
| fixed_fisher/jacobian/5 | 16 | 67.67 | 0.894 | 62.5% |
| damped_fisher/jacobian/5 | 16 | 67.62 | 0.894 | 62.5% |
| lbfgs/jacobian/5 | 16 | 96.52 | 0.219 | 87.5% |
| local_fisher/jacobian/5 | 12 | 91.13 | 0.210 | 91.7% |
| statistics_mlp | 16 | 6.08 | 1.267 | 25.0% |
| midpoint_set | 16 | 6.18 | 4.649 | 0.0% |
| direction_plucker_set | 16 | 6.15 | 3.237 | 12.5% |
| compact_pci | 16 | 9.04 | 3.760 | 12.5% |
| Exp3 B5_Feature | 16 | 2.44 | 0.896 | 62.5% |
| Exp3 B1_MLEM | 16 | 58.42 | 0.653 | 62.5% |
| Exp3 B2_OSEM | 16 | 59.23 | 0.538 | 75.0% |
| Exp3 B7_Sparse | 16 | 452.87 | 0.187 | 87.5% |
| Exp4 feature_only | 16 | 1.39 | 0.658 | 68.8% |
| Exp4 fixed_refinement | 16 | 65.54 | 0.366 | 93.8% |
| Exp4 adaptive_refinement | 16 | 1.46 | 0.475 | 81.2% |

local_fisher/jacobian/3 met the three 300k targets on its 12-frame subset at 57.71 ms, 0.224 mm and 100.0% success. The update budget was selected from this same exploratory subset.

Stage status

- physical: complete
- network: complete
- field: complete
- local_fisher: complete
- robustness: complete

The physical pilot used sampled importance-weighted Jᵀ diag(1/λ) J from the independent reconstructed reference. The fixed Fisher update uses the same reference matrix throughout. Its half-step variant shares that matrix. The current-pose Fisher diagnostic recomputes the sampled matrix, with a 0.2% positive floor only in the metric. The score estimator projects six cached derivative images at observed LORs. Zero-support failures in the pure model are included in success rates. The range of starting errors is shown in the few-step figure. This is an empirical test across representative poses rather than a capture-range claim.

The network ablation shares poses and observations with the paired PCI CNN. Set pooling operates on 16 grouped weighted LOR tokens with count, midpoint moments and optional canonical direction and moment coordinates. Midpoints describe geometry. The PCI-like baseline uses a 32³ sensitivity-normalized backprojection and a shared encoder. The two encoders use a shared simulated 9M reference sample from the reconstructed activity. Training, preparation and inference costs are available separately in the CSVs.

DL-HMC++ uses paired PET cloud images and attention. Its paper includes scanners with distinct TOF characteristics. We did not verify Vision 600 non-TOF input compatibility with the released preprocessing. The public repository exposes notebooks and weights. Its README states MIT, but the linked license file could not be verified. The scanner-specific preprocessing and clinical supervision were outside the scope of this compact comparison. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13097669/) · [Public repository](https://github.com/maxxxxxxcai/DL-HMC-TMI)

The field pilot uses nonnegative predictions from symmetric physical LOR features. Rotated and translated held-out LORs were evaluated with the exact arbitrary-LOR projector. The benchmark compares CPU field queries and a GPU teacher and has no motion-dependent mass model, limiting the field conclusions to projection prediction and derivative agreement.

| Phantom | Off-grid relative L2 | Directional derivative relative L2 | CPU field / GPU teacher at 300k queries |
|---|---:|---:|---:|
| brainweb | 0.110 | 0.926 | 27.92× |
| shepp_logan | 0.081 | 0.660 | 33.61× |

## Controlled numerical background

| Method | Median ms | Median TRE mm | ≤1 mm |
|---|---:|---:|---:|
| gradient_descent | 68.19 | 1.474 | 33.3% |
| fixed_fisher | 68.92 | 0.409 | 100.0% |
| damped_fisher | 68.70 | 1.104 | 41.7% |
| lbfgs | 91.14 | 0.759 | 83.3% |

The 5-update current-pose Fisher diagnostic used a shared subset of 12 300k frames and the same feature-Jacobian initial poses.

| Method | Median ms | Median TRE mm | ≤1 mm |
|---|---:|---:|---:|
| fixed_fisher | 67.56 | 0.786 | 75.0% |
| local_fisher | 91.13 | 0.210 | 91.7% |
| lbfgs | 98.86 | 0.262 | 83.3% |

## Three-update comparison on the same 12 replay frames

| Method | Median ms | P95 ms | Median TRE mm | ≤1 mm |
|---|---:|---:|---:|---:|
| Local Fisher | 57.71 | 66.03 | 0.224 | 100.0% |
| Exp. 3 OSEM + registration | 59.23 | 61.80 | 0.538 | 83.3% |
| Exp. 4 fixed refinement | 67.90 | 71.96 | 0.298 | 91.7% |

The 0.2% background provides positive support and regularizes the Fisher denominator. The true-only and background rows use different Poisson draws and subsets. The stronger numerical-background results therefore do not establish the performance of a support floor in true-only data.


The measured CPU field did not break even against the GPU exact projector. The off-grid derivative error also limits its use for optimizer updates independent of that backend comparison.

## Interpretation

The best compact learned median came from Statistical MLP (1.267 mm, 6.08 ms). The comparison tests these specific low-capacity representations, so it cannot establish that LOR inputs generally outperform PCI.

The priority for another pilot is to keep exact Poisson updates and train or calibrate an initializer that improves rotation and combined-motion errors on independent references. A field should pass a pose-derivative test as well as a projection-value test before introducing its likelihood. Attenuation, scatter and randoms can enter the explicit forward model without changing this validation protocol. A CT reference also needs independent alignment validation.


The bounded pilot omitted learned residual motion, cross-attention, cross-phantom transfer, subsampling and reference mismatch ablations, and empirical GPU neural latency and peak memory. The field used a single compact MLP. Separate true-only and numerical background likelihoods leave a place for future attenuation and contamination terms. Calibrating failure detection and motion derivatives on independent references is a concrete next test. The pilot does not establish clinical performance or research novelty.


## Count robustness

Only the 3-update current-pose Fisher candidate was extended. The replay uses the same held poses at new archived count levels without changing the update rule.

| Moving counts | Observations | Median ms | Median TRE mm | ≤1 mm |
|---:|---:|---:|---:|---:|
| 30,000 | 12 | 40.83 | 0.621 | 91.7% |
| 300,000 | 12 | 57.71 | 0.224 | 100.0% |
| 1,500,000 | 12 | 111.77 | 0.170 | 91.7% |

Run from the project root in the existing PET environment with a free CUDA device.

```bash
for stage in physical network field local_fisher robustness report; do
  timeout 1200 python -m experiments.exp05_methodology_exploration.run "$stage"
done
```

- [accuracy_efficiency](accuracy_efficiency.csv)
- [count_robustness](count_robustness.csv)
- [feature_network_results](feature_network_results.csv)
- [pci_baseline_results](pci_baseline_results.csv)
- [physical_optimizer_results](physical_optimizer_results.csv)
- [projection_field_results](projection_field_results.csv)
- [01_accuracy_runtime](figures/01_accuracy_runtime.png)
- [02_few_step](figures/02_few_step.png)
- [03_lor_ablation](figures/03_lor_ablation.png)
- [04_lor_pci](figures/04_lor_pci.png)
- [05_projection_error](figures/05_projection_error.png)
- [06_rotation_combined](figures/06_rotation_combined.png)
- [07_count_robustness](figures/07_count_robustness.png)
- [08_training_inference](figures/08_training_inference.png)
