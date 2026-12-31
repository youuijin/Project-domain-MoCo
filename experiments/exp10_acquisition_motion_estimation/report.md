# Experiment 10 · Acquisition-driven Motion Detection and Estimation

This pilot evaluates relative rigid motion from a single continuous PET acquisition for CT-referenced projection-domain motion estimation. The native protocol uses BrainWeb 04 and the existing Modified Shepp–Logan phantom, native Vision 600 non-TOF LORs, and a nominal stationary rate of 300,000 counts/s. The observations contain true coincidences. CT alignment and final motion correction are outside this experiment.

## Native BrainWeb 04 observations

The Sudden acquisition produced **17,867,670 observed coincidences** against 17,868,899 expected. All six framing schemes, including the 600 microframes, retained the same observed total. The development-selected COD+CUSUM detector marked five adjacent boundaries during the 2.4 s transition. Against a single change onset, precision was 0.20, recall was 1.00, F1 was 0.33, and the first causal notification was 0.59 s after onset. The separately seeded stationary test had zero alarms over 60 s.

In Sudden, R6 selected 0–39 s with 11,698,676 counts. The maximum within-reference RMS displacement relative to its midpoint was 0.007 mm. Normalized image mismatch was 0.348, versus 0.354 for the independent 9M control, 0.847 for the 1 s reference and 0.418 for the blurred full acquisition. On the disjoint 59–60 s comparison, exact sparse TRE was 0.072 mm with R1 and 11.845 mm with R6. The R6 line search ended abnormally, so this difference alone cannot establish a reference-quality limit.

| Sudden, adaptive R6 | TRE ≤1 mm | Sum of per-frame processing (s) |
| --- | ---: | ---: |
| Exact sparse Poisson | 2/4 | 3.14 |
| OSEM + registration | 3/4 | 3.20 |
| Local Fisher | 2/4 | 0.93 |
| Exp. 9 tiled fused | 4/4 | 0.94 |
| Exp. 9 tiled fused few-step | 2/4 | 0.63 |

The full tiled interpolation estimates had 0.20–0.27 mm TRE on the three disjoint moving frames. Its table occupied 9,709,913,136 bytes. Building the table and mass model took 24.57 s in addition to reconstructing the selected reference, so the adaptive end-to-end comparison favors OSEM + registration at this measured frame count. The shared 0–39 s frame is included in the table and the overlap is recorded in the CSV. This is a small paired pilot.

Gradual took 401.1 s to simulate at 0.1 s resolution. The 24 detected boundaries produced 25 frames, with maximum frame-midpoint GT variation of 0.584 mm across those segments. R6 selected 55–60 s offline, with 1,466,871 counts and 0.068 mm within-reference variation. In four adaptive trials, exact sparse, OSEM + registration and full tiled interpolation all reached 1 mm, while Local Fisher and few-step interpolation each reached 1 mm in one trial. The late R6 also makes this case an informative capture-range check for estimators initialized at identity.

Complex produced 11 adaptive frames. COD+CUSUM emitted no boundary during the rotation-only transitions at 19.57–21.57 s and 32.27–34.27 s. The extended Exp. 4 moments with CUSUM did flag 34.0 s with their frozen threshold, but missed the earlier rotation-only transition. R6 selected a high-count 10.5–37.5 s segment that contained 8,065,939 counts and **5.89 mm** of within-reference GT variation. A reference can score well by observed stability and counts while spanning multiple poses. Full tiled interpolation reached 1 mm on 3/4 measured Complex adaptive frames, OSEM + registration on 2/4, and exact sparse on 1/4 for that reference.

Across all four conditions, the first-5-second R3 reference reached 1 mm in all 12 sampled disjoint 1 s exact-sparse trials. R2 reached 1 mm in 3/12. R1 reached 1 mm in 16/16 sampled 1 s trials, all independent of its reference counts. The favorable R3 result applies to these sampled moving windows and the early parts of these trajectories. R3 had 0.067 mm of within-reference variation in Gradual and zero in the other conditions.

The native pilot completed in 982.6 s. The sampled device peak was 13,558 MiB (13.24 GiB). Full tiled interpolation took 29.26 s end to end for the four Sudden adaptive frames versus 6.88 s for OSEM + registration. Across the four native conditions, the full tiled end-to-end time was greater than OSEM + registration at the sampled adaptive frame counts. Table construction and the mass-model fit account for most of that time.

All 43 detected frames met the preset minimum of 0.5 s and 100,000 counts. Raising the minimum duration to 1 s or the minimum count to 200,000 would leave 31 frames eligible, with measured boundaries held fixed. A 2 s minimum would leave 22. These are eligibility checks and do not merge neighboring poses.

### Fixed-frame tracking

In the full causal Gradual replay, the first 1 s acquisition frame was the reference and all 59 moving observations were disjoint from it. Previous-pose initialization retained usable estimates across the full sequence. Constant-velocity extrapolation and resets were less reliable with these settings. The median TRE column uses finite estimates and the success denominator includes failures.

| Gradual 1 s tracker | TRE ≤1 mm | Finite estimates | Median TRE (mm) |
| --- | ---: | ---: | ---: |
| B1 Independent | 21/59 | 41/59 | 0.984 |
| B2 Previous pose | 51/59 | 59/59 | 0.580 |
| B3 Constant velocity | 38/59 | 59/59 | 0.667 |
| B4 Previous pose + reset | 23/59 | 44/59 | 0.981 |
| B5 Adjacent feasibility | 0/3 | 3/3 | 1.949 |

B2 ended at 0.511 mm TRE. In the separate offline Gradual excerpt, all eight disjoint 1 s windows reached 1 mm for B1–B4 when the later R6 was supplied. This indicates that both access to an informative reference and initialization affect fixed-frame accuracy. For Complex, the first-change 1 s excerpt with causal R2 reached 1 mm on 2/8 frames for B1 and 3/8 for B2, B3 and B4. The Complex B5 feasibility excerpt reached 0/3 with causal R2.

In the Sudden 1 s excerpt, B2 and B3 each reached 4/8 with causal R2, versus 1/8 for B1 and B4. With the matched offline R6, B2 and B3 reached 8/8, including all six frames disjoint from the reference. B1 and B4 reached 6/8, including four of the disjoint frames. The Complex offline R6 1 s excerpt reached 3/8 for each of B1–B4. All three successes were disjoint. The five shared frames in that excerpt sampled different portions of the trajectory, so the subgroup difference does not estimate an effect of sharing counts.

### Conclusions

1. **An acquisition-derived stable reference is possible in this simulation.** Stationary, Sudden and Gradual yielded low-variation R6 intervals. Complex showed that the COD detector and the count-prioritized selection rule can miss rotation and select a mixed-pose reference.
2. **Accuracy can be retained without the independent 9M reference.** R3 performed well in the sampled fixed 1 s trials. R6 with full tiled interpolation also reached 1 mm in 12/13 adaptive trials across the four conditions. The result depended on the selected interval and estimator. The independent control remained more consistent than R2 and exact sparse R6 on the disjoint 1 s reference comparisons.
3. **Framing and initialization address different motion regimes.** Adaptive framing produced one stationary frame, clustered short frames around the Sudden transition, and protected against excessive within-frame variation in Gradual. Causal 1 s B2 tracked the gradual sequence reliably in this run. Sudden fixed-frame tracking also benefited from prior estimates when the informative reference was supplied. Complex exposed a failure to detect rotation for adaptive reference selection and failures with a short causal reference for fixed framing. Absolute runtimes and success fractions for adaptive samples and fixed excerpts refer to different frame sets.
4. **Full tiled interpolation reduced frame processing time but had higher end-to-end time.** With the same R6 and paired adaptive frames, amortization of the 19.64–24.57 s table and mass setup did not occur in this pilot. B5 measured adjacent reconstruction costs with exact sparse likelihood. Rebuilding the Exp. 9 table at each B5 step was outside the bounded feasibility run.
5. **The failure mechanism changed with the case.** Complex demonstrated a detector and reference-selection failure, and low-count R2 showed a reference-information limitation. In the Sudden adaptive R6 frames 40–40.5 s and 41–60 s, the post-fit exact likelihood was finite at the GT midpoint and lower than at the returned exact pose by 0.00975 and 0.13135 per count. This is evidence of capture/optimization failure on the fitted objective. The three exact Complex trials above 1 mm preferred their fitted poses to the GT midpoint under the fitted reference model. That is consistent with an imperfect, multi-pose reference or temporal model mismatch. The full tiled and few-step variants used the same table, so their accuracy gap also demonstrates sensitivity to initialization and update budget.
6. **Subsequent DL work has concrete targets.** One is a count-calibrated rotation-sensitive change and stability estimate that can reject ambiguous reference intervals. A second is a broad-capture initializer with pose and reference uncertainty, so tracking can choose when to keep a previous estimate, reset it or defer a low-information frame. Disjoint-count and motion-contaminated reference cases provide explicit evaluation strata for both.

Native evaluation and the tracking replay together took 1,224.4 s (20 min 24 s), excluding data preparation and figure export.

## Design

- Exp. 8 midpoint quadrature splits intervals at motion keyframes and applies the weighted image warps before projection. Acquisition draws use independent Poisson counts per view batch and conditional categorical sampling within each batch. Their superposition has the binwise Poisson distribution. The stationary sensitivity fixes the activity-to-count scale, so motion can change the expected total. Each 0.1 s observation is sampled once. A native sparse LOR index and integer multiplicity are stored per frame, with offsets on disk. The 0.5, 1, 2 and 5 s fixed frames and adaptive frames add these same observations. The acquisition validation table checks count conservation.
- The projection features are 3D LOR midpoint COD, COD plus covariance, physical radial and signed ring-difference regional moments, the Exp. 4 selected extended moment variant for each phantom, and a grouped Hellinger discrepancy. These features use sparse counts and scanner geometry. Image-based comparison begins with the reconstruction and registration baseline. Adjacent, running-reference and CUSUM scores use the effective count from the two compared observations. A separate stationary realization sets each threshold and a separate development motion ranks the detectors. The detector marks the start of a triggering window as a retrospective boundary. Delay and B4 resets use the time at which that window becomes available.
- R0 is the phantom and R1 is a separately sampled stationary PET reconstruction. R2 and R3 use the first 1 s and 5 s. R4 and R5 use the first and longest eligible detected segment. R6 ranks eligible segments by log observed counts with a penalty for the mean observed change score relative to the threshold. R7 sums the acquisition. Lower-than-minimum frame length or counts are flagged, and detected boundaries are preserved. The segment rules use measured events. GT motion is used to synthesize and evaluate the data, including reference mismatch and within-interval variation.
- Image registration and exact sparse Poisson optimization use the same frames and reference volumes. OSEM follows the existing Exp. 3 sparse numerator and complete subset sensitivity updates and streams the occupied bins in chunks. Local Fisher reuses the Exp. 6 update. The Exp. 9 table requires available VRAM and a passing exact-sparse reference check before setup. The native table and mass-model time are attributed to the interpolation methods. A finite-objective failure in true-only Poisson estimation is recorded when the reference cannot explain occupied bins.
- B1–B4 use contiguous fixed windows. The native prefix uses the first completed 1 s reference. Replay includes excerpts around the first observed change with both this causal R2 and offline R6, plus the full causal 1 s Gradual sequence. Excerpt selection is retrospective, while each estimator uses preceding estimates and change decisions available at that frame. B5 composes estimated adjacent transforms as `T_current←prior × T_prior←reference` and includes the cost of reconstructing each adjacent reference. B5 uses exact sparse likelihood, so it has no projection table to rebuild. These timing results cover only the measured frames.

## Metrics

Transforms are active and map physical RAS+ voxel-center locations into scanner coordinates. The relative GT transform is `T_t × inverse(T_r)`, with both poses evaluated at their frame midpoints. For each phantom, Exp. 1's target generator selects up to 8,192 nonzero activity voxel centers uniformly without replacement using its fixed seed. The targets are moved into reference-midpoint coordinates. RMS TRE is the square root of the mean squared Euclidean difference between the estimated and GT transformed targets. Rotation error is the SO(3) geodesic angle. The separate interval residual averages squared point displacements over the acquisition quadrature times before taking the square root. For R0/R1, the relative evaluation uses the stationary coordinate system.

The reference image comparison includes normalized L2 mismatch to the phantom and the spatial coefficient of variation in its high-activity mask. The latter includes anatomy and reconstruction structure as well as noise. Stationary false positives are reported per minute. Abrupt-motion delay is measured from the first changing keyframe and uses causal detection availability. GPU memory is the maximum sampled total device usage from `nvidia-smi`. It includes desktop and other processes and may miss brief allocation spikes. Stage timings and native reference-table memory are reported separately from this device measurement.

The end-to-end comparison includes reference reconstruction, feature and table setup, detection and framing when used by the method, and the evaluated frame work. Acquisition simulation and development calibration are reported separately.

## Reproduce

Use the existing `moco` Conda environment from the repository root. The native runner needs the standard activity NIfTI for each phantom. It generates its own projection geometry and sensitivity.

The local native run used Windows, RTX 5060 Ti GPU 0, Python 3.12.7, CUDA 12.9, CuPy 14.3.0, `parallelproj` 3.0.0, and `parallelproj-core` 3.1.0.

```bash
conda activate moco
python -m phantom brainweb --subjects 4
python -m simulation_environment.prepare --case brainweb
CUDA_VISIBLE_DEVICES=0 PROJECTION_MOCO_DEVICE=cuda python -m experiments.exp10_acquisition_motion_estimation.run --case brainweb --trajectory sudden --trajectory stationary --trajectory gradual --trajectory complex --max-seconds 6900
native=experiments/exp10_acquisition_motion_estimation/results/native
excerpt=experiments/exp10_acquisition_motion_estimation/results/native_tracking_excerpt
CUDA_VISIBLE_DEVICES=0 PROJECTION_MOCO_DEVICE=cuda python -m experiments.exp10_acquisition_motion_estimation.replay "$native" --output "$excerpt"
python -m experiments.exp10_acquisition_motion_estimation.figures "$native" --excerpt "$excerpt"
python -m experiments.exp10_acquisition_motion_estimation.publish "$native" --excerpt "$excerpt"
```

The public BrainWeb download helper requires `brainweb==1.7.0`. To prepare the existing Modified Shepp–Logan case, supply the original activity and attenuation NIfTI files expected by `phantom shepp-logan --source-dir`. The synthetic smoke command uses a separate reduced scanner and separately labeled outputs.

```bash
CUDA_VISIBLE_DEVICES=0 PROJECTION_MOCO_DEVICE=cuda python -m experiments.exp10_acquisition_motion_estimation.run --smoke --max-seconds 240
python -m experiments.exp10_acquisition_motion_estimation.figures experiments/exp10_acquisition_motion_estimation/results/smoke
```

See the run directory for the configuration snapshot, progress and skip reasons, seven CSV result tables, sparse acquisitions, and the eight figure types. The two-hour bound applies to the pilot and the native command reserves time for reporting.

- Acquisition, detection, and framing. [Acquisition validation](acquisition_validation.csv) · [Detection results](detection_results.csv) · [Adaptive frames](adaptive_frames.csv)
- References, paired estimates, and tracking. [Reference selection](reference_selection.csv) · [Motion estimation](motion_estimation.csv) · [Temporal tracking](temporal_tracking.csv) · [Post-fit likelihood diagnostics](results/native_tracking_excerpt/postfit_diagnostics.csv)
- Completion and timing. [Progress](progress.json) · [Total runtime](total_runtime.csv) · [Sudden runtime figure](figures/brainweb/sudden/08_total_runtime.png) · [Gradual frame TRE figure](figures/brainweb/gradual/06_frame_tre.png)
- Rotation review. The timeline overlays frozen CUSUM boundaries on the three original GT rotation trajectories. The accuracy figure shows the four sampled tiled-fused estimates per trajectory, their R6-relative GT, and their geodesic rotation error. [Detection timeline](figures/brainweb/rotation/rotation_detection_timeline.png) · [Rotation accuracy](figures/brainweb/rotation/rotation_estimation_accuracy.png)

Regenerate the two rotation figures from the published CSVs with `python -m experiments.exp10_acquisition_motion_estimation.rotation_figures`.

### Additive-background sensitivity check

The Complex and stationary acquisitions were replayed with identical true counts. The four paired conditions add randoms, scatter, both, or neither. Independent Poisson backgrounds target 10% randoms and 20% scatter of nominal combined prompts when both are present. The single-component conditions use the same respective absolute rates. Randoms are uniform over valid native LORs. Scatter uses a fixed empirical stationary template from 0–20 s, blurred in the radial direction by a Gaussian with a standard deviation of 18 native bins. This is a controlled additive test at fixed true exposure with a stationary scatter shape.

The frozen rules are the original Exp. 10 CUSUM thresholds and drift. The matched rules fit 20–40 s of the stationary record for each background condition and test on 40–60 s. The frozen stationary test uses the full 20–60 s segment. [Detection comparison](results/background_pilot/detection_comparison.csv) · [Component counts](results/background_pilot/prompt_counts.csv) · [Frozen-rule timeline](results/background_pilot/complex_background_detection.png) · [Matched-rule timeline](results/background_pilot/complex_background_detection_matched.png)

With the frozen rules, adding both backgrounds raised stationary false alarms from 0 to 24 for COD and from 0 to 75 for COD plus covariance over 40 s. The third-order detector raised 79 alarms across 79 scored stationary windows. Its apparent detection of both rotation-only transitions in that condition came with near-continuous alarms.

With condition-matched calibration, COD plus covariance detected 5/5 Complex transitions and 2/2 rotation-only transitions on true counts, and 3/5 and 0/2 with both backgrounds. The third-order detector went from 5/5 and 2/2 to 4/5 and 1/2. Each had one stationary false alarm over the 20 s held-out segment with both backgrounds. These results cover one paired Complex acquisition and one stationary record at the chosen background strengths.

Run with `CUDA_VISIBLE_DEVICES=0 PROJECTION_MOCO_DEVICE=cuda python -m experiments.exp10_acquisition_motion_estimation.background_pilot`.

## Coverage and execution checks

- The four BrainWeb 04 scenarios each use a complete 600-microframe acquisition. Accuracy and timing combinations are a bounded sample. Workflow A processes up to four candidate frames per trajectory and the reference feasibility check processes up to four 1 s frames per reference. The B5 feasibility test processes at most three consecutive frames per excerpt. The true-only exact estimator retains its finite-objective check and the primary A methods start from a common identity initialization.
- The existing Modified Shepp–Logan source NIfTI files and standardized activity were absent locally. The synthetic reduced-geometry check exercised all four trajectory types and the BrainWeb measurements use the actual standardized BrainWeb 04 activity. No results are assigned to Modified Shepp–Logan.
- On Windows, the existing Exp. 0 modules now permit importing when Linux's `resource` module is unavailable. A sparse export header initially contained a NumPy integer representation that the reader could not parse. The writer now uses a Python integer and all eight stored index/count headers were repaired without changing payloads. All four 600-frame totals were verified from the memory-mapped payloads after the repair.
