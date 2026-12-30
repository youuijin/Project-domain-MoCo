# Projection-domain pooling and motion detection

A Vision 600 non-TOF pilot uses Shepp–Logan and BrainWeb 04. The fixed reference pose and motion pose are independently Poisson sampled. Every layout receives the same observed pair. Each phantom and count has 96 calibration pairs, 96 independent static test pairs, and 32 moving pairs per positive single-axis pose. No reconstruction enters a detection score.

The first seven layouts retain native axial planes while summing adjacent view and radial bins. The 8 mm axial variant groups by physical axial midpoint and retains signed ring difference. The axial-sum variant merges every axial plane. Raw counts and total exposure are preserved by each sum. The 95th percentile of independent static calibration sets each layout and metric threshold. Score direction is fixed. The results characterize detection, without measuring pose accuracy.

| Count | Family | Magnitude | Layout | Median NCC AUROC | Median sensitivity | Median test FPR |
|---:|---|---:|---|---:|---:|---:|
| 30000 | translation | 2 | original | 0.537 | 6.2% | 6.2% |
| 30000 | translation | 2 | 4×4 | 0.493 | 6.2% | 9.9% |
| 30000 | translation | 2 | 8×8 | 0.490 | 6.2% | 7.8% |
| 30000 | translation | 2 | 16×16 | 0.502 | 0.0% | 3.1% |
| 30000 | translation | 2 | 4×4 + axial sum | 0.551 | 12.5% | 7.3% |
| 300000 | translation | 2 | original | 0.528 | 4.7% | 3.6% |
| 300000 | translation | 2 | 4×4 | 0.517 | 9.4% | 5.7% |
| 300000 | translation | 2 | 8×8 | 0.552 | 12.5% | 10.9% |
| 300000 | translation | 2 | 16×16 | 0.501 | 9.4% | 10.4% |
| 300000 | translation | 2 | 4×4 + axial sum | 0.920 | 59.4% | 6.2% |
| 30000 | translation | 5 | original | 0.546 | 3.1% | 6.2% |
| 30000 | translation | 5 | 4×4 | 0.495 | 9.4% | 9.9% |
| 30000 | translation | 5 | 8×8 | 0.558 | 7.8% | 7.8% |
| 30000 | translation | 5 | 16×16 | 0.577 | 4.7% | 3.1% |
| 30000 | translation | 5 | 4×4 + axial sum | 0.817 | 28.1% | 7.3% |
| 300000 | translation | 5 | original | 0.672 | 9.4% | 3.6% |
| 300000 | translation | 5 | 4×4 | 0.831 | 53.1% | 5.7% |
| 300000 | translation | 5 | 8×8 | 0.890 | 75.0% | 10.9% |
| 300000 | translation | 5 | 16×16 | 0.863 | 53.1% | 10.4% |
| 300000 | translation | 5 | 4×4 + axial sum | 1.000 | 100.0% | 6.2% |
| 30000 | translation | 10 | original | 0.560 | 3.1% | 6.2% |
| 30000 | translation | 10 | 4×4 | 0.674 | 21.9% | 9.9% |
| 30000 | translation | 10 | 8×8 | 0.703 | 21.9% | 7.8% |
| 30000 | translation | 10 | 16×16 | 0.727 | 6.2% | 3.1% |
| 30000 | translation | 10 | 4×4 + axial sum | 0.999 | 100.0% | 7.3% |
| 300000 | translation | 10 | original | 0.851 | 37.5% | 3.6% |
| 300000 | translation | 10 | 4×4 | 0.994 | 96.9% | 5.7% |
| 300000 | translation | 10 | 8×8 | 1.000 | 100.0% | 10.9% |
| 300000 | translation | 10 | 16×16 | 1.000 | 100.0% | 10.4% |
| 300000 | translation | 10 | 4×4 + axial sum | 1.000 | 100.0% | 6.2% |
| 30000 | rotation | 2 | original | 0.519 | 7.8% | 6.2% |
| 30000 | rotation | 2 | 4×4 | 0.515 | 7.8% | 9.9% |
| 30000 | rotation | 2 | 8×8 | 0.532 | 9.4% | 7.8% |
| 30000 | rotation | 2 | 16×16 | 0.523 | 4.7% | 3.1% |
| 30000 | rotation | 2 | 4×4 + axial sum | 0.505 | 6.2% | 7.3% |
| 300000 | rotation | 2 | original | 0.511 | 4.7% | 3.6% |
| 300000 | rotation | 2 | 4×4 | 0.545 | 10.9% | 5.7% |
| 300000 | rotation | 2 | 8×8 | 0.555 | 12.5% | 10.9% |
| 300000 | rotation | 2 | 16×16 | 0.521 | 10.9% | 10.4% |
| 300000 | rotation | 2 | 4×4 + axial sum | 0.563 | 6.2% | 6.2% |
| 30000 | rotation | 5 | original | 0.547 | 0.0% | 6.2% |
| 30000 | rotation | 5 | 4×4 | 0.473 | 9.4% | 9.9% |
| 30000 | rotation | 5 | 8×8 | 0.487 | 3.1% | 7.8% |
| 30000 | rotation | 5 | 16×16 | 0.489 | 1.6% | 3.1% |
| 30000 | rotation | 5 | 4×4 + axial sum | 0.533 | 9.4% | 7.3% |
| 300000 | rotation | 5 | original | 0.600 | 3.1% | 3.6% |
| 300000 | rotation | 5 | 4×4 | 0.605 | 12.5% | 5.7% |
| 300000 | rotation | 5 | 8×8 | 0.561 | 12.5% | 10.9% |
| 300000 | rotation | 5 | 16×16 | 0.556 | 9.4% | 10.4% |
| 300000 | rotation | 5 | 4×4 + axial sum | 0.587 | 17.2% | 6.2% |
| 30000 | rotation | 10 | original | 0.497 | 4.7% | 6.2% |
| 30000 | rotation | 10 | 4×4 | 0.481 | 3.1% | 9.9% |
| 30000 | rotation | 10 | 8×8 | 0.465 | 3.1% | 7.8% |
| 30000 | rotation | 10 | 16×16 | 0.446 | 1.6% | 3.1% |
| 30000 | rotation | 10 | 4×4 + axial sum | 0.595 | 12.5% | 7.3% |
| 300000 | rotation | 10 | original | 0.578 | 6.2% | 3.6% |
| 300000 | rotation | 10 | 4×4 | 0.698 | 25.0% | 5.7% |
| 300000 | rotation | 10 | 8×8 | 0.733 | 26.6% | 10.9% |
| 300000 | rotation | 10 | 16×16 | 0.642 | 17.2% | 10.4% |
| 300000 | rotation | 10 | 4×4 + axial sum | 0.944 | 73.4% | 6.2% |

Each median gives equal weight to the two phantoms and three axes. The per-condition CSV preserves axial and phantom dependence. At this pilot size the estimates are descriptive and small differences between layouts can arise from sampling variability. The earlier Exp. 0 pilot, which includes both signs and additional motion scores, remains separate.

- [Per-condition scores](performance.csv)
- [Median, minimum and maximum across conditions](summary.csv)
- [30k AUROC heatmap](auroc_30000.png)
- [300k AUROC heatmap](auroc_300000.png)
- [300k NCC by motion axis](ncc_by_axis_300000.png)
