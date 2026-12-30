# Projection-domain pooling cost

CUDA timing covers two GPU-resident sparse frames on the RTX A6000. Each layout uses 72 matched pairs per count across the two phantoms and stationary, +5 mm X translation and +5° Z rotation. The first pair in each condition is warmed up and excluded. Layout timing order is randomized. Pooling includes native-index mapping, sorting and summation for both frames. Score timing covers normalized L2, NCC distance and count-normalized Poisson LRT together. The original grouping time is the native-index mapping cost in the existing implementation. Timing excludes simulation, host input transfer, saving and reconstruction.

Dense size is the theoretical float32 allocation for one frame, including padded and structural bins. Sparse size is the measured sum of GPU array bytes for the nonzero-bin IDs and integer counts in one frame, excluding temporary CUDA buffers. Footprints pool both sides of the pair. Storage units use decimal GB and MB.

## 30,000 expected counts per frame

| Layout | Shape V×R×planes | Dense GB/frame | Occupied/frame | Sparse MB/frame | Group ms/pair | Score ms/pair | Total median/P95 ms/pair |
|---|---|---:|---:|---:|---:|---:|---:|
| original | 399×520×6400 | 5.31149 | 29998 | 0.4800 | 0.177 | 0.494 | 0.671/0.708 |
| 2×2 | 200×260×6400 | 1.3312 | 29988 | 0.4798 | 1.076 | 0.509 | 1.587/1.623 |
| 4×4 | 100×130×6400 | 0.3328 | 29946 | 0.4791 | 1.073 | 0.508 | 1.579/1.618 |
| 8×8 | 50×65×6400 | 0.0832 | 29780 | 0.4765 | 1.072 | 0.509 | 1.576/1.624 |
| 16×16 | 25×33×6400 | 0.02112 | 29174 | 0.4668 | 1.069 | 0.509 | 1.580/1.630 |
| view 8×1 | 50×520×6400 | 0.6656 | 29970 | 0.4795 | 1.074 | 0.510 | 1.582/1.633 |
| radial 1×8 | 399×65×6400 | 0.663936 | 29974 | 0.4796 | 1.071 | 0.506 | 1.576/1.626 |
| 4×4 + axial 8 mm | 100×130×2722 | 0.141544 | 29873 | 0.4780 | 1.077 | 0.510 | 1.584/1.622 |
| 4×4 + axial sum | 100×130×1 | 5.2e-05 | 2304 | 0.0369 | 1.066 | 0.506 | 1.572/1.620 |

## 300,000 expected counts per frame

| Layout | Shape V×R×planes | Dense GB/frame | Occupied/frame | Sparse MB/frame | Group ms/pair | Score ms/pair | Total median/P95 ms/pair |
|---|---|---:|---:|---:|---:|---:|---:|
| original | 399×520×6400 | 5.31149 | 299648 | 4.7944 | 0.182 | 1.501 | 1.683/1.745 |
| 2×2 | 200×260×6400 | 1.3312 | 298461 | 4.7754 | 1.289 | 1.512 | 2.798/2.889 |
| 4×4 | 100×130×6400 | 0.3328 | 294169 | 4.7067 | 1.284 | 1.507 | 2.790/2.823 |
| 8×8 | 50×65×6400 | 0.0832 | 278363 | 4.4538 | 1.285 | 1.442 | 2.740/2.784 |
| 16×16 | 25×33×6400 | 0.02112 | 230138 | 3.6822 | 1.277 | 1.229 | 2.534/2.621 |
| view 8×1 | 50×520×6400 | 0.6656 | 297110 | 4.7538 | 1.290 | 1.511 | 2.798/2.873 |
| radial 1×8 | 399×65×6400 | 0.663936 | 297106 | 4.7537 | 1.290 | 1.512 | 2.800/2.892 |
| 4×4 + axial 8 mm | 100×130×2722 | 0.141544 | 285989 | 4.5758 | 1.287 | 1.475 | 2.765/2.859 |
| 4×4 + axial sum | 100×130×1 | 5.2e-05 | 2488 | 0.0398 | 1.265 | 0.506 | 1.769/1.862 |

The total latency is the median or P95 of the per-pair sums. It may differ from the sum of the stage medians.

[Raw per-pair measurements](pooling_cost_raw.csv) · [Aggregated CSV](pooling_cost_summary.csv) · [Cost chart](pooling_cost.png)
