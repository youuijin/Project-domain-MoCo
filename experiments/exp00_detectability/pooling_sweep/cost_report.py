"""Summarize per-frame footprints and measured per-pair costs."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ORDER=("original","2×2","4×4","8×8","16×16","view 8×1","radial 1×8","4×4 + axial 8 mm","4×4 + axial sum")


def main():
    grouped=defaultdict(list)
    with (HERE/"pooling_cost_raw.csv").open() as f:
        for row in csv.DictReader(f):
            grouped[int(row["count"]),row["layout"]].append(row)
    lines=["# Projection-domain pooling cost","",
           "CUDA timing covers two GPU-resident sparse frames on the RTX A6000. Each layout uses 72 matched pairs per count "
           "across the two phantoms and stationary, +5 mm X translation and +5° Z rotation. The first pair in each condition "
           "is warmed up and excluded. Layout timing order is randomized. Pooling includes native-index mapping, sorting and "
           "summation for both frames. Score timing covers normalized L2, NCC distance and count-normalized Poisson LRT together. "
           "The original grouping time is the native-index mapping cost in the existing implementation. Timing excludes simulation, "
           "host input transfer, saving and reconstruction.","",
           "Dense size is the theoretical float32 allocation for one frame, including padded and structural bins. Sparse size is the "
           "measured sum of GPU array bytes for the nonzero-bin IDs and integer counts in one frame, excluding temporary CUDA buffers. "
           "Footprints pool both sides of the pair. Storage units use decimal GB and MB.",""]
    summary=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),layout="constrained")
    labels=("Original","2×2","4×4","8×8","16×16","View 8×1","Radial 1×8","4×4 + axial 8 mm","4×4 + axial sum")
    for i,count in enumerate(sorted({a for a,b in grouped})):
        lines.extend((f"## {count:,} expected counts per frame","",
            "| Layout | Shape V×R×planes | Dense GB/frame | Occupied/frame | Sparse MB/frame | Group ms/pair | Score ms/pair | Total median/P95 ms/pair |",
            "|---|---|---:|---:|---:|---:|---:|---:|"))
        totals=[]
        occupied=[]
        for label in ORDER:
            rows=grouped[count,label]
            def numbers(key):
                return np.array([float(row[key]) for row in rows])
            first=rows[0]
            item={k:first[k] for k in ("count","layout","views","radial_bins","planes","dense_bins","dense_float32_bytes")}
            item.update(pairs=len(rows),occupied_per_frame=np.median(np.r_[numbers("occupied_a"),numbers("occupied_b")]),
                        sparse_bytes_per_frame=np.median(np.r_[numbers("sparse_a_bytes"),numbers("sparse_b_bytes")]),
                        group_ms=np.median(numbers("group_ms")),score_ms=np.median(numbers("score_ms")),
                        total_ms=np.median(numbers("total_ms")),p95_total_ms=np.quantile(numbers("total_ms"),.95))
            summary.append(item)
            lines.append(f"| {label} | {item['views']}×{item['radial_bins']}×{item['planes']} | "
                         f"{int(item['dense_float32_bytes'])/1e9:.6g} | {item['occupied_per_frame']:.0f} | "
                         f"{item['sparse_bytes_per_frame']/1e6:.4f} | {item['group_ms']:.3f} | "
                         f"{item['score_ms']:.3f} | {item['total_ms']:.3f}/{item['p95_total_ms']:.3f} |")
            totals.append((item["group_ms"],item["score_ms"]))
            occupied.append(item["sparse_bytes_per_frame"]/1e6)
        lines.append("")
        axes[i,0].barh(labels,occupied)
        axes[i,0].set(xlabel="Sparse MB per frame",title=f"{count:,} counts · sparse footprint")
        prep,score=np.asarray(totals).T
        axes[i,1].barh(labels,prep,label="Mapping and sum pooling")
        axes[i,1].barh(labels,score,left=prep,label="Three detection scores")
        axes[i,1].set(xlabel="ms per pair · stage medians",title=f"{count:,} counts · GPU time")
        axes[i,1].legend(fontsize=8)
        for ax in axes[i]:
            ax.invert_yaxis()
    lines.extend(("The total latency is the median or P95 of the per-pair sums. It may differ from the sum of the stage medians.",
                  "", "[Raw per-pair measurements](pooling_cost_raw.csv) · [Aggregated CSV](pooling_cost_summary.csv) · "
                  "[Cost chart](pooling_cost.png)"))
    (HERE/"pooling_cost.md").write_text("\n".join(lines)+"\n")
    with (HERE/"pooling_cost_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    fig.savefig(HERE/"pooling_cost.png",dpi=145)


if __name__=="__main__":
    main()
