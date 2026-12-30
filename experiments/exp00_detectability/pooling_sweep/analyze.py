"""Show detection performance by pooling layout, motion family and magnitude."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def groups(rows,keys):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def summarize(rows):
    result=[]
    for key,rr in groups(rows,("count","family","magnitude","pooling","metric")).items():
        q={k:v for k,v in zip(("count","family","magnitude","pooling","metric"),key)}
        per=[(r["phantom"],r["axis"]) for r in rr]
        assert len(per)==len(set(per))
        for field in ("auroc","tpr","fpr"):
            vals=[float(r[field]) for r in rr]
            q[field]=np.median(vals)
            q[field+"_min"]=min(vals)
            q[field+"_max"]=max(vals)
        q["conditions"]=len(rr)
        result.append(q)
    return result


def main():
    with (HERE/"performance.csv").open() as f:
        rows=list(csv.DictReader(f))
    table=summarize(rows)
    with (HERE/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    layouts=list(dict.fromkeys(r["pooling"] for r in rows))
    methods=list(dict.fromkeys(r["metric"] for r in rows))
    sizes=("2","5","10")
    for count in ("30000","300000"):
        subset=[r for r in table if r["count"]==count]
        fig,axes=plt.subplots(2,3,figsize=(12.4,8.1),layout="constrained")
        for i,family in enumerate(("translation","rotation")):
            for j,method in enumerate(methods):
                ax=axes[i,j]
                sel={(r["pooling"],r["magnitude"]):r for r in subset if r["family"]==family and r["metric"]==method}
                matrix=np.ma.masked_invalid([[sel.get((p,a),{}).get("auroc",np.nan) for a in sizes] for p in layouts])
                image=ax.imshow(matrix,aspect="auto",vmin=.35,vmax=1,cmap="viridis")
                for y,x in np.ndindex(matrix.shape):
                    if not np.ma.getmaskarray(matrix)[y,x]:
                        v=matrix[y,x]
                        ax.text(x,y,f"{v:.2f}",ha="center",va="center",color="black" if v>.76 else "white",fontsize=9)
                ax.set(xticks=range(3),xticklabels=sizes,yticks=range(len(layouts)),
                       yticklabels=layouts if j==0 else [],xlabel="Translation (mm)" if i==0 else "Rotation (°)",
                       title=method)
        fig.colorbar(image,ax=axes.ravel(),label="Median AUROC across phantoms and motion axes")
        fig.suptitle(f"Projection-domain detection at {int(count):,} expected counts per frame")
        fig.savefig(HERE/f"auroc_{count}.png",dpi=150)
        plt.close(fig)
    # Expose axis-specific complete results at the main count, including the worst axis.
    subset=[r for r in rows if r["count"]=="300000" and r["metric"]=="1−NCC"]
    fig,axes=plt.subplots(2,3,figsize=(13,7.2),layout="constrained",sharey=True)
    for i,family in enumerate(("translation","rotation")):
        for j,axis in enumerate("XYZ"):
            ax=axes[i,j]
            for key in ("original","4×4","8×8","16×16","4×4 + axial sum"):
                common=[r for r in subset if r["family"]==family and r["axis"]==axis and r["pooling"]==key]
                groups_size=groups(common,("magnitude",))
                x=sorted(groups_size,key=lambda z:int(z[0]))
                ax.plot([int(z[0]) for z in x],[np.median([float(r["auroc"]) for r in groups_size[z]]) for z in x],
                        marker="o",label=key)
            ax.axhline(.5,color=".6",ls=":")
            ax.set(title=f"{family.capitalize()} {axis}",ylim=(0,1.03),xticks=[2,5,10],
                   xlabel="mm" if i==0 else "degrees")
            if j==0:
                ax.set_ylabel("NCC-distance AUROC")
    axes[-1,-1].legend(fontsize=8,loc="lower right")
    fig.suptitle("Axis-specific motion detection at 300,000 expected counts per frame")
    fig.savefig(HERE/"ncc_by_axis_300000.png",dpi=150)
    plt.close(fig)
    report=["# Projection-domain pooling and motion detection","",
            "A Vision 600 non-TOF pilot uses Shepp–Logan and BrainWeb 04. The fixed reference pose and motion pose are independently "
            "Poisson sampled. Every layout receives the same observed pair. Each phantom and count has 96 calibration pairs, "
            "96 independent static test pairs, and 32 moving pairs per positive single-axis pose. No reconstruction enters a detection score.","",
            "The first seven layouts retain native axial planes while summing adjacent view and radial bins. The 8 mm axial variant "
            "groups by physical axial midpoint and retains signed ring difference. The axial-sum variant merges every axial plane. "
            "Raw counts and total exposure are preserved by each sum. The 95th percentile of independent static calibration sets each "
            "layout and metric threshold. Score direction is fixed. The results characterize detection, without measuring pose accuracy.","",
            "| Count | Family | Magnitude | Layout | Median NCC AUROC | Median sensitivity | Median test FPR |",
            "|---:|---|---:|---|---:|---:|---:|"]
    for q in table:
        if q["metric"]=="1−NCC" and q["pooling"] in ("original","4×4","8×8","16×16","4×4 + axial sum"):
            report.append(f"| {q['count']} | {q['family']} | {q['magnitude']} | {q['pooling']} | "
                          f"{q['auroc']:.3f} | {q['tpr']:.1%} | {q['fpr']:.1%} |")
    report+=["","Each median gives equal weight to the two phantoms and three axes. The per-condition CSV preserves axial and "
             "phantom dependence. At this pilot size the estimates are descriptive and small differences between layouts can arise "
             "from sampling variability. The earlier Exp. 0 pilot, which includes both signs and additional motion scores, remains separate.","",
             "- [Per-condition scores](performance.csv)","- [Median, minimum and maximum across conditions](summary.csv)",
             "- [30k AUROC heatmap](auroc_30000.png)","- [300k AUROC heatmap](auroc_300000.png)",
             "- [300k NCC by motion axis](ncc_by_axis_300000.png)"]
    (HERE/"report.md").write_text("\n".join(report)+"\n")


if __name__=="__main__":
    main()
