"""Analyze the paired five-bin TOF comparison and plot the pilot summaries."""

import argparse
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation_environment.common import CASES, read_json, write_csv
from ..analyze import LABELS, compare, read_rows
from .run import COUNTS, HERE

MODELS = ("non_tof", "tof_5bin")
REPS = ("original", "pooling")
METHODS = {"deviance": "Poisson LRT", "normalized_deviance": "Count-normalized LRT",
           "cod": "COD", "covariance": "Covariance", "combined": "Standardized combination"}
FEATURE_NAMES = ("x","y","z","xx","xy","xz","yy","yz","zz")
GROUPS = ("translation","rotation")


def calibrate_features(rows):
    cohorts = defaultdict(list)
    for row in rows:
        if row["representation"]=="original":
            cohorts[row["phantom"],row["target"],row["model"]].append(row)
        else:
            row.update(cod="",covariance="",combined="",threshold_role="")
    scales=[]
    for (phantom,target,model),group in cohorts.items():
        values=np.array([[float(r[f"delta_{k}"]) for k in FEATURE_NAMES] for r in group])
        values[:,[4,5,7]] *= np.sqrt(2)
        calibration=np.flatnonzero([r["split"]=="calibration" for r in group])
        assert len(calibration)==120
        fit=calibration[:60]
        scale=np.maximum(values[fit].std(axis=0,ddof=1),1e-8)
        scales.append({"phantom":phantom,"target":target,"model":model,
                       **{f"sd_{k}":v for k,v in zip(FEATURE_NAMES,scale,strict=True)}})
        cod=np.linalg.norm(values[:,:3],axis=1)
        covariance=np.linalg.norm(values[:,3:],axis=1)
        combined=np.linalg.norm(values/scale,axis=1)
        for r,c,v,g in zip(group,cod,covariance,combined,strict=True):
            r.update(cod=c,covariance=v,combined=g,threshold_role="")
        for i in calibration:
            group[i]["threshold_role"]="cutoff"
        for i in fit:
            group[i]["threshold_role"]="fit"
    return scales


def validate_margins(rows):
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["phantom"],row["seed"]][row["representation"],row["model"]]=row
    for group in pairs.values():
        assert len(group)==4
        for count in ("count_a","count_b"):
            assert len({r[count] for r in group.values()})==1
        for rep in REPS:
            assert float(group[rep,"non_tof"]["deviance"]) <= float(group[rep,"tof_5bin"]["deviance"])+1e-7
        for model in MODELS:
            assert float(group["pooling",model]["deviance"]) <= float(group["original",model]["deviance"])+1e-7


def evaluate(rows):
    cohorts=defaultdict(lambda:defaultdict(list))
    for r in rows:
        key=r["phantom"],r["target"],r["representation"],r["model"]
        cohorts[key][r["split"],r["pose"]].append(r)
    results=[]
    rng=np.random.default_rng(34165)
    for case in CASES:
        for count in COUNTS:
            for rep in REPS:
                a,b=(cohorts[case,str(count),rep,model] for model in MODELS)
                for (split,pose),motion in a.items():
                    if split!="motion": continue
                    blocks=[a["test","static"],motion]
                    other=[b["test","static"],b[split,pose]]
                    for left,right in zip(blocks,other,strict=True):
                        assert len(left)==len(right)
                        assert [(x["seed"],x["count_a"],x["count_b"]) for x in left]==[
                            (x["seed"],x["count_a"],x["count_b"]) for x in right]
                    h0,h1=map(len,blocks)
                    assert (h0,h1)==(120,32)
                    w0=rng.multinomial(h0,np.full(h0,1/h0),size=500)
                    w1=rng.multinomial(h1,np.full(h1,1/h1),size=500)
                    for method in METHODS if rep=="original" else ("deviance","normalized_deviance"):
                        scores=[]
                        wins=[]
                        fpr=[]
                        tpr=[]
                        cutoffs=[]
                        for cohort,(static,moving) in zip((a,b),(blocks,other),strict=True):
                            calibration=cohort["calibration","static"]
                            if method in {"cod","covariance","combined"}:
                                calibration=[r for r in calibration if r["threshold_role"]=="cutoff"]
                            assert {r["seed"] for r in calibration}.isdisjoint(r["seed"] for r in static+moving)
                            null,test,signal=[np.array([float(r[method]) for r in group])
                                              for group in (calibration,static,moving)]
                            threshold,auc,sensitivity,false_positive_rate=compare(null,test,signal)
                            wins.append((signal[:,None]>test)+.5*(signal[:,None]==test))
                            scores.append(auc)
                            cutoffs.append(threshold)
                            tpr.append(sensitivity)
                            fpr.append(false_positive_rate)
                        boot=np.sum((w1@(wins[1]-wins[0]))*w0,axis=1)/(h0*h1)
                        lo,hi=np.quantile(boot,(.025,.975))
                        row={"phantom":case,"target":count,"representation":rep,
                             "pose":pose,"family":motion[0]["family"],"method":method}
                        results.append({**row,"auroc_non_tof":scores[0],"auroc_tof":scores[1],
                                        "delta_auroc":scores[1]-scores[0],
                                        "paired_bootstrap_low":lo,"paired_bootstrap_high":hi,
                                        "threshold_non_tof":cutoffs[0],"threshold_tof":cutoffs[1],
                                        "tpr_non_tof":tpr[0],"tpr_tof":tpr[1],
                                        "fpr_non_tof":fpr[0],"fpr_tof":fpr[1]})
    return results


def chart(result,root):
    fig,axs=plt.subplots(2,3,figsize=(12,6.3),sharey=True,layout="constrained")
    x=np.arange(len(METHODS))
    for i,family in enumerate(GROUPS):
        for j,count in enumerate(COUNTS):
            ax=axs[i,j]
            for k,(model,color) in enumerate(zip(MODELS,("#71828f","#287d86"),strict=True)):
                suffix="tof" if model=="tof_5bin" else model
                y=[median(r[f"auroc_{suffix}"] for r in result if
                          (r["family"],r["target"],r["method"],r["representation"])==(family,count,m,"original"))
                   for m in METHODS]
                ax.bar(x+(.18 if k else -.18),y,width=.34,color=color,label="5-bin TOF" if k else "non-TOF")
            ax.set(title=f"{family.capitalize()} · {count:,} counts",ylim=(0,1.05))
            ax.axhline(.5,ls="--",color=".5",lw=.8)
            ax.set_xticks(x,("LRT","Normalized\nLRT","COD","Covariance","Combined"),fontsize=8)
            if not j: ax.set_ylabel("Median pose AUROC")
    axs[0,0].legend(fontsize=8,loc="lower right")
    fig.savefig(root/"tof_vs_non_tof.png",dpi=175)
    plt.close(fig)


def projection_figure(root,shards):
    fig,axs=plt.subplots(2,6,figsize=(13,4.8),layout="constrained")
    for i,case in enumerate(CASES):
        with np.load(shards[case]/"static_planes.npz") as a, np.load(shards[case]/"rotation_X_+5_planes.npz") as b:
            start,stop=190,335
            delta=(b["planes"][0,:,start:stop]-a["planes"][0,:,start:stop])*300000/float(a["total"])
            images=[delta.sum(axis=-1),*np.moveaxis(delta,-1,0)]
            limit=max(float(np.abs(x).max()) for x in images)
            for j,img in enumerate(images):
                ax=axs[i,j]
                plot=ax.imshow(img.T,origin="lower",aspect="auto",cmap="RdBu_r",
                               vmin=-limit,vmax=limit,extent=(0,img.shape[0],start,stop))
                ax.set_title(("non-TOF sum","< −72 mm","−72 to −24","−24 to +24","+24 to +72","> +72 mm")[j])
                if not j: ax.set_ylabel(f"{LABELS[case]}\nRadial bin")
                if i: ax.set_xlabel("View index")
            fig.colorbar(plot,ax=axs[i],shrink=.8,label="Expected count change per bin")
    fig.suptitle("X +5° rotation · noise-free direct plane · 300,000 expected static counts")
    fig.savefig(root/"tof_projection_differences.png",dpi=175)
    plt.close(fig)


def report(root,result,validation):
    lines=["# Experiment 0 · 5-bin TOF feasibility and detectability", "",
           "The experiment keeps the existing Vision 600 geometry, phantom and motion conventions, and 300,000 true coincidences/s. "
           "It compares the same samples with 5 TOF labels and with the TOF axis summed. A sampled event has exactly the same "
           "view, radial bin and plane in both models. Each count condition uses 120 independent H0 calibration pairs, "
           "120 H0 test pairs and 32 H1 pairs per pose. Features use 60 H0 pairs to estimate scale and 60 to set cutoffs. "
           "Translation poses are X +5, Z +5, and Z +10 mm. Rotation poses are X +5°, X +10°, and Z +5°. "
           "The test uses selected pilot poses on both phantoms.", "",
           "The Gaussian timing resolution is 214 ps FWHM (about 32.1 mm spatial FWHM). "
           "The four bin boundaries along the LOR are −72, −24, +24 and +72 mm. "
           "The edge bins include the tails. Integration uses 11 temporary 48 mm bins and sums the outer contributions into "
           "two tail bins before sampling, leaving five observed categories. This is a coarse experimental TOF model. "
           "For TOF COD and covariance the representative event coordinate uses bin centers "
           "(−96, −48, 0, +48, +96 mm) along that LOR. For non-TOF it uses the LOR midpoint. "
           "Feature scores use original LORs. The two LRT scores are also compared after 4×4 view/radial pooling.", "",
           "The projection check compares the TOF sum with the existing non-TOF operator on the GPU, before a per-LOR roundoff correction. "
           f"The maximum relative L1 difference was {max(float(x['relative_l1_before_roundoff_correction']) for x in validation):.2e}. "
           "Sample totals match across all four representations and the deviance never increases under aggregation. "
           f"The largest total difference against the original follow-up projection was "
           f"{max(abs(float(x['relative_total_difference_to_followup'])) for x in validation):.2e}. "
           "Scores always increase with predicted motion evidence. The 95th percentile uses matched independent calibration. "
           "Reported AUROCs below are medians across both phantoms and selected poses. The CSV includes paired percentile bootstrap "
           "intervals for each AUROC change conditional on the fitted feature scales. Intervals are descriptive across tested conditions.", "",
           "| Counts | Motion | Representation | Metric | non-TOF AUROC | TOF AUROC | Median paired change |",
           "|---:|---|---|---|---:|---:|---:|"]
    for count in COUNTS:
        for family in GROUPS:
            for rep in REPS:
                for key,label in METHODS.items():
                    rows=[r for r in result if
                          (r["target"],r["family"],r["method"],r["representation"])==(count,family,key,rep)]
                    if rows:
                        vals=[median(r[k] for r in rows) for k in ("auroc_non_tof","auroc_tof","delta_auroc")]
                        lines.append(f"| {count:,} | {family} | {rep} | {label} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:+.3f} |")
    lines += ["", "## Low-count rotation by phantom", "",
              "| Phantom | Method | non-TOF AUROC | TOF AUROC | Median paired change |",
              "|---|---|---:|---:|---:|"]
    for case in CASES:
        for key,label in METHODS.items():
            subset = [r for r in result if (r["phantom"],r["target"],r["family"],r["representation"],r["method"])
                      ==(case,30_000,"rotation","original",key)]
            a,b,delta=[median(r[k] for r in subset) for k in ("auroc_non_tof","auroc_tof","delta_auroc")]
            lines.append(f"| {LABELS[case]} | {label} | {a:.3f} | {b:.3f} | {delta:+.3f} |")
    memory = max(int(r["reserved_gpu_bytes"]) for r in validation)/1024**3
    lines += ["", f"Maximum measured CuPy pool reservation at the projection checkpoint was {memory:.1f} GiB.", ""]
    lines += ["", "- [Paired motion score comparison](tof_vs_non_tof.png)",
              "- [Noise-free changes across five TOF bins](tof_projection_differences.png)",
              "- [Per-pose performance and paired intervals](performance_summary.csv)",
              "- [Per-pair results](pair_scores.csv)",
              "- [TOF-to-non-TOF projection check](projection_validation.csv)", "",
              "The timing parameter follows the [Siemens Biograph Vision product specification]"
              "(https://www.siemens-healthineers.com/molecular-imaging/pet-ct/biograph-vision).", ""]
    (root/"tof_report.md").write_text("\n".join(lines))


def main(root):
    shards={case:root/"shards"/case for case in CASES}
    for path in shards.values():
        assert read_json(path/"complete.json")=={"status":"PASS","smoke":False}
    rows=[r for path in shards.values() for r in read_rows(path/"pair_scores.csv")]
    validation=[{"phantom":case,**r} for case,path in shards.items() for r in read_rows(path/"projection_validation.csv")]
    assert len(rows)==10_368 and len(validation)==14
    validate_margins(rows)
    historical={(r["phantom"],r["pose"]):float(r["projection_total"])
                for r in read_rows(HERE.parent/"projection_totals.csv")}
    for r in validation:
        r["relative_total_difference_to_followup"]=float(r["total"])/historical[r["phantom"],r["pose"]]-1
        assert abs(r["relative_total_difference_to_followup"])<1e-6
    scales=calibrate_features(rows)
    result=evaluate(rows)
    assert len(result)==252
    write_csv(root/"pair_scores.csv",rows)
    write_csv(root/"performance_summary.csv",result)
    write_csv(root/"feature_calibration.csv",scales)
    write_csv(root/"projection_validation.csv",validation)
    chart(result,root)
    projection_figure(root,shards)
    report(root,result,validation)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",default=HERE)
    main(cli.parse_args().root)
