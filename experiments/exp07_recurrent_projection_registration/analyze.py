"""Reports for completed gated stages and matched replay comparison."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from simulation_environment.common import write_json
from ..exp04_accelerated_estimation.run import metric

HERE=Path(__file__).resolve().parent


def read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,rows):
    if not rows:
        return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def groups(rows,*keys):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def median(rows,key):
    return float(np.median([float(r[key]) for r in rows]))


def summary(rows):
    e=np.array([float(r["tre_mm"]) for r in rows])
    t=np.array([float(r["runtime_s"]) for r in rows])*1000
    finite=e[np.isfinite(e)]
    return dict(n=len(e),median_ms=np.median(t),p95_ms=np.quantile(t,.95),
                median_tre_mm=np.median(finite) if len(finite) else np.nan,
                p95_tre_mm=np.quantile(finite,.95) if len(finite) else np.nan,
                success=np.mean(e<=1),translation_mm=median(rows,"translation_error_mm"),
                rotation_deg=median(rows,"rotation_geodesic_deg"))


def plot_physical(out,figures,represent,curves):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,(case,) in zip(axes,sorted(groups(represent,"phantom")),strict=True):
        for row in [r for r in represent if r["phantom"]==case]:
            vals=[float(row[f"retention_{k}"]) for k in ("tx","ty","tz","rx","ry","rz")]
            ax.plot(range(6),vals,"o-",label=row["layout"])
        ax.set(title=case,xticks=range(6),xticklabels=("tx","ty","tz","rx","ry","rz"),
               ylim=(0,1),ylabel="Native Fisher diagonal fraction")
        ax.legend(fontsize=8)
    fig.savefig(figures/"01_fisher_retention.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,layout="constrained")
    for i,case in enumerate(("brainweb","shepp_logan")):
        for j,family in enumerate(("translation","rotation","combined")):
            ax=axes[i,j]
            subset=[r for r in curves if r["phantom"]==case and r["family"]==family]
            for (count,),r in sorted(groups(subset,"target").items(),key=lambda q:int(q[0][0])):
                vals=sorted(groups(r,"fraction").items(),key=lambda q:float(q[0][0]))
                score=np.array([median(v,"physical_match") for _,v in vals])
                ax.plot([float(k[0]) for k,_ in vals],score.max()-score,"o-",markersize=3,label=count if count!="0" else "expected")
            ax.axvline(1,color=".5",ls=":")
            ax.set(title=case+" · "+family,xlabel="Injected amplitude multiplier" if i else "",
                   ylabel="Overlap loss above best" if j==0 else "")
    axes[0,-1].legend(fontsize=7)
    fig.savefig(figures/"02_correspondence_landscape.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(11,6),layout="constrained")
    for i,case in enumerate(("brainweb","shepp_logan")):
        data=np.load(out/f"{case}_combined_pattern.npz")
        ref,expected,noisy=[data[k][1].sum(axis=-1)/data[k].sum() for k in ("ref","expected","noisy")]
        delta=expected-ref
        high=max(ref.max(),expected.max(),noisy.max())
        for j,im in enumerate((ref,expected,noisy,delta)):
            ax=axes[i,j]
            vmax=high if j<3 else float(abs(delta).max())
            ax.imshow(im.T,origin="lower",aspect="auto",extent=(-123,123,-132,132),
                      cmap="inferno" if j<3 else "RdBu_r",vmin=0 if j<3 else -vmax,vmax=vmax)
            ax.set(title=("Reference","Moved expected","Moved 1.5M","Expected difference")[j],
                   xlabel="Radial coordinate (mm)",ylabel=case+" axial (mm)" if j==0 else "")
    fig.savefig(figures/"03_spatial_patterns.png",dpi=150)
    plt.close(fig)


def analyze(out):
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    rep=read(out/"representation_analysis.csv")
    curves=read(out/"correlation_analysis.csv")
    raw=read(out/"neural_predictions.csv")
    gate=json.loads((out/"correspondence_gate.json").read_text()) if (out/"correspondence_gate.json").exists() else {}
    rows=[]
    cache={}
    for r in raw:
        name=r["phantom"]
        if name not in cache:
            with np.load(out/f"{name}_spatial.npz") as d:
                cache[name]={k:d[k] for k in ("seed","gt","points","reference_projection_s","reference_reconstruction_s")}
        data=cache[name]
        i=np.flatnonzero(data["seed"]==int(r["seed"])).item()
        matrix=np.array([float(r[f"matrix_{j}"]) for j in range(16)]).reshape(4,4)
        pred=np.r_[matrix[:3,3],Rotation.from_matrix(matrix[:3,:3]).as_euler("xyz",degrees=True)]
        rows.append({**r,"reference_setup_s":float(data["reference_projection_s"]+data["reference_reconstruction_s"]),
                     **metric(pred,data["gt"][i],data["points"])})
    one=[r for r in rows if r["method"] in ("direct","global","correlation")]
    loops=[r for r in rows if r["method"] in ("shared","untied","feedback","guided")]
    save(out/"learning_results.csv",one)
    save(out/"loop_ablation.csv",loops)
    save(out/"geometry_attention_ablation.csv",[r for r in rows if r["method"] in ("global","correlation","feedback","guided")])
    key=lambda r:(r["phantom"],r["pose"],r["seed"])
    match={key(r) for r in rows}
    prior=out.parent/"exp06_learned_motion_update"
    baseline=[r for r in read(prior/"independent_fisher.csv") if key(r) in match]
    baseline+=read(out/"mlem_results.csv")
    baseline += [{**r,"method":"Exp6 "+r["method"]} for r in read(prior/"single_layout_timing.csv")
                 if key(r) in match and r["tokens"]=="64"]
    baseline += [{**r,"method":"Exp6 residual · 16"} for r in read(prior/"single_layout_timing.csv")
                 if key(r) in match and r["tokens"]=="16" and r["method"]=="residual"]
    baseline += [r for r in read(prior/"learning_results.csv") if key(r) in match and r["method"]=="frozen compact PCI"]
    all_results=defaultdict(list)
    for r in rows:
        all_results[r["method"],r["loops"],r["training_poses"]].append(r)
    for r in baseline:
        all_results[r["method"],"",""].append(r)
    all_summary=[dict(method=m,loops=l,training_poses=n,**summary(v)) for (m,l,n),v in all_results.items()]
    save(out/"accuracy_efficiency.csv",all_summary)
    recurrent_cohort={r["phantom"] for r in loops}
    paired_summary=[]
    if recurrent_cohort:
        actual=[r for r in rows+baseline if r["phantom"] in recurrent_cohort and r.get("training_poses","96")=="96"]
        ag=defaultdict(list)
        for r in actual:
            ag[r["method"],r.get("loops","baseline")].append(r)
        paired_summary=[dict(method=method,loops=step,**summary(v)) for (method,step),v in ag.items()]
        save(out/"paired_recurrent_cohort.csv",paired_summary)
    capture=[]
    for (case,family,count,repeat),v in groups(curves,"phantom","family","target","repeat").items():
        for method in ("ncc","local_ncc","physical_match"):
            best=max(v,key=lambda r:float(r[method]))
            capture.append(dict(phantom=case,family=family,target=count,repeat=repeat,method=method,
                                best_fraction=float(best["fraction"]),error_tre_mm=float(best["tre_mm"]),
                                ax_phase_mm=best["phase_axial_mm"]))
    save(out/"restricted_capture.csv",capture)
    if rep and curves:
        plot_physical(out,figures,rep,curves)
    learning=read(out/"learning_curve.csv")
    if learning:
        fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
        for (case,),v in groups([r for r in learning if r["method"]=="correlation"],"phantom").items():
            v.sort(key=lambda r:int(r["training_poses"]))
            ax.plot([int(r["training_poses"]) for r in v],[float(r["validation_mse"])**.5 for r in v],"o-",label=case)
        ax.set(xlabel="Training poses",ylabel="Independent-reference validation RMS (mm)")
        ax.legend()
        fig.savefig(figures/"04_learning_curve.png",dpi=150)
        plt.close(fig)
    if all_summary:
        fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
        for r in all_summary:
            if r["training_poses"]=="48" or r["loops"] in ("2","3"):
                continue
            ax.scatter(r["median_ms"],r["median_tre_mm"],label=r["method"]+((" · "+r["loops"]) if r["loops"] else ""))
        ax.axvline(20,ls=":",color=".6"); ax.axhline(.5,ls=":",color=".6")
        ax.set(xscale="log",xlabel="Median frame time (ms)",ylabel="Median RMS TRE (mm)")
        ax.legend(fontsize=6,ncol=3)
        fig.savefig(figures/"05_accuracy_runtime.png",dpi=150)
        plt.close(fig)
    if loops:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        # The per-phantom panels avoid quietly pooling differently gated cohorts.
        for ax,case in zip(axes,("brainweb","shepp_logan"),strict=True):
            for (method,),v in groups([r for r in loops if r["phantom"]==case],"method").items():
                kv=sorted(groups(v,"loops").items(),key=lambda z:int(z[0][0]))
                ax.plot([int(x[0]) for x,_ in kv],[median(q,"tre_mm") for _,q in kv],"o-",label=method)
            ax.set(title=case,xticks=[1,2,3,4],xlabel="Fixed loops",ylabel="Median RMS TRE (mm)")
            if ax.lines:
                ax.legend(fontsize=8)
        fig.savefig(figures/"06_loop_ablation.png",dpi=150)
        plt.close(fig)
    process={name:"complete" if (out/file).exists() else "no completion record"
             for name,file in (("physics","physics_complete.json"),("dataset","dataset_complete.json"),
                               ("network","network_complete.json"),("mlem","mlem_complete.json"))}
    net=json.loads((out/"network_complete.json").read_text()) if (out/"network_complete.json").exists() else {}
    write_json(out/"progress.json",dict(**process,correspondence_gate=gate,recurrent_gate=net.get("recurrent_validation_gate",{}),report="complete"))
    write_json(out/"config.json",dict(counts=[30000,300000,1500000],primary=[16,6,8,5],
               training_poses=[48,96],validation_poses=16,seed=72027,independent_reference_seed=62040,
               loop_depths=[1,2,3,4]))
    body=["# Experiment 7 · Geometry-guided recurrent projection registration","",
          "The pilot uses fully 3D non-TOF Vision 600 replay. The grid receives occupied LOR counts directly and the network "
          "never receives a native dense VRP tensor. A streamed expected projection is used for reference construction and physics diagnostics. "
          "There are two phantom-specific models and no subject-level generalization claim.","",
          "Angular sectors use physical normal directions. Signed radial and signed ring difference are flipped consistently "
          "to the canonical angular half-turn. Axial position uses the physical ring midpoint in millimetres. Count conservation includes "
          "the overflow bins. Network encoding crops overflows after aggregation and retains three signed obliqueness groups. "
          "Fisher retention is measured against the same native reconstructed-reference model with a common 0.2% positive support floor "
          "for information estimation. Correlation and neural replay are true-only.","",
          "| Phantom | Angular × radial mm × axial mm × obliqueness | Grid cells | Min Fisher diagonal | Aggregation ms | Count error |",
          "|---|---|---:|---:|---:|---:|"]
    for r in rep:
        body.append(f"| {r['phantom']} | {r['layout']} | {r['bins']} | {float(r['information_min']):.1%} | "
                    f"{1000*float(r['aggregation_median_s']):.3f} | {r['max_count_error']} |")
    body+=["","## Non-learned correspondence","",
           "The candidate bank is an exact reprojected reference along three declared injection directions. It supplies an oracle-direction "
           "landscape and does not measure blind 6-DOF capture range. A general 3D rotation cannot be modeled with one sinogram shift. "
           "Multi-view mean NCC, windowed NCC and physical count-distribution overlap are recorded for expected and independently sampled inputs. "
           "Zero-padded phase correlation is reported only for the Z-translation marginal, where a shift approximation is geometrically interpretable.","",
           "| Counts | Multi-view NCC hit | Local NCC hit | Physical match hit |",
           "|---:|---:|---:|---:|"]
    for n in (0,30000,300000,1500000):
        if capture:
            stats=[]
            for m in ("ncc","local_ncc","physical_match"):
                v=[r for r in capture if int(r["target"])==n and r["method"]==m]
                stats.append(np.mean([abs(r["best_fraction"]-1)<=.5 for r in v]))
            body.append(f"| {n if n else 'Expected'} | {stats[0]:.1%} | {stats[1]:.1%} | {stats[2]:.1%} |")
    for (family,),samples in groups([r for r in capture if r["target"]==300000 and r["method"]=="physical_match"],"family").items():
        minima=[]
        for item in samples:
            axis=sorted((float(v["physical_match"]) for v in curves if v["target"]=="300000" and
                         v["phantom"]==item["phantom"] and v["family"]==family and int(v["repeat"])==item["repeat"]),reverse=True)
            minima.append(axis[0]-axis[1])
        body.append(f"At 300k the median peak margin over the runner-up on the sampled {family} ray was {np.median(minima):.2e}.")
    for case in ("brainweb","shepp_logan"):
        v=[r for r in curves if r["phantom"]==case and r["target"]=="300000" and r["family"]=="translation" and
           float(r["fraction"])==1]
        if v:
            body.append(f"For an injected +5 mm axial shift, {case} phase correlation returned "
                        f"{median(v,'phase_axial_mm'):.2f} mm median. The single axial marginal was biased under this geometry.")
    body+=["","A hit means the peak is within half of the injected amplitude on the restricted ray. "
           f"The declared network gate passed on these physics checks if marked true. Gate passed = {gate.get('passed','unavailable')}.","",
           "## Learned correspondence and pose feedback","",
           "The same compact encoder and pose loss are used in direct, global cross-attention and local cosine matching heads. "
           "The recurrent runs compare a shared block, a width-reduced untied block with a similar parameter budget, pose feedback with static "
           "neighbors, and pose feedback with geometry-guided neighbors. Intermediate outputs are supervised in mm displacement. "
           "The validation gate requires a one-shot model to reduce mean squared displacement by 10% relative to identity. "
           "Training uses 96 generated poses with a 48-pose correlation ablation. Sixteen separate validation poses and archived test poses "
           "use an independent reconstructed reference. Trajectories are excluded from training.","",
           "Reference features are cached. The recurrent worker left-composes SE(3) exponential updates without invoking a projector. "
           "For guided lookup the forward pose is inverted, then the direction and moment of representative moving lines are transformed. "
           "Distances minimize over both Plücker signs across the angular seam. The coarse local atlas does not model exact scanner coverage or detector "
           "sensitivity at off-grid transformed lines. Tokens are neighborhoods of measured LOR distributions and have no event-level correspondences.","",
           "| 300k method | Loops | Trained poses | Frames | Median ms | P95 ms | Median TRE mm | P95 TRE mm | ≤1 mm |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in all_summary:
        if r["training_poses"]=="48":
            continue
        body.append(f"| {r['method']} | {r['loops'] or '—'} | {r['training_poses'] or '—'} | {r['n']} | {r['median_ms']:.2f} | "
                    f"{r['p95_ms']:.2f} | {r['median_tre_mm']:.3f} | {r['p95_tre_mm']:.3f} | {r['success']:.1%} |")
    successful=[r for r in all_summary if r["n"]==14 and r["training_poses"]=="96" and r["median_ms"]<=20 and r["median_tre_mm"]<=.5 and r["success"]>=.95]
    body+=["",("Successful neural configurations met all three pilot targets: "+", ".join(r["method"] for r in successful)+"."
               if successful else ("No measured neural configuration met all three 300k research targets." if raw else "Neural measurements are pending.")),"",
           "The table uses seed-replayed inputs shared with Exp. 6 baselines and its independent 9M reference. Recurrent rows can have fewer samples "
           "if the validation gate admits only one phantom. Reference projection and encoding are one-time costs. Frame latency sums GPU projection-grid "
           "aggregation and standalone CUDA inference including transfer. Process IPC is outside the timing. The compact PCI baseline is the frozen "
           "simplified Exp. 5 model and does not reproduce DL-HMC++.","",
           "## Evidence and limitations",""]
    if paired_summary:
        body+=["","Matched recurrent cohort including the zero-recurrence controls","",
                "| Method | Loops | Frames | Median ms | Median TRE mm | ≤1 mm |",
                "|---|---:|---:|---:|---:|---:|"]
        for r in paired_summary:
            if r["loops"] in ("2","3"):
                continue
            body.append(f"| {r['method']} | {r['loops']} | {r['n']} | {r['median_ms']:.2f} | {r['median_tre_mm']:.3f} | {r['success']:.1%} |")
    recurrent_names=sorted({r["phantom"] for r in loops})
    if recurrent_names:
        for case in recurrent_names:
            matched_cases=[r for r in baseline if r["phantom"]==case and
                           r["method"] in ("Local Fisher independent","OSEM + registration independent")]
            for (method,),v in groups(matched_cases,"method").items():
                q=summary(v)
                body.append(f"In the {case} recurrent cohort, {method} had {q['median_tre_mm']:.3f} mm median TRE, "
                            f"{q['median_ms']:.2f} ms median time and {q['success']:.1%} success over {q['n']} frames.")
    for (case,),items in groups(rows,"phantom").items():
        applicable=[r for r in items if r["training_poses"]=="96"]
        if applicable:
            agg=[(method,loop,summary(v)) for (method,loop),v in groups(applicable,"method","loops").items()]
            best=min(agg,key=lambda pair:pair[2]["median_tre_mm"])
            body.append(f"{case}'s lowest descriptive median was {best[2]['median_tre_mm']:.3f} mm at "
                        f"{best[0]} loop {best[1]}. This is a held-out descriptive comparison across the tested variants.")
    for case in ("brainweb","shepp_logan"):
        v=[r for r in loops if r["phantom"]==case]
        if not v:
            continue
        by=groups(v,"method","loops")
        if all(k in by for k in (("shared","1"),("shared","4"),("feedback","4"),("guided","4"),("untied","4"))):
            shared1=median(by["shared","1"],"tre_mm")
            shared4=median(by["shared","4"],"tre_mm")
            feedback=median(by["feedback","4"],"tre_mm")
            guide=median(by["guided","4"],"tre_mm")
            untied=median(by["untied","4"],"tre_mm")
            body.append(f"{case} shared-weight median TRE moved from {shared1:.3f} mm at one update to "
                        f"{shared4:.3f} mm at four. At four loops the untied, static pose-feedback, and geometry-guided "
                        f"medians were {untied:.3f}, {feedback:.3f}, and {guide:.3f} mm.")
    if learning:
        body+=["","## Model cost and learning curve","",
               "| Method | Parameters | Cached encoding ms | Incremental CUDA peak MiB |",
               "|---|---:|---:|---:|"]
        for (method,),v in groups([r for r in rows if r["training_poses"]=="96" and
                                  r["loops"]==("1" if r["method"] in ("direct","global","correlation") else "4")],"method").items():
            body.append(f"| {method} | {int(median(v,'parameters'))} | {1000*median(v,'reference_encoding_s'):.2f} | "
                        f"{median(v,'peak_increment_bytes')/1048576:.2f} |")
        for (name,),v in groups([r for r in learning if r["method"]=="correlation"],"phantom").items():
            v.sort(key=lambda r:int(r["training_poses"]))
            body.append(f"{name} correlation validation RMS at 48 and 96 generated training poses was "
                        +", ".join(f"{float(r['validation_mse'])**.5:.3f} mm" for r in v)+".")
    if (figures/"image_alignment.png").exists():
        body+=["","The image comparison transforms the same noisy 300k MLEM frame using learned, MLEM-registration and GT poses. "
                "The stationary reference uses its own display scale. Every version of a moving frame within an anatomical plane shares one scale."]
    body+=["","The results support a separation between recoverable physical spatial patterns and a learned network's ability to recover "
           "an unknown 6-DOF pose from them. Model variants and loop ablations are small feasibility tests. A calibration-aware treatment of "
           "off-grid LOR coverage and detector sensitivity would be needed before attenuation, scatter, randoms or CT conditioning. "
           "Those effects were outside the forward model here. No research novelty is established.","",
           "## References","",
           "- Recurrent correlation lookup informed the bounded local search. [RAFT](https://arxiv.org/abs/2003.12039) · [Recurrent Dynamic Correlation](https://pubmed.ncbi.nlm.nih.gov/41201925/)",
           "- Geometry-aware neighborhood matching motivated Plücker line distances. [GeoTransformer](https://arxiv.org/abs/2202.06688)",
           "- Latent bottlenecks and weight sharing motivated the compact repeated updater. [Perceiver](https://arxiv.org/abs/2103.03206) · [Tiny Recursive Model](https://arxiv.org/abs/2510.04871)",
           "- The paired PCI comparison is conceptually related to supervised PET motion estimation. [DL-HMC++](https://pubmed.ncbi.nlm.nih.gov/41082441/)",
           "","## Reproduction","",
           "Use the existing PET environment for spatial physics, dataset generation, image comparison and report generation. "
           "Use the separate CUDA PyTorch environment for the cached network worker. The stages are shown below in order.","",
           "```bash","python -m experiments.exp07_recurrent_projection_registration.spatial physics",
           "python -m experiments.exp07_recurrent_projection_registration.spatial dataset",
           "/opt/conda/envs/pytorch/bin/python -m experiments.exp07_recurrent_projection_registration.network",
           "python -m experiments.exp07_recurrent_projection_registration.compare",
           "python -m experiments.exp07_recurrent_projection_registration.analyze","```",
           "","## Files",""]
    body.extend(f"- [{p.stem}]({p.name})" for p in sorted(out.glob("*.csv")))
    body.extend(f"- [{p.stem}](figures/{p.name})" for p in sorted(figures.glob("*.png")))
    (out/"report.md").write_text("\n".join(body)+"\n")


if __name__=="__main__":
    analyze(HERE)
