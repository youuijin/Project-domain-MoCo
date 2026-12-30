"""Summarize held-out pose and score performance and show aligned images."""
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


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    images=HERE/"figures"
    images.mkdir(exist_ok=True)
    if (HERE/"predictions.csv").exists() and not (HERE/"extend_complete.json").exists():
        from .run import main as profile
        profile(HERE,"extend")
    physical=read("fisher_profile.csv")
    predictions=read("predictions.csv") if (HERE/"predictions.csv").exists() else []
    metrics=[]
    scores=[]
    caches={}
    estimated={}
    fisher_est={}
    for row in predictions:
        name=row["phantom"]
        if name not in caches:
            with np.load(HERE/f"{name}_teacher.npz") as data:
                caches[name]={k:data[k] for k in ("score","gt","init","candidate","points","teacher_s")}
        data=caches[name]
        i=int(row["row"])
        estimate=np.array([float(row[f"p{k}"]) for k in range(6)])
        init=data["init"][i]
        gt=data["gt"][i]
        method=row["method"]
        if method=="score":
            teacher=data["score"][i]
            norm=np.linalg.norm(teacher)
            scores.append(dict(**row,cosine=float(estimate@teacher/max(np.linalg.norm(estimate)*norm,1e-10)),
                               magnitude_error=abs(np.linalg.norm(estimate)-norm)/max(norm,1e-10)))
            continue
        if method=="residual":
            a=Rotation.from_euler("xyz",estimate[3:],degrees=True)
            b=Rotation.from_euler("xyz",init[3:],degrees=True)
            estimate=np.r_[a.apply(init[:3])+estimate[:3],(a*b).as_euler("xyz",degrees=True)]
        elif method=="distilled_update":
            estimate=data["candidate"][i]+estimate
        metrics.append(dict(**row,runtime_s=float(row["preprocess_s"])+float(row["inference_s"]),
                            teacher_s=data["teacher_s"][i],**metric(estimate,gt,data["points"])))
        estimated[name,row["pose"],method,row["tokens"]]=estimate

    if scores:
        save("score_validation.csv",scores)
    if metrics and not (HERE/"independent_fisher.csv").exists():
        from .run import proposal,step,SEED
        from ..exp04_accelerated_estimation.features import prepare, estimate, refined, variant, VARIANTS, GROUP_NAMES
        from ..exp04_accelerated_estimation.run import Case, original_initial, objective
        from ..exp03_conventional_comparison import run as conv
        from ..exp01_motion_modeling.run import clock
        from ..exp05_methodology_exploration.compact import PCI
        import torch
        torch.set_num_threads(2)
        exact=[]
        independent=[]
        baseline=[]
        settings=json.loads((HERE.parent/"exp03_conventional_comparison/config.json").read_text())["primary_settings"]
        policies=json.loads((HERE.parent/"exp04_accelerated_estimation/pilot_complete.json").read_text())["policies"]
        for name in ("brainweb","shepp_logan"):
            case=Case(name)
            refs,_=conv.make_reference(case.scanner,case.recon,name,case.image,case.raw,case.still,case.stored,0.,
                                        np.random.default_rng(SEED+13))
            ref=refs["R1"]
            conv.prepare_registration_refs({"R1":ref},case.recon,settings)
            case.recon.sensitivities(2,settings["subsets"])
            geo,models,build,cal=prepare(case,ref,0.)
            policy=policies[name]
            feature=policy["variant"]
            estimator=policy["estimator"]
            groups_for_feature=[key for key in VARIANTS[feature] if key in GROUP_NAMES]
            t=clock()
            _,cdf,_=case.scanner.full(ref["image"],distribution=True)
            prop=proposal(case,ref,cdf,16000)
            setup=clock()-t
            model=PCI().eval()
            checkpoint=HERE.parent/"exp05_methodology_exploration"/"checkpoints"/f"{name}_compact_pci.pt"
            model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
            with np.load(HERE/f"{name}_teacher.npz") as cache:
                for i in np.flatnonzero(cache["split"]=="test"):
                    pose=str(cache["pose"][i])
                    rep=0 if case.poses[pose][0]=="trajectory" else 4
                    obs=next(case.observations(pose,[(300000,rep)],0.,"test"))
                    t=clock()
                    x=np.clip(original_initial(case,ref,obs)["jacobian"],-18,18)
                    ob=objective(case,ref,obs)
                    calls=0
                    for _ in range(3):
                        _,g,h,*_=step(case,ref,ob,x,prop)
                        calls+=1
                        if g is None:
                            x[:]=np.nan
                            break
                        x=np.clip(x-.75*np.linalg.solve(h,g),-18,18)
                    elapsed=clock()-t
                    fisher_est[name,pose]=x.copy()
                    independent.append(dict(phantom=name,pose=pose,seed=obs["seed"],method="Local Fisher independent",
                                            runtime_s=elapsed,setup_s=setup,reference_s=ref["common_s"],
                                            fp_calls=calls+7*ob.backward_calls,bp_calls=ob.backward_calls,
                                            **metric(x,obs["gt"],case.points)))
                    t=clock()
                    k=settings["osem_iterations"]
                    rec=case.recon.reconstruct(obs,2,settings["subsets"],(k,),0.)[k][0]
                    reference,prepared,_=ref["registration_cache"][2]
                    osem=conv.reg_result(reference,rec,case.scanner.grid,case.center,settings,prepared=prepared)
                    osem_time=clock()-t
                    t=clock()
                    features=variant(geo.for_sample(obs["idx"],obs["y"],groups_for_feature),feature)
                    initial,_,_=estimate(features,models[feature],estimator,obs["target"])
                    feature_time=clock()-t
                    adjusted,detail=refined(case,ref,obs,initial,{"runtime_s":feature_time},policy["optimizer"])
                    for method,p,elapsed,built in (("OSEM + registration independent",osem["x"],osem_time,
                                                   sum(r["seconds"] for r in case.recon.setup)),
                                                  ("Exp4 feature independent",initial,feature_time,build+cal),
                                                  ("Exp4 refinement independent",adjusted,feature_time+detail["preprocess_s"]+
                                                   detail["refinement_s"],build+cal)):
                        baseline.append(dict(phantom=name,pose=pose,seed=obs["seed"],method=method,runtime_s=elapsed,
                                             setup_s=built,reference_s=ref["common_s"],**metric(p,obs["gt"],case.points)))
                    initial_value=ob.calculate(np.clip(cache["init"][i],-18,18))[0]
                    for method in ("direct","residual","distilled_update"):
                        guess=estimated[name,pose,method,"64"]
                        final=ob.calculate(guess)[0]
                        exact.append(dict(phantom=name,pose=pose,method=method,initial_nll=initial_value,
                                          final_nll=final,improvement=initial_value-final))
                    now=clock()
                    with torch.no_grad():
                        pose_pci=(5*model(torch.from_numpy(cache["pci"][i][None]).float())[0]).numpy()
                    infer=clock()-now
                    template=next(r for r in metrics if r["phantom"]==name and r["pose"]==pose)
                    metrics.append({**template,"method":"frozen compact PCI","tokens":"archived",
                                    "inference_s":infer,"preprocess_s":cache["pci_s"][i],
                                    "runtime_s":infer+cache["pci_s"][i],"training_s":"","validation_loss":"",**{f"p{k}":x for k,x in enumerate(pose_pci)},
                                    **metric(pose_pci,obs["gt"],case.points)})
        save("independent_fisher.csv",independent+baseline)
        independent.extend(baseline)
        save("likelihood_validation.csv",exact)
        save("learning_results.csv",metrics)
    elif metrics:
        independent=read("independent_fisher.csv")
        exact=[{**r,"improvement":float(r["improvement"])} for r in read("likelihood_validation.csv")]
        metrics=read("learning_results.csv")
    else:
        independent=[]
    groups=defaultdict(list)
    for r in physical:
        groups["Local Fisher",r["target"],f'{r["initializer"]}/{r["proposal"]}',"archived reference"].append(r)
    keys={(r["phantom"],r["pose"],r["seed"],r["target"]) for r in physical}
    exp=HERE.parent
    for filename,tag in ((exp/"exp03_conventional_comparison/results/motion_estimation.csv","Exp3"),
                         (exp/"exp04_accelerated_estimation/selective_refinement.csv","Exp4")):
        with filename.open() as f:
            for r in csv.DictReader(f):
                if (r["phantom"],r["pose"],r["seed"],r["target"]) not in keys or r["reference"]!="R1":
                    continue
                if tag=="Exp3" and (r["method"],r["configuration"])!=("B2_OSEM","s2_i2"):
                    continue
                if tag=="Exp4" and r["method"] not in ("feature_only","fixed_refinement"):
                    continue
                groups[tag+" "+r["method"],r["target"],"archived","archived reference"].append(
                    {**r,"runtime_s":r.get("end_to_end_s",r.get("runtime_s"))})
    for r in independent:
        groups[r["method"],"300000","archived","independent reference"].append(r)
    for r in metrics:
        groups[r["method"],"300000",r["tokens"],"independent reference"].append(r)
    summary=[]
    for (method,count,settings,reference),rows in groups.items():
        e=np.array([float(r["tre_mm"]) for r in rows])
        t=np.array([float(r["runtime_s"]) for r in rows])*1000
        finite=np.isfinite(e)
        summary.append(dict(method=method,count=count,settings=settings,reference=reference,n=len(e),
            median_ms=np.median(t),p95_ms=np.quantile(t,.95),median_tre=np.median(e[finite]) if finite.any() else np.nan,
            p95_tre=np.quantile(e[finite],.95) if finite.any() else np.nan,success=np.mean(e<=1),
            translation_mm=np.nanmedian([float(r["translation_error_mm"]) for r in rows]),
            rotation_deg=np.nanmedian([float(r["rotation_geodesic_deg"]) for r in rows])))
    save("accuracy_efficiency.csv",summary)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    shown=[r for r in summary if r["count"]=="300000" and (r["settings"] in ("64","jacobian/16000","archived"))]
    for r in shown:
        ax.scatter(r["median_ms"],r["median_tre"],label=r["method"])
    ax.set(xscale="log",xlabel="Median end-to-end time (ms)",ylabel="Median RMS TRE (mm)")
    ax.axvline(20,ls=":",color=".5")
    ax.legend(fontsize=7)
    fig.savefig(images/"accuracy_runtime.png",dpi=150)
    plt.close(fig)
    from ..exp04_accelerated_estimation.run import Case, original_initial
    from ..exp05_methodology_exploration.compact import PCI
    from motion import warp_volume_transform
    from ..exp01_motion_modeling.run import rigid
    import cupy as cp
    import torch
    torch.set_num_threads(2)
    # Held-out images use the same noisy frame and a single moving MLEM image per row.
    cases=[]
    if estimated and fisher_est and (HERE/"brainweb_teacher.npz").exists():
        for name in ("brainweb","shepp_logan"):
            case=Case(name)
            obs=next(case.observations("combined_2",[(300000,4)],0.,"test"))
            moving=case.recon.reconstruct(obs,2,1,(5,),0.)[5][0]
            gt=obs["gt"]
            guess=estimated[name,"combined_2","residual","64"]
            g=case.scanner.grid
            def align(x):
                tr=np.linalg.inv(rigid(x,case.center).matrix())
                return warp_volume_transform(moving,tr,g.spacing,g.origin)
            f=fisher_est[name,"combined_2"]
            cases.append((name,[case.image,moving,align(guess),align(f) if np.isfinite(f).all() else moving,align(gt)]))
    if cases:
        fig,axes=plt.subplots(len(cases)*3,5,figsize=(12,12),layout="constrained")
        for n,(name,volumes) in enumerate(cases):
            for i,view in enumerate(("Sagittal","Coronal","Axial")):
                m=cp.asnumpy(volumes[1].take(volumes[1].shape[i]//2,axis=i))
                shared_scale=np.quantile(m[m>0],.99) if np.any(m>0) else 1.
                for j,v in enumerate(volumes):
                    image=cp.asnumpy(v.take(v.shape[i]//2,axis=i)).T
                    vmax=shared_scale if j else (np.quantile(image[image>0],.99) if np.any(image>0) else 1.)
                    ax=axes[n*3+i,j]
                    ax.imshow(image,origin="lower",cmap="inferno",vmin=0,vmax=vmax,extent=(-160,160,-160,160))
                    ax.set(xlim=(-112,112),ylim=(-112,112))
                    if j==0:
                        ax.set_ylabel(name+" "+view)
                    if n==0 and i==0:
                        ax.set_title(("Stationary truth","Moving MLEM","Learned alignment","Fisher alignment","GT alignment")[j])
        fig.savefig(images/"image_level_alignment.png",dpi=130)
        plt.close(fig)
    elif not (images/"image_level_alignment.png").exists():
        for path in HERE.glob("*_image_preview.npz"):
            data=np.load(path)["slices"]
            fig,axes=plt.subplots(3,3,figsize=(8,8))
            for col,label in enumerate(("Reference","Moving activity","Fisher aligned")):
                for i in range(3):
                    axes[i,col].imshow(data[col,i].T,origin="lower",cmap="inferno")
                    axes[i,col].set_axis_off()
                axes[0,col].set_title(label)
            fig.savefig(images/(path.stem+".png"),dpi=140)
            plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    fieldnames=("warp_s","fp_s","bp_s","gradient_derivative_s","matrix_s","update_s")
    for count in ("30000","300000","1500000"):
        v=[r for r in physical if r["target"]==count and r["initializer"]=="jacobian" and r["proposal"]=="16000"]
        axes[0].plot(range(len(fieldnames)),[1000*np.median([float(r[k]) for r in v]) for k in fieldnames],"o-",label=count)
    axes[0].set(xticks=list(range(len(fieldnames))),xticklabels=["Warp","FP","BP","Warp derivative","Matrix","Solve"],
                ylabel="Component median (ms)")
    axes[0].tick_params(axis="x",rotation=25)
    axes[0].legend()
    for count in ("30000","300000","1500000"):
        v=[]
        for n in ("4000","16000","32000"):
            records=[r for r in physical if r["target"]==count and r["repeat"]=="4" and r["initializer"]=="jacobian" and r["proposal"]==n]
            v.append(dict(settings="jacobian/"+n,median_tre=np.nanmedian([float(r["tre_mm"]) for r in records])))
        v.sort(key=lambda r:int(r["settings"].split("/")[-1]))
        axes[1].plot([int(r["settings"].split("/")[-1]) for r in v],[r["median_tre"] for r in v],"o-",label=count)
    axes[1].set(xlabel="Fisher proposal draws",ylabel="Median RMS TRE (mm)")
    axes[1].legend()
    fig.savefig(images/"fisher_profile.png",dpi=150)
    plt.close(fig)
    if metrics:
        fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
        for method in ("direct","residual","distilled_update"):
            v=[r for r in summary if r["method"]==method]
            v.sort(key=lambda r:int(r["settings"]))
            axes[0].plot([int(r["settings"]) for r in v],[r["median_tre"] for r in v],"o-",label=method)
        axes[0].set(xlabel="LOR tokens",ylabel="Median RMS TRE (mm)")
        axes[0].legend()
        axes[1].boxplot([[r["cosine"] for r in scores if r["tokens"]==n and np.isfinite(r["cosine"])]
                         for n in ("16","64","128")],tick_labels=["16","64","128"])
        axes[1].set(xlabel="LOR tokens",ylabel="Score direction cosine")
        fig.savefig(images/"learning_objectives.png",dpi=150)
        plt.close(fig)
    text=["# Experiment 6 · Physics-guided learned motion updates","",
          "The fixed Exp. 5 Local Fisher configuration uses three updates, a 16k importance proposal and the original damping. "
          "The independent benchmark uses repeat 4 from X translation, Z rotation and two combined poses per phantom. "
          "Repeats 0 and 1 were added at 300k for the frozen configuration. Initialization and proposal ablations use repeat 4 only. Their medians are descriptive.","",
          "| Method | Counts | Config | Reference | n | Median ms | P95 ms | Median TRE | P95 TRE | ≤1 mm |",
          "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["settings"] in ("64","archived","jacobian/16000"):
            text.append(f"| {r['method']} | {r['count']} | {r['settings']} | {r['reference']} | {r['n']} | "
                        f"{r['median_ms']:.2f} | {r['p95_ms']:.2f} | {r['median_tre']:.3f} | {r['p95_tre']:.3f} | {r['success']:.1%} |")
    rows=[r for r in physical if r["target"]=="300000" and r["initializer"]=="jacobian" and r["proposal"]=="16000"]
    hit=[r for r in summary if r["count"]=="300000" and r["median_ms"]<=20 and
         r["median_tre"]<=.5 and r["success"]>=.95]
    text+=["","The three joint 300k targets were met by "+(", ".join(r["method"] for r in hit) if hit else "none of the tested configurations")+".",
           "","## Profile","",
           "Warp and FP columns include the exact objective and sampled Fisher work. Matrix time measures reduction and transfer after the derivative projections. "
           "The exact score keeps the original true-only model. The positive floor applies only to the Fisher metric.",""]
    for key in ("warp_s","fp_s","bp_s","gradient_derivative_s","matrix_s","update_s","setup_s","reference_s"):
        text.append(f"- {key} median {1000*np.median([float(r[key]) for r in rows]):.2f} ms")
    if (HERE/"fisher_component_audit.csv").exists():
        v=read("fisher_component_audit.csv")
        for label,key in (("Sampled Fisher derivative warps","sampled_warp_s"),("Sampled Fisher forward calls","sampled_fp_s"),
                          ("Exact Poisson objective and score","exact_score_s")):
            text.append(f"- {label} median {1000*np.median([float(r[key]) for r in v]):.2f} ms on the additional 300k repeats.")
    text+=["","## Cache and inference","",
           "The PET process streamed projections and cached reference/moving grouped LOR features and teacher values. "
           "The separate CUDA PyTorch process used those arrays with no PET dependencies. Training used 48 generated poses per phantom "
           "with independent validation poses. Validation and held-out learning estimates used a second independently reconstructed 9M stationary reference. Reference LOR tokens were sampled at 300k from each reconstructed activity model. "
           "OSEM, feature-only and fixed refinement were also rerun with the same independent reference and observations as the learned methods. Archived rows use the original reference.","",
           "The shared encoder takes weighted midpoint/direction/Plücker-moment tokens at 16, 64 or 128 groups. "
           "The residual head composes relative rigid transforms about the common image center. The score head was trained with Fisher whitening. "
           "Distilled updates predict one physical step. Network methods omit projections during inference. "
           "The preprocessing column charges the full shared token extraction and initialization. Neural frame time sums staged preprocessing and CUDA inference, including tensor upload and output transfer. Process IPC and cache reads are excluded. The setup column includes all three sampled operators. "
           "Image previews use one display scale for all versions of each moving frame and MLEM is used for visualization.",""]
    if scores:
        for n in ("16","64","128"):
            v=[r for r in scores if r["tokens"]==n]
            text.append(f"- {n} tokens median score cosine {np.nanmedian([r['cosine'] for r in v]):.3f}, "
                        f"relative magnitude error {np.nanmedian([r['magnitude_error'] for r in v]):.3f}.")
    if metrics:
        text+=["","## Independent-reference diagnostics",""]
        for method in ("direct","residual","distilled_update","frozen compact PCI"):
            v=[r for r in metrics if r["method"]==method and r["tokens"] in ("64","archived")]
            bad=[r["pose"] for r in v if not float(r["tre_mm"])<=1]
            text.append(f"- {method} missed 1 mm on {len(bad)}/{len(v)} frames. Failed poses were "+(", ".join(bad) if bad else "absent")+".")
        for method in ("direct","residual","distilled_update"):
            v=[r for r in exact if r["method"]==method]
            count=sum(np.isfinite(r["improvement"]) and r["improvement"]>0 for r in v)
            text.append(f"- {method} improved finite exact likelihood relative to the feature initializer on {count}/{len(v)} frames.")
        for name,data in caches.items():
            text.append(f"- {name} teacher evaluations took {float(np.sum(data['teacher_s'])):.2f} s, excluding simulation, token generation and reference setup.")
    text+=["","Learned Fisher and joint updates were deferred. The frozen compact PCI is a simplified Exp. 5 model evaluated on these observations. "
           "Exact NLL checks are evaluation-only and excluded from inference timing. Iterative learned rollout was not performed. The study covers two phantom-specific feasibility cases.","",
           "## Files",""]
    text.extend(f"- [{p.stem}]({p.name})" for p in sorted(HERE.glob("*.csv")))
    text.extend(f"- [{p.stem}](figures/{p.name})" for p in sorted(images.glob("*.png")))
    (HERE/"report.md").write_text("\n".join(text)+"\n")
    write_json(HERE/"config.json",dict(counts=[30000,300000,1500000],steps=3,proposals=[4000,16000,32000],
               tokens=[16,64,128],train_poses_per_phantom=48,validation_poses_per_phantom=12,seed=62027))
    write_json(HERE/"progress.json",dict(profile="complete",cache="complete" if (HERE/"cache_complete.json").exists() else "unverified",
               neural="complete" if predictions else "unavailable",report="complete",joint="deferred"))


if __name__=="__main__":
    main()
