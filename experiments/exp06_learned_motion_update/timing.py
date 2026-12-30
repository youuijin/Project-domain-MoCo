"""Time only the requested token path and verify it reproduces cached inputs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from ..exp03_conventional_comparison import run as conv
from ..exp04_accelerated_estimation.run import Case, original_initial
from ..exp01_motion_modeling.run import clock
from .run import representation, SEED

HERE=Path(__file__).resolve().parent


def main():
    from .analyze import read,save
    from ..exp05_methodology_exploration.compact import PCI
    import torch
    torch.set_num_threads(2)
    learned=read("learning_results.csv")
    measured=[]
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        refs,_=conv.make_reference(case.scanner,case.recon,name,case.image,case.raw,case.still,case.stored,0.,
                                   np.random.default_rng(SEED+13))
        ref=refs["R1"]
        with np.load(HERE/f"{name}_teacher.npz") as cached:
            model=PCI().eval()
            model.load_state_dict(torch.load(HERE.parent/"exp05_methodology_exploration"/"checkpoints"/f"{name}_compact_pci.pt",
                                             map_location="cpu",weights_only=True))
            for i in np.flatnonzero(cached["split"]=="test"):
                pose=str(cached["pose"][i])
                obs=next(case.observations(pose,[(300000,0 if case.poses[pose][0]=="trajectory" else 4)],0.,"test"))
                t=clock()
                original_initial(case,ref,obs)
                init_s=clock()-t
                same_observation=representation(case,obs,None)
                for n in (16,64,128):
                    t=clock()
                    single=representation(case,obs,None,(n,))[n]
                    sample_s=clock()-t
                    np.testing.assert_allclose(single,same_observation[n],rtol=2e-5,atol=2e-6)
                    cache_delta=float(np.max(np.abs(single-cached[f"moving{n}"][i])))
                    for r in learned:
                        if (r["phantom"],r["pose"],r["tokens"])!=(name,pose,str(n)):
                            continue
                        prep=sample_s+(init_s if r["method"]!="direct" else 0.)
                        measured.append({**r,"isolated_prep_s":prep,"cached_token_max_abs_difference":cache_delta,"runtime_s":prep+float(r["inference_s"])})
                pci_row=next(r for r in learned if r["phantom"]==name and r["pose"]==pose and r["method"]=="frozen compact PCI")
                with torch.no_grad():
                    x=(5*model(torch.tensor(cached["pci"][i][None]))[0]).numpy()
                pci_row.update({f"p{k}":v for k,v in enumerate(x)})
    save("learning_results.csv",learned)
    save("single_layout_timing.csv",measured)
    summary=[]
    for n in ("16","64","128"):
        for method in ("direct","residual","distilled_update"):
            v=[r for r in measured if r["tokens"]==n and r["method"]==method]
            t=np.array([float(r["runtime_s"]) for r in v])*1000
            e=np.array([float(r["tre_mm"]) for r in v])
            summary.append(dict(tokens=n,method=method,n=len(v),median_ms=np.median(t),p95_ms=np.quantile(t,.95),
                                median_tre_mm=np.median(e),success_1mm=np.mean(e<=1)))
    save("single_layout_summary.csv",summary)
    summary_all=read("accuracy_efficiency.csv")
    for q in summary:
        old=next(r for r in summary_all if r["method"]==q["method"] and r["settings"]==q["tokens"])
        summary_all.append({**old,"settings":q["tokens"]+"/single layout","median_ms":q["median_ms"],"p95_ms":q["p95_ms"]})
    save("accuracy_efficiency.csv",summary_all)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for m in ("direct","residual","distilled_update"):
        v=[r for r in summary if r["method"]==m]
        ax.plot([int(r["tokens"]) for r in v],[r["median_ms"] for r in v],"o-",label=m)
    ax.axhline(20,color=".5",ls=":")
    ax.set(xlabel="Token count",ylabel="Single-layout frame time (ms)")
    ax.legend()
    fig.savefig(HERE/"figures/single_layout_runtime.png",dpi=140)
    plt.close(fig)
    report=HERE/"report.md"
    text=report.read_text()
    lines=["## Single-layout preprocessing check","",
           "The main table conservatively charges extraction of all three layouts. This check replays the same held-out arrays "
           "with only one layout and verifies equality against extracting all layouts from that replay observation. Differences from the original training cache are recorded separately. Inference times are unchanged. "
           "The direct path omits Jacobian initialization. Interprocess handoff remains outside the measured total.","",
           "| Model | Tokens | Median ms | P95 ms | Median TRE mm | ≤1 mm |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['method']} | {r['tokens']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
                     f"{r['median_tre_mm']:.3f} | {r['success_1mm']:.1%} |")
    lines+=["","- [Single-layout measurements](single_layout_timing.csv)",
            "- [Single-layout latency figure](figures/single_layout_runtime.png)","",""]
    report.write_text(text.replace("## Files", "\n".join(lines)+"## Files"))
    import json
    from simulation_environment.common import write_json
    progress=json.loads((HERE/"progress.json").read_text())
    progress["single_layout"]="complete"
    write_json(HERE/"progress.json",progress)


if __name__=="__main__":
    main()
