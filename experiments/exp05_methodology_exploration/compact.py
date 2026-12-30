"""CPU compact learning with CUDA simulation and projection teachers."""
import csv
import time
import numpy as np
import cupy as cp
import torch
from torch import nn

from motion import transform_endpoints
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid, sample
from .run import Case, SEED, metric, identities

torch.set_num_threads(2)


def tokens(case,idx,y):
    a,b=case.scanner.endpoints(idx)
    mid=(a+b)/200
    d=b-a
    d/=cp.linalg.norm(d,axis=1)[:,None]
    sign=cp.where((d[:,0]<0)|((d[:,0]==0)&(d[:,1]<0)),-1,1)
    d*=sign[:,None]
    view=cp.asarray(idx)//(case.scanner.nr*case.scanner.np)
    region=(view*4//case.scanner.nv)*4+cp.clip(((mid[:,2]+1.3)/.65).astype(cp.int32),0,3)
    basis=cp.column_stack((mid,mid**2,mid[:,0]*mid[:,1],mid[:,0]*mid[:,2],mid[:,1]*mid[:,2],d,
                           cp.cross(mid,d)))
    masks=(cp.arange(16)[:,None]==region)*y.astype(cp.float32)
    mass=masks.sum(axis=1)
    return cp.asnumpy(cp.column_stack((mass/mass.sum(),(masks@basis)/cp.maximum(mass[:,None],1))))


class SetModel(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,6))
    def forward(self,x):
        weight=x[...,0:1].clamp(min=1e-5)
        h=self.encoder(x)
        return self.head(torch.cat(((h*weight).sum(1),h.amax(1)),dim=1))


class PCI(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Conv3d(1,4,5,stride=2,padding=2),nn.SiLU(),
                                  nn.Conv3d(4,8,3,stride=2,padding=1),nn.SiLU(),
                                  nn.AvgPool3d(2),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(1024,48),nn.SiLU(),nn.Linear(48,6))
    def forward(self,x):
        return self.head(torch.cat((self.encode(x[:,:1]),self.encode(x[:,1:])),dim=1))


def crop(x):
    from cupyx.scipy.ndimage import zoom
    v=zoom(x,tuple(32/n for n in x.shape),order=1)
    return cp.asnumpy(v/cp.maximum(v.max(),1e-9))


def train(model,X,Y,V,Z,seconds=75):
    start=time.perf_counter()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=np.inf
    best_state=None
    stale=0
    for epoch in range(180):
        model.train()
        for ids in torch.randperm(len(X)).split(16):
            loss=nn.functional.mse_loss(model(X[ids]),Y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val=float(nn.functional.mse_loss(model(V),Z))
        if val<best-1e-5:
            best=val
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            stale=0
        else:
            stale+=1
        if stale>=14 or time.perf_counter()-start>=seconds:
            break
    model.load_state_dict(best_state)
    return time.perf_counter()-start,epoch+1,best


def dataset(case,rng):
    refs,_=case.refs(0.)
    r=refs["R1"]
    scanner=case.scanner
    _,cdf,_=scanner.full(r["image"],distribution=True)
    idx,y=sample(scanner,cdf,9_000_000,rng)
    t=clock()
    reference=tokens(case,idx,y)
    ref_tokens_s=clock()-t
    t=clock()
    reference_pci=crop(case.recon.backproject(dict(idx=idx,y=y),0.)[0])
    ref_pci_s=clock()-t
    output=[]
    def collect(obs):
        t=clock()
        feature=tokens(case,obs["idx"],obs["y"])
        feature[:,1:]-=reference[:,1:]
        feat_s=clock()-t
        t=clock()
        moving,*_=case.recon.backproject(obs,0.)
        pci=np.stack((reference_pci,crop(moving)))
        pci_s=clock()-t
        output.append((dict(**identities(obs),gt=obs["gt"]),feature,pci,feat_s,pci_s))
    for i in range(44):
        gt=rng.uniform(-1,1,6)*np.array([5.,5.,5.,5.,5.,5.])
        raw,dist,_=scanner.full(scanner.warp(case.image,rigid(gt,case.center)),distribution=True)
        for repeat in range(2):
            seed=int(rng.integers(0,2**32))
            idx,y=sample(scanner,dist,300000*raw[0]/case.base,np.random.default_rng(seed))
            collect(dict(idx=idx,y=y,phantom=case.case,pose=f"generated_{i}",family="combined",gt=gt,
                         split="train" if i<34 else "validation",reference="R1",repeat=repeat,seed=seed,
                         bg=0.,target=300000,observed=int(y.sum())))
    for name in ("stationary","tz_plus5","rx_plus5","combined_1","combined_2","combined_3","sudden","gradual","complex"):
        design=[(300000,0)] if case.poses[name][0]=="trajectory" else [(300000,2),(300000,3)]
        for obs in case.observations(name,design,0.,"test"):
            collect(obs)
    return output,ref_tokens_s,ref_pci_s


def network(out):
    torch.manual_seed(SEED)
    (out/"checkpoints").mkdir(exist_ok=True)
    data={}
    for case_name in ("brainweb","shepp_logan"):
        case=Case(case_name)
        items,rt,rp=dataset(case,np.random.default_rng(SEED+(case_name=="brainweb")))
        data[case_name]=(items,case.points,rt,rp)
        del case
        cp.get_default_memory_pool().free_all_blocks()
    for pci in (False,True):
        for name,(items,points,rt,rp) in data.items():
            for method in (("compact_pci",) if pci else ("statistics_mlp","midpoint_set","direction_plucker_set")):
                def encode(item):
                    _,feat,volume,*_=item
                    if pci:
                        return volume
                    if method=="statistics_mlp":
                        return feat[:,:10].ravel()
                    return feat[:,:10] if method=="midpoint_set" else feat
                def split(label):
                    selected=[item for item in items if item[0]["split"]==label]
                    return (torch.from_numpy(np.stack([encode(item) for item in selected])).float(),
                            torch.from_numpy(np.stack([item[0]["gt"] for item in selected])).float()/5)
                model=(PCI() if pci else (nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,6))
                       if method=="statistics_mlp" else SetModel(10 if method=="midpoint_set" else 16)))
                training,epochs,validation=train(model,*split("train"),*split("validation"))
                torch.save(model.state_dict(),out/"checkpoints"/f"{name}_{method}.pt")
                model.eval()
                result=[]
                for item in items:
                    obs,_,_,fs,ps=item
                    if obs["split"]!="test":
                        continue
                    t=time.perf_counter()
                    with torch.no_grad():
                        pred=5*model(torch.from_numpy(encode(item))[None].float())[0].numpy()
                    infer=time.perf_counter()-t
                    prep=ps if pci else fs
                    result.append(dict(**{k:v for k,v in obs.items() if k!="gt"},method=method,
                                       runtime_s=prep+infer,preprocess_s=prep,inference_s=infer,training_s=training,
                                       reference_encode_s=rp if pci else rt,parameters=sum(p.numel() for p in model.parameters()),
                                       epochs=epochs,val_mse=validation,**metric(pred,obs["gt"],points)))
                append_rows(out/("pci_baseline_results.csv" if pci else "feature_network_results.csv"),result)
                print(name,method,"complete",flush=True)


def field(out):
    torch.manual_seed(SEED)
    (out/"checkpoints").mkdir(exist_ok=True)
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        scanner=case.scanner
        _,cdf,_=scanner.full(ref["image"],distribution=True)
        rng=np.random.default_rng(SEED)
        idx,_=sample(scanner,cdf,105000,rng,75000)
        rng.shuffle(idx)
        train_idx,test=idx[:-20000],idx[-20000:]
        def encode(e):
            a,b=e
            d=b-a
            d/=cp.linalg.norm(d,axis=1)[:,None]
            # Sign-invariant products retain the orientation of a non-TOF line.
            return cp.asnumpy(cp.column_stack(((a+b)/200,d*d,d[:,0]*d[:,1],d[:,0]*d[:,2],d[:,1]*d[:,2])))
        def pack(indices):
            e=scanner.endpoints(indices)
            values=cp.asnumpy(scanner.op(e)(ref["image"]))
            return torch.from_numpy(encode(e)),torch.from_numpy(values)[:,None]
        x,y=pack(train_idx)
        v,z=pack(test[:4000])
        scale=max(float(y.quantile(.95)),1e-6)
        net=nn.Sequential(nn.Linear(9,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1),nn.Softplus())
        seconds,epochs,val=train(net,x,y/scale,v,z/scale,110)
        checkpoint=out/"checkpoints"/f"{name}_field.pt"
        torch.save(net.state_dict(),checkpoint)
        size=checkpoint.stat().st_size
        records=[]
        e=scanner.endpoints(test[4000:])
        direction=np.array([1.,.2,-.3,.5,.7,-.4])
        def score(end):
            t=clock()
            values=cp.asnumpy(scanner.op(end)(ref["image"]))
            teacher=clock()-t
            t=clock()
            with torch.no_grad():
                est=net(torch.from_numpy(encode(end)))[:,0].numpy()*scale
            return values,est,teacher,clock()-t
        native=score(e)
        off=tuple(transform_endpoints(p,np.linalg.inv(rigid(direction*4,case.center).matrix())) for p in e)
        transformed=score(off)
        d1=score(tuple(transform_endpoints(p,np.linalg.inv(rigid(direction*.1,case.center).matrix())) for p in off))
        d2=score(tuple(transform_endpoints(p,np.linalg.inv(rigid(-direction*.1,case.center).matrix())) for p in off))
        dt=(d1[0]-d2[0])/.2
        dp=(d1[1]-d2[1])/.2
        for label,(value,pred,teacher,query) in (("native",native),("off_grid",transformed)):
            records.append(dict(phantom=name,condition=label,lors=len(value),relative_l2=np.linalg.norm(value-pred)/np.linalg.norm(value),
                                weighted_l2=np.sqrt(np.sum(value*(value-pred)**2)/np.sum(value**3)),
                                derivative_error=np.linalg.norm(dt-dp)/np.linalg.norm(dt) if label=="off_grid" else "",
                                teacher_s=teacher,field_s=query,fit_s=seconds,epochs=epochs,val_mse=val,
                                parameters=sum(p.numel() for p in net.parameters()),model_bytes=size,break_even_frames=""))
        benchmark,_=sample(scanner,cdf,330000,rng,120000)
        benchmark=np.setdiff1d(benchmark,train_idx)
        rng.shuffle(benchmark)
        assert len(benchmark)>=300000
        for n in (30000,300000):
            arr=benchmark[:n]
            value,pred,teacher,query=score(scanner.endpoints(arr))
            records.append(dict(phantom=name,condition="query_benchmark",lors=n,relative_l2=np.linalg.norm(value-pred)/np.linalg.norm(value),
                                weighted_l2=np.sqrt(np.sum(value*(value-pred)**2)/np.sum(value**3)),derivative_error="",
                                teacher_s=teacher,field_s=query,fit_s=seconds,epochs=epochs,val_mse=val,
                                parameters=sum(p.numel() for p in net.parameters()),model_bytes=size,
                                break_even_frames=seconds/(teacher-query) if query<teacher else ""))
        append_rows(out/"projection_field_results.csv",records)
        del case,scanner,ref
        cp.get_default_memory_pool().free_all_blocks()


def report(out):
    import json
    import csv
    from collections import defaultdict
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from simulation_environment.common import write_json
    from ..exp04_accelerated_estimation.analyze import write

    def load(path):
        if not path.exists():
            return []
        with path.open() as f:
            return list(csv.DictReader(f))

    physical=load(out/"physical_optimizer_results.csv")
    network_rows=load(out/"feature_network_results.csv")
    pci=load(out/"pci_baseline_results.csv")
    fields=load(out/"projection_field_results.csv")
    count_replay=load(out/"count_robustness.csv")
    exp4=load(out.parent/"exp04_accelerated_estimation"/"selective_refinement.csv")
    status=json.loads((out/"progress.json").read_text())
    # Restrict the scored comparison to shared Exp. 3 replay keys.
    def k(r):
        return r["phantom"],r["pose"],r["repeat"],r["seed"]
    pure=[r for r in physical if r["bg"]=="0.0"]
    shared={k(r) for r in pure}&{k(r) for r in network_rows}&{k(r) for r in pci}
    from ..exp03_conventional_comparison import run as exp3
    archived=load(exp3.HERE/"results"/"motion_estimation.csv")
    settings=json.loads((exp3.HERE/"config.json").read_text())["primary_settings"]
    choose={"B1_MLEM":f"i{settings['mlem_iterations']}","B2_OSEM":f"s{settings['subsets']}_i{settings['osem_iterations']}",
            "B5_Feature":"regularized_ls","B7_Sparse":"identity"}
    groups=defaultdict(list)
    seen=set()
    for r in pure+network_rows+pci:
        trial=k(r),r["method"],r.get("initialization"),r.get("updates")
        if trial in seen:
            continue
        seen.add(trial)
        if k(r) in shared:
            label=r["method"]
            if "updates" in r:
                label+=f"/{r['initialization']}/{r['updates']}"
            groups[label].append(r)
    for r in archived:
        if r["reference"]=="R1" and r["background_fraction"]=="0.0" and k(r) in shared and choose.get(r["method"])==r["configuration"]:
            groups["Exp3 "+r["method"]].append({**r,"runtime_s":r["end_to_end_s"]})
    for r in exp4:
        if r["reference"]=="R1" and r["bg"]=="0.0" and k(r) in shared:
            groups["Exp4 "+r["method"]].append(r)
    if not groups:
        for r in pure+network_rows+pci:
            label=r["method"]
            if "updates" in r:
                label+=f"/{r['initialization']}/{r['updates']}"
            groups[label].append(r)
    def stats(label,v):
        tre=np.array([float(r["tre_mm"]) for r in v])
        finite=np.isfinite(tre)
        t=np.array([float(r["runtime_s"])*1000 for r in v])
        return dict(method=label,observations=len(v),median_ms=float(np.median(t)),p95_ms=float(np.quantile(t,.95)),
                    median_tre_mm=float(np.median(tre[finite])) if finite.any() else np.nan,
                    p95_tre_mm=float(np.quantile(tre[finite],.95)) if finite.any() else np.nan,
                    success_1mm=float(np.mean(tre<=1)),failure_rate=float(1-finite.mean()))
    summary=[stats(label,v) for label,v in groups.items()]
    write(out/"accuracy_efficiency.csv",summary)
    figures=out/"figures"
    figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figures/f"{name}.png",dpi=150)
        plt.close(fig)
    labels={"feature":"Feature","direction_plucker_set":"Direction + Plücker","midpoint_set":"Midpoint",
            "statistics_mlp":"Statistical MLP","compact_pci":"Paired PCI CNN"}
    neural=[r for r in summary if r["method"] in labels]
    fig,ax=plt.subplots(figsize=(7,4))
    visible=[]
    for r in summary:
        if np.isfinite(r["median_tre_mm"]):
            m=r["method"]
            label=labels.get(m,m)
            if m in labels or m in ("Exp3 B2_OSEM","Exp3 B7_Sparse","Exp4 fixed_refinement") or m.endswith("/5") and "/jacobian/" in m:
                ax.scatter(r["median_ms"],r["median_tre_mm"],label=label)
                visible.append(r)
    front=[]
    for r in sorted(visible,key=lambda item:(item["median_ms"],item["median_tre_mm"])):
        if not front or r["median_tre_mm"]<front[-1]["median_tre_mm"]:
            front.append(r)
    ax.plot([r["median_ms"] for r in front],[r["median_tre_mm"] for r in front],":",color=".55")
    ax.set(xscale="log",xlabel="Median time (ms)",ylabel="Median TRE (mm)")
    ax.legend(fontsize=6,ncol=2)
    save(fig,"01_accuracy_runtime")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    ax=axes[0]
    for method in ("gradient_descent","fixed_fisher","damped_fisher","local_fisher","lbfgs"):
        q=[]
        for n in (1,2,3,5):
            v=[r for r in pure if r["method"]==method and r["updates"]==str(n) and r["initialization"]=="jacobian"]
            q.append(stats(method,v)["median_tre_mm"] if v else np.nan)
        ax.plot((1,2,3,5),q,"o-",label=method)
    ax.set(xlabel="Updates",ylabel="Median finite TRE (mm)")
    ax.legend()
    for method in ("gradient_descent","fixed_fisher","damped_fisher","local_fisher","lbfgs"):
        v=[r for r in pure if r["method"]==method and r["updates"]=="5"]
        axes[1].scatter([float(r["initial_tre_mm"]) for r in v],[float(r["tre_mm"]) for r in v],label=method,s=14)
    axes[1].set(xlabel="Initial TRE (mm)",ylabel="TRE after 5 updates (mm)")
    axes[1].axhline(1,color=".5",ls=":")
    save(fig,"02_few_step")
    for tag,collection in (("03_lor_ablation",[r for r in neural if r["method"]!="compact_pci"]),
                           ("04_lor_pci",neural)):
        if collection:
            fig,ax=plt.subplots(figsize=(7,4))
            ax.bar([labels[r["method"]] for r in collection],[r["median_tre_mm"] for r in collection])
            ax.set(ylabel="Median TRE (mm)")
            save(fig,tag)
    if fields:
        available=[r for r in fields if r["condition"]!="query_benchmark"]
        fig,ax=plt.subplots(figsize=(7,4))
        ax.bar([r["phantom"]+"\n"+r["condition"] for r in available],[float(r["relative_l2"]) for r in available])
        ax.set(ylabel="Relative projection L2 error")
        save(fig,"05_projection_error")
    if neural:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for i,f in enumerate(("rotation","independent_combined")):
            selection=[r for r in (network_rows+pci) if r["family"]==f]
            names=list(dict.fromkeys(r["method"] for r in selection))
            axes[i].bar(range(len(names)),[np.median([float(r["tre_mm"]) for r in selection if r["method"]==m]) for m in names])
            axes[i].set(title=f.replace("_"," "),xticks=range(len(names)),xticklabels=[labels[m] for m in names],ylabel="Median TRE (mm)")
            axes[i].tick_params(axis="x",rotation=25)
        save(fig,"06_rotation_combined")
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        names=[r["method"] for r in neural]
        for ax,field,title in zip(axes[:2],("training_s","reference_encode_s"),("Training (s)","Reference encoding (s)"),strict=True):
            ax.bar(range(len(names)),[np.median([float(r[field]) for r in network_rows+pci if r["method"]==m]) for m in names])
            ax.set(xticks=range(len(names)),xticklabels=[labels[m] for m in names],ylabel=title)
            ax.tick_params(axis="x",rotation=27)
        prep=[1000*np.median([float(r["preprocess_s"]) for r in network_rows+pci if r["method"]==m]) for m in names]
        infer=[1000*np.median([float(r["inference_s"]) for r in network_rows+pci if r["method"]==m]) for m in names]
        axes[2].bar(range(len(names)),prep,label="Preprocessing")
        axes[2].bar(range(len(names)),infer,bottom=prep,label="CPU inference")
        axes[2].set(xticks=range(len(names)),xticklabels=[labels[m] for m in names],ylabel="Frame time (ms)")
        axes[2].tick_params(axis="x",rotation=27)
        axes[2].legend(fontsize=8)
        save(fig,"08_training_inference")
    count_stats=[]
    if count_replay:
        center=[r for r in pure if r["method"]=="local_fisher" and r["updates"]=="3"]
        for target in (30000,300000,1500000):
            items=[r for r in center+count_replay if int(r["target"])==target]
            if items:
                count_stats.append((target,stats("local_fisher",items)))
        fig,axes=plt.subplots(1,3,figsize=(10,3.6))
        for ax,key,label in zip(axes,("median_tre_mm","success_1mm","median_ms"),
                                ("Median TRE (mm)","TRE ≤ 1 mm fraction","Median time (ms)"),strict=True):
            ax.plot([n for n,_ in count_stats],[q[key] for _,q in count_stats],"o-")
            ax.set(xscale="log",xlabel="Moving expected counts",ylabel=label)
        save(fig,"07_count_robustness")
    write_json(out/"config.json",dict(seed=SEED,counts=[n for n,_ in count_stats] or [300000],train_poses=34,validation_poses=10,
               cpu_torch=torch.__version__,torch_cuda=torch.cuda.is_available(),
               projector_gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),scope="two phantom-specific compact pilot",
               shared_replay_count=len(shared)))
    lines=["# Experiment 5 · Methodology exploration","",
           f"The 300k comparison uses {len(shared)} replay frames shared by the physical and learned routes. "
           "The simulator and arbitrary-LOR projector used CUDA. Compact networks and field fitting used the installed CPU PyTorch. The alternate preinstalled CUDA PyTorch environment lacked CuPy. "
           "Training used 34 generated poses per phantom, validation used 10 separate generated poses, and archived test trajectories were held out. "
           "Only BrainWeb 04 and Modified Shepp–Logan were available in the common environment. This is phantom-specific feasibility.","",
           "| Method | Frames | Median ms | Median TRE mm | ≤1 mm |",
           "|---|---:|---:|---:|---:|"]
    items=[r for r in summary if "/" not in r["method"] or r["method"].endswith("/5") and "/jacobian/" in r["method"]]
    for r in items:
        lines.append(f"| {r['method']} | {r['observations']} | {r['median_ms']:.2f} | {r['median_tre_mm']:.3f} | {r['success_1mm']:.1%} |")
    passing=[r for r in summary if r["median_ms"]<=60 and r["median_tre_mm"]<=.5 and r["success_1mm"]>=.95]
    lines+=[""]
    for r in passing:
        lines.append(f"{r['method']} met the three 300k targets on its {r['observations']}-frame subset at "
                     f"{r['median_ms']:.2f} ms, {r['median_tre_mm']:.3f} mm and {r['success_1mm']:.1%} success. "
                     "The update budget was selected from this same exploratory subset.")
    if not passing:
        lines.append("No configuration met all three 300k targets.")
    lines+=["",
            "Stage status",""]
    lines.extend(f"- {stage}: {status.get(stage,'no completion record')}" for stage in ("physical","network","field","local_fisher","robustness"))
    lines+=["",
            "The physical pilot used sampled importance-weighted Jᵀ diag(1/λ) J from the independent reconstructed reference. "
            "The fixed Fisher update uses the same reference matrix throughout. Its half-step variant shares that matrix. The current-pose Fisher diagnostic recomputes the sampled matrix, with a 0.2% positive floor only in the metric. "
            "The score estimator projects six cached derivative images at observed LORs. Zero-support failures in the pure model "
            "are included in success rates. The range of starting errors is shown in the few-step figure. "
            "This is an empirical test across representative poses rather than a capture-range claim.","",
            "The network ablation shares poses and observations with the paired PCI CNN. Set pooling operates on 16 grouped weighted "
            "LOR tokens with count, midpoint moments and optional canonical direction and moment coordinates. Midpoints describe geometry. "
            "The PCI-like baseline uses a 32³ sensitivity-normalized backprojection and a shared encoder. The two encoders use a shared simulated 9M reference sample from the reconstructed activity. Training, preparation and "
            "inference costs are available separately in the CSVs.","",
            "DL-HMC++ uses paired PET cloud images and attention. Its paper includes scanners with distinct TOF characteristics. We did not verify Vision 600 non-TOF input compatibility with the released preprocessing. "
            "The public repository exposes notebooks and weights. Its README states MIT, but the linked license file could not be verified. "
            "The scanner-specific preprocessing and clinical supervision were outside the scope of this compact comparison. "
            "[Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13097669/) · [Public repository](https://github.com/maxxxxxxcai/DL-HMC-TMI)","",
            "The field pilot uses nonnegative predictions from symmetric physical LOR features. Rotated and translated held-out "
            "LORs were evaluated with the exact arbitrary-LOR projector. The benchmark compares CPU field queries and a GPU teacher and has no motion-dependent mass model, limiting "
            "the field conclusions to projection prediction and derivative agreement.","",
            "| Phantom | Off-grid relative L2 | Directional derivative relative L2 | CPU field / GPU teacher at 300k queries |",
            "|---|---:|---:|---:|"]
    for r in fields:
        if r["condition"]=="off_grid":
            q=next(s for s in fields if s["phantom"]==r["phantom"] and s["condition"]=="query_benchmark" and s["lors"]=="300000")
            lines.append(f"| {r['phantom']} | {float(r['relative_l2']):.3f} | {float(r['derivative_error']):.3f} | {float(q['field_s'])/float(q['teacher_s']):.2f}× |")
    lines+=["","## Controlled numerical background","",
            "| Method | Median ms | Median TRE mm | ≤1 mm |","|---|---:|---:|---:|"]
    for method in ("gradient_descent","fixed_fisher","damped_fisher","local_fisher","lbfgs"):
        v=[r for r in physical if r["bg"]=="0.002" and r["method"]==method and r["initialization"]=="jacobian" and r["updates"]=="5"]
        if v:
            q=stats(method,v)
            lines.append(f"| {method} | {q['median_ms']:.2f} | {q['median_tre_mm']:.3f} | {q['success_1mm']:.1%} |")
    local_keys={k(r) for r in pure if r["method"]=="local_fisher" and r["updates"]=="5"}
    if local_keys:
        lines+=["","The 5-update current-pose Fisher diagnostic used a shared subset of "
                 f"{len(local_keys)} 300k frames and the same feature-Jacobian initial poses.","",
                 "| Method | Median ms | Median TRE mm | ≤1 mm |","|---|---:|---:|---:|"]
        for method in ("fixed_fisher","local_fisher","lbfgs"):
            v=[r for r in pure if k(r) in local_keys and r["initialization"]=="jacobian" and
               r["method"]==method and r["updates"]=="5"]
            if v:
                q=stats(method,v)
                lines.append(f"| {method} | {q['median_ms']:.2f} | {q['median_tre_mm']:.3f} | {q['success_1mm']:.1%} |")
        local_three=[r for r in pure if r["method"]=="local_fisher" and r["updates"]=="3"]
        comparison_keys={k(r) for r in local_three}
        baseline=[{**r,"runtime_s":r["end_to_end_s"]} for r in archived if r["method"]=="B2_OSEM"
                  and r["configuration"]==choose["B2_OSEM"] and r["reference"]=="R1"
                  and r["background_fraction"]=="0.0" and k(r) in comparison_keys]
        old_refine=[r for r in exp4 if r["method"]=="fixed_refinement" and r["reference"]=="R1"
                    and r["bg"]=="0.0" and k(r) in comparison_keys]
        lines+=["","## Three-update comparison on the same 12 replay frames","",
                "| Method | Median ms | P95 ms | Median TRE mm | ≤1 mm |",
                "|---|---:|---:|---:|---:|"]
        for method,v in (("Local Fisher",local_three),("Exp. 3 OSEM + registration",baseline),
                         ("Exp. 4 fixed refinement",old_refine)):
            if v:
                q=stats(method,v)
                lines.append(f"| {method} | {q['median_ms']:.2f} | {q['p95_ms']:.2f} | {q['median_tre_mm']:.3f} | {q['success_1mm']:.1%} |")
    lines+=["","The 0.2% background provides positive support and regularizes the Fisher denominator. The true-only and background "
            "rows use different Poisson draws and subsets. The stronger numerical-background results therefore do not establish the "
            "performance of a support floor in true-only data.",""]
    if fields and not any(r.get("break_even_frames") for r in fields):
        lines+=["","The measured CPU field did not break even against the GPU exact projector. The off-grid derivative error "
                "also limits its use for optimizer updates independent of that backend comparison."]
    if neural:
        best=min(neural,key=lambda r:r["median_tre_mm"])
        lines+=["","## Interpretation","",
                f"The best compact learned median came from {labels[best['method']]} "
                f"({best['median_tre_mm']:.3f} mm, {best['median_ms']:.2f} ms). The comparison tests these specific "
                "low-capacity representations, so it cannot establish that LOR inputs generally outperform PCI."]
    lines+=["","The priority for another pilot is to keep exact Poisson updates and train or calibrate an initializer "
            "that improves rotation and combined-motion errors on independent references. A field should pass a "
            "pose-derivative test as well as a projection-value test before introducing its likelihood. Attenuation, "
            "scatter and randoms can enter the explicit forward model without changing this validation protocol. "
            "A CT reference also needs independent alignment validation.",""]
    lines+=["","The bounded pilot omitted learned residual motion, cross-attention, cross-phantom transfer, subsampling and reference "
            "mismatch ablations, and empirical GPU neural latency and peak memory. The field used a single compact MLP. "
            "Separate true-only and numerical background likelihoods leave a place for future attenuation and contamination terms. "
            "Calibrating failure detection and motion derivatives on independent references is a concrete next test. "
            "The pilot does not establish clinical performance or research novelty.","",
            ]
    if count_stats:
        lines+=["","## Count robustness","",
                "Only the 3-update current-pose Fisher candidate was extended. The replay uses the same held poses "
                "at new archived count levels without changing the update rule.","",
                "| Moving counts | Observations | Median ms | Median TRE mm | ≤1 mm |",
                "|---:|---:|---:|---:|---:|"]
        for n,q in count_stats:
            lines.append(f"| {n:,} | {q['observations']} | {q['median_ms']:.2f} | {q['median_tre_mm']:.3f} | {q['success_1mm']:.1%} |")
    else:
        lines+=["","Count robustness was not evaluated beyond 300k in this pilot. Figure 07 is unavailable."]
    lines+=["",
            "Run from the project root in the existing PET environment with a free CUDA device.", "",
            "```bash","for stage in physical network field local_fisher robustness report; do",
            "  timeout 1200 python -m experiments.exp05_methodology_exploration.run \"$stage\"",
            "done","```",""]
    lines.extend(f"- [{f.stem}]({f.name})" for f in sorted(out.glob("*.csv")))
    lines.extend(f"- [{f.stem}](figures/{f.name})" for f in sorted(figures.glob("*.png")))
    (out/"report.md").write_text("\n".join(lines)+"\n")
