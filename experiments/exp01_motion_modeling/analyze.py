"""Summarize projection-model errors, likelihood landscapes, and rigid estimates."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from configuration import snapshot
from simulation_environment.common import read_json, write_csv, write_json
from .run import CASES, COUNTS, ENV, FEAT, FEATURE_SCALE, HERE, PARAM, PILOT, SEED, SOURCE, TRAJECTORIES


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(row,key):
    return float(row[key])


def merge(shards,name):
    return [r for shard in shards.values() for r in read(shard/name)]


def estimator(fit, count, reference):
    j=np.asarray(fit["jacobian"])/FEATURE_SCALE[:,None]
    covariance=np.array(fit["h0_scaled_covariance"][str(count or COUNTS[-1])][reference])
    ridge=.05*np.diag(np.diag(covariance))
    eigen,v=np.linalg.eigh(.95*covariance+ridge)
    whitening=(v/np.sqrt(np.maximum(eigen,1e-12)))@v.T
    design=whitening@j
    u,s,vt=np.linalg.svd(design,full_matrices=False)
    regularization=.05*s[0]
    return {"cod":np.pad(np.diag(1/np.diag(j[:3,:3])),((0,3),(0,6))),
            "pseudoinverse":np.linalg.pinv(j),
            "weighted_ls":np.linalg.pinv(design)@whitening,
            "regularized_ls":((vt.T*(s/(s*s+regularization**2)))@u.T)@whitening}


def errors(truth,fit,points):
    rotation0,rotation1=Rotation.from_euler("xyz",truth[3:],degrees=True),Rotation.from_euler("xyz",fit[3:],degrees=True)
    delta=fit-truth
    return {"translation_error_mm":np.linalg.norm(delta[:3]),
            "rotation_geodesic_deg":(rotation0.inv()*rotation1).magnitude()*180/np.pi,
            "tre_mm":np.sqrt(np.mean(np.sum((rotation0.apply(points)-rotation1.apply(points)-delta[:3])**2,axis=1))),
            **{f"error_{q}":d for q,d in zip(PARAM,delta,strict=True)}}


def estimates(shards,rows):
    calibration={case:read_json(path/"calibration.json") for case,path in shards.items()}
    h0={}
    for case in CASES:
        row=next(r for r in rows if r["phantom"]==case and r["kind"]=="temporal_instant" and r["time_s"]=="0.0"
                 and int(r["target"])==0)
        h0[case]=np.array([float(row[f"a_{f}"]) for f in FEAT])
    points={case:np.load(path/"tre_points.npy") for case,path in shards.items()}
    matrices={(fit,count,r):estimator(calibration[fit],count,r)
              for fit in CASES for count in (0,*COUNTS) for r in ("noise_free","independent_noisy")}
    results=[]
    for r in rows:
        case=r["phantom"]
        count=int(r["target"])
        a=np.array([float(r[f"a_{f}"]) for f in FEAT])
        b=np.array([float(r[f"b_{f}"]) for f in FEAT])
        truth=np.array([float(r[f"gt_{p}"]) for p in PARAM])
        models=(case,"shepp_logan") if case=="brainweb" else (case,)
        modes=("noise_free",) if count==0 else ("noise_free","independent_noisy")
        for fit in models:
            for mode in modes:
                delta=(b-(h0[case] if mode=="noise_free" else a))/FEATURE_SCALE
                for method,w in matrices[fit,count,mode].items():
                    started=perf_counter()
                    result=w@delta
                    duration=perf_counter()-started
                    jac=np.asarray(calibration[fit]["jacobian"])/FEATURE_SCALE[:,None]
                    results.append({**{k:r[k] for k in ("phantom","kind","pose","time_s","target","seed","source",
                                                       "frame_start_s","frame_end_s","intraframe_rms_tre_mm",
                                                       "intraframe_max_tre_mm","midpoint_gt","projection_runtime_s")},
                                    "calibration_phantom":fit,"reference":mode,"method":method,
                                    **{f"gt_{k}":x for k,x in zip(PARAM,truth,strict=True)},
                                    **{f"est_{k}":x for k,x in zip(PARAM,result,strict=True)},
                                    **errors(truth,result,points[case]),
                                    "scaled_feature_residual":np.linalg.norm(delta-jac@result),
                                    "estimate_runtime_s":duration,"refinement_status":"","initializer_tre_mm":""})
    return results


def refine(shards,rows,output):
    import cupy as cp
    from .run import Scanner, clock, f9, nll, rigid
    scanner=Scanner()
    center=snapshot()["phantom"]["rotation_center_mm"]
    additional=[]
    rng=np.random.default_rng(SEED+71)
    for case,path in shards.items():
        image=cp.asarray(nib.load(ENV/"phantoms"/case/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
        points=np.load(path/"tre_points.npy")
        stationary=scanner.mass(image)
        weights=read_json(path/"calibration.json")
        cached=np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
        raw,_,_=scanner.full(cached=cached)
        reference_feature=f9(raw)
        for archive in sorted(path.glob("events_*.npz")):
            scenario,count=archive.stem.removeprefix("events_").rsplit("_",1)
            target=int(count)
            data=np.load(archive)
            seed=int(data["seed"])
            row=next(r for r in rows if (r["phantom"],r["kind"],r["pose"],r["target"],int(r["seed"]),
                                         r["calibration_phantom"],r["method"],r["reference"])
                     ==(case,"temporal_integrated",scenario,count,seed,case,"regularized_ls","noise_free"))
            gt=np.array([row[f"gt_{k}"] for k in PARAM])
            gain=target/stationary
            for fraction in (0.,.002):
                if fraction:
                    n=rng.poisson(target*fraction)
                    vr=rng.integers(len(scanner.v),size=n)
                    axial=rng.integers(scanner.np,size=n)
                    bg_indices=((scanner.v[vr]*scanner.nr+scanner.r[vr])*scanner.np+axial).astype(np.int32)
                    idx,inverse=np.unique(np.concatenate([data["idx"],bg_indices]),return_inverse=True)
                    y=cp.asarray(np.bincount(inverse,weights=np.r_[data["y"],np.ones(n)]))
                    # Use the background-augmented observations for the starting feature as well.
                    delta=(scanner.feature_sample(idx,y)-reference_feature)/FEATURE_SCALE
                    x=estimator(weights,target,"noise_free")["regularized_ls"]@delta
                else:
                    idx,y=data["idx"],cp.asarray(data["y"])
                    x=np.array([row[f"est_{k}"] for k in PARAM])
                op=scanner.op(scanner.endpoints(idx))
                bg=target*fraction/scanner.nvalid
                trials=[x,np.zeros(6),*[x+d for d in np.eye(6)],*[x-d for d in np.eye(6)]]
                scores=[]
                t=clock()
                for trial in trials:
                    moved=scanner.warp(image,rigid(trial,center))
                    scores.append(nll(scanner.mass(moved)*gain+bg*scanner.nvalid,op(moved)*gain+bg,y)[0])
                elapsed=clock()-t
                finite=np.isfinite(scores)
                if finite.any():
                    best=trials[np.argmin(scores)]
                    status="finite optimum within local candidates"
                else:
                    best=x
                    status="all candidates infinite; no update"
                method="exact_sparse_local_background" if fraction else "exact_sparse_local"
                updated={**row,"method":method,"estimate_runtime_s":elapsed,
                         "scaled_feature_residual":"","refinement_status":status,
                         "initializer_tre_mm":errors(gt,x,points)["tre_mm"],
                         **{f"est_{k}":j for k,j in zip(PARAM,best,strict=True)},**errors(gt,best,points)}
                additional.append(updated)
                with (output/"refinement_zero_support.csv").open("a",newline="") as f:
                    header=["phantom","scenario","target","background_fraction","finite_candidates","total_candidates","status"]
                    writer=csv.writer(f)
                    if f.tell()==0: writer.writerow(header)
                    writer.writerow([case,scenario,target,fraction,int(finite.sum()),len(trials),status])
    return additional


def full_geometry_comparison(shards,output):
    """Run paired A/B on every physical LOR at one representative combined pose."""
    import cupy as cp
    from .run import Scanner, clock, gaussian_fixture, nll, rigid, timing
    from motion import transform_endpoints

    write_json(output/"analytic_fixture.json",gaussian_fixture())
    scanner=Scanner()
    center=snapshot()["phantom"]["rotation_center_mm"]
    records,runtimes=[],[]
    for case,path in shards.items():
        image=cp.asarray(nib.load(ENV/"phantoms"/case/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
        pose=rigid([4,0,13,6,0,0],center)
        t=clock()
        moved=scanner.warp(image,pose)
        warp_s=clock()-t
        a_s=b_s=trans_s=0.
        per_plane=cp.zeros((6,scanner.np),dtype=cp.float64)
        count=0
        transform=np.linalg.inv(pose.matrix())
        for section in scanner.p.batches():
            p=scanner.p
            t=clock()
            operator,view,rad=p.batch_operator(section)
            a=operator(moved)
            a_s+=clock()-t
            t=clock()
            planes=cp.arange(scanner.np)
            e=p.lor_descriptor.coordinates((p.views[section][view])[:,None],rad[:,None],planes)
            e=tuple(transform_endpoints(x.reshape(-1,3),transform) for x in e)
            trans_s+=clock()-t
            t=clock()
            b=scanner.op(e)(image)
            b_s+=clock()-t
            diff=a-b
            count+=len(a)
            sums=(a,b,diff*diff,a*a,cp.abs(diff),(a>0)&(b<=0))
            per_plane+=cp.stack([x.reshape(-1,scanner.np).sum(axis=0,dtype=cp.float64) for x in sums])
            del operator,e,a,b,diff,sums
        assert count==scanner.nvalid
        arr=cp.asnumpy(per_plane)
        for band,keep in [("all",np.ones(len(scanner.rd),bool)),
                          *[(f"[{lo},{hi})",(scanner.rd>=lo)&(scanner.rd<hi))
                            for lo,hi in zip((0,8,16,32,48,64),(8,16,32,48,64,80))]]:
            ma,mb,sq,den,l1,zero=arr[:,keep].sum(axis=1)
            records.append({"phantom":case,"pose":"sudden_final_combined","ring_difference":band,
                            "valid_lors":int(scanner.nvalid/scanner.np*np.count_nonzero(keep)),
                            "relative_l2":np.sqrt(sq/den),"relative_total_difference":mb/ma-1,
                            "count_weighted_l1":l1/ma,"a_positive_b_zero_lors":int(zero)})
        runtimes.extend([timing(case,"A full geometry", "sudden_final_combined",warp_s=warp_s,
                                projection_s=a_s,total_s=warp_s+a_s),
                         timing(case,"B full geometry", "sudden_final_combined",endpoint_transform_s=trans_s,
                                projection_s=b_s,total_s=trans_s+b_s)])
        base=scanner.mass(image)
        for target in COUNTS:
            data=np.load(path/f"events_complex_{target}.npz")
            ix=scanner.endpoints(data["idx"])
            measured=cp.asarray(data["y"])
            gain=target/base
            t=clock()
            warped=scanner.warp(image,pose)
            warp=clock()-t
            t=clock()
            mass=scanner.mass(warped)*gain
            sens=clock()-t
            t=clock()
            a=scanner.op(ix)(warped)
            ap=clock()-t
            t=clock()
            nll(mass,a*gain,measured)
            al=clock()-t
            t=clock()
            moved_end=tuple(transform_endpoints(x,transform) for x in ix)
            tr=clock()-t
            t=clock()
            b=scanner.op(moved_end)(image)
            bp=clock()-t
            t=clock()
            nll(mass,b*gain,measured)
            bl=clock()-t
            name=f"complex_observations_{target}"
            runtimes.extend([timing(case,"B exact single pair",name,warp_s=warp,sensitivity_s=sens,projection_s=ap,
                                    likelihood_s=al,total_s=warp+sens+ap+al),
                             timing(case,"B hybrid single pair",name,warp_s=warp,sensitivity_s=sens,
                                    endpoint_transform_s=tr,projection_s=bp,likelihood_s=bl,
                                    total_s=warp+sens+tr+bp+bl)])
    write_csv(output/"full_geometry_comparison.csv",records)
    return runtimes


def landscape(lrt):
    grouped=defaultdict(list)
    for row in lrt:
        truth=row["truth"]
        z,r=map(float,(row["z_mm"],row["rx_deg"]))
        if truth in ("stationary","translation") and r!=0: continue
        if truth=="rotation" and z!=0: continue
        key=tuple(row[k] for k in ("phantom","truth","target","background_fraction"))
        grouped[key].append(row)
    output=[]
    for key,group in grouped.items():
        for model in ("exact_sparse_nll","hybrid_nll"):
            valid=[r for r in group if np.isfinite(float(r[model]))]
            best=min(valid,key=lambda r:float(r[model])) if valid else None
            output.append({**dict(zip(("phantom","truth","target","background_fraction"),key,strict=True)),
                           "model":model,"gt_z_mm":group[0]["gt_z_mm"],"gt_rx_deg":group[0]["gt_rx_deg"],
                           "min_z_mm":best["z_mm"] if best else "","min_rx_deg":best["rx_deg"] if best else "",
                           "nll_min":best[model] if best else np.inf,"finite_candidates":len(valid),
                           "tested_candidates":len(group)})
    return output


class Figures:
    def __init__(self,output):
        self.out=output/"figures"
        self.out.mkdir(exist_ok=True)

    def save(self,fig,name,title):
        fig.suptitle(title)
        fig.savefig(self.out/f"{name}.png",dpi=145)
        plt.close(fig)


def forward_plots(f,shards,rows):
    figs=[plt.subplots(2,2,figsize=(8,6),layout="constrained") for _ in range(3)]
    for i,(case,path) in enumerate(shards.items()):
        data=np.load(path/"projection_example.npz")
        for j,key in enumerate(("reference","moved")):
            ax=figs[0][1][i,j]
            ax.imshow(data[key].T,origin="lower",cmap="inferno")
            ax.set_title(f"{case} · {key}")
            ax.set_axis_off()
        vmax=data["a"].max()
        for j,key in enumerate(("a","b")):
            ax=figs[1][1][i,j]
            ax.imshow(data[key].T,origin="lower",aspect="auto",cmap="inferno",vmin=0,vmax=vmax)
            ax.set(title=f"{case} · method {key.upper()}",xlabel="View",ylabel="Radial bin",ylim=(180,340))
        err=data["b"]-data["a"]
        for j,values in enumerate((err,np.abs(err))):
            ax=figs[2][1][i,j]
            ax.imshow(values.T,origin="lower",aspect="auto",cmap="RdBu_r" if j==0 else "magma",
                      vmin=-np.abs(err).max() if j==0 else 0,vmax=np.abs(err).max())
            ax.set(title=f"{case} · {'B − A' if j==0 else '|B − A|'}",xlabel="View",ylabel="Radial bin",ylim=(180,340))
    for (fig,_),name,title in zip(figs,("01_phantoms","02_A_B_direct_plane","03_projection_difference"),
                                  ("Reference and Z +5 mm activity","Matched direct plane · Z +5 mm",
                                   "Direct-plane projection discrepancy · Z +5 mm"),strict=True):
        f.save(fig,name,title)
    fig,axs=plt.subplots(1,2,figsize=(8,3.6),layout="constrained")
    for j,family in enumerate(("translation","rotation")):
        for case in CASES:
            m=[[float(r["relative_l2"]) for r in rows if
                (r["phantom"],r["group"],r["family"],abs(float(r["amplitude"])))==(case,"all",family,a)]
               for a in (2,5,10)]
            axs[j].plot([2,5,10],[median(q) for q in m],"o-",label=case)
        axs[j].set(xlabel="Motion magnitude (mm)" if j==0 else "Motion magnitude (°)",ylabel="Relative L2 error")
    axs[0].legend(fontsize=8)
    f.save(fig,"04_error_magnitude","Median Method A/B error across axes and signs")
    fig,axs=plt.subplots(1,3,figsize=(11,3.7),layout="constrained")
    for j,kind in enumerate(("ring_difference","axial_midpoint_mm","radial_mm")):
        for case in CASES:
            bins=defaultdict(list)
            for r in rows:
                if (r["phantom"],r["group"])==(case,kind) and r["pose"]=="translation_Z_+5":
                    bins[r["band"]].append(float(r["relative_l2"]))
            axs[j].plot(range(len(bins)),[median(v) for v in bins.values()],"o-",label=case)
        axs[j].set(xticks=range(len(bins)),xticklabels=list(bins),xlabel=kind.replace("_"," "),
                   ylabel="Relative L2 error")
        axs[j].tick_params(axis="x",labelrotation=40,labelsize=7)
    axs[0].legend(fontsize=8)
    f.save(fig,"05_error_geometry","Approximation error versus physical LOR geometry · Z +5 mm")


def grid_diagnostics(rows,output):
    result=[]
    for case in CASES:
        for model in ("exact_sparse_nll","hybrid_nll"):
            for target in COUNTS:
                selected=[r for r in rows if (r["phantom"],r["target"],r["truth"],float(r["background_fraction"]))
                          ==(case,str(target),"combined",.002)]
                grid={(float(r["z_mm"]),float(r["rx_deg"])):float(r[model]) for r in selected}
                grid_axis=(0,3,5,7,10)
                local=[]
                for i,z in enumerate(grid_axis[1:-1],1):
                    for j,r in enumerate(grid_axis[1:-1],1):
                        neighbors=[grid[grid_axis[i+a],grid_axis[j+b]] for a,b in ((-1,0),(1,0),(0,-1),(0,1))]
                        if grid[z,r] < min(neighbors):
                            local.append((z,r))
                center=grid[5,5]
                hzz=(grid[7,5]+grid[3,5]-2*center)/4
                hrr=(grid[5,7]+grid[5,3]-2*center)/4
                hzr=(grid[7,7]-grid[3,7]-grid[7,3]+grid[3,3])/16
                result.append({"phantom":case,"target":target,"model":model,"interior_local_minima":str(local),
                               "z_curvature":hzz,"rx_curvature":hrr,"cross_curvature":hzr,
                               "normalized_cross_curvature":hzr/np.sqrt(hzz*hrr) if min(hzz,hrr)>0 else "",
                               "background_fraction":.002})
    write_csv(output/"objective_grid_diagnostics.csv",result)


def combined_landscape(f,rows):
    fig,axs=plt.subplots(2,2,figsize=(8,6.8),layout="constrained")
    xy=(0,3,5,7,10)
    for i,case in enumerate(CASES):
        selected=[r for r in rows if (r["phantom"],r["target"],r["truth"],float(r["background_fraction"]))
                  ==(case,"300000","combined",.002)]
        for j,k in enumerate(("exact_sparse_nll","hybrid_nll")):
            grid={(float(r["z_mm"]),float(r["rx_deg"])):float(r[k]) for r in selected}
            field=np.array([[grid[z,r] for z in xy] for r in xy])
            ax=axs[i,j]
            artist=ax.contourf(xy,xy,field-field.min(),levels=12)
            ax.scatter(5,5,marker="+",c="white",s=90,label="GT")
            iy,ix=np.unravel_index(field.argmin(),field.shape)
            ax.scatter(xy[ix],xy[iy],marker="x",c="#fc9",s=65,label="Grid minimum")
            ax.set(title=f"{case} · {'exact sparse' if j==0 else 'hybrid'}",xlabel="Z (mm)",ylabel="Rx (°)")
            ax.legend(fontsize=7)
            fig.colorbar(artist,ax=ax,label="NLL minus grid minimum")
    f.save(fig,"06b_combined_landscape","Combined motion likelihood · 300k counts")



def overview_b(f,lrt,land,timings):
    fig,axs=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for i,case in enumerate(CASES):
        for j,truth in enumerate(("stationary","translation","rotation")):
            ax=axs[i,j]
            rows=[r for r in lrt if (r["phantom"],r["truth"],r["target"],float(r["background_fraction"]))
                  ==(case,truth,"300000",.002) and float(r["z_mm" if truth=="rotation" else "rx_deg"])==0.]
            xp="rx_deg" if truth=="rotation" else "z_mm"
            rows.sort(key=lambda r:float(r[xp]))
            minimum=min(float(r["exact_sparse_nll"]) for r in rows)
            for key,fmt,label in (("exact_sparse_nll","o-","Exact sparse"),("dense_nll","x","Dense"),
                                  ("hybrid_nll","s--","Hybrid")):
                valid=[r for r in rows if r[key]!="" and np.isfinite(float(r[key]))]
                ax.plot([float(r[xp]) for r in valid],[float(r[key])-minimum for r in valid],fmt,ms=3,label=label)
            ax.axvline(float(rows[0]["gt_rx_deg" if truth=="rotation" else "gt_z_mm"]),color=".55",ls=":")
            ax.set(title=f"{case} · {truth}",xlabel="Rx (°)" if truth=="rotation" else "Z (mm)",ylabel="NLL minus sparse minimum")
    axs[0,0].legend(fontsize=8)
    f.save(fig,"06_likelihood_curves","300k Poisson data · matched 0.2% uniform background")
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
    for j,m in enumerate(("z_mm","rx_deg")):
        for model,marker in (("exact_sparse_nll","o"),("hybrid_nll","x")):
            group=[r for r in land if r["model"]==model and r["min_"+m]!="" and float(r["background_fraction"])>.0]
            axs[j].scatter([float(r["gt_"+m]) for r in group],[float(r["min_"+m]) for r in group],
                           marker=marker,alpha=.55,label=model)
        axs[j].plot([-5,10],[-5,10],ls=":",color=".5")
        axs[j].set(xlabel="Ground truth",ylabel="Grid minimum",title=m)
    axs[0].legend(fontsize=8)
    f.save(fig,"07_objective_minima","Candidate-grid minima · positive background")
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    labels=[]
    for count in COUNTS:
        labels.append(f"{count:,}")
    for i,case in enumerate(CASES):
        for j,truth in enumerate((0.,.002)):
            for k,method in enumerate(("exact_sparse","hybrid")):
                y=[]
                for count in COUNTS:
                    ss=[r for r in lrt if (r["phantom"],r["target"],float(r["background_fraction"]))
                        ==(case,str(count),truth)]
                    y.append(np.mean([np.isinf(float(r[method+"_nll"])) for r in ss]))
                axs[i].plot(range(3),y,marker="o" if k==0 else "s",ls="-" if j==0 else "--",
                            label=f"{method} · {100*truth:g}% background")
        axs[i].set(title=case,xticks=range(3),xticklabels=labels,ylabel="Infinite objective fraction",xlabel="Target counts",ylim=(-.03,1.03))
    axs[0].legend(fontsize=7)
    f.save(fig,"08_zero_support","Pure true events compared with matched positive background")
    sections=("B dense streaming","B exact sparse","B hybrid sparse")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    current=np.zeros(3)
    for key in ("warp_s","dense_projection_s","sensitivity_s","endpoint_transform_s","projection_s","likelihood_s"):
        vals=[median([float(r[key]) for r in timings if r["section"]==s and r[key]!=""] or [0.]) for s in sections]
        ax.bar(range(3),vals,bottom=current,label=key)
        current+=vals
    ax.set(xticks=range(3),xticklabels=sections,ylabel="Seconds per batched candidate")
    ax.legend(fontsize=7)
    f.save(fig,"09_runtime_breakdown","Objective runtime · common scoring pass shown in each bar")
    fig,ax=plt.subplots(figsize=(7,3.8),layout="constrained")
    vals=[max(int(r["pool_reserved_bytes"]) for r in timings if r["section"]==s)/2**30 for s in sections]
    ax.bar(range(3),vals)
    ax.set(xticks=range(3),xticklabels=sections,ylabel="CuPy pool reservation (GiB)")
    f.save(fig,"10_gpu_memory","GPU memory at operation checkpoints")


def overview_c(f,shards,rows,jac,analysis):
    fig,axs=plt.subplots(1,2,figsize=(10,5),layout="constrained")
    for ax,(case,path) in zip(axs,shards.items(),strict=True):
        j=np.asarray(read_json(path/"calibration.json")["jacobian"])/FEATURE_SCALE[:,None]
        artist=ax.imshow(j,aspect="auto",cmap="RdBu_r",vmin=-.75,vmax=.75)
        ax.set(title=case,xticks=range(6),xticklabels=PARAM,yticks=range(9),yticklabels=FEAT)
    fig.colorbar(artist,ax=axs,label="Scaled feature / mm or degree")
    f.save(fig,"11_jacobian","0.5 mm/degree central-difference Jacobian")
    fig,ax=plt.subplots(figsize=(7.5,4.3),layout="constrained")
    for r in analysis:
        ax.plot(range(1,7),[float(r[f"sv_{i}"]) for i in range(1,7)],"o-",
                label=f"{r['phantom']} · {r['step_mm_deg']}",alpha=.75)
    ax.set(yscale="log",xlabel="Singular value index",ylabel="Singular value")
    ax.legend(fontsize=7,ncol=2)
    f.save(fig,"12_singular_values","Feature sensitivity across finite-difference steps")
    selected=[r for r in rows if r["kind"] in ("single_axis","independent_combined")
              and r["method"]=="regularized_ls" and r["target"]=="300000" and r["reference"]=="noise_free"
              and r["phantom"]==r["calibration_phantom"]]
    for first,name in ((0,"13_translation_estimates"),(3,"14_rotation_estimates")):
        fig,axs=plt.subplots(1,3,figsize=(10,3.4),layout="constrained")
        for ax,k in zip(axs,PARAM[first:first+3],strict=True):
            for case in CASES:
                group=[r for r in selected if r["phantom"]==case]
                ax.scatter([float(r[f"gt_{k}"]) for r in group],[float(r[f"est_{k}"]) for r in group],
                           s=8,alpha=.24,label=case)
            ax.plot([-11,11],[-11,11],ls=":",color=".5")
            ax.set(title=k,xlabel="Ground truth",ylabel="Estimate")
        axs[0].legend(fontsize=7)
        f.save(fig,name,"Held-out single-axis and combined poses · 300k counts")
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,(case,path) in zip(axs,shards.items(),strict=True):
        j=np.asarray(read_json(path/"calibration.json")["jacobian"])/FEATURE_SCALE[:,None]
        normalized=j/np.linalg.norm(j,axis=0)
        artist=ax.imshow(normalized.T@normalized,cmap="RdBu_r",vmin=-1,vmax=1)
        ax.set(title=case,xticks=range(6),xticklabels=PARAM,yticks=range(6),yticklabels=PARAM)
    fig.colorbar(artist,ax=axs,label="Cosine between sensitivity directions")
    f.save(fig,"15_parameter_coupling","Translation and rotation coupling in scaled feature space")
    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for j,metric in enumerate(("translation_error_mm","tre_mm")):
        for fit in CASES:
            med=[]
            for count in (0,*COUNTS):
                group=[r for r in rows if (r["phantom"],r["kind"],r["method"],r["calibration_phantom"],
                                           r["reference"],int(r["target"]))==
                       ("brainweb","independent_combined","regularized_ls",fit,"noise_free",count)]
                med.append(median(float(r[metric]) for r in group))
            axs[j].plot(range(4),med,"o-",label=f"{fit} Jacobian")
        axs[j].set(xticks=range(4),xticklabels=("Noise-free","30k","300k","1.5M"),ylabel=metric.replace("_"," "))
    axs[0].legend(fontsize=8)
    f.save(fig,"16_cross_phantom","BrainWeb combined-pose estimates · matched versus transferred calibration")


def overview_d(f,rows):
    chosen=[r for r in rows if r["kind"]=="temporal_instant" and r["target"]=="300000"
            and r["reference"]=="noise_free" and r["phantom"]==r["calibration_phantom"]
            and r["method"]=="regularized_ls"]
    for k,scenario in enumerate(TRAJECTORIES,17):
        fig,axs=plt.subplots(2,3,figsize=(10.5,6),sharex=True,layout="constrained")
        for q,ax in zip(PARAM,axs.flat,strict=True):
            for case in CASES:
                group=[r for r in chosen if (r["phantom"],r["pose"])==(case,scenario)]
                by=defaultdict(list)
                for r in group: by[float(r["time_s"])].append(r)
                t=sorted(by)
                ax.plot(t,[float(by[s][0][f"gt_{q}"]) for s in t],":",color=".4",
                        label="GT" if case==CASES[0] else None)
                ax.plot(t,[median(float(r[f"est_{q}"]) for r in by[s]) for s in t],"o-",ms=3,label=case)
            ax.set(title=q,ylabel="mm" if q[0]=="t" else "°")
        axs[0,0].legend(fontsize=7)
        for ax in axs[-1]: ax.set_xlabel("Original trajectory time (s)")
        f.save(fig,f"{k}_{scenario}_trajectory",f"{scenario.capitalize()} · instantaneous representative poses · 300k counts")
    fig,axs=plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    for scenario,ax in zip(TRAJECTORIES,axs,strict=True):
        for case in CASES:
            by=defaultdict(list)
            for r in chosen:
                if (r["phantom"],r["pose"])==(case,scenario):
                    by[float(r["time_s"])].append(float(r["tre_mm"]))
            t=sorted(by)
            ax.plot(t,[median(by[s]) for s in t],"o-",label=case)
        ax.set(title=scenario,xlabel="Time (s)",ylabel="RMS TRE (mm)")
    axs[0].legend(fontsize=8)
    f.save(fig,"20_temporal_tre","Held-pose estimation along archived trajectories")
    fig,axs=plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    for name,ax in zip(TRAJECTORIES,axs,strict=True):
        for case in CASES:
            by=defaultdict(list)
            for r in rows:
                if (r["kind"],r["pose"],r["phantom"],r["calibration_phantom"],r["method"],r["reference"])==(
                    "temporal_integrated",name,case,case,"regularized_ls","noise_free") and r["target"]!="0":
                    by[round(float(r["frame_end_s"])-float(r["frame_start_s"]),1)].append(r)
            widths=sorted(by)
            ax.plot(widths,[median(float(r["tre_mm"]) for r in by[w]) for w in widths],"o-",label=case)
            ax.plot(widths,[float(by[w][0]["intraframe_rms_tre_mm"]) for w in widths],ls=":",color=".65")
        ax.set(title=name,xscale="log",xlabel="Acquisition frame (s)",ylabel="RMS TRE (mm)")
    axs[0].legend(fontsize=8)
    f.save(fig,"21_duration_error","Intra-frame motion · estimated TRE and intra-frame variation (dotted)")


def write_report(output,modeling,lrt,land,analysis,est,timings):
    finite=[r for r in lrt if r["dense_minus_exact"]!=""]
    numerical=read_json(HERE/"numerical_validation.json")
    lines=[
        "# Experiment 1 · Projection-domain motion modeling and estimation",
        "",
        "The experiment uses the validated Vision 600 non-TOF VRP geometry, 160³ at 2 mm isotropic, CuPy and "
        "parallelproj 3.0.0. It uses the existing Shepp–Logan and BrainWeb 04 phantoms and true-only stationary calibration "
        "at 300,000 counts/s. Temporal evaluation uses the natural 60-second Sudden, Gradual and Complex keyframes "
        "at their saved timestamps. Six degrees of freedom use RAS+ with mm and extrinsic fixed-axis XYZ degrees. "
        "GT is used to generate and score observations. The candidate grids are fixed and sparse refinement starts from "
        "the feature estimate or identity.",
        "",
        "## A. Forward model",
        "",
        "A warps the source image and applies the scanner projector. B applies the inverse rigid matrix to both LOR endpoints "
        "and projects the original activity. The small fixture covers identity, integer and subvoxel Z shifts, rotation, "
        "combined rigid motion, endpoint reversal, rotation center and loss at the image boundary. "
        f"Maximum endpoint reversal relative error was {max(x['reversal'] for x in numerical.values()):.2e}. "
        f"For the combined fixture the correct inverse gave relative L2 {numerical['combined']['relative_A_B']:.4f} "
        f"and the forward transform gave {numerical['combined']['wrong_direction']:.4f}. "
        "A and B represent different discretizations, including trilinear image interpolation and Joseph ray sampling.",
        "",
        f"The Vision comparison uses 300,000 valid uniformly sampled LORs per pose and displays the full matched direct plane. "
        "Grouped errors below are for the representative sample. The [full-geometry check](full_geometry_comparison.csv) "
        "tests the archived final Sudden pose on every physical LOR, including ring-difference strata. "
        "Count-weighted L1 is the absolute residual mass divided by the "
        "A mass, and peak NRMSE divides RMSE by the maximum A bin value. Positive A bins mapping to zero in B are recorded.",
        "",
        "| Phantom | Motion | Median relative L2 | Maximum relative L2 |",
        "|---|---|---:|---:|",
    ]
    for case in CASES:
        for family in ("translation","rotation","trajectory"):
            vals=[float(r["relative_l2"]) for r in modeling if (r["phantom"],r["family"],r["group"])==(case,family,"all")]
            lines.append(f"| {case} | {family} | {median(vals):.5f} | {max(vals):.5f} |")
    full=read(output/"full_geometry_comparison.csv")
    lines += ["", "Full-geometry relative L2 at the archived combined endpoint is "
              +", ".join(f"{r['phantom']} {float(r['relative_l2']):.4f}" for r in full if r["ring_difference"]=="all")+".", ""]
    full_runtime={(r["phantom"],r["section"]):float(r["total_s"]) for r in timings
                  if r["section"] in ("A full geometry","B full geometry")}
    lines += ["The measured full-geometry times (A including warp, B including endpoint transforms) were "
              +", ".join(f"{case} {full_runtime[case,'A full geometry']:.3f} s and "
                         f"{full_runtime[case,'B full geometry']:.3f} s" for case in CASES)
              +". On this implementation, the transformed geometry does not accelerate full projection.", ""]
    analytic=read_json(output/"analytic_fixture.json")
    lines += ["The continuous anisotropic Gaussian fixture measured A/B relative L2 versus an analytic line integral "
              f"at 2 mm ({analytic['2.0']['A_relative_l2']:.4f}, {analytic['2.0']['B_relative_l2']:.4f}) and "
              f"1 mm ({analytic['1.0']['A_relative_l2']:.4f}, {analytic['1.0']['B_relative_l2']:.4f}). "
              "This is a separate discretization check on a smooth target.", ""]
    lines += [
        "",
        "Method C was deferred. Native plane indices enumerate detector ring pairs, so axial midpoint and obliqueness "
        "are coupled. An arbitrary inverse-transformed endpoint pair often lies between native ring-pair samples or outside "
        "their support. A defensible interpolator needs signed radial/angular orientation handling at the angular seam, "
        "physical midpoint and obliqueness neighborhoods, and a coverage test that respects virtual detector slots. "
        "C coverage and C error are unmeasured.",
        "",
        "## B. Poisson objective",
        "",
        "The exact sparse objective projects only the observed occupied LORs on the warped image and obtains the "
        "full rate from the stored sensitivity inner product. Dense validation streams the full geometry and looks up "
        "occupied bins. A conservative transverse bound skips rays guaranteed to miss the interpolation support, which retain "
        "zero expectation. At the five tested full-geometry candidate points the maximum finite dense–sparse "
        f"difference was {max(abs(float(r['dense_minus_exact'])) for r in finite):.4g}, or "
        f"{max(abs(float(r['dense_minus_exact']))/int(r['target']) for r in finite):.2e} per target event. "
        "The hybrid objective uses B for the observed LORs and A's sensitivity total. It mixes discretizations.",
        "",
        "The controlled background generates independent uniform Poisson counts on all physical LORs. It uses "
        "0.2% of the stationary target and scales foreground to 99.8%. For each candidate its expected total includes all "
        "uniform background counts. No epsilon is used for pure or background calculations. Infinite values propagate "
        "to the candidate-grid results.",
        "",
        "| Model | Fraction of infinite pure objectives | Fraction with 0.2% background |",
        "|---|---:|---:|",
    ]
    for k,name in (("exact_sparse_nll","Exact sparse"),("hybrid_nll","Hybrid")):
        vals=[np.mean([np.isinf(float(r[k])) for r in lrt if float(r["background_fraction"])==b]) for b in (0,.002)]
        lines.append(f"| {name} | {vals[0]:.3f} | {vals[1]:.3f} |")
    for section in ("B dense streaming","B exact sparse","B hybrid sparse"):
        vals=[float(r["total_s"]) for r in timings if r["section"]==section]
        lines += ["",f"{section} median candidate wall time was {median(vals):.3f} s. Each scored candidate shares a batch "
                  "across the phantom's observation sets. The shared likelihood scoring time is included in each reported method. "
                  "Memory reports operation-checkpoint pool reservation and device occupancy. The sensitivity is precomputed "
                  "and reused from the verified simulation. Its file load is timed with scanner and reference initialization."]
    bg300=[r for r in land if r["target"]=="300000" and float(r["background_fraction"])==.002]
    recovery=sum(float(r["min_z_mm"])==float(r["gt_z_mm"]) and float(r["min_rx_deg"])==float(r["gt_rx_deg"]) for r in bg300)
    lines += ["",f"At 300k with controlled background, {recovery}/{len(bg300)} grid minima recovered both declared GT "
              "coordinates exactly, pooling the two models and phantoms. These minima are on a finite grid that contains "
              "the test poses and do not constitute continuous 6-DOF recovery."]
    lines += [
        "",
        "Candidate axes use Z translation and X rotation. The combined truth is (Z +5 mm, X +5°), evaluated on the union "
        "of independent axis scans and the fixed 5×5 Z/Rx grid. With pure observations many candidate curves have "
        "discontinuous finite support. The background curves provide a controlled finite comparison. The landscape CSV gives "
        "the minimum and number of finite candidates for each declared grid and count.",
        "",
        "## C. Feature Jacobian and estimation",
        "",
        "Features are COD and the six independent covariance components. Feature scaling uses 1 mm and 100 mm². "
        "Parameter scaling uses 1 mm and 1 degree. The 0.5 mm/degree calibration is used for estimation, with symmetric "
        "0.25, 0.5 and 1.0 perturbations reported. Noise-weighted fits use 64 independent H0 calibration pairs per count and "
        "phantom. Covariance uses 5% shrinkage toward the diagonal and a numerical eigenvalue floor of 1e-12 in scaled units. "
        "Noise-free data use the 1.5M H0 covariance as an error metric. Ridge uses 5% of the largest whitened singular value. "
        "Axis-wise COD estimates translation and reports a zero rotation component. The cross-phantom test transfers the "
        "Shepp–Logan Jacobian and weights onto BrainWeb with a BrainWeb stationary feature baseline.",
        "",
        "| Phantom | Step | Rank | Condition number | Relative difference from 0.5 |",
        "|---|---:|---:|---:|---:|"]
    for row in analysis:
        lines.append(f"| {row['phantom']} | {row['step_mm_deg']} | {row['rank']} | "
                     f"{float(row['condition_number']):.2f} | {float(row['relative_difference_vs_half_step']):.2e} |")
    lines += ["","The error tables report translation Euclidean error, rotation geodesic error, and RMS TRE on a fixed set "
              "of 8,192 activity-support voxel centers per phantom. The repeated single-axis observations come from the original "
              "Exp. 0 projection data. Independent combined poses and held-trajectory poses use newly sampled data. "
              "The noise-free reference is kept separate from independent noisy reference observations.","",
              "| Phantom | Calibration | 300k independent combined translation median error (mm) | Rotation median error (°) | Median TRE (mm) |",
              "|---|---|---:|---:|---:|"]
    for case in CASES:
        for fit in (("brainweb","shepp_logan") if case=="brainweb" else ("shepp_logan",)):
            sel=[r for r in est if (r["phantom"],r["calibration_phantom"],r["kind"],r["target"],r["method"],r["reference"])
                 ==(case,fit,"independent_combined","300000","regularized_ls","noise_free")]
            vals=[median(float(r[m]) for r in sel) for m in ("translation_error_mm","rotation_geodesic_deg","tre_mm")]
            lines.append(f"| {case} | {fit} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines += ["","## D. Temporal feasibility","",
              "D1 presents held-constant acquisitions at representative times. D2 performs exposure-weighted image-warp "
              "integration before forward projection for three widths around one moving interval per trajectory. Linear projection "
              "makes this equivalent to integrating the sub-frame projection rates. Keyframes and frame edges are preserved. "
              "The target is the exposure-weighted translation and weighted mean rotation. The CSV also stores the frame-center "
              "pose, the RMS TRE across integrated poses and the largest sampled intra-frame TRE to the mean pose. "
              "A single rigid transform has limited ability to represent a frame with intra-frame motion. These prescribed "
              "windows depend on GT timing and are solely for evaluation.",
              "",
              "Exact-sparse local refinement tests 14 poses for the first Poisson draw per integrated frame. It uses the "
              "regularized feature estimate, identity and ±1 in each of six coordinates. An all-infinite candidate set "
              "is reported as an unsuccessful refinement and retains the initializer. A separate controlled version adds "
              "an independent uniform Poisson background with mean 0.2% of the target count on all valid LORs to the measured "
              "frame. It adds precisely that background to the candidate means and total term. The foreground scale is retained." ,"",
              "| Trajectory | Exposure (s) | Median translation error (mm) | Median geodesic rotation error (°) | Median TRE (mm) | Median intra-frame RMS TRE (mm) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in TRAJECTORIES:
        for count in COUNTS:
            matches=[r for r in est if (r["kind"],r["pose"],r["method"],r["reference"],int(r["target"]))
                     ==("temporal_integrated",name,"regularized_ls","noise_free",count)
                     and r["phantom"]==r["calibration_phantom"]]
            if matches:
                vals=[median(float(r[k]) for r in matches) for k in ("translation_error_mm","rotation_geodesic_deg","tre_mm",
                                                                     "intraframe_rms_tre_mm")]
                lines.append(f"| {name} | {count/300000:g} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines += ["", "*Translation column is the median Euclidean pose error. The temporal summary CSV supplies RMSE across "
              "replicates and the maximum pose error.", "",
              "- [Forward accuracy](modeling_accuracy.csv)",
              "- [Likelihood comparisons](likelihood_comparison.csv)",
              "- [Objective grid minima](objective_landscape.csv)",
              "- [Combined grid curvature and local minima](objective_grid_diagnostics.csv)",
              "- [Feature Jacobian](feature_jacobian.csv)",
              "- [Rank, singular values and condition numbers](jacobian_analysis.csv)",
              "- [Held-out motion estimates](motion_estimation.csv)",
              "- [Temporal estimates](temporal_estimation.csv)",
              "- [Temporal aggregate errors](temporal_summary.csv)",
              "- [Sparse refinement support](refinement_zero_support.csv)",
              "- [Runtime and memory](runtime_memory.csv)", "",
              "## Figures", ""]
    lines.extend(f"- [{p.stem.replace('_',' ')}](figures/{p.name})" for p in sorted((output/"figures").glob("*.png")))
    refinements=[r for r in est if r["method"].startswith("exact_sparse_local")]
    if refinements:
        lines += ["", "## Integrated-frame exact sparse refinement", "",
                  "| Score model | Finite grid found | Median TRE before refinement (mm) | Median TRE after refinement (mm) | Median refinement time (s) |",
                  "|---|---:|---:|---:|---:|"]
        for method in ("exact_sparse_local","exact_sparse_local_background"):
            group=[r for r in refinements if r["method"]==method]
            finite=sum(not r["refinement_status"].startswith("all candidates") for r in group)
            med=median(float(r["tre_mm"]) for r in group)
            pairs={(r["phantom"],r["pose"],r["target"],r["seed"]):r for r in est
                   if r["method"]=="regularized_ls" and r["reference"]=="noise_free"
                   and r["phantom"]==r["calibration_phantom"] and r["kind"]=="temporal_integrated"}
            before=median(float(pairs[r["phantom"],r["pose"],r["target"],r["seed"]]["tre_mm"]) for r in group)
            if method.endswith("background"):
                before=median(float(r["initializer_tre_mm"]) for r in group)
            lines.append(f"| {method} | {finite}/{len(group)} | {before:.3f} | {med:.3f} | "
                         f"{median(float(r['estimate_runtime_s']) for r in group):.3f} |")
    lines += ["", "## Reproducing the experiment", "",
              "Run `python -m experiments.exp01_motion_modeling.run --phantom CASE --output PATH` for each case "
              "into `shards/shepp_logan` and `shards/brainweb` under a fresh result directory. Then run "
              "`python -m experiments.exp01_motion_modeling.analyze --output RESULT_DIR` in the verified Docker environment. "
              "The small fixture is available as `fixture()` in the experiment runner."]
    (output/"report.md").write_text("\n".join(lines)+"\n")


def main(output,skip_refinement):
    shards={case:output/"shards"/case for case in CASES}
    assert all(read_json(p/"complete.json")["status"]=="PASS" for p in shards.values())
    a=merge(shards,"modeling_accuracy.csv")
    b=merge(shards,"likelihood_comparison.csv")
    jac=merge(shards,"feature_jacobian.csv")
    analysis=merge(shards,"jacobian_analysis.csv")
    times=merge(shards,"runtime_memory.csv")
    if not skip_refinement:
        times.extend(full_geometry_comparison(shards,output))
    observations=merge(shards,"observations.csv")
    estimates_all=estimates(shards,observations)
    mines=landscape(b)
    if not skip_refinement:
        (output/"refinement_zero_support.csv").unlink(missing_ok=True)
        estimates_all.extend(refine(shards,estimates_all,output))
    temporal=[r for r in estimates_all if r["kind"].startswith("temporal")]
    groups=defaultdict(list)
    for r in temporal:
        key=tuple(r[k] for k in ("phantom","kind","pose","target","method","calibration_phantom","reference"))
        groups[key].append(r)
    temporal_summary=[]
    for key,g in groups.items():
        temporal_summary.append({**dict(zip(("phantom","kind","pose","target","method","calibration_phantom","reference"),
                                            key,strict=True)),
                                 "n":len(g),"translation_rmse_mm":np.sqrt(np.mean([r["translation_error_mm"]**2 for r in g])),
                                 "rotation_rmse_deg":np.sqrt(np.mean([r["rotation_geodesic_deg"]**2 for r in g])),
                                 "rms_tre_mm":np.sqrt(np.mean([r["tre_mm"]**2 for r in g])),
                                 "max_pose_tre_mm":max(r["tre_mm"] for r in g),
                                 "median_frame_runtime_s":median(r["estimate_runtime_s"]+float(r["projection_runtime_s"] or 0) for r in g)})
    for name,rows in (("modeling_accuracy",a),("likelihood_comparison",b),("feature_jacobian",jac),
                      ("jacobian_analysis",analysis),("runtime_memory",times),("objective_landscape",mines),
                      ("motion_estimation",[r for r in estimates_all if r["kind"]!="temporal_integrated"]),
                      ("temporal_estimation",temporal),("temporal_summary",temporal_summary)):
        write_csv(output/f"{name}.csv",rows)
    write_json(output/"config.json",{"standard_environment":snapshot(),"seed":SEED,"source_motion":str(SOURCE.relative_to(HERE.parents[1])),
                                    "single_axis":read_json(PILOT/"config.json")["pilot_translation_mm"],
                                    "counts":list(COUNTS),"feature_units":["mm"]*3+["mm^2"]*6,
                                    "feature_scales":FEATURE_SCALE.tolist(),"parameter_scales_mm_deg":[1]*6,
                                    "background_fraction":.002,"stage_d_frames_s":[.1,1,5],
                                    "d_independent_frame_pose_scaling":"none","interpolation_C":"deferred"})
    figs=Figures(output)
    forward_plots(figs,shards,a)
    overview_b(figs,b,mines,times)
    combined_landscape(figs,b)
    grid_diagnostics(b,output)
    overview_c(figs,shards,estimates_all,jac,analysis)
    overview_d(figs,temporal)
    write_report(output,a,b,mines,analysis,estimates_all,times)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=HERE)
    cli.add_argument("--skip-refinement",action="store_true")
    args=cli.parse_args()
    main(args.output,args.skip_refinement)
