"""Run the frozen package and official networks, then score stored relative poses."""
import argparse
from functools import wraps
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from configuration import PROJECT
from ..direction_aware_geometric_motion_pilot.deploy import Frozen
from ..prototype_failure_analysis_pilot.common import labels, rms
from ..prototype_failure_analysis_pilot.confirm import cases, meta
from ..prototype_failure_analysis_pilot.deploy import process
from ..prototype_failure_analysis_pilot.diagnose import per_frame, summarize
from .common import CKPT, CONFIG, OUT, PILOT6, InputAudit, arrays, read, save, write
from .learn import ARCHITECTURES, Corpus, amp, errors, forward, matrix, network, validate


def checksum(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def freeze():
    package=PILOT6/"checkpoints"/"final"
    files=[package/name for name in ("prototype.pt","geometry_B0_coarse.npz","protocol.json")]
    files.append(PILOT6/"locked_prototype.json")
    lock=json.loads(files[-1].read_text())
    if (lock["model"],lock["policy"])!=(CONFIG["prototype_checkpoint"],CONFIG["prototype_policy"]):
        raise RuntimeError("The V-01 specification differs from the Pilot 6 lock.")
    source=PILOT6/"checkpoints"/"extended_range_184113.pt"
    if checksum(source)!=checksum(files[0]):
        raise RuntimeError("The deployed weights differ from the selected source checkpoint.")
    data=dict(model=lock["model"],policy=lock["policy"],observed_reference_s=[0,1],
              physical_bins=13824,latent_dimensions=64,pose_head="antisymmetric SE(3)",
              background_training="matched replay",pose_training="extended range",
              checkpoint_sha256=checksum(source),hashes={str(p.relative_to(PROJECT)):checksum(p) for p in files},
              cases=len(cases()),new_training=False,post_processing=False)
    if (OUT/"frozen_prototype_audit.json").exists():
        previous=json.loads((OUT/"frozen_prototype_audit.json").read_text())
        if previous!=data:
            raise RuntimeError("The frozen package changed after V-01 started.")
    save("frozen_prototype_audit.json",data)
    return package


def device_mib():
    free,total=torch.cuda.mem_get_info()
    return (total-free)/2**20


@torch.inference_mode()
def infer(model,arch,images,scale,mixed,width=None):
    torch.cuda.synchronize()
    start=perf_counter()
    inputs=torch.from_numpy(images[:,None]/scale).to("cuda:0")
    dt=torch.arange(1,len(inputs),device="cuda:0",dtype=torch.int32)
    predictions=[]
    width=width or CONFIG["evaluation_batch"]
    with amp(mixed):
        for j in range(1,len(inputs),width):
            moving=inputs[j:j+width]
            reference=inputs[:1].expand_as(moving)
            predictions.append(forward(model,arch,(reference,moving,dt[j-1:j-1+len(moving)],None,None)))
    values=torch.cat(predictions).float().cpu().numpy()
    torch.cuda.synchronize()
    net=perf_counter()-start
    start=perf_counter()
    poses=np.linalg.inv(matrix(values))
    return poses,net,device_mib(),perf_counter()-start


@torch.inference_mode()
def latency_probe(model,arch,images,scale,mixed):
    frames=np.linspace(1,len(images)-1,CONFIG["latency_probe_frames"]).astype(int)
    values=[]
    poses=[]
    ref=torch.from_numpy(images[:1,None]/scale).to("cuda:0")
    torch.cuda.synchronize()
    for i in frames:
        start=perf_counter()
        moving=torch.from_numpy(images[i:i+1,None]/scale).to("cuda:0")
        dt=torch.tensor([i],device="cuda:0",dtype=torch.int32)
        with amp(mixed):
            pose=forward(model,arch,(ref,moving,dt,None,None)).float().cpu().numpy()
        poses.append(np.linalg.inv(matrix(pose))[0])
        torch.cuda.synchronize()
        values.append(perf_counter()-start)
    return values,frames,np.stack(poses)


def pool_profile(model,case):
    events=[]
    pipeline=model.pipeline
    original={k:getattr(pipeline,k) for k in ("device_lookup","device_group")}

    def measure(fn):
        @wraps(fn)
        def timed(*args):
            begin=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            begin.record()
            result=fn(*args)
            end.record()
            events.append((begin,end))
            return result
        return timed

    for k,v in original.items():
        setattr(pipeline,k,measure(v))
    try:
        with np.load(case,allow_pickle=False) as f:
            process(model,f,"R0")
        torch.cuda.synchronize()
        return sum(a.elapsed_time(b) for a,b in events)/1000
    finally:
        for k,v in original.items():
            setattr(pipeline,k,v)


def run_frozen(package,paths):
    audit=InputAudit([*paths,*package.glob("*")])
    start=perf_counter()
    with audit.inference():
        model=Frozen(package,"prototype")
    torch.cuda.synchronize()
    cold=perf_counter()-start
    with audit.inference():
        with np.load(paths[0],allow_pickle=False) as f:
            process(model,f,"R0")
    dest=OUT/"frozen"
    dest.mkdir(exist_ok=True)
    for case in paths:
        if (dest/case.name).exists():
            continue
        loads,inferences,complete,allocator,device,frame_times=[],[],[],[],[],[]
        for _ in range(CONFIG["runtime_repeats"]):
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            with audit.inference():
                with np.load(case,allow_pickle=False) as f:
                    pred,gap,counts,t,_,switches=process(model,f,"R0")
            complete.append(perf_counter()-start)
            loads.append(max(0.,complete[-1]-float(t.sum())))
            inferences.append(float(t.sum()))
            frame_times.append(t[1:])
            allocator.append(torch.cuda.max_memory_allocated()/2**20)
            device.append(device_mib())
            if switches:
                raise RuntimeError("The frozen R0 policy cannot switch references.")
        with audit.inference():
            pooling=pool_profile(model,case)
        info=dict(loading_s=loads, inference_s=inferences, complete_s=complete, cold_model_s=cold,
                  profile_pooling_gpu_s=pooling,
                  median_frame_ms=float(np.median(frame_times)*1000),p95_frame_ms=float(np.quantile(frame_times,.95)*1000),
                  peak_torch_mib=max(allocator),peak_device_sampled_mib=max(device))
        arrays(dest/case.name,data=pred[1:],counts=counts,gap=gap[1:],metadata=json.dumps(info))
    save("frozen_dependency_audit.json",dict(reads=sorted(audit.reads),truth_opened=False,reference="observed first 1 s"))


def score(case,poses,counts,tag,gap=None):
    tag=meta(case)|tag
    truth,within,roi=labels(tag["scene"],tag["subject"],fresh=True)
    frame=per_frame(poses,np.zeros(len(poses)) if gap is None else gap,counts,counts[0],truth,within,roi,tag)
    q=truth[0]@roi@truth[0].T
    extra=dict(stationary_jitter_mm=float(np.median(rms(np.concatenate([np.eye(4)[None],poses[:-1]]),poses,q))),
               stationary_terminal_tre_mm=frame[-1]["tre_mm"]) if tag["scene"]=="stationary" else {}
    return tag|summarize(frame)|extra,frame


@torch.inference_mode()
def sanity(m,arch,corpus,tag,mixed):
    row=[tag|dict(check="held_out_validation",**r) for r in validate(m,arch,corpus,mixed=mixed)]
    pair,ids,dt=corpus.validation("combined")
    dt.fill(5)
    groups={"same_observation":(np.column_stack([pair[:,0],pair[:,0]]),np.tile([2,2],(len(pair),1))),
            "stationary_independent":(np.column_stack([pair[:,0],pair[:,0]]),ids),
            "moving_fixed_delta":(pair,ids),
            "fixed_reference_change":(np.column_stack([np.repeat(pair[0,0],len(pair)),pair[:,1]]),ids)}
    for check,(pairs,draws) in groups.items():
        predictions,truths,refs,inverses=[],[],[],[]
        for j in range(0,len(pair),8):
            idx=slice(j,j+8)
            b=corpus.pack(pairs[idx],draws[idx],dt[idx])
            with amp(mixed):
                pred=forward(m,arch,b).float().cpu().numpy()
                rev=forward(m,arch,(b[1],b[0],b[2],None,None)).float().cpu().numpy()
            predictions.append(pred)
            inverses.append(rev)
            truths.append(b[3].cpu().numpy())
            refs.append(b[4])
        p,t,q,z=[np.concatenate(v) for v in (predictions,truths,refs,inverses)]
        tre,tr,rot=errors(p,t,q)
        magn=errors(np.zeros_like(t),t,q)[0]
        cycle=matrix(z)@matrix(p)
        cycle_error=rms(cycle,np.eye(4),np.eye(4)*1.)
        subsets={"all":np.ones(len(p),dtype=bool)}
        if check=="moving_fixed_delta":
            translation_motion=np.linalg.norm(t[:,:3],axis=1)
            rotation_motion=np.linalg.norm(t[:,3:],axis=1)
            subsets.update(small_translation=(magn<=1)&(magn>.02)&(rotation_motion<1e-3),
                           small_rotation=(magn<=1)&(magn>.02)&(translation_motion<1e-3),
                           large_motion=magn>=5)
        for variant,select in subsets.items():
            if select.any():
                row.append(tag|dict(check=check,variant=variant,n=int(select.sum()),
                    median_tre=float(np.median(tre[select])),p95_tre=float(np.quantile(tre[select],.95)),
                    zero_p95_tre=float(np.quantile(magn[select],.95)),
                    translation_mm=float(np.median(tr[select])),rotation_deg=float(np.median(rot[select])),
                    prediction_rms_variation=float(np.linalg.norm(p[select].std(axis=0))),
                    cycle_matrix_rms=float(np.median(cycle_error[select]))))
    return row


def run_models(paths,zero_only):
    checks=[r|dict(model=r["run"],check="fixed_subset_overfit") for r in read("dl_overfit_smoke.csv")] if (
        OUT/"dl_overfit_smoke.csv").exists() else []
    equivalence=[]
    dest=OUT/"dl_batched_estimates"
    dest.mkdir(exist_ok=True)
    corpus=Corpus()
    audit=InputAudit([OUT/"pci"/p.name for p in paths])
    variants=[(arch,"zero_shot",0,"released",None) for arch in ARCHITECTURES]
    if not zero_only:
        for arch in ARCHITECTURES:
            for protocol in ("scratch","finetune"):
                for seed in CONFIG["seeds"]:
                    for budget in ("800","best"):
                        path=CKPT/f"{arch}_{protocol}_{seed}_{budget}.pt"
                        if not path.exists():
                            raise FileNotFoundError(f"Missing required trained checkpoint {path}")
                        variants.append((arch,protocol,seed,budget,path))
        diagnostic=f"DL_HMC_scratch_f32_b32_{CONFIG['seeds'][0]}"
        if (OUT/f"trained_{diagnostic}.json").exists():
            variants.extend(("DL_HMC","scratch_f32_b32",CONFIG["seeds"][0],budget,CKPT/f"{diagnostic}_{budget}.pt")
                            for budget in ("800","best"))
        for arch in ARCHITECTURES:
            staged=f"{arch}_scratch_staged_{CONFIG['seeds'][0]}"
            if (OUT/f"trained_{staged}.json").exists():
                variants.append((arch,"scratch_staged",CONFIG["seeds"][0],"best",CKPT/f"{staged}_best.pt"))
    for arch,protocol,seed,budget,path in variants:
        name=f"{arch}_{protocol}_{seed}_{budget}"
        mixed=path is not None and "f32" not in protocol
        torch.set_float32_matmul_precision("high" if mixed else "highest")
        start=perf_counter()
        model=network(arch=="DL_HMC_plus",pretrained=path is None).eval()
        scale=1.
        if path:
            weights=torch.load(path,map_location="cpu",weights_only=True)
            model.load_state_dict(weights["weights"],strict=True)
            scale=float(weights["pci_scale"])
        torch.cuda.synchronize()
        cold=perf_counter()-start
        base=dict(model=name,architecture=arch,protocol=protocol,training_seed=seed,budget=budget,pci_scale=scale,
                  precision="BF16 autocast" if mixed else "FP32")
        prev=corpus.scale
        corpus.scale=scale
        checks.extend(sanity(model,arch,corpus,base,mixed))
        corpus.scale=prev
        write("dl_sanity_checks.csv",checks)
        with audit.inference():
            with np.load(OUT/"pci"/paths[0].name,allow_pickle=False) as f:
                warm=f["data"][:CONFIG["evaluation_batch"]+1]
                batched,_,_,_=infer(model,arch,warm,scale,mixed)
                _,indices,serial=latency_probe(model,arch,warm,scale,mixed)
        delta=batched[indices-1]-serial
        dq=batched[indices-1,:3,:3]@serial[:,:3,:3].swapaxes(-1,-2)
        eq=base|dict(max_translation_difference_mm=float(np.max(np.linalg.norm(delta[:,:3,3],axis=1))),
                     max_rotation_difference_deg=float(np.max(np.rad2deg(Rotation.from_matrix(dq).magnitude()))))
        width=1 if max(eq["max_translation_difference_mm"],eq["max_rotation_difference_deg"])>.1 else CONFIG["evaluation_batch"]
        eq["evaluation_batch"]=width
        equivalence.append(eq)
        write("dl_batched_equivalence.csv",equivalence)
        for file in paths:
            target=dest/f"{file.stem}_{name}.npz"
            if target.exists():
                continue
            start=perf_counter()
            with audit.inference():
                with np.load(OUT/"pci"/file.name,allow_pickle=False) as f:
                    images,counts,pci=f["data"],f["counts"],json.loads(str(f["metadata"]))
            cache_read=perf_counter()-start
            peaks=[]
            net=[]
            rigid=[]
            frame_times=[]
            for _ in range(CONFIG["runtime_repeats"]):
                torch.cuda.reset_peak_memory_stats()
                with audit.inference():
                    pred,net_s,peak,rigid_s=infer(model,arch,images,scale,mixed,width)
                peaks.append((peak,torch.cuda.max_memory_allocated()/2**20))
                net.append(net_s)
                rigid.append(rigid_s)
                with audit.inference():
                    latency,_,_=latency_probe(model,arch,images,scale,mixed)
                    frame_times.extend(latency)
            info=base|dict(loading_s=pci["loading_s"],backprojection_s=pci["work_s"],
                inference_s=net,rigid_transform_s=float(np.median(rigid)),evaluation_batch=width,
                complete_s=list(np.array(pci["loading_s"])+pci["work_s"]+net+rigid),cold_scanner_s=pci["cold_setup_s"],
                cold_model_s=cold,derived_cache_read_s=cache_read,p95_frame_ms=float(np.quantile(frame_times,.95)*1000),
                median_frame_ms=float(np.median(frame_times)*1000),peak_torch_mib=max(p[1] for p in peaks),
                peak_device_sampled_mib=max([p[0] for p in peaks]+[pci["peak_device_sampled_mib"]]))
            arrays(target,data=pred,counts=counts,metadata=json.dumps(info))
        del model
        torch.cuda.empty_cache()
        print("Independent evaluation",name,flush=True)
    save("dl_dependency_audit.json",dict(reads=sorted(audit.reads),truth_opened=False,
         known_frame_delta=True,reference="same first observed 1 s",pci_source="V-01 observed-only cache"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","frozen","dl","score"))
    parser.add_argument("--zero-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    package=freeze()
    paths=cases()
    if args.stage=="audit":
        return
    if args.stage=="frozen":
        run_frozen(package,paths)
        return
    if args.stage=="dl":
        torch.set_float32_matmul_precision("high")
        run_models(paths,args.zero_only)
        return
    rows,frames=[],[]
    for file in paths:
        specs=[(OUT/"frozen"/file.name,"Proposed"),(OUT/"exact"/file.name,"exact_sparse")]
        specs.extend((p,"") for p in (OUT/"dl_batched_estimates").glob(file.stem+"_*.npz"))
        for path,model in specs:
            if not path.exists():
                continue
            with np.load(path,allow_pickle=False) as f:
                info=json.loads(str(f["metadata"]))
                if model=="exact_sparse":
                    info["registration_s"]=info["work_s"][0]-info["reference_recon_s"]
                    info["complete_s"]=list(np.array(info["loading_s"])+info["work_s"])
                for key in ("loading_s","complete_s","inference_s","backprojection_s"):
                    if key in info:
                        series=info[key]
                        info[key]=float(np.median(series))
                        if key=="complete_s":
                            info["warm_repeats"]=len(series)
                            if len(series)>1:
                                info["warm_min_s"]=float(np.min(series))
                                info["warm_max_s"]=float(np.max(series))
                                info["warm_p95_s"]=float(np.quantile(series,.95))
                group=dict(model=model or info["model"],track="A",policy="first_observed_1s")
                row,frame=score(file,f["data"],f["counts"],group,f["gap"] if "gap" in f.files else None)
            rows.append(row|info)
            frames.extend(frame)
    write("v01_scored.csv",rows)
    write("v01_frames.csv",frames)


if __name__=="__main__":
    main()
