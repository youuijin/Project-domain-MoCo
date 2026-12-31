"""Export compact packages and time end-to-end batch-1 inference."""

import csv
import json
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

from .common import CFG, OUT, PILOT, SCALE, write
from .deploy import FrozenInference
from .temporal import ORIGINAL


def read(name):
    with (OUT/name).open() as file:
        return list(csv.DictReader(file))


def select(rows,model,head_name):
    eligible=[r for r in rows if r["model"]==model and r["split"]=="validation" and r["head"]==head_name
              and r["family"]=="all" and int(r["ref_count"])==int(r["moving_count"])==300000]
    return min(eligible,key=lambda r:float(r["moving_p95_tre_mm"]))


def package():
    root=OUT/"checkpoints"
    package_dir=root/"inference"
    package_dir.mkdir(exist_ok=True)
    shutil.copy2(PILOT/"checkpoints/scanner_geometry.npz",package_dir/"scanner_geometry.npz")
    shutil.copy2(root/"native_scanner_geometry.npz",package_dir/"native_scanner_geometry.npz")
    evaluation=read("observability_learning.csv")
    auxiliary=read("autoencoder_comparison.csv")
    geometry=read("native_geometry_comparison.csv")
    configurations={}
    extras=[mode for mode,rows in (("M3_separation",evaluation),("AE4",auxiliary)) if any(r["model"]==mode for r in rows)]
    for name in ("M0","M0_raw","M0_total","M2","M3","M4","AE3",*extras):
        summary=select(auxiliary if name.startswith("AE") else evaluation,name,"joint")
        source=root/f"{summary['checkpoint']}.pt"
        saved=torch.load(source,map_location="cpu",weights_only=True)
        configurations[name]=dict(kind=name,encoder=saved["encoder"],pose=saved["joint_head"],
            input_mode=saved.get("input_mode","sqrt_normalized"),source=source.stem,
            scale=torch.as_tensor(SCALE,dtype=torch.float32),mean=torch.zeros(256),std=torch.ones(256),
            threshold=float(summary["validation_threshold"]),gated=False)
    for mode in ("D0","D1","D2","D3"):
        summary=select(geometry,mode,"joint")
        source=root/f"{mode}_{summary['seed']}.pt"
        saved=torch.load(source,map_location="cpu",weights_only=True)
        configurations[mode]=dict(kind=mode,encoder=saved["encoder"],pose=saved["joint_head"],
            input_mode="sqrt_normalized",source=source.stem,scale=torch.as_tensor(SCALE,dtype=torch.float32),
            mean=torch.zeros(256),std=torch.ones(256),threshold=0.,gated=False)
    old=torch.load(PILOT/"checkpoints"/f"{ORIGINAL}.pt",map_location="cpu",weights_only=True)
    probes=torch.load(PILOT/"checkpoints"/f"{ORIGINAL}_probes.pt",map_location="cpu",weights_only=True)
    for mode in ("T0","T1_identity","T2_reverse","T3_composition","T4_detection_gate"):
        state=probes["fit"]["pose"]
        mean,std=probes["fit"]["mean"],probes["fit"]["std"]
        if mode not in ("T0","T4_detection_gate"):
            saved=torch.load(root/f"{mode}.pt",map_location="cpu",weights_only=True)["head"]
            state={k.removeprefix("head."):v for k,v in saved.items() if k.startswith("head.")}
            mean,std=saved["mean"],saved["std"]
        configurations[mode]=dict(kind=mode,encoder=old["encoder"],pose=state,
            input_mode="sqrt_normalized",source=ORIGINAL,scale=torch.as_tensor(SCALE,dtype=torch.float32),
            mean=mean,std=std,threshold=float(probes["thresholds"]["distance"]),gated=mode=="T4_detection_gate")
    for mode,payload in configurations.items():
        assert all(key not in payload for key in ("training_decoder","training_cache","truth","expected_rate"))
        torch.save(payload,package_dir/f"{mode}.pt")
    return package_dir


def archive():
    root=PILOT.parent.parent/"exp10_acquisition_motion_estimation/results/native/acquisitions/brainweb/complex"
    return [np.load(root/f"{k}.npy",mmap_mode="r") for k in ("offsets","indices","counts")]


def frame(source,start,extent):
    offsets,ids,counts=source
    region=slice(offsets[start],offsets[start+extent])
    return ids[region],counts[region],extent/10


@torch.inference_mode()
def timings(package_dir):
    angles=archive()
    rows=[]
    extras=[mode for mode in ("M3_separation","AE4") if (package_dir/f"{mode}.pt").exists()]
    for mode in ("M0","M0_raw","M2","M3","M4","AE3",*extras,"D0","D1","D2","D3","T4_detection_gate"):
        artifact=package_dir/f"{mode}.pt"
        begin=perf_counter()
        candidate=FrozenInference(artifact,"cuda:0")
        torch.cuda.synchronize()
        load_ms=(perf_counter()-begin)*1000
        begin=perf_counter()
        reference=candidate.encode(*frame(angles,0,10))
        torch.cuda.synchronize()
        ref_ms=(perf_counter()-begin)*1000
        for extent in (5,10,50):
            torch.cuda.reset_peak_memory_stats()
            for i in range(12):
                now=perf_counter()
                obs=frame(angles,(20,210,470)[i%3],extent)
                a=perf_counter()
                latent=candidate.encode(*obs)
                torch.cuda.synchronize()
                b=perf_counter()
                p,d=candidate.predict(reference,latent)
                p.cpu()
                d.cpu()
                c=perf_counter()
                # No intermediate device synchronization in the complete timing.
                start=perf_counter()
                q,e=candidate.predict(reference,candidate.encode(*frame(angles,(20,210,470)[i%3],extent)))
                q.cpu()
                e.cpu()
                end=perf_counter()
                if i>=3:
                    rows.append(dict(model=mode,frame_s=extent/10,repeat=i-3,records=len(obs[0]),
                        extraction_ms=(a-now)*1000,complete_encoding_ms=(b-a)*1000,pose_and_distance_ms=(c-b)*1000,
                        complete_ms=(end-start)*1000,reference_1s_ms=ref_ms,patient_setup_ms=0,
                        warm_model_setup_ms=load_ms,peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                        scanner_lookup_bytes=(package_dir/"scanner_geometry.npz").stat().st_size+
                            ((package_dir/"native_scanner_geometry.npz").stat().st_size if mode in ("D2","D3") else 0),
                        latent_bytes=64*4,network_parameters=sum(p.numel() for p in candidate.encoder.parameters())+
                            sum(p.numel() for p in candidate.pose.parameters())))
    write("runtime_memory.csv",rows)


@torch.inference_mode()
def audit(package_dir):
    observations=archive()
    reference=frame(observations,0,10)
    moving=frame(observations,210,10)
    artifact_reads=set()
    active=[False]

    def access(event,args):
        if event!="open" or not active[0] or not isinstance(args[0],str):
            return
        from pathlib import Path
        path=Path(args[0]).resolve()
        if PILOT.parents[2] in path.parents and path.is_relative_to(OUT.parent.parent.parent):
            assert path.parent==package_dir, f"Unexpected workspace file: {path}"
            artifact_reads.add(path.name)

    sys.addaudithook(access)
    stats=[]
    active[0]=True
    try:
        for mode in ("M4","D3","AE3","T4_detection_gate"):
            cpu=FrozenInference(package_dir/f"{mode}.pt","cpu")
            gpu=FrozenInference(package_dir/f"{mode}.pt","cuda:0")
            a,b=cpu.predict(cpu.encode(*reference),cpu.encode(*moving))
            u,v=gpu.predict(gpu.encode(*reference),gpu.encode(*moving))
            np.testing.assert_allclose(a.numpy(),u.cpu().numpy(),rtol=.003,atol=.003)
            np.testing.assert_allclose(b.numpy(),v.cpu().numpy(),rtol=.003,atol=.003)
            stats.append(dict(model=mode,cpu_gpu_agree=True))
    finally:
        active[0]=False
    report=dict(standalone_module="experiments.motion_information_preservation_pilot.deploy",
        observed_workspace_artifacts=sorted(artifact_reads),assays=stats,dense_native_allocations=False,
        inputs=["observed frame sparse LOR indices and counts", "exposure", "scanner geometry lookup","frozen weights"],
        expected_rate=False,gt_activity=False,gt_pose=False,independent_motion_free_reference=False,
        oracle_stationary_label=False,patient_specific_table=False,patient_jacobian=False,
        patient_specific_fit=False,training_decoder=False)
    assert len(artifact_reads)==6
    (OUT/"inference_dependency_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))


def main():
    torch.set_num_threads(2)
    package_dir=package()
    timings(package_dir)
    audit(package_dir)


if __name__=="__main__":
    main()
