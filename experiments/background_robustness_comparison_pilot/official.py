"""Run published notebook model definitions with the released frozen weights."""
import argparse
import ast
import io
import json
import sys
from time import perf_counter
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from ..scalable_direction_aware_motion_pilot.common import save_arrays
from .common import OUT
from .io import save

EXTERNAL=OUT/"external"


def network(plus, *, pretrained=True, device="cuda:0"):
    if plus:
        path=EXTERNAL/"dl-hmc-plus"/"Evaluation.ipynb"
        names={"UNet","Cross_attention","cross_att_dataloader"}
        model_name="cross_att_dataloader"
        weight=EXTERNAL/"dl-hmc-plus"/"model_weight"/"Best_FDG.ckpt"
        load=weight
        scope={}
    else:
        path=EXTERNAL/"dl-hmc"/"notebooks"/"miccai_testing.ipynb"
        names={"PETRegNet"}
        model_name="PETRegNet"
        sys.path.insert(0,str(EXTERNAL/"dependencies"))
        import monai
        scope={"monai":monai}
        if pretrained:
            segments=sorted((EXTERNAL/"dl-hmc"/"resources"/"model").glob("*.zip.*"))
            with zipfile.ZipFile(io.BytesIO(b"".join(p.read_bytes() for p in segments))) as archive:
                name,=archive.namelist()
                load=io.BytesIO(archive.read(name))
    scope.update(torch=torch,nn=nn,F=F)
    cells=json.loads(path.read_text(encoding="utf-8"))["cells"]
    definitions=[]
    for cell in cells:
        if cell["cell_type"]!="code":
            continue
        source="".join(cell["source"])
        if not any(f"class {name}(" in source for name in names):
            continue
        for node in ast.parse(source).body:
            if isinstance(node,ast.ClassDef) and node.name in names:
                # Preserve inference layers and remove the Lightning trainer dependency.
                node.bases=[ast.parse("nn.Module",mode="eval").body]
                node.body=[x for x in node.body if isinstance(x,ast.FunctionDef) and
                           x.name in ("__init__","forward","contracting_block")]
                definitions.append(node)
    if {node.name for node in definitions}!=names:
        raise RuntimeError("Official notebook inference definitions changed")
    module=ast.fix_missing_locations(ast.Module(body=definitions,type_ignores=[]))
    exec(compile(module,str(path),"exec"),scope)
    model=scope[model_name]()
    if pretrained:
        state=torch.load(load,map_location="cpu",weights_only=True)
        model.load_state_dict(state["state_dict"],strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--reference-normalized",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    (OUT/"estimates").mkdir(exist_ok=True)
    summary=[]
    for plus in (True,False):
        method="DL_HMC_plus_frozen_Vision" if plus else "DL_HMC_frozen_Vision"
        if args.reference_normalized:
            method+="_ref_norm"
        try:
            started=perf_counter()
            model=network(plus)
            probe=torch.ones((1,1,32,32,32),device="cuda:0")
            x=model(probe,probe) if plus else model(probe,probe,torch.ones(1,device="cuda:0"))
            assert x.shape==(1,6) and torch.isfinite(x).all()
            torch.cuda.synchronize()
            model_init=perf_counter()-started
            summary.append(dict(method=method,checkpoint_loaded=True,inference_shape=list(x.shape)))
            if args.smoke:
                continue
            for path in sorted((OUT/"pci").glob("*.npz")):
                destination=OUT/"estimates"/f"{path.stem}_{method}.npz"
                if destination.exists():
                    continue
                _,subject,scene,seed,arm=path.stem.split("_",4)
                t=perf_counter()
                with np.load(path) as f:
                    volumes=f["pci"]
                    meta={k:float(f[k]) for k in f.files if k!="pci"}
                transfer=perf_counter()-t
                torch.cuda.reset_peak_memory_stats()
                t=perf_counter()
                scale=max(float(np.quantile(volumes[0],.99)),1e-12) if args.reference_normalized else 1.
                fixed=torch.as_tensor(volumes[:1,None]/scale,device="cuda:0")
                poses=[]
                for i in range(1,60):
                    moving=torch.as_tensor(volumes[i:i+1,None]/scale,device="cuda:0")
                    value=model(fixed,moving) if plus else model(fixed,moving,torch.tensor([i],device="cuda:0"))
                    pose=value[0].cpu().numpy()
                    transform=np.eye(4)
                    transform[:3,:3]=Rotation.from_euler("XYZ",pose[3:],degrees=True).as_matrix()
                    transform[:3,3]=pose[:3]
                    # Author target maps moving to reference. The common metric expects reference to moving.
                    poses.append(np.linalg.inv(transform))
                network_s=perf_counter()-t
                meta.update(method=method,track="fixed_first1",subject=subject,scene=scene,seed=seed,arm=arm,
                    observation=path.stem,input="native",network_s=network_s,model_init_s=model_init,
                    peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,pci_load_s=transfer,
                    pci_reference_scale=scale,max_pose_matrix_std=float(np.std(poses,axis=0).max()),
                    complete_s=meta["loading_s"]+meta["backprojection_s"]+network_s)
                save_arrays(destination,poses=poses,anchor=0,first=1,metadata=json.dumps(meta))
            print(method,"completed",flush=True)
        except Exception as error:
            summary.append(dict(method=method,failure=str(error)))
            print(method,str(error),flush=True)
    save("official_ref_normalization_audit.json" if args.reference_normalized else "official_runtime_audit.json",summary)


if __name__=="__main__":
    main()
