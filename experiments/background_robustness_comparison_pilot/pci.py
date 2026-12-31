"""Adapt stored Vision prompt LORs to physical-FOV PCI inputs for the official checkpoints."""
from time import perf_counter

import cupy as cp
import numpy as np

from ..scalable_direction_aware_motion_pilot.common import save_arrays
from ..scalable_direction_aware_motion_pilot.physical import GeometryScanner
from .common import OUT
from .io import save


def area_weights(n,step,source_center,extent):
    source=np.arange(n+1)*step+source_center-n*step/2
    target=np.linspace(-extent/2,extent/2,33)
    width=np.minimum(target[1:,None],source[None,1:])-np.maximum(target[:-1,None],source[None,:-1])
    return cp.asarray((width.clip(min=0)/np.diff(target)[:,None]).astype(np.float32))


def main():
    cp.get_default_memory_pool().set_limit(size=7*2**30)
    directory=OUT/"pci"
    directory.mkdir(exist_ok=True)
    started=perf_counter()
    scanner=GeometryScanner(dict(view_batch_size=8))
    grid=scanner.grid
    weight=[area_weights(n,s,c,f) for n,s,c,f in zip(grid.shape,grid.spacing,grid.center,
                                                      (256*1.22,256*1.22,207*1.23),strict=True)]
    setup=perf_counter()-started
    before=cp.cuda.runtime.memGetInfo()
    for path in sorted(OUT.glob("native_*.npz")):
        _,subject,scene,seed,arm=path.stem.split("_",4)
        if arm not in ("true","combined") or (subject=="04" and seed!="archived"):
            continue
        if subject!="04" and scene not in ("stationary","complex"):
            continue
        started=perf_counter()
        with np.load(path,allow_pickle=False) as f:
            if "indices" not in f.files:
                continue
            y,idx,edges=(f[k] for k in ("counts","indices","offsets"))
        load=perf_counter()-started
        images=[]
        peak=(before[1]-before[0])/2**20
        started=perf_counter()
        for a,b in zip(edges[:-1],edges[1:],strict=True):
            op=scanner.op(scanner.endpoints(idx[a:b]))
            projected=op.adjoint(cp.asarray(y[a:b],dtype=cp.float32))
            image=cp.where(scanner.sens>0,projected/cp.maximum(scanner.sens,1e-12),0)
            x=cp.einsum("ia,abc->ibc",weight[0],image)
            x=cp.einsum("jb,ibc->ijc",weight[1],x)
            x=cp.einsum("kc,ijc->ijk",weight[2],x)
            images.append(cp.asnumpy(x))
            free,total=cp.cuda.runtime.memGetInfo()
            peak=max(peak,(total-free)/2**20)
        elapsed=perf_counter()-started
        save_arrays(directory/path.name,pci=np.stack(images),loading_s=load,backprojection_s=elapsed,scanner_setup_s=setup,
                    peak_pci_device_mib=peak)
        print("Vision PCI",path.stem,flush=True)
    save("pci_audit.json",dict(input="observed native sparse prompt bins",target_voxels=[32,32,32],
         field_of_view_mm=[256*1.22,256*1.22,207*1.23],patient_fit=False,gt=False,raw_list_mode=False))


if __name__=="__main__":
    main()
