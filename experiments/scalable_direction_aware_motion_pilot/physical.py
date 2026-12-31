"""Observed-only native sparse Poisson refinement using scanner geometry."""
from time import perf_counter

import cupy as cp
import numpy as np

from phantom import common_grid
from projection import compute_backend, configured_scanner
from vision import VisionProjector
from ..exp01_motion_modeling.run import Scanner, rigid
from ..exp03_conventional_comparison.run import ProjectedFrames
from ..exp04_accelerated_estimation.gradient import AdjointObjective, fit
from ..exp10_acquisition_motion_estimation.estimation import Estimation, parameters


class GeometryScanner(Scanner):
    def __init__(self, config):
        xp, device, _ = compute_backend()
        if device == "cpu" or cp.cuda.runtime.getDeviceCount()!=1:
            raise RuntimeError("Select one CUDA GPU before constructing the scanner.")
        self.config=configured_scanner()
        self.grid=common_grid()
        self.p=VisionProjector(xp,device,self.config,self.grid.shape,self.grid.spacing,self.grid.origin)
        self.p.view_batch_size=config["view_batch_size"]
        self.d=self.p.lor_descriptor
        self.nv,self.nr,self.np=self.p.out_shape
        self.nvalid=int(self.d.valid.sum())*self.np
        self.sens=self.p.adjoint()


class ObservedReconstruction(Estimation):
    def __init__(self, config):
        self.scanner=GeometryScanner(config)
        self.cfg=config
        self.check=lambda:None
        self.center=self.scanner.grid.center
        self.projected=ProjectedFrames(self.scanner)
        self.projected.scanner_config=self.scanner.config
        self.sensitivity_elapsed=0.

    def observed_reference(self, observation):
        started=perf_counter()
        image,_=self.reconstruct(observation)
        mass=self.scanner.mass(image)
        cp.cuda.Stream.null.synchronize()
        return image,mass,perf_counter()-started

    def refine(self, reference, observation, initial, *, maximum_updates=3, calls=18):
        image,mass=reference
        indices,counts=observation
        start=perf_counter()
        y=cp.asarray(counts,dtype=cp.float32)
        # Fixed total floor for zero-rate occupied bins, not a fitted scatter model.
        data=dict(idx=indices,y=y,target=int(np.sum(counts,dtype=np.int64)),bg=.0001)
        objective=AdjointObjective(self.scanner,image,self.center,mass,data)
        setup=perf_counter()-start
        result=fit(objective,parameters(initial,self.center),"analytic",budget=calls,
                   reuse_initial=True,max_updates=maximum_updates)
        result["setup_s"]=setup
        result["backward_calls"]=objective.backward_calls
        states=[]
        for k in range(1,4):
            accepted=result["accepted"][:k]
            if accepted:
                last=accepted[-1]
                best=rigid(last[4],self.center).matrix()
            else:
                best=initial.copy()
            # Charge the actual exhaustion cost when a requested step was never accepted.
            if len(accepted)<k:
                elapsed=result["elapsed"]
                num=len(result["trace"])
            else:
                elapsed=accepted[-1][1]
                num=accepted[-1][0]
            states.append(dict(T=best,updates=len(accepted),objective_calls=num,
                gradient_calls=sum(r[3] is not None for r in result["trace"][:num]),
                elapsed=elapsed+setup,objective=result["trace"][num-1][1] if num else None))
        return result,states
