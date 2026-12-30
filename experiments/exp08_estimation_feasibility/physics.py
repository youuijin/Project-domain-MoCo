"""Matched blind native and aggregated Poisson motion estimation."""
import argparse
from pathlib import Path
import cupy as cp
import numpy as np

from simulation_environment.common import write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid
from ..exp04_accelerated_estimation.gradient import CONTRACT, pull_transform, fit
from ..exp04_accelerated_estimation.run import Case, metric, identities, original_initial, objective
from ..exp07_recurrent_projection_registration.spatial import Grid, LAYOUTS

HERE=Path(__file__).resolve().parent
LAYOUTS=LAYOUTS+((16,3,4,5),)
BUDGET=85


class ProjectedGrid:
    """Reuse physical valid LOR operators and stream their sufficient statistics."""
    def __init__(self,case,ref):
        s=case.scanner
        self.case=case
        self.ref=ref
        self.s=s
        support=np.argwhere(cp.asnumpy(ref["image"]>0))
        coords=support*s.grid.spacing+s.grid.origin-case.center
        # Upper bound on transverse line distance for any covered rigid pose.
        # Rotation may tilt axial extent into transverse and enlarge XY support.
        # The global support radius is rotation invariant.
        radius=np.linalg.norm(coords,axis=1).max()+np.linalg.norm(case.center[:2])+np.hypot(18,18)+np.linalg.norm(s.grid.spacing)
        self.blocks=[]
        planes=cp.arange(s.np)
        for section in s.p.batches():
            v,r=np.nonzero(s.d.valid[section] & (s.line_radius[section]<radius))
            if len(v):
                e=s.d.coordinates((v+section.start)[:,None],r[:,None],planes)
                op=s.op(tuple(x.reshape(-1,3) for x in e))
                self.blocks.append((section,v,r,op))

    def compress(self,layout):
        grid=Grid(self.s,layout)
        blocks=[]
        for section,v,r,op in self.blocks:
            flip=grid.flip[v+section.start]
            ids=[]
            for sign in (0,1):
                sel=np.flatnonzero(flip==sign)
                if len(sel):
                    grouping=grid.vr[v[sel]+section.start,r[sel],None]*grid.nz+cp.arange(grid.nz)
                    ids.append((sel,grouping,grid.ax_mat[sign],grid.ap[sign]))
            blocks.append((op,ids,len(v)))
        return grid,blocks

    def forward(self,image,grid,blocks):
        total=cp.zeros(grid.size,dtype=cp.float64)
        for op,ids,count in blocks:
            y=op(image).reshape(count,self.s.np)
            for sel,group,ax,_ in ids:
                reduced=y[sel]@ax
                total+=cp.bincount(group.ravel(),weights=reduced.ravel(),minlength=grid.size)
        return total

    def back(self,weights,blocks):
        out=cp.zeros_like(self.ref["image"])
        for op,ids,count in blocks:
            y=cp.empty((count,self.s.np),dtype=cp.float32)
            for sel,group,_,ap in ids:
                y[sel]=weights[group[:,ap]]
            out+=op.adjoint(y.ravel())
        return out


class AggregateObjective:
    def __init__(self,projector,grid,blocks,obs):
        self.projector=projector
        self.grid=grid
        self.blocks=blocks
        self.image=projector.ref["image"]
        self.center=projector.case.center
        self.s=projector.s
        self.y=grid.sample(obs["idx"],obs["y"]).ravel()
        assert float(self.y.sum())==obs["observed"]
        self.positive=self.y>0
        self.target=obs["target"]
        self.alpha=self.target/projector.ref["alpha_base"]

    def rates(self,x):
        moved=self.s.warp(self.image,rigid(x,self.center))
        return self.projector.forward(moved,self.grid,self.blocks)*self.alpha

    def calculate(self,x,derivative=None):
        rates=self.rates(x)
        if bool(cp.any(rates[self.positive]<=0)):
            return np.inf,None
        value=float((rates.sum()-cp.dot(self.y[self.positive],cp.log(rates[self.positive])))/self.target)
        if derivative is None:
            return value,None
        ratio=cp.zeros_like(rates)
        ratio[self.positive]=self.y[self.positive]/rates[self.positive]
        adjoint=self.projector.back((1-ratio).astype(cp.float32)*(self.alpha/self.target),self.blocks)
        g=self.s.grid
        affine,jacobian=pull_transform(x,self.center,g.spacing,g.origin)
        n=(self.image.size+127)//128
        partial=cp.empty((6,n),dtype=cp.float64)
        CONTRACT((n,),(128,),(self.image,cp.ascontiguousarray(adjoint),cp.asarray(affine),cp.asarray(jacobian),
                             *map(np.int32,self.image.shape),partial))
        return value,cp.asnumpy(partial.sum(axis=1))


def verify(ob,x):
    # Image/grid dot product and directional derivative validate the exact
    # grouped operator at a smooth non-integer pose before any fitting.
    moved=ob.s.warp(ob.image,rigid(x,ob.center))
    xproj=ob.projector.forward(moved,ob.grid,ob.blocks)
    mass=ob.s.mass(moved)
    np.testing.assert_allclose(float(xproj.sum()),mass,rtol=1e-5)
    random=cp.linspace(.2,1.2,ob.grid.size,dtype=cp.float32)
    coeff=ob.projector.back(random,ob.blocks)
    np.testing.assert_allclose(float(cp.dot(xproj,random.astype(cp.float64))),
                               float(cp.sum(moved*coeff,dtype=cp.float64)),rtol=6e-6)
    d=np.array([.4,-.3,.5,.6,-.3,.2])
    value,g=ob.calculate(x,"analytic")
    assert np.isfinite(value) and g is not None
    ref=(ob.calculate(x+.03*d)[0]-ob.calculate(x-.03*d)[0])/.06
    err=abs(ref-g@d)/max(abs(ref),1e-6)
    assert err<.11,(ref,g@d,err)
    return err


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        start=clock()
        project=ProjectedGrid(case,ref)
        common=clock()-start
        obs_list=[]
        for pose in ("rz_plus5","combined_2"):
            obs_list.extend(case.observations(pose,[(300000,4)],0.,"test"))
        starts=[original_initial(case,ref,obs)["jacobian"] for obs in obs_list]
        for spec in (None,*LAYOUTS):
            label="native" if spec is None else "x".join(map(str,spec))
            start=clock()
            grid,blocks=(None,None) if spec is None else project.compress(spec)
            setup=clock()-start+(common if spec else 0.)
            for i,(obs,x0) in enumerate(zip(obs_list,starts,strict=True)):
                ob=objective(case,ref,obs) if spec is None else AggregateObjective(project,grid,blocks,obs)
                err=""
                if i==0 and spec:
                    err=verify(ob,np.array([.47,-.62,.81,.9,-.6,.95]))
                t=clock()
                data=fit(ob,x0,"analytic",budget=BUDGET,reuse_initial=True)
                elapsed=clock()-t
                append_rows(out/"representation_ceiling.csv",[dict(**identities(obs),layout=label,
                    cells=grid.size if spec else case.scanner.nvalid,setup_s=setup,runtime_s=elapsed,
                    evaluations=len(data["trace"]),optimizer_iterations=len(data["accepted"]),derivative_error=err,
                    status=data["status"],initial_tre_mm=metric(x0,obs["gt"],case.points)["tre_mm"],
                    **metric(data["x"],obs["gt"],case.points))])
                print(name,label,obs["pose"],len(data["trace"]),flush=True)
            del grid,blocks
        del case,ref,project,ob
        cp.get_default_memory_pool().free_all_blocks()
    write_json(out/"representation_complete.json",dict(status="PASS",budget=BUDGET))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE)
    run(parser.parse_args().output)
