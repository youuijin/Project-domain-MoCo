"""Matched full-data non-TOF and five-bin TOF MLEM on stationary BrainWeb 04."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import cupy as cp
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np
import parallelproj_core as core

from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import ENV, write_json
from simulation_environment.vision_validation import stream_em
from visualization import VIEWS, intensity_ax
from ...run import HERE as PILOT
from ..analyze import read_rows
from .run import HERE, SIGMA_MM, WIDTH_MM, project

COUNTS=(300_000,1_500_000)
N_FINE=17
GROUPS=((0,7),(7,8),(8,9),(9,10),(10,N_FINE))
CHUNK=160_000

SAMPLE=r"""
extern "C" __global__ void sample_stationary(const double* cdf, const short* slots, const long* offsets,
 const int* active, int size, double scale, unsigned long long seed, unsigned int* out) {
    const int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=size) return;
    const int profile=active[q];
    const long begin=offsets[profile];
    Draw d={cdf+begin,slots+begin,(int)(offsets[profile+1]-begin),-1,scale,
            seed+(unsigned long long)profile*0xd1342543de82ef95ULL};
    for(double value=d.next();d.bin<d.n;value=d.next()) out[begin+d.bin]=(unsigned int)value;
}
"""


def counts(projection, shape, target, seed, sampler):
    nview,nrad,nplane=shape
    active=cp.flatnonzero(projection.present).astype(cp.int32)
    values=cp.zeros(len(projection.cdf),dtype=cp.uint32)
    sampler(((len(active)+127)//128,), (128,), (projection.cdf,projection.slots,projection.offsets,active,
            np.int32(len(active)),np.float64(target/projection.total),np.uint64(seed),values))
    idx=cp.flatnonzero(values)
    profile=cp.searchsorted(projection.offsets,idx,side="right")-1
    group,plane=cp.divmod(profile,nplane)
    lor,tof_bin=cp.divmod(projection.slots[idx].astype(cp.int32),5)
    view=4*group+(lor%16)//4
    radial=4*(lor//16)+lor%4
    assert int(view.max())<nview and int(radial.max())<nrad
    line=((view*nrad+radial)*nplane+plane).astype(cp.int32)
    tof_values=values[idx].astype(cp.float32)
    native,inverse=cp.unique(line,return_inverse=True)
    native_values=cp.bincount(inverse,weights=tof_values).astype(cp.float32)
    return (native,None,native_values),(line,tof_bin,tof_values)


class ObservedOperator:
    def __init__(self,p,line,tof_bin=None):
        nv,nr,np_=p.out_shape
        self.p=p
        self.size=len(line)
        view,rem=cp.divmod(line,nr*np_)
        radial,plane=cp.divmod(rem,np_)
        start,end=p.lor_descriptor.coordinates(cp.asnumpy(view),cp.asnumpy(radial),plane)
        self.start,self.end=start,end
        self.tof=tof_bin
        self.sigma=cp.asarray([SIGMA_MM],dtype=cp.float32)
        self.offset=cp.zeros(1,dtype=cp.float32)

    def fine_projection(self,image):
        out=cp.empty((self.size,N_FINE),dtype=cp.float32)
        p=self.p
        core.joseph3d_tof_sino_fwd(self.start,self.end,image,p.img_origin,p.voxel_size,out,
                                  WIDTH_MM,self.sigma,self.offset,N_FINE,4.,
                                  stream=cp.cuda.get_current_stream().ptr)
        return out

    def non_tof_projection(self,image):
        out=cp.empty(self.size,dtype=cp.float32)
        p=self.p
        core.joseph3d_fwd(self.start,self.end,image,p.img_origin,p.voxel_size,out,
                          stream=cp.cuda.get_current_stream().ptr)
        return out

    def __call__(self,image):
        if self.tof is None:
            return self.non_tof_projection(image)
        p=self.fine_projection(image)
        values=cp.zeros(self.size,dtype=cp.float32)
        for i,(start,end) in enumerate(GROUPS):
            values+=cp.where(self.tof==i,p[:,start:end].sum(axis=1),0)
        return values

    def adjoint(self,values):
        out=cp.zeros(self.p.in_shape,dtype=cp.float32)
        p=self.p
        values=cp.ascontiguousarray(values)
        stream=cp.cuda.get_current_stream().ptr
        if self.tof is None:
            core.joseph3d_back(self.start,self.end,out,p.img_origin,p.voxel_size,values,stream=stream)
        else:
            fine=cp.zeros((self.size,N_FINE),dtype=cp.float32)
            for i,(start,end) in enumerate(GROUPS):
                fine[:,start:end]=cp.where(self.tof==i,values,0)[:,None]
            core.joseph3d_tof_sino_back(self.start,self.end,out,p.img_origin,p.voxel_size,fine,
                                       WIDTH_MM,self.sigma,self.offset,N_FINE,4.,stream=stream)
        return out


def verify_model(p, support, line, tof):
    subset=cp.linspace(0,len(line)-1,3000,dtype=cp.int32)
    operator=ObservedOperator(p,line[subset],tof[subset])
    image=cp.ascontiguousarray(cp.random.default_rng(651).random(p.in_shape,dtype=cp.float32)*support)
    p0=operator.non_tof_projection(image)
    p5=operator.fine_projection(image).sum(axis=1)
    relative_l1=float(cp.abs(p0-p5).sum(dtype=cp.float64)/p0.sum(dtype=cp.float64))
    assert relative_l1 < 2e-6
    test=cp.linspace(.5,1.5,operator.size,dtype=cp.float32)
    fwd=float(cp.sum(operator(image)*test,dtype=cp.float64))
    back=float(cp.sum(image*operator.adjoint(test),dtype=cp.float64))
    np.testing.assert_allclose(fwd,back,rtol=3e-5)
    return {"tof_sum_relative_l1":relative_l1,"adjoint_relative_error":abs(fwd-back)/abs(fwd)}


def render(output,grid,reference,images,iterations):
    for count in COUNTS:
        if (count,"tof_5bin") not in images: continue
        fig,axes=plt.subplots(3,3,figsize=(9.2,8.5),layout="constrained")
        norm=plt.Normalize(0,float(np.percentile(reference[reference>0],99)))
        labels=("Ground truth","Non-TOF MLEM","5-bin TOF MLEM")
        for i,volume in enumerate((reference,images[count,"non_tof"],images[count,"tof_5bin"])):
            for j,view in enumerate(VIEWS):
                label=f"{labels[i]}\n{view[0]}" if j==0 else view[0]
                artist=intensity_ax(axes[i,j],volume,grid,view,label,norm=norm,limit=112)
        fig.colorbar(artist,ax=axes,label="Activity · shared scale",shrink=.72)
        fig.suptitle(f"BrainWeb 04 · {count:,} expected true counts · {iterations} MLEM iterations")
        fig.savefig(output/f"brainweb_{count}_mlem_comparison.png",dpi=175)
        plt.close(fig)


def run(iterations,output):
    output.mkdir(exist_ok=False)
    grid=common_grid()
    p,_=build_standard_projector()
    p.view_batch_size=4
    truth_nii=nib.load(ENV/"phantoms"/"brainweb"/"activity.nii.gz")
    truth=truth_nii.get_fdata(dtype=np.float32)
    sensitivity_nii=nib.load(ENV/"phantoms"/"sensitivity.nii.gz")
    np.testing.assert_allclose(sensitivity_nii.affine,truth_nii.affine,atol=1e-6)
    sensitivity=cp.asarray(sensitivity_nii.get_fdata(dtype=np.float32),order="C")
    print("Projecting stationary BrainWeb",flush=True)
    projection=project(p,truth,[])
    np.testing.assert_allclose(float(cp.sum(cp.asarray(truth)*sensitivity,dtype=cp.float64)),projection.total,rtol=4e-5)
    sampler=cp.RawKernel((PILOT/"pairwise.cu").read_text()+SAMPLE,"sample_stationary",options=("--std=c++17",))
    seed_rows=read_rows(HERE/"shards"/"brainweb"/"pair_scores.csv")
    datasets={}
    for target in COUNTS:
        row=next(r for r in seed_rows if (r["target"],r["pose"],r["representation"],r["model"])
                 ==(str(target),"rotation_X_+5","original","non_tof"))
        draws=counts(projection,p.out_shape,target,int(row["seed"]),sampler)
        for _,_,value in draws:
            assert int(value.sum(dtype=cp.float64))==int(row["count_a"])
        datasets[target]=(draws,row)
    base=projection.total
    del projection
    cp.get_default_memory_pool().free_all_blocks()

    result={}
    images={}
    report={"phantom":"BrainWeb 04","scanner":"Vision 600","iterations":iterations,
            "tof_bins":5,"tof_timing_fwhm_ps":214,"fine_integration_bins":N_FINE,
            "tof_boundaries_mm":[-72,-24,24,72],"attenuation":False,"background":False,
            "voxel_spacing_mm":list(grid.spacing),"geometry_sensitivity":"shared exact TOF marginal",
            "runs":[]}
    for target,model in product(COUNTS,("non_tof","tof_5bin")):
        draws,row=datasets[target]
        line,tof_bin,values=draws[model=="tof_5bin"]
        if model=="tof_5bin" and not result:
            result=verify_model(p,sensitivity>0,line,tof_bin)
        entries=[]
        operators=[]
        for begin in range(0,len(line),CHUNK):
            block=slice(begin,begin+CHUNK)
            operators.append(ObservedOperator(p,line[block],None if tof_bin is None else tof_bin[block]))
            entries.append((len(operators)-1,values[block]))
        print(f"{target:,} · {model} · {len(line):,} occupied bins",flush=True)
        begin=perf_counter()
        image=stream_em(p.xp,p.device,lambda index: operators[int(index)],entries,sensitivity,iterations)
        observed=int(row["count_a"])
        predicted=float(cp.sum(image*sensitivity,dtype=cp.float64))
        np.testing.assert_allclose(predicted,observed,rtol=3e-5)
        recovered=cp.asnumpy(image)*(base/target)
        assert np.isfinite(recovered).all()
        images[target,model]=recovered
        grid.save(output/f"brainweb_{target}_{model}_mlem.nii.gz",recovered)
        mask=truth>0
        nrmse=float(np.linalg.norm((recovered-truth)[mask])/np.linalg.norm(truth[mask]))
        report["runs"].append({"target":target,"model":model,"seed":int(row["seed"]),
                               "observed":observed,"predicted":predicted,"occupied_bins":len(line),
                               "nrmse_in_activity_support":nrmse,"seconds":perf_counter()-begin})
        report["verification"]=result
        write_json(output/"summary.json",report)
        if all((target,m) in images for m in ("non_tof","tof_5bin")):
            render(output,grid,truth,images,iterations)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations",type=int,default=30)
    parser.add_argument("--output",type=Path,default=HERE/"mlem_comparison")
    args=parser.parse_args()
    run(args.iterations,args.output)
