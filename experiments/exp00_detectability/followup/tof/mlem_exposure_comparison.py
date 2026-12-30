"""Extend the matched BrainWeb MLEM previews to 600 seconds without list-mode expansion."""

from time import perf_counter

import cupy as cp
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np

from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import ENV, read_json, write_json
from visualization import VIEWS, intensity_ax
from .mlem_preview import CHUNK, PILOT, SAMPLE, ObservedOperator, verify_model
from .run import HERE, project

TARGET=180_000_000
SEED=20261229600
CHECKPOINTS=(5,30)
MODELS=("non_tof","tof_5bin")
DURATIONS=(1,5,600)
OUTPUT=HERE/"mlem_exposure_comparison"


def sample_dense_bins(projection,shape, *, scale=None, seed=SEED):
    scale = TARGET/projection.total if scale is None else scale
    nv,nr,planes=shape
    source=(PILOT/"pairwise.cu").read_text()+SAMPLE
    sampler=cp.RawKernel(source,"sample_stationary",options=("--std=c++17",))
    active=cp.flatnonzero(projection.present).astype(cp.int32)
    counts=cp.zeros(len(projection.cdf),dtype=cp.uint32)
    sampler(((len(active)+127)//128,), (128,), (projection.cdf,projection.slots,projection.offsets,active,
            np.int32(len(active)),np.float64(scale),np.uint64(seed),counts))
    occupied=cp.flatnonzero(counts)
    lines=cp.empty(len(occupied),dtype=cp.int32)
    labels=cp.empty(len(occupied),dtype=cp.int8)
    values=counts[occupied].astype(cp.float32)
    for begin in range(0,len(occupied),4_000_000):
        ix=slice(begin,begin+4_000_000)
        selected=occupied[ix]
        profile=(cp.searchsorted(projection.offsets,selected,side="right")-1).astype(cp.int32)
        group,plane=cp.divmod(profile,planes)
        lor,tof=cp.divmod(projection.slots[selected].astype(cp.int32),5)
        view=4*group+(lor%16)//4
        radial=4*(lor//16)+lor%4
        assert int(view.max())<nv and int(radial.max())<nr
        lines[ix]=(view*nr+radial)*planes+plane
        labels[ix]=tof
    return lines,labels,values


def collapse_bins(lines,values):
    starts=cp.empty(len(lines),dtype=cp.bool_)
    starts[0]=True
    starts[1:]=lines[1:]!=lines[:-1]
    boundaries=cp.flatnonzero(starts)
    sum_lor=cp.ElementwiseKernel(
        "raw int32 lines, raw float32 values, int64 begin, int64 length", "float32 total",
        """
        total=0;
        const int line=lines[begin];
        for(long j=begin;j<length && lines[j]==line;j++) total+=values[j];
        """, "sum_observed_tof_bins")
    totals=sum_lor(lines,values,boundaries,np.int64(len(lines)))
    return lines[boundaries],totals


def read_short(grid,reference):
    images={}
    records=[]
    for step,folder in ((5,"mlem_early_comparison"),(30,"mlem_comparison")):
        path=HERE/folder
        saved=read_json(path/"summary.json")
        assert saved["iterations"]==step
        for run in saved["runs"]:
            rate=run["target"]
            frame=nib.load(path/f"brainweb_{rate}_{run['model']}_mlem.nii.gz")
            np.testing.assert_allclose(frame.affine,reference.affine,atol=1e-6)
            assert frame.shape==grid.shape
            images[step,rate//300_000,run["model"]]=frame.get_fdata(dtype=np.float32)
            records.append({**run,"iterations":step,"duration_s":rate//300_000})
    assert len(images)==8
    return images,records


def render(output,grid,truth,images,iterations):
    limit=float(np.percentile(truth[truth>0],99))
    labels=("Ground truth","Non-TOF · 1 s","5-bin TOF · 1 s","Non-TOF · 5 s","5-bin TOF · 5 s",
            "Non-TOF · 10 min","5-bin TOF · 10 min")
    columns=[truth,*[images[iterations,d,m] for d in DURATIONS for m in MODELS]]
    fig,axes=plt.subplots(3,len(columns),figsize=(19,8.5),layout="constrained")
    for i,(axes_row,view) in enumerate(zip(axes,VIEWS,strict=True)):
        for j,(ax,image) in enumerate(zip(axes_row,columns,strict=True)):
            artist=intensity_ax(ax,image,grid,view,labels[j] if i==0 else None,
                                norm=plt.Normalize(0,limit),limit=112,labels=False)
            if j==0:
                ax.set_ylabel(view[0])
    fig.colorbar(artist,ax=axes,label="Activity · shared scale",shrink=.75)
    fig.suptitle(f"BrainWeb 04 · fully 3D MLEM · {iterations} iterations",fontsize=16)
    fig.savefig(output/f"brainweb_1s_5s_10min_mlem_{iterations:02d}.png",dpi=165)
    plt.close(fig)


def run():
    OUTPUT.mkdir(exist_ok=False)
    grid=common_grid()
    reference=nib.load(ENV/"phantoms"/"brainweb"/"activity.nii.gz")
    truth=reference.get_fdata(dtype=np.float32)
    images,records=read_short(grid,reference)
    sensitivity_nii=nib.load(ENV/"phantoms"/"sensitivity.nii.gz")
    np.testing.assert_allclose(sensitivity_nii.affine,reference.affine,atol=1e-6)
    sensitivity=cp.asarray(sensitivity_nii.get_fdata(dtype=np.float32),order="C")
    projector,_=build_standard_projector()
    projector.view_batch_size=4
    print("10 min: forward projection and Poisson sampling",flush=True)
    projection=project(projector,truth,[])
    base=projection.total
    np.testing.assert_allclose(float(cp.sum(cp.asarray(truth)*sensitivity,dtype=cp.float64)),base,rtol=4e-5)
    line,label,values=sample_dense_bins(projection,projector.out_shape)
    del projection
    cp.get_default_memory_pool().free_all_blocks()
    observed=int(values.sum(dtype=cp.float64))
    collapsed,totals=collapse_bins(line,values)
    assert observed==int(totals.sum(dtype=cp.float64)), (observed,float(totals.sum(dtype=cp.float64)))
    verification=verify_model(projector,sensitivity>0,line,label)
    support=sensitivity>0
    denominator=cp.where(support,sensitivity,1)
    mask=truth>0
    report={"phantom":"BrainWeb 04","scanner":"Vision 600","rate_true_per_s":300_000,
            "observed_10min":observed,"poisson_seed_10min":SEED,"tof_bins":5,
            "tof_boundaries_mm":[-72,-24,24,72],"mlem_checkpoints":list(CHECKPOINTS),
            "attenuation":False,"background":False,"verification_10min":verification,"runs":records}
    for model,ids,labels,counts in (("non_tof",collapsed,None,totals),("tof_5bin",line,label,values)):
        print(f"10 min · {model} · {len(ids):,} occupied bins · {observed:,} observed events",flush=True)
        ops=[]
        chunk=CHUNK*4
        for begin in range(0,len(ids),chunk):
            sl=slice(begin,begin+chunk)
            ops.append((ObservedOperator(projector,ids[sl],None if labels is None else labels[sl]),counts[sl]))
        image=support.astype(cp.float32)
        started=perf_counter()
        for iteration in range(1,max(CHECKPOINTS)+1):
            numerator=cp.zeros_like(image)
            for operator,y in ops:
                predicted=cp.maximum(operator(image),np.finfo(np.float32).tiny)
                numerator+=operator.adjoint(y/predicted)
            image*=numerator/denominator
            cp.cuda.get_current_stream().synchronize()
            if iteration==1 or iteration%5==0:
                print(f"10 min · {model} · MLEM {iteration}/{max(CHECKPOINTS)}",flush=True)
            if iteration in CHECKPOINTS:
                predicted_count=float(cp.sum(image*sensitivity,dtype=cp.float64))
                np.testing.assert_allclose(predicted_count,observed,rtol=3e-5)
                result=cp.asnumpy(image)*(base/TARGET)
                assert np.isfinite(result).all()
                grid.save(OUTPUT/f"brainweb_600s_{model}_mlem_{iteration:02d}.nii.gz",result)
                images[iteration,600,model]=result
                records.append({"target":TARGET,"model":model,"seed":SEED,"observed":observed,
                                "predicted":predicted_count,"occupied_bins":len(ids),"iterations":iteration,
                                "duration_s":600,"seconds":perf_counter()-started,"nrmse_in_activity_support":
                                float(np.linalg.norm((result-truth)[mask])/np.linalg.norm(truth[mask]))})
                write_json(OUTPUT/"summary.json",report)
                if model=="tof_5bin":
                    render(OUTPUT,grid,truth,images,iteration)
        del ops
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    run()
