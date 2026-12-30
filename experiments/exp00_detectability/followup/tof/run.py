"""Paired five-bin TOF versus collapsed non-TOF on the existing Vision 600."""

import argparse
from pathlib import Path
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np
import parallelproj_core

from configuration import snapshot
from motion import warp_volume
from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import CASES, ENV, read_json, write_json
from ...run import HERE as PILOT, Projection, append_rows, geometry_coordinates, pose_list, seed_batch, sync
from ..run import feature

HERE = Path(__file__).resolve().parent
WIDTH_MM = 48.
FWHM_PS = 214.
SIGMA_MM = (.299792458 / 2) * FWHM_PS / np.sqrt(8*np.log(2))
TEMP_BINS = 11
POSES = {"static", "translation_X_+5", "translation_Z_+5", "translation_Z_+10",
         "rotation_X_+5", "rotation_X_+10", "rotation_Z_+5"}
COUNTS = (30_000, 300_000, 1_500_000)


class TofProjection(Projection):
    """Compressed positive (LOR, TOF) bins in the pilot's four-view profiles."""

    def __init__(self, shape, display_planes):
        super().__init__(shape, display_planes)
        self.width *= 5
        self.display = np.zeros((len(display_planes), shape[0], shape[1], 5), dtype=np.float32)
        self.tof_mass = np.zeros(5)
        self.error_mass = self.missing_mass = self.peak_relative = 0.

    def __setitem__(self, section, block):
        self.display[:, section] = cp.asnumpy(block[:, :, self.display_planes]).transpose(2, 0, 1, 3)
        pad = (4-len(block), (-self.nr)%4)
        if any(pad):
            block = cp.pad(block, ((0,pad[0]), (0,pad[1]), (0,0), (0,0)))
        groups = self.width//80
        grouped = block.reshape(4,groups,4,self.planes,5).transpose(3,1,0,2,4).reshape(self.planes,self.width)
        positive = grouped>0
        self.length.append(cp.count_nonzero(positive,axis=1).astype(cp.int32))
        cdf = cp.cumsum(grouped,axis=1,dtype=cp.float64)
        self.cdf.append(cdf[positive])
        self.slots.append(cp.nonzero(positive)[1].astype(cp.int16))
        self.total += float(cdf[:,-1].sum())
        self.positive += len(self.slots[-1])
        self.tof_mass += cp.asnumpy(block.sum(axis=(0,1,2),dtype=cp.float64))


def project(p, volume, display_planes):
    data = TofProjection(p.out_shape, display_planes)
    image = cp.ascontiguousarray(cp.asarray(volume,dtype=cp.float32))
    sigma = cp.asarray([SIGMA_MM],dtype=cp.float32)
    offset = cp.zeros(1,dtype=cp.float32)
    desc = p.lor_descriptor
    planes = cp.arange(desc.num_planes)
    for section in p.batches():
        views = p.views[section]
        v,r = np.nonzero(desc.valid[views])
        start,end = desc.coordinates(views[v,None],r[:,None],planes)
        start,end = start.reshape(-1,3),end.reshape(-1,3)
        raw = cp.empty((len(start),TEMP_BINS),dtype=cp.float32)
        parallelproj_core.joseph3d_tof_sino_fwd(
            start,end,image,p.img_origin,p.voxel_size,raw,WIDTH_MM,sigma,offset,TEMP_BINS,4.,
            stream=cp.cuda.get_current_stream().ptr)
        exact = cp.empty(raw.shape[:-1],dtype=cp.float32)
        parallelproj_core.joseph3d_fwd(start,end,image,p.img_origin,p.voxel_size,exact,
                                      stream=cp.cuda.get_current_stream().ptr)
        collapsed = cp.concatenate((raw[...,:4].sum(axis=-1,keepdims=True),
                                    raw[...,4:7],raw[...,7:].sum(axis=-1,keepdims=True)),axis=-1)
        mass = collapsed.sum(axis=-1)
        data.error_mass += float(cp.abs(mass-exact).sum(dtype=cp.float64))
        data.missing_mass += float(exact[mass==0].sum(dtype=cp.float64))
        delta=cp.abs(mass-exact)/cp.maximum(exact,1e-3)
        data.peak_relative=max(data.peak_relative,float(delta.max()))
        # Roundoff correction keeps the LOR margin the original non-TOF rate.
        collapsed *= (exact/cp.where(mass>0,mass,1))[...,None]
        block = cp.zeros((len(views),desc.num_rad,desc.num_planes,5),dtype=cp.float32)
        block[v,r] = collapsed.reshape(len(v),desc.num_planes,5)
        data[section] = block
    data.finish()
    if data.missing_mass/data.total>1e-7 or data.error_mass/data.total>1e-5:
        raise RuntimeError("TOF integration failed to preserve the non-TOF LOR margins")
    return data


def midpoint_geometry(geometry, coordinates):
    mid,_,z=geometry_coordinates(geometry,coordinates)
    ends=coordinates["endpoints_mm"]
    delta=ends[0,coordinates["end_crystal"],:2]-ends[0,coordinates["start_crystal"],:2]
    delta[~coordinates["geometry_valid_vr"]]=0
    nv,nr,planes=geometry["sinogram_shape"]
    gv,gr=(nv+3)//4,(nr+3)//4
    delta=np.pad(delta,((0,gv*4-nv),(0,gr*4-nr),(0,0)))
    delta=delta.reshape(gv,4,gr,4,2).transpose(0,2,1,3,4).reshape(gv,gr*16,2)
    rings=ends[:,0,2]
    nrings=len(rings)
    assert nrings**2==planes
    dz=(rings[None,:]-rings[:,None]).ravel()
    np.testing.assert_allclose(cp.asnumpy(z),((rings[None,:]+rings[:,None])/2).ravel(),atol=1e-5)
    return mid,cp.asarray(delta,dtype=cp.float32),z,cp.asarray(dz,dtype=cp.float32)


def pairs(kernel,a,b,seeds,scale,geom):
    active=cp.flatnonzero(a.present|b.present).astype(cp.int32)
    result=[]
    for offset in range(0,len(seeds),3):
        batch=cp.asarray(seeds[offset:offset+3],dtype=cp.uint64)
        out=cp.empty((56,len(batch),len(active)),dtype=cp.float64)
        n=len(batch)*len(active)
        kernel(((n+127)//128,), (128,),
               (a.cdf,a.slots,a.offsets,b.cdf,b.slots,b.offsets,active,np.int32(len(active)),
                np.int32(a.planes),np.int32(a.width),*geom,np.float64(WIDTH_MM),np.float64(scale),
                batch,np.int32(len(batch)),out))
        result.append(cp.asnumpy(out.sum(axis=2)).T)
    return np.concatenate(result)


def records(values,seeds,common):
    features={}
    for model,j in (("non_tof",16),("tof_5bin",36)):
        a,b=values[:,j:j+10],values[:,j+10:j+20]
        fa,*_=feature(a)
        fb,*_=feature(b)
        features[model]=fb-fa
    count_a,count_b=values[:,16],values[:,26]
    np.testing.assert_array_equal(values[:,36],count_a)
    np.testing.assert_array_equal(values[:,46],count_b)
    for index,(rep,model) in enumerate((("original","non_tof"),("original","tof_5bin"),
                                        ("pooling","non_tof"),("pooling","tof_5bin"))):
        loss,joint,a,b=values[:,index*4:index*4+4].T
        total=count_a+count_b
        deviance=2*np.log(2)*total-loss
        delta=features[model]
        for i,seed in enumerate(seeds):
            yield {**common,"representation":rep,"model":model,"seed":int(seed),
                   "count_a":int(count_a[i]),"count_b":int(count_b[i]),"deviance":deviance[i],
                   "normalized_deviance":deviance[i]/total[i],"jaccard":joint[i]/(a[i]+b[i]-joint[i]),
                   **{f"delta_{k}":v for k,v in zip(("x","y","z","xx","xy","xz","yy","yz","zz"),delta[i],strict=True)}}


def run(case,output,smoke):
    from ..run import HERE as FOLLOWUP
    geom = read_json(ENV/"reports"/"geometry.json")
    env = snapshot()
    assert read_json(ENV/"reports"/"environment_validation.json")["configuration"]==env
    p,_=build_standard_projector()
    assert geom["model"]=="vision600" and tuple(geom["sinogram_shape"])==p.out_shape
    p.view_batch_size=4
    cfg=read_json(PILOT/"config.json")
    coords=np.load(ENV/"reports"/"detector_and_vrp_coordinates.npz")
    data=midpoint_geometry(geom,coords)
    display=[geom["example_plane_by_signed_rd"][str(rd)] for rd in (0,8)]
    paths = (PILOT/"pairwise.cu", FOLLOWUP/"kernel.cu", HERE/"pairwise.cu")
    kernel=cp.RawKernel("\n".join(f.read_text() for f in paths),"follow_tof",options=("--std=c++17",))
    kernel.compile()
    grid=common_grid()
    phantom=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
    np.testing.assert_array_equal(phantom.affine,grid.affine)
    activity=phantom.get_fdata(dtype=np.float32)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"config.json",{"phantom":case,"tof_bins":5,"bin_internal_edges_mm":[-72,-24,24,72],
                                     "bin_display_centers_mm":[-96,-48,0,48,96],
                                     "temporary_integration_bins":TEMP_BINS,"time_fwhm_ps":FWHM_PS,
                                     "sigma_mm":SIGMA_MM,"scanner":env["scanner"],"smoke":smoke,
                                     "seed":cfg["seed"],"true_rate_per_s":env["simulation"]["reference_true_rate_counts_per_s"]})
    for j,(pose,rigid) in enumerate(pose_list(cfg,tuple(env["phantom"]["rotation_center_mm"]))):
        if pose["pose"] not in ({"static","rotation_X_+5"} if smoke else POSES):
            continue
        print(case,pose["pose"],flush=True)
        time=perf_counter()
        pr=project(p,activity if not j else warp_volume(activity,rigid,grid.spacing,grid.origin),display)
        if not j:
            ref=pr
        elapsed=perf_counter()-time
        if pose["pose"] in {"static","rotation_X_+5"} and not smoke:
            np.savez_compressed(output/f"{pose['pose']}_planes.npz",planes=pr.display,total=pr.total)
        append_rows(output/"projection_validation.csv",[{**pose,"total":pr.total,
                    "relative_l1_before_roundoff_correction":pr.error_mass/pr.total,
                    "relative_missing_mass":pr.missing_mass/pr.total,"peak_bin_relative_error":pr.peak_relative,
                    **{f"tof{k}_fraction":x/pr.total for k,x in enumerate(pr.tof_mass)},
                    "seconds":elapsed,"reserved_gpu_bytes":cp.get_default_memory_pool().total_bytes()}])
        for level,target in enumerate(COUNTS):
            if smoke and level!=0: continue
            splits=[("calibration",0,120),("test",1,120)] if not j else [("motion",2,32)]
            for split,sid,n in splits:
                if smoke: n=4
                seeds=seed_batch(cfg,case,level,sid+301,j,n)
                raw=pairs(kernel,ref,pr,seeds,target/ref.total,data)
                append_rows(output/"pair_scores.csv",list(records(raw,seeds,
                            {"phantom":case,**pose,"split":split,"target":target})))
        sync()
        del pr
        cp.get_default_memory_pool().free_all_blocks()
    write_json(output/"complete.json",{"status":"PASS","smoke":smoke})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phantom",choices=CASES,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    run(args.phantom,args.output,args.smoke)
