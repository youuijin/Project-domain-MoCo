"""Screen fixed disjoint Vision layouts and project their common refinements."""
import argparse
import json
from time import perf_counter

import cupy as cp
import numpy as np

from ..contrastive_projection_representation_pilot.poses import matrix
from ..contrastive_projection_representation_pilot.prepare import modified_shepp_logan
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner
from ..motion_information_preservation_pilot.common import SCALE, full_matrix
from ..motion_information_preservation_pilot.project import axial_pair, fisher, warp
from .common import CACHE, CFG, CKPT, OUT, PILOT1, PILOT2, emit, save_json

PROFILES = {
    "B1_angular": (16, 16, 18, 3),
    "B2_radial": (8, 48, 12, 3),
    "B3_axial": (8, 24, 24, 3),
    "B4_oblique": (8, 24, 12, 6),
    "B5_joint": (12, 24, 12, 4),
    "B6_joint_axial": (12, 16, 24, 3),
}
POOL = cp.RawKernel(r"""
extern "C" __global__ void group_projection(const float* values,const int* rows,const int* vr,
  const unsigned char* reverse,const int* ap,float* pooled,int plane_count,int axial_cells,int size) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if (i>=size || values[i]<=0.f) return;
 int row=rows[i/plane_count];
 int p=reverse[row]*plane_count+i%plane_count;
 atomicAdd(pooled+vr[row]*axial_cells+ap[p],values[i]);
}
""", "group_projection")


def layouts(scanner):
    old = dict(np.load(PILOT1 / "checkpoints/scanner_geometry.npz"))
    xy = cp.asnumpy(scanner.d.endpoints)[0, :, :2]
    start = xy[scanner.d.start_in_ring_index]
    end = xy[scanner.d.end_in_ring_index]
    middle, direction = (start + end) / 2, end - start
    center = np.argmin(np.where(scanner.d.valid, np.linalg.norm(middle, axis=-1), np.inf), axis=1)
    central = direction[np.arange(scanner.nv), center]
    angle = np.mod(np.arctan2(central[:, 0], -central[:, 1]), np.pi)
    theta = np.arctan2(direction[..., 0], -direction[..., 1])
    signed_radius = (middle[..., 0] * np.cos(theta) + middle[..., 1] * np.sin(theta)) * np.where(
        old["reverse"].reshape(scanner.nv, scanner.nr), -1, 1)
    axial = cp.asnumpy(scanner.z)
    slope = scanner.d.end_plane_index - scanner.d.start_plane_index
    output = {}
    for idx, name in enumerate(("B0_coarse", "Bfine")):
        output[name] = {key: old[f"{key}{idx}"] for key in ("vr", "ap", "shape", "radial", "axial", "oblique")}
    for name, (views, radial, z, oblique) in PROFILES.items():
        r_cut = np.linspace(-120, 120, radial - 1)
        z_cut = np.linspace(-128, 128, z - 1)
        sign_cut = {3: (-8, 9), 4: (-16, 0, 16), 6: (-28, -12, 0, 12, 28)}[oblique]
        vr = np.floor(angle[:, None] * views / np.pi).astype(int) * radial + np.digitize(signed_radius, r_cut)
        ap = np.stack([np.digitize(axial, z_cut) * oblique + np.digitize(sign * slope, sign_cut) for sign in (1, -1)])
        mids = lambda e: (np.r_[2*e[0]-e[1],e] + np.r_[e,2*e[-1]-e[-2]])/2
        output[name] = dict(vr=vr.ravel().astype(np.int32), ap=ap.astype(np.int32),
                            shape=np.array([views,radial,z,oblique]),radial=mids(r_cut),
                            axial=mids(z_cut),oblique=mids(np.array(sign_cut)))
    for name, value in output.items():
        path = CKPT / f"geometry_{name}.npz"
        np.savez_compressed(path, reverse=old["reverse"], nr=old["nr"], np=old["np"],
                           **{f"{k}0":v for k,v in value.items()})
    return old["reverse"], output


def joint(a,b):
    """Refine two disjoint partitions into common atoms without a native-LOR table."""
    row, vr = np.unique(np.stack((a["vr"],b["vr"]),axis=1),axis=0,return_inverse=True)
    axis, ap = np.unique(np.stack((a["ap"].ravel(),b["ap"].ravel()),axis=1),axis=0,return_inverse=True)
    sizes = [int(np.prod(x["shape"][2:])) for x in (a,b)]
    marginal = [(row[:,i,None]*sizes[i]+axis[None,:,i]).astype(np.int32).ravel() for i in range(2)]
    return dict(vr=vr.astype(np.int32),ap=ap.reshape(a["ap"].shape).astype(np.int32),
                shape=np.array([len(row),len(axis)])), marginal


class Project:
    def __init__(self,scanner,reverse,geometry):
        self.s = scanner
        self.reverse = cp.asarray(reverse,dtype=cp.uint8)
        self.geometry = [(name, cp.asarray(g["vr"]),cp.asarray(g["ap"]),int(np.prod(g["shape"])),
                          int(np.prod(g["shape"][2:])) if len(g["shape"])==4 else int(g["shape"][1]))
                         for name,g in geometry.items()]
        self.peak=0.

    def run(self,images,base,step=None):
        s=self.s
        support=cp.any(cp.stack([cp.any(v>0,axis=2) for v in images]),axis=0)
        xy=np.argwhere(cp.asnumpy(support))*s.grid.spacing[:2]+s.grid.origin[:2]
        radius=np.linalg.norm(xy,axis=1).max()+np.linalg.norm(s.grid.spacing)
        accepted=s.d.valid&(s.line_radius<=radius)
        output={name:cp.zeros((len(images),size),dtype=cp.float32) for name,_,_,size,_ in self.geometry}
        native=np.zeros((3,6,6))
        floors=(0.,CFG["pool_floor"],.001)
        planes=cp.arange(s.np)
        for section in s.p.batches():
            view,rad=np.nonzero(accepted[section])
            if not len(view):
                continue
            view+=section.start
            ends=s.d.coordinates(view[:,None],rad[:,None],planes)
            op=s.op(tuple(x.reshape(-1,3) for x in ends))
            block=cp.stack([op(im) for im in images])*(CFG["nominal_rate"]/base)
            if step is not None:
                derivative=(block[2::2]-block[1::2]).T/(2*step)
                mean=block[0]
                union=cp.any(block>0,axis=0)
                for i,floor in enumerate(floors):
                    mask=mean>0 if floor==0 else union
                    d=derivative[mask]/cp.sqrt(cp.maximum(mean[mask],floor))[:,None]
                    native[i]+=cp.asnumpy(d.T@d)
            rows=cp.asarray(view*s.nr+rad,dtype=cp.int32)
            for name,vr,ap,_,nz in self.geometry:
                for i,values in enumerate(block):
                    POOL(((values.size+255)//256,),(256,),
                         (values,rows,vr,self.reverse,ap,output[name][i],np.int32(s.np),np.int32(nz),np.int32(values.size)))
            free,total=cp.cuda.runtime.memGetInfo()
            self.peak=max(self.peak,(total-free)/2**20)
        observed={name:cp.asnumpy(v) for name,v in output.items()}
        actual=[s.mass(v)*CFG["nominal_rate"]/base for v in images]
        for name,v in observed.items():
            np.testing.assert_allclose(v.sum(1,dtype=np.float64),actual,rtol=2e-4,err_msg=name)
        return observed,native


def screen(scanner,reverse,geom,poses):
    candidates=Project(scanner,reverse,geom)
    rows=[]
    cases=[("development","brainweb04",i,scanner.image) for i in CFG["pool_development_anchors"]]
    cases += [("holdout","brainweb04",i,scanner.image) for i in CFG["pool_holdout_anchors"]]
    cases += [("holdout","shepp_logan",120,modified_shepp_logan(scanner.grid))]
    eligible=[k for k in geom if k!="Bfine"]
    selected=None
    for split,phantom,i,image in cases:
        if split=="holdout" and selected is None:
            decision=[]
            for layout in eligible:
                v=[float(r["generalized_1"]) for r in rows if r["split"]=="development" and
                    r["layout"]==layout and r["step_mm"]==.25 and r["floor"]==CFG["pool_floor"]]
                decision.append((float(np.median(v)),layout))
            selected=[k for _,k in sorted(decision,reverse=True) if k!="B0_coarse"][:2]
            save_json("pooling_selection.json",dict(selected=selected,ranking=sorted(decision,reverse=True),uses_holdout=False))
        for step in ((.25,.5) if split=="development" else (.25,)):
            target=CACHE/f"fisher_{phantom}_{i}_{step}.npz"
            if not target.exists():
                frames=[warp(scanner,image,p) for p in [poses[i],*axial_pair(poses[i],step)]]
                grouped,reference=candidates.run(frames,scanner.mass(image),step=step)
                np.savez(target,**grouped,native=reference)
            with np.load(target) as data:
                for n,floor in enumerate((0.,CFG["pool_floor"],.001)):
                    native=data["native"][n]
                    tag=dict(split=split,phantom=phantom,pose_id=i,step_mm=step,floor=floor)
                    rows.append(full_matrix(tag|dict(layout="native"),native,native))
                    for layout in geom:
                        g=data[layout].astype(float)
                        info=fisher(g[0],(g[2::2]-g[1::2]).T/(2*step),floor,np.any(g>0,axis=0))
                        rows.append(full_matrix(tag|dict(layout=layout,total_retention=np.trace(info)/np.trace(native)),
                                                info,native))
        emit("fisher_retention.csv",rows)
        print("Fisher",split,phantom,i,flush=True)
    for name,item in geom.items():
        selected_vr=item["vr"].reshape(scanner.nv,scanner.nr)[scanner.d.valid]
        flags=reverse.reshape(scanner.nv,scanner.nr)[scanner.d.valid]
        covered=[]
        for sign in (False,True):
            ap=np.unique(item["ap"][int(sign)])
            covered.extend((np.unique(selected_vr[flags==sign])[:,None]*int(np.prod(item["shape"][2:]))+ap).ravel())
        candidates_row=dict(layout=name,cells=int(np.prod(item["shape"])),valid_cells=len(np.unique(covered)),
            scanner_valid_lors=int(scanner.nvalid),angle_cells=int(item["shape"][0]),radial_cells=int(item["shape"][1]),
            axial_cells=int(item["shape"][2]),obliqueness_cells=int(item["shape"][3]),
            selected=name in selected,input_bytes=int(np.prod(item["shape"]))*4,
            lookup_bytes=(CKPT/f"geometry_{name}.npz").stat().st_size)
        with (CACHE/f"layout_{name}.json").open("w") as f:
            json.dump(candidates_row,f)
    emit("pooling_layout_comparison.csv",[json.loads(f.read_text()) for f in sorted(CACHE.glob("layout_*.json"))])
    return candidates.peak


def training_cache(scanner,reverse,geom,poses):
    splits=json.loads((PILOT1/"data_split_audit.json").read_text())
    selected=json.loads((OUT/"pooling_selection.json").read_text())["selected"]
    joints={}
    for name in selected:
        combined,marginals=joint(geom["B0_coarse"],geom[name])
        joints[name]=combined
        np.savez(CACHE/f"marginals_{name}.npz",base=marginals[0],selected=marginals[1])
    projector=Project(scanner,reverse,joints)
    cases = [("brainweb04",scanner.image,[*splits["splits"]["train"],*splits["splits"]["validation"],*splits["splits"]["test"],*splits["splits"]["composition"]]),
             ("shepp_logan",modified_shepp_logan(scanner.grid),splits["splits"]["test"])]
    for name,image,ids in cases:
        base=scanner.mass(image)
        for j,i in enumerate(ids):
            path=CACHE/f"joint_{name}_{i}.npz"
            if not path.exists():
                values,_=projector.run([warp(scanner,image,poses[i])],base)
                np.savez_compressed(path,**{k:v[0] for k,v in values.items()})
                if j%12==0:
                    print("Common atoms",name,j+1,len(ids),flush=True)
    dev=[]
    with np.load(PILOT2/"training_cache/development.npz") as data:
        labels=data["labels"]
    for i,params in zip((0,12,24,36,48,60),labels,strict=True):
        path=CACHE/f"joint_dev_{i}.npz"
        if not path.exists():
            values,_=projector.run([warp(scanner,scanner.image,matrix(p/SCALE)@poses[i]) for p in params],scanner.base)
            np.savez_compressed(path,**values)
    return projector.peak


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("screen","cache"))
    args=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    CKPT.mkdir(exist_ok=True)
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    s=AcquisitionScanner("brainweb",{"view_batch_size":CFG["projection_view_batch"]})
    reverse,geom=layouts(s)
    poses=np.load(PILOT1/"training_cache/transforms.npy")
    start=perf_counter()
    peak=(screen if args.phase=="screen" else training_cache)(s,reverse,geom,poses)
    save_json(f"pool_{args.phase}_resources.json",dict(wall_s=perf_counter()-start,device_peak_mib=peak))


if __name__=="__main__":
    main()
