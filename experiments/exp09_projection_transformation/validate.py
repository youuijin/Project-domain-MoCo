"""Stage the physical transform, reference table and independent accuracy tests."""
import argparse
from pathlib import Path

import cupy as cp
from cupyx.scipy.ndimage import map_coordinates, spline_filter
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from motion import warp_volume
from projection import make_lor_projector
from simulation_environment.common import ENV, write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import Scanner, clock, memory, rigid
from .geometry import checks, endpoints, inverse, line_coordinates

HERE = Path(__file__).resolve().parent
POSES = {"identity":np.zeros(6)}
for i, name in enumerate(("tx","ty","tz","rx","ry","rz")):
    POSES[name] = np.eye(6)[i]*5
POSES.update(combined=np.array([3.,-4,5,-3,4,5]), boundary=np.array([-8.,7,-10,8,-8,9]))
METHODS = ("nearest","linear","cubic","scattered")
SEED = 920717
COARSE_STEPS = (144,2.,3.,.035)
FINE_STEPS = (288,1.,1.5,.0175)


def save(name, rows):
    if name=="runtime_memory":
        fields=("stage","phantom","pose","n","method","seconds","table_bytes",
                "pool_active_bytes","pool_reserved_bytes","device_used_bytes")
        rows=[{key:row.get(key,"") for key in fields} for row in rows]
    if name=="geometry_validation":
        for row in rows:
            for key in ("structural_invalid_vr","gap_neighbor_probe","axial_edge_probe"):
                row.setdefault(key,"")
    append_rows(HERE/(name+".csv"),rows)


class Table:
    def __init__(self, op, image, limits, steps, support):
        self.support=cp.asarray(support,dtype=cp.float32)
        self.outer=None
        angles, dr, dz, dk=steps
        self.spacing=np.array([np.pi/angles,dr,dz,dk],dtype=np.float32)
        self.shape=(angles,*[2*int(np.ceil(extent/step))+1 for extent,step in zip(limits,self.spacing[1:])])
        self.origin=np.array([0.,*[-(n//2)*h for n,h in zip(self.shape[1:],self.spacing[1:])]],dtype=np.float32)
        self.data=cp.empty((angles+6,*self.shape[1:]),dtype=cp.float32)
        step=270000
        flat=self.data[3:-3].reshape(-1)
        shape=self.shape
        for start in range(0,flat.size,step):
            index=cp.arange(start,min(start+step,flat.size))
            multi=cp.stack(cp.unravel_index(index,shape),axis=1)
            q=multi.astype(cp.float32)*cp.asarray(self.spacing)+cp.asarray(self.origin)
            flat[start:start+len(q)]=op(endpoints(q))(image)
        # (theta + pi, -radial, z, -slope) is the same unoriented line.
        self.data[:3]=self.data[-6:-3,::-1,:,::-1]
        self.data[-3:]=self.data[3:6,::-1,:,::-1]
        self.coefficients=None

    def cubic(self):
        self.coefficients=spline_filter(self.data,order=3,output=cp.float32,mode="mirror")

    def query(self,q,method):
        h=(q-cp.asarray(self.origin))/cp.asarray(self.spacing)
        covered=cp.all((h[:,1:]>=0)&(h[:,1:]<=cp.asarray(self.shape[1:])-1),axis=1)
        # Certified zeros use the reference voxel support box padded for Joseph interpolation.
        axis=cp.stack((cp.cos(q[:,0]),cp.sin(q[:,0]),q[:,3]),axis=1)
        p=cp.stack((-q[:,1]*axis[:,1],q[:,1]*axis[:,0],q[:,2]),axis=1)
        denom=cp.where(cp.abs(axis)>1e-7,axis,1.)
        t=(self.support[:,None,:]-p)/denom
        parallel=cp.abs(axis)<=1e-7
        outside=cp.any(parallel&((p<self.support[0])|(p>self.support[1])),axis=1)
        miss=outside|(cp.max(cp.where(parallel,-cp.inf,cp.min(t,axis=0)),axis=1)>
                      cp.min(cp.where(parallel,cp.inf,cp.max(t,axis=0)),axis=1))
        h[:,0]+=3
        order={"nearest":0,"linear":1,"cubic":3}[method]
        data=self.coefficients if order==3 else self.data
        pred=map_coordinates(data,h.T,order=order,mode="nearest",prefilter=False)
        pred=cp.where(miss,0.,cp.where(covered,cp.maximum(pred,0.),cp.nan))
        if self.outer is not None:
            missing=~cp.isfinite(pred)
            if bool(cp.any(missing)):
                pred[missing],covered[missing],miss[missing]=self.outer.query(q[missing],"linear")
        return pred,covered,miss


def support_box(image, spacing, origin):
    found=cp.argwhere(image>0)
    bounds=cp.asnumpy(cp.stack((found.min(axis=0)-2,found.max(axis=0)+2)))
    return bounds*np.asarray(spacing)+np.asarray(origin)


def bank_query(tree, values, q, scales):
    dq, index=tree.query(cp.asnumpy(q)/scales,k=12,workers=4)
    w=1/np.maximum(dq,1e-5)**3
    return cp.asarray((values[index]*w).sum(axis=1)/w.sum(axis=1),dtype=cp.float32)


def draw(scanner,n,rng, radial=None):
    keep=np.ones(len(scanner.v),bool) if radial is None else scanner.line_radius[scanner.v,scanner.r]<radial
    trans=rng.choice(np.flatnonzero(keep),size=n)
    plane=rng.integers(scanner.np,size=n)
    return ((scanner.v[trans]*scanner.nr+scanner.r[trans])*scanner.np+plane).astype(np.int32)


def relative(a,b):
    den=float(cp.linalg.norm(a))
    return float(cp.linalg.norm(a-b))/den if den else np.nan


def measure(teacher,pred,keep):
    a,b=teacher[keep],pred[keep]
    mass=float(a.sum(dtype=cp.float64))
    return dict(relative_l2=relative(a,b),count_weighted_l1=float(cp.abs(a-b).sum(dtype=cp.float64))/mass if mass else np.nan,
                signed_count_error=float(b.sum(dtype=cp.float64))/mass-1 if mass else np.nan,
                positive_to_zero=int(cp.sum((a>0)&(b<=0))),teacher_positive=int(cp.sum(a>0)),
                zero_to_positive=int(cp.sum((a==0)&(b>0))),evaluated=int(keep.sum()))


def evaluate(stage, phantom, op, warp, image, center, table, end, native=None, groups=None, poses=None):
    setup=clock()
    table.cubic()
    save("runtime_memory",[dict(stage=stage,phantom=phantom,method="cubic_setup",seconds=clock()-setup,**memory())])
    if native is not None:
        setup=clock()
        samples=cp.asnumpy(line_coordinates(*native))
        amplitudes=cp.asnumpy(op(native)(image))
        scales=np.array([.035,3.,4.,.045])
        mirrored=samples*np.array([1,-1,1,-1])
        mapped=np.concatenate((samples,mirrored+[-np.pi,0,0,0],mirrored+[np.pi,0,0,0]))
        tree=cKDTree(mapped/scales)
        values=np.tile(amplitudes,3)
        save("runtime_memory",[dict(stage=stage,phantom=phantom,method="native_scattered_setup",seconds=clock()-setup,**memory())])
    for name,pose in (poses or POSES).items():
        info=dict(stage=stage,phantom=phantom,pose=name,n=len(end[0]))
        t=clock()
        a=op(end)(warp(image,pose))
        save("runtime_memory",[dict(**info,method="image_warp_project",seconds=clock()-t,**memory())])
        t=clock()
        transformed=inverse(end,pose,center)
        b=op(transformed)(image)
        q=line_coordinates(*transformed)
        save("runtime_memory",[dict(**info,method="inverse_lor_exact",seconds=clock()-t,**memory())])
        denom=float(b.sum(dtype=cp.float64))
        for band,subset in (groups or {"all":cp.ones(len(q),dtype=bool)}).items():
            save("interpolation_accuracy",[dict(**info,band=band,method="image_warp_vs_inverse",**measure(b,a,subset))])
        def predict(coords,method):
            if method=="scattered":
                guess=bank_query(tree,values,coords,scales)
                _,coverage,zero=table.query(coords,"nearest")
                return cp.where(zero,0.,cp.where(coverage,guess,cp.nan)),coverage,zero
            return table.query(coords,method)
        for method in METHODS if native is not None else METHODS[:-1]:
            t=clock()
            pred,covered,cert= predict(q,method)
            save("runtime_memory",[dict(**info,method=method,seconds=clock()-t,**memory())])
            finite=cp.isfinite(pred)
            for band,subset in (groups or {"all":cp.ones(len(q),dtype=bool)}).items():
                keep=finite&subset
                missed=(~finite)&subset
                band_mass=float(b[subset].sum(dtype=cp.float64))
                save("interpolation_accuracy",[dict(**info,band=band,method=method,**measure(b,pred,keep))])
                save("support_coverage",[dict(**info,band=band,method=method,
                     evaluated=int(subset.sum()),inside_grid=int((covered&subset).sum()),
                     certified_outside_zero=int((~covered&cert&subset).sum()),unsupported=int(missed.sum()),
                     unsupported_teacher_positive=int(cp.sum(missed&(b>0))),
                     unsupported_mass_fraction=float(b[missed].sum(dtype=cp.float64))/band_mass if band_mass else np.nan)])
        if name in ("identity","combined","boundary"):
            for axis,d in enumerate(np.eye(6)*.25):
                moved=[inverse(end,pose+sign*d,center) for sign in (1,-1)]
                bc=[op(e)(image) for e in moved]
                ac=[op(end)(warp(image,pose+sign*d)) for sign in (1,-1)]
                target=(bc[0]-bc[1])/.5
                different=[line_coordinates(*e) for e in moved]
                for method in (*METHODS,"image_warp_vs_inverse"):
                    if method=="scattered" and native is None:
                        continue
                    rates=ac if method=="image_warp_vs_inverse" else [predict(c,method)[0] for c in different]
                    ok=cp.isfinite(rates[0])&cp.isfinite(rates[1])
                    derivative=(rates[0]-rates[1])/.5
                    save("derivative_validation",[dict(**info,axis=axis,method=method,n_finite=int(ok.sum()),
                         relative_l2=relative(target[ok],derivative[ok]),teacher_norm=float(cp.linalg.norm(target[ok])),
                         signed_mass_derivative_error=float(cp.sum(derivative[ok]-target[ok],dtype=cp.float64)))])
        if name=="combined":
            np.savez_compressed(HERE/f"{stage}_{phantom}_preview.npz",teacher=cp.asnumpy(b),warp=cp.asnumpy(a),
                                linear=cp.asnumpy(table.query(q,"linear")[0]),cubic=cp.asnumpy(table.query(q,"cubic")[0]),
                                q=cp.asnumpy(q),image=cp.asnumpy(image[:,:,image.shape[2]//2]))


def small():
    rng=np.random.default_rng(SEED)
    shape=(56,56,48)
    spacing=np.array([2.,2.,2.],dtype=np.float32)
    origin=-(np.array(shape)-1)*spacing/2
    x,y,z=cp.ogrid[:shape[0],:shape[1],:shape[2]]
    x,y,z=[j*spacing[i]+origin[i] for i,j in enumerate((x,y,z))]
    image=cp.ascontiguousarray((((x/38)**2+(y/31)**2+(z/37)**2)<1).astype(cp.float32)+
                              .7*((((x-11)/9)**2+((y+8)/11)**2+((z-8)/15)**2)<1))
    def op(ab):
        return make_lor_projector(*ab,shape,spacing,origin)
    def warp(img,pose):
        return cp.ascontiguousarray(warp_volume(img,rigid(pose,np.zeros(3)),spacing,origin))
    coords=cp.asarray(rng.uniform([0,-65,-55,-.4],[np.pi,65,55,.4],size=(20000,4)),dtype=cp.float32)
    end=endpoints(coords,100)
    save("geometry_validation",list(checks(end,POSES,np.zeros(3),"small")))
    t=clock()
    table=Table(op,image,(64,70,.70),(90,2,2,.04),support_box(image,spacing,origin))
    save("runtime_memory",[dict(stage="small",phantom="ellipsoids",method="reference_table",
         seconds=clock()-t,table_bytes=table.data.nbytes,**memory())])
    evaluate("small","ellipsoids",op,warp,image,np.zeros(3),table,end)
    import csv
    with (HERE/"interpolation_accuracy.csv").open() as stream:
        rows=[r for r in csv.DictReader(stream) if r["stage"]=="small" and r["method"]=="cubic"]
    ok=max(float(r["relative_l2"]) for r in rows)<.12
    write_json(HERE/"small_complete.json",dict(passed=ok,gate="all small geometry cubic relative L2 < 0.12"))
    if not ok:
        raise RuntimeError("small geometry interpolation gate failed")


def vision(fine=False):
    s=Scanner()
    rng=np.random.default_rng(SEED+1)
    idx=draw(s,100000,rng)
    end=s.endpoints(idx)
    native=None if fine else s.endpoints(draw(s,260000,rng,radial=170))
    stage="Vision600_fine" if fine else "Vision600"
    v, rem=np.divmod(idx,s.nr*s.np)
    r, plane=np.divmod(rem,s.np)
    near_gap=np.zeros_like(s.d.valid)
    for offset in (-1,1):
        near_gap|=~np.roll(s.d.valid,offset,axis=1)
    z_mid=cp.asnumpy(s.z)[plane]
    ang=line_coordinates(*end)[:,0]
    geom=list(checks(tuple(x[:18000] for x in end),POSES,s.grid.center,"Vision600"))
    for row in geom:
        row.update(structural_invalid_vr=int((~s.d.valid).sum()),gap_neighbor_probe=int(near_gap[v,r].sum()),
                   axial_edge_probe=int((np.abs(z_mid)>100).sum()))
    if not fine:
        save("geometry_validation",geom)
    bands={"all":cp.ones(len(idx),dtype=bool),"angular_seam":(ang<.04)|(ang>cp.pi-.04),
           "gap_neighbor":cp.asarray(near_gap[v,r]),"edge_axial":cp.asarray(np.abs(z_mid)>100),
           "large_obliqueness":cp.asarray(s.rd[plane]>50)}
    for phantom in ("brainweb","shepp_logan"):
        img=cp.asarray(nib.load(ENV/"phantoms"/phantom/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
        support=support_box(img,s.grid.spacing,s.grid.origin)
        t=clock()
        table=Table(s.op,img,(150,165,.70),FINE_STEPS if fine else COARSE_STEPS,support)
        save("runtime_memory",[dict(stage=stage,phantom=phantom,method="reference_table",seconds=clock()-t,
             table_bytes=table.data.nbytes,**memory())])
        evaluate(stage,phantom,s.op,lambda a,p:s.warp(a,rigid(p,s.grid.center)),img,s.grid.center,table,end,native,bands,
                 {k:POSES[k] for k in ("identity","combined","boundary")} if fine else None)
        print(phantom,"projection validation complete",flush=True)
        del table
        cp.get_default_memory_pool().free_all_blocks()
    write_json(HERE/("fine_complete.json" if fine else "vision_complete.json"),
               dict(passed=True,probes=len(idx),native_anchors=0 if fine else len(native[0])))


def fine():
    vision(fine=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("small","vision","fine"))
    globals()[parser.parse_args().stage]()
