"""GPU feasibility checks for rigid PET projection and low-dimensional pose estimation."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cupy as cp
import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from configuration import PROJECT, snapshot
from motion import KeyframedMotion, MotionKeyframe, RigidPose, motion_integration_edges, transform_endpoints, warp_volume
from phantom import common_grid
from projection import build_standard_projector, make_lor_projector
from simulation_environment.common import CASES, ENV, read_json, write_json
from ..exp00_detectability.run import pose_list, sync, append_rows
from ..exp00_detectability.followup.run import feature

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/"exp00_detectability"
SOURCE=PROJECT/"simulation_environment/motion/natural/config.json"
COUNTS=(30_000,300_000,1_500_000)
STEPS=(.25,.5,1.)
SEED=2026123101
PARAM=("tx","ty","tz","rx","ry","rz")
FEAT=("x","y","z","xx","yy","zz","xy","xz","yz")
RAW_TO_F=(0,1,2,3,6,8,4,5,7)
FEATURE_SCALE=np.array([1,1,1,100,100,100,100,100,100])
PARAM_SCALE=np.ones(6)
TRAJECTORIES=("sudden","gradual","complex")


def clock():
    sync()
    return perf_counter()


def memory():
    free,total=cp.cuda.runtime.memGetInfo()
    return {"pool_active_bytes":cp.get_default_memory_pool().used_bytes(),
            "pool_reserved_bytes":cp.get_default_memory_pool().total_bytes(),
            "device_used_bytes":total-free}


def vector(pose):
    return np.array((*pose.translation_mm,*pose.rotation_deg))


def rigid(values,center):
    return RigidPose(tuple(values[:3]),tuple(values[3:]),tuple(center))


def f9(raw):
    f,*_=feature(np.atleast_2d(raw))
    return f[:,RAW_TO_F][0]


def support_points(image,grid):
    pts=np.argwhere(image>0)
    rng=np.random.default_rng(SEED)
    subset=pts[rng.choice(len(pts),min(len(pts),8192),replace=False)]
    return subset*grid.spacing+grid.origin


def tre(reference,estimate,points):
    delta=estimate.matrix()-reference.matrix()
    return np.sqrt(np.mean(np.sum((points@delta[:3,:3].T+delta[:3,3])**2,axis=1)))


def nll(mass, mu, y):
    zeros=(mu<=0)&(y>0)
    hits=int(cp.count_nonzero(zeros))
    if hits:
        return np.inf,hits,int(y[zeros].sum())
    return float(mass-cp.dot(y.astype(cp.float64),cp.log(mu.astype(cp.float64)))),0,0


def fixture():
    p,_=build_standard_projector()
    xp=p.xp
    shape=(21,21,21)
    origin=xp.asarray([-20,-20,-20.],dtype=xp.float32,device=p.device)
    q=cp.indices(shape)-10
    image=cp.exp(-((q[0]-2)/4.)**2-((q[1]+1)/5.)**2-(q[2]/3.)**2).astype(cp.float32)
    image[cp.sum(q*q,axis=0)>70]=0
    angles=np.linspace(0,np.pi,36,endpoint=False)
    ang,r,z=np.meshgrid(angles,np.linspace(-29,29,31),[-12,-6,0,6,12],indexing="ij")
    norm=np.stack((np.cos(ang),np.sin(ang),np.zeros_like(ang)),axis=-1)
    direction=np.stack((-np.sin(ang),np.cos(ang),np.zeros_like(ang)),axis=-1)
    midpoint=norm*r[...,None]
    midpoint[...,2]=z
    a,b=[cp.asarray((midpoint+s*90*direction).reshape(-1,3),dtype=cp.float32) for s in (-1,1)]
    def op(a,b):
        return make_lor_projector(a,b,shape,(2,2,2),origin)
    nominal=op(a,b)
    sens=nominal.adjoint(cp.ones(len(a),dtype=cp.float32))
    outputs={}
    for name,x in (("identity",[0]*6),("integer",[0,0,2,0,0,0]),("sub_voxel",[0,0,.7,0,0,0]),
                   ("rotate",[0,0,0,4,3,6]),("combined",[1,2,.5,3,-4,5]),
                   ("clipping",[0,0,40,0,0,0])):
        pose=rigid(x,(1,2,-2))
        mat=pose.matrix()
        np.testing.assert_allclose(mat[:3,:3]@pose.center_mm+mat[:3,3],np.asarray(pose.center_mm)+x[:3],atol=1e-12)
        moved=warp_volume(image,pose,(2,2,2),(-20,-20,-20))
        pa=nominal(moved)
        aa,bb=(transform_endpoints(s,np.linalg.inv(mat)) for s in (a,b))
        pb=op(aa,bb)(image)
        reverse=op(bb,aa)(image)
        rel=lambda u,v:float(cp.linalg.norm(u-v)/cp.maximum(cp.linalg.norm(u),1e-8))
        y=cp.random.default_rng(SEED).poisson(pa*8)
        valid=y>0
        dense=nll(float((pa*8).sum(dtype=cp.float64)),pa[valid]*8,y[valid])[0]
        sparse=nll(8*float(cp.sum(sens*moved,dtype=cp.float64)),op(a[valid],b[valid])(moved)*8,y[valid])[0]
        outputs[name]={"relative_A_B":rel(pa,pb),"reversal":rel(pb,reverse),"dense":dense,"sparse":sparse,
                       "activity_ratio":float(moved.sum()/image.sum())}
        if name=="combined":
            wrong=op(transform_endpoints(a,mat),transform_endpoints(b,mat))(image)
            outputs[name]["wrong_direction"]=rel(pa,wrong)
    assert outputs["identity"]["relative_A_B"]<1e-6
    assert outputs["integer"]["relative_A_B"]<1e-6
    assert outputs["clipping"]["activity_ratio"]==0
    assert all(v["reversal"]<1e-5 for v in outputs.values())
    assert all(abs(v["dense"]-v["sparse"])<2e-5*max(1,abs(v["dense"])) for v in outputs.values())
    assert outputs["combined"]["relative_A_B"]<outputs["combined"]["wrong_direction"]
    return outputs


def gaussian_fixture():
    """Compare A/B against continuous line integrals on two image grids."""
    p,_=build_standard_projector()
    angle,rad,z=np.meshgrid(np.linspace(0,np.pi,48,endpoint=False),np.arange(-16.,17.,2.),[-9.,0.,9.])
    midpoint=np.stack((np.cos(angle)*rad,np.sin(angle)*rad,z),axis=-1).reshape(-1,3)
    d=np.stack((-np.sin(angle),np.cos(angle),.15*np.cos(2*angle)),axis=-1).reshape(-1,3)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    pose=RigidPose((2.,-3.,1.),(5.,-7.,9.),(1.,2.,-2.))
    inverse=np.linalg.inv(pose.matrix())
    sigma=np.array([4.5,7.,6.])
    source_center=np.array([2.,-1.,3.])
    dref=d@inverse[:3,:3].T/sigma
    off=(midpoint@inverse[:3,:3].T+inverse[:3,3]-source_center)/sigma
    a=np.sum(dref*dref,axis=1)
    b=np.sum(dref*off,axis=1)
    truth=np.sqrt(2*np.pi/a)*np.exp(-.5*(np.sum(off*off,axis=1)-b*b/a))
    endpoints=tuple(cp.asarray(midpoint+sign*100*d,dtype=cp.float32) for sign in (-1,1))
    e_ref=tuple(transform_endpoints(x,inverse) for x in endpoints)
    summary={}
    for step in (2.,1.):
        n=int(80/step)+1
        origin=(-40.,)*3
        coords=cp.indices((n,n,n),dtype=cp.float32)*step-40
        img=cp.exp(-.5*sum(((coords[i]-source_center[i])/sigma[i])**2 for i in range(3))).astype(cp.float32)
        origin_device=cp.asarray(origin,dtype=cp.float32)
        a=cp.asnumpy(make_lor_projector(*endpoints,img.shape,(step,)*3,origin_device)(
            warp_volume(img,pose,(step,)*3,origin)))
        b=cp.asnumpy(make_lor_projector(*e_ref,img.shape,(step,)*3,origin_device)(img))
        summary[str(step)]={"A_relative_l2":float(np.linalg.norm(a-truth)/np.linalg.norm(truth)),
                            "B_relative_l2":float(np.linalg.norm(b-truth)/np.linalg.norm(truth))}
    return summary


class Scanner:
    def __init__(self):
        self.p,_=build_standard_projector()
        self.p.view_batch_size=8
        self.grid=common_grid()
        self.d=self.p.lor_descriptor
        self.nv,self.nr,self.np=self.p.out_shape
        self.v,self.r=np.nonzero(self.d.valid)
        self.nvalid=len(self.v)*self.np
        self.sens=cp.asarray(nib.load(ENV/"phantoms/sensitivity.nii.gz").get_fdata(dtype=np.float32),order="C")
        coord=np.load(ENV/"reports/detector_and_vrp_coordinates.npz")
        xy=coord["endpoints_mm"][0,:,:2]
        mid=(xy[coord["start_crystal"]]+xy[coord["end_crystal"]])/2
        mid[~self.d.valid]=0
        self.xy=cp.asarray(mid,dtype=cp.float64)
        self.z=cp.asarray(coord["axial_midpoint_mm"],dtype=cp.float64)
        self.rd=np.abs(self.d.start_plane_index-self.d.end_plane_index)
        self.radius=coord["signed_radial_mm"]
        # Exact closest transverse distance of the physical line to isocenter.
        start_xy=xy[coord["start_crystal"]]
        end_xy=xy[coord["end_crystal"]]
        dx,dy=np.moveaxis(end_xy-start_xy,-1,0)
        self.line_radius=np.abs(start_xy[...,0]*dy-start_xy[...,1]*dx)/np.maximum(np.hypot(dx,dy),1)
        self.basis=cp.stack([cp.ones_like(self.z),self.z,self.z*self.z],axis=1).astype(cp.float32)
        self.batchsize=8
        rng=np.random.default_rng(SEED)
        n=300_000
        trans=rng.integers(len(self.v),size=n)
        plane=rng.integers(self.np,size=n)
        self.probe=((self.v[trans]*self.nr+self.r[trans])*self.np+plane).astype(np.int32)
        self.direct=int(np.argmin(np.abs(cp.asnumpy(self.z))+1000*self.rd))
        self.figure_idx=((self.v*self.nr+self.r)*self.np+self.direct).astype(np.int32)
        self.probe_end=self.endpoints(self.probe)
        self.fig_end=self.endpoints(self.figure_idx)

    def endpoints(self, flat):
        v, rem=np.divmod(np.asarray(flat),self.nr*self.np)
        r,p=np.divmod(rem,self.np)
        return self.d.coordinates(v,r,cp.asarray(p))

    def op(self,endpoints):
        return make_lor_projector(*endpoints,self.p.in_shape,self.grid.spacing,self.p.img_origin)

    def warp(self,image,pose):
        return cp.ascontiguousarray(warp_volume(image,pose,self.grid.spacing,self.grid.origin))

    def mass(self,image):
        return float(cp.sum(self.sens*image,dtype=cp.float64))

    def subset_coordinates(self,flat):
        flat=cp.asarray(flat)
        v,rem=cp.divmod(flat,self.nr*self.np)
        r,p=cp.divmod(rem,self.np)
        return self.xy[v,r,0],self.xy[v,r,1],self.z[p]

    def feature_sample(self,idx,n):
        x,y,z=self.subset_coordinates(idx)
        raw=cp.stack([n.sum(),*((n*q).sum() for q in (x,y,z,x*x,x*y,x*z,y*y,y*z,z*z))])
        return f9(cp.asnumpy(raw))

    def spread(self,fields):
        x,y=self.xy[...,0],self.xy[...,1]
        a,b,c=cp.moveaxis(fields,-1,0)
        return cp.asnumpy(cp.stack([a.sum(),(a*x).sum(),(a*y).sum(),b.sum(),(a*x*x).sum(),(a*x*y).sum(),
                                    (b*x).sum(),(a*y*y).sum(),(b*y).sum(),c.sum()]))

    def full(self,image=None,*,cached=None,distribution=False,dense_datasets=(),block_groups=None,on_block=None):
        """Stream valid VRP slabs; optionally retain a compact sampling distribution."""
        fields=cp.empty((self.nv,self.nr,3),dtype=cp.float64)
        cdf,indices=[],[]
        offset=0.
        mass=0.
        t=clock()
        if cached is None:
            occupied_xy=np.argwhere(cp.asnumpy(cp.any(image>0,axis=2)))
            support=occupied_xy*self.grid.spacing[:2]+self.grid.origin[:2]
            radial_bound=np.linalg.norm(support,axis=1).max()+np.linalg.norm(self.grid.spacing[:2])+.01
            accepted=self.d.valid & (self.line_radius<=radial_bound)
            axial_planes=cp.arange(self.np)
        for section in self.p.batches():
            if cached is not None:
                block=cp.asarray(cached[section])
            else:
                view,rad=np.nonzero(accepted[section])
                start,end=self.d.coordinates((view+section.start)[:,None],rad[:,None],axial_planes)
                op=self.op((start.reshape(-1,3),end.reshape(-1,3)))
                block=cp.zeros((section.stop-section.start,self.nr,self.np),dtype=cp.float32)
                block[view,rad]=op(image).reshape(len(view),-1)
                del op,start,end
            mass+=float(block.sum(dtype=cp.float64))
            fields[section]=(block.reshape(-1,self.np)@self.basis).reshape(block.shape[:2]+(3,))
            if on_block is not None:
                on_block(section,block)
            if distribution:
                arr=block.ravel()
                pos=cp.flatnonzero(arr>0)
                if len(pos):
                    cum=cp.cumsum(arr[pos],dtype=cp.float64)
                    cum+=offset
                    offset=float(cum[-1])
                    cdf.append(cum)
                    indices.append((pos+section.start*self.nr*self.np).astype(cp.int32))
            if block_groups is not None:
                for dataset,mask,local in block_groups.get(section.start,()):
                    dense_datasets[dataset][mask]=block.ravel()[local]
        raw=self.spread(fields)
        raw[0]=mass
        sampler=None
        if distribution:
            sampler=(cp.concatenate(indices),cp.concatenate(cdf))
            np.testing.assert_allclose(offset,raw[0],rtol=8e-6)
        seconds=clock()-t
        return raw,sampler,seconds


def sample(scanner,sampler,expected,rng,background=0.):
    idx,cdf=sampler
    total=float(cdf[-1])
    signal=rng.poisson(expected)
    u=cp.asarray(np.minimum(rng.random(signal)*total,np.nextafter(total,0)))
    occupied=idx[cp.searchsorted(cdf,u)]
    if background:
        num=rng.poisson(background)
        v=rng.integers(len(scanner.v),size=num)
        p=rng.integers(scanner.np,size=num)
        occupied=cp.concatenate((occupied,cp.asarray(((scanner.v[v]*scanner.nr+scanner.r[v])*scanner.np+p).astype(np.int32))))
    bins,counts=cp.unique(occupied,return_counts=True)
    return cp.asnumpy(bins),counts


def inspect_trajectory(center,points):
    cfg=read_json(SOURCE)
    output={}
    for name in TRAJECTORIES:
        path=KeyframedMotion([MotionKeyframe(**f) for f in cfg["scenarios"][name]["keyframes"]],center_mm=center)
        exported=np.load(SOURCE.parent/"trajectories"/f"{name}_transforms.npz")
        assert np.allclose([path(t).matrix() for t in exported["time_s"][::30]],exported["T_ref_to_scanner"][::30])
        if not (SOURCE.parent/"animations"/f"brainweb_{name}.gif").is_file():
            raise FileNotFoundError("Restored GIF is missing")
        t=exported["time_s"]
        m=exported["T_ref_to_scanner"]
        diff=m-np.eye(4)
        mu=points.mean(axis=0)
        cov=np.cov(points,rowvar=False,bias=True)
        disp=np.einsum("tij,jk,tik->t",diff[:,:3,:3],cov,diff[:,:3,:3])+np.sum(
            (diff[:,:3,:3]@mu+diff[:,:3,3])**2,axis=1)
        times=[0.,60.,float(t[disp.argmax()]),15.,30.,45.]
        moving=[(lo,hi) for lo,hi in zip(path.keyframes[:-1],path.keyframes[1:])
                if not np.allclose(vector(path(lo.time_s)),vector(path(hi.time_s)))]
        if name in ("sudden","complex"):
            a,b=moving[0]
            times += [a.time_s,(a.time_s+b.time_s)/2,b.time_s]
        output[name]=(path,sorted(set(times)),(moving[0][0].time_s+moving[0][1].time_s)/2)
    return output


def rows_accuracy(scanner,image,pose,case,info,sample):
    t=clock()
    moved=scanner.warp(image,pose)
    warp_s=clock()-t
    t=clock()
    a=scanner.op(scanner.probe_end)(moved)
    a_s=clock()-t
    t=clock()
    endpoints=tuple(transform_endpoints(x,np.linalg.inv(pose.matrix())) for x in scanner.probe_end)
    trans_s=clock()-t
    t=clock()
    b=scanner.op(endpoints)(image)
    b_s=clock()-t
    a,b=map(cp.asnumpy,(a,b))
    flat=scanner.probe
    v,rest=np.divmod(flat,scanner.nr*scanner.np)
    r,p=np.divmod(rest,scanner.np)
    z=cp.asnumpy(scanner.z)[p]
    radial=np.abs(scanner.radius[v,r])
    rd=scanner.rd[p]
    groups=[("all","all",np.ones(len(a),bool))]
    for label,val,edges in (("radial_mm",radial,[0,30,60,100,160,500]),
                            ("axial_midpoint_mm",z,[-140,-80,-40,0,40,80,140]),
                            ("ring_difference",rd,[0,8,16,32,48,64,80])):
        groups += [(label,f"[{lo},{hi})",(lo<=val)&(val<hi)) for lo,hi in zip(edges[:-1],edges[1:])]
    rows=[]
    for axis,band,keep in groups:
        u,w=a[keep],b[keep]
        norm=np.linalg.norm(u)
        error=u-w
        mass=float(u.sum(dtype=np.float64))
        rows.append({"phantom":case,**info,"group":axis,"band":band,"valid_lors":len(u),
                     "relative_l2":float(np.linalg.norm(error)/norm) if norm else np.nan,
                     "nrmse_peak":float(np.sqrt(np.mean(error**2))/u.max()) if norm else np.nan,
                     "count_weighted_l1":float(np.abs(error).sum()/mass) if mass else np.nan,
                     "relative_total_difference":float(w.sum(dtype=np.float64)/mass-1) if mass else np.nan,
                     "a_positive_b_zero_fraction":float(np.mean(w[u>0]==0)) if mass else np.nan,
                     "c_unsupported_fraction":"","reference_signal_bins":int((u>0).sum())})
    if sample:
        pa=scanner.op(scanner.fig_end)(moved)
        pb=scanner.op(tuple(transform_endpoints(x,np.linalg.inv(pose.matrix())) for x in scanner.fig_end))(image)
        aa=np.zeros((scanner.nv,scanner.nr),np.float32)
        bb=aa.copy()
        aa[scanner.v,scanner.r]=cp.asnumpy(pa)
        bb[scanner.v,scanner.r]=cp.asnumpy(pb)
        np.savez_compressed(sample,a=aa,b=bb,reference=cp.asnumpy(image[:,:,80]),moved=cp.asnumpy(moved[:,:,80]))
    return rows,{"phantom":case,"section":"A","pose":info["pose"],"warp_s":warp_s,"dense_projection_s":"",
                 "sensitivity_s":"","endpoint_transform_s":trans_s,"projection_s":a_s+b_s,"likelihood_s":"",
                 "total_s":warp_s+trans_s+a_s+b_s,**memory()}


def timing(case,section,pose,**times):
    keys=("warp_s","dense_projection_s","sensitivity_s","endpoint_transform_s","projection_s","likelihood_s","total_s")
    return {"phantom":case,"section":section,"pose":pose,**{k:times.get(k,"") for k in keys},**memory()}


def likelihoods(scanner,image,base,center,case,output,ref_sampler,rng):
    # Fixed candidate grid and independent observations at four declared poses.
    truths={"stationary":(0,0),"translation":(5,0),"rotation":(0,5),"combined":(5,5)}
    candidates=sorted(set([(z,0) for z in range(-5,11)]+[(0,r) for r in range(-5,11)]
                          +[(z,r) for z in (0,3,5,7,10) for r in (0,3,5,7,10)]))
    full_points={(0,0),(3,0),(5,0),(0,5),(5,5)}
    datasets=[]
    for truth,(z,r) in truths.items():
        if truth=="stationary":
            sampler=ref_sampler
        else:
            pose=rigid([0,0,z,r,0,0],center)
            _,sampler,ts=scanner.full(scanner.warp(image,pose),distribution=True)
            append_rows(output/"runtime_memory.csv",[timing(case,"B observation precompute",truth,dense_projection_s=ts,total_s=ts)])
        for count in COUNTS:
            for fraction in (0.,.002):
                idx,y=sample(scanner,sampler,count*(1-fraction)*float(sampler[1][-1])/base,rng,
                             background=count*fraction)
                datasets.append({"truth":truth,"target":count,"background_fraction":fraction,"idx":idx,"y":y,
                                 "gt_z_mm":z,"gt_rx_deg":r})
        del sampler
    flat,inverse=np.unique(np.concatenate([r["idx"] for r in datasets]),return_inverse=True)
    e=scanner.endpoints(flat)
    occupied=scanner.op(e)
    group=defaultdict(list)
    n=0
    for d in datasets:
        d["shared"]=cp.asarray(inverse[n:n+len(d["idx"])])
        n+=len(d["idx"])
    block_stride=scanner.nr*scanner.np
    for start in range(0,scanner.nv,scanner.p.view_batch_size):
        lo,hi=np.searchsorted(flat,[start*block_stride,(start+scanner.p.view_batch_size)*block_stride])
        group[start]=[(0,slice(lo,hi),flat[lo:hi]-start*block_stride)]
    for z,r in candidates:
        pose=rigid([0,0,z,r,0,0],center)
        t=clock()
        warped=scanner.warp(image,pose)
        w=clock()-t
        t=clock()
        mass=scanner.mass(warped)
        s=clock()-t
        t=clock()
        a=occupied(warped)
        a_s=clock()-t
        t=clock()
        ep=tuple(transform_endpoints(x,np.linalg.inv(pose.matrix())) for x in e)
        trans=clock()-t
        t=clock()
        b=scanner.op(ep)(image)
        b_s=clock()-t
        del ep
        if (z,r) in full_points:
            buf=cp.empty(len(flat),dtype=cp.float32)
            raw,_,dense_s=scanner.full(warped,dense_datasets=(buf,),block_groups=group)
            dense_mass=raw[0]
            np.testing.assert_allclose(dense_mass,mass,rtol=3e-5)
            delta=float(cp.max(cp.abs(a-buf)))
            assert delta<3e-4
        else:
            dense_s=""
            dense_mass=buf=None
            delta=None
        rows=[]
        t=clock()
        for d in datasets:
            q=d["shared"]
            count,bf=d["target"],d["background_fraction"]
            gain=count*(1-bf)/base
            bg=count*bf/scanner.nvalid
            total=gain*mass+bg*scanner.nvalid
            av,bv=a[q],b[q]
            la,za,ea=nll(total,gain*av+bg,d["y"])
            lb,zb,eb=nll(total,gain*bv+bg,d["y"])
            ld,zd,ed=("",None,None) if buf is None else nll(gain*dense_mass+bg*scanner.nvalid,gain*buf[q]+bg,d["y"])
            error=ld-la if buf is not None and np.isfinite(ld) and np.isfinite(la) else ""
            if buf is not None:
                assert zd==za
                if error!="":
                    assert abs(error)<2e-5*count
            rows.append({"phantom":case,**{k:v for k,v in d.items() if k not in ("idx","shared","y")},
                         "z_mm":z,"rx_deg":r,"observed":int(d["y"].sum()),"occupied_lors":len(q),
                         "dense_nll":ld,"exact_sparse_nll":la,"hybrid_nll":lb,
                         "dense_minus_exact":error,"exact_zero_lors":za,"hybrid_zero_lors":zb,
                         "exact_zero_events":ea,"hybrid_zero_events":eb,
                         "artificial_hybrid_zeros":int(cp.count_nonzero((av>0)&(bv<=0))),
                         "exact_total_mean":total,"dense_max_occupied_projection_delta":delta})
        l=clock()-t
        append_rows(output/"likelihood_comparison.csv",rows)
        append_rows(output/"runtime_memory.csv",[
            timing(case,"B exact sparse",f"z{z}_rx{r}",warp_s=w,sensitivity_s=s,projection_s=a_s,likelihood_s=l,total_s=w+s+a_s+l),
            timing(case,"B hybrid sparse",f"z{z}_rx{r}",warp_s=w,sensitivity_s=s,endpoint_transform_s=trans,
                   projection_s=b_s,likelihood_s=l,total_s=w+s+trans+b_s+l),
            *([timing(case,"B dense streaming",f"z{z}_rx{r}",warp_s=w,dense_projection_s=dense_s,
                       likelihood_s=l,total_s=w+dense_s+l)] if dense_s!="" else [])])
        cp.get_default_memory_pool().free_all_blocks()


def calibration(scanner,image,center,case,output,ref_sampler,rng,base):
    jac={}
    scale=FEATURE_SCALE[:,None]/PARAM_SCALE[None,:]
    for step in STEPS:
        matrix=[]
        for k in range(6):
            values=[]
            for sign in (-1,1):
                x=np.zeros(6)
                x[k]=sign*step
                raw,_,time=scanner.full(scanner.warp(image,rigid(x,center)))
                values.append(f9(raw))
                append_rows(output/"runtime_memory.csv",[timing(case,"C finite difference",f"{k}_{sign*step}",
                                                                  dense_projection_s=time,total_s=time)])
            matrix.append((values[1]-values[0])/(2*step))
        jac[step]=np.array(matrix).T
    baseline=jac[.5]
    for step,j in jac.items():
        sv=np.linalg.svd(j/scale,compute_uv=False)
        assert np.linalg.matrix_rank(j/scale)==6
        append_rows(output/"feature_jacobian.csv",[
            {"phantom":case,"step_mm_deg":step,"feature":f,"parameter":p,"jacobian":j[i,k],
             "scaled_jacobian":j[i,k]/scale[i,k]} for i,f in enumerate(FEAT) for k,p in enumerate(PARAM)])
        append_rows(output/"jacobian_analysis.csv",[
            {"phantom":case,"step_mm_deg":step,"rank":6,"condition_number":sv[0]/sv[-1],
             "relative_difference_vs_half_step":np.linalg.norm((j-baseline)/scale)/np.linalg.norm(baseline/scale),
             **{f"sv_{i+1}":v for i,v in enumerate(sv)}}])
    fits={}
    t=clock()
    for count in COUNTS:
        values=[]
        for _ in range(64):
            a,ya=sample(scanner,ref_sampler,count,rng)
            b,yb=sample(scanner,ref_sampler,count,rng)
            values.append((scanner.feature_sample(a,ya),scanner.feature_sample(b,yb)))
        a,b=np.asarray(values).transpose(1,0,2)
        fits[str(count)]={
            "independent_noisy":np.cov(((b-a)/FEATURE_SCALE).T).tolist(),
            "noise_free":np.cov((b/FEATURE_SCALE).T).tolist(),
        }
    ts=clock()-t
    append_rows(output/"runtime_memory.csv",[timing(case,"C H0 covariance precompute","static_64_per_count",total_s=ts)])
    write_json(output/"calibration.json",{"jacobian":baseline.tolist(),"h0_scaled_covariance":fits,
                                         "per_count_h0_pairs":64,"reference_projection_integral":base})


def load_single_axis(case,output):
    table=PILOT/"followup"/"feature_analysis.csv"
    import csv
    rows=[]
    with table.open() as f:
        for r in csv.DictReader(f):
            if r["phantom"]!=case or r["representation"]!="original" or r["family"] not in ("rotation","translation"):
                continue
            if r["split"]=="noise_free" or (r["split"]=="motion" and int(r["target"]) in COUNTS):
                p=np.zeros(6)
                p["XYZ".index(r["axis"])+3*(r["family"]=="rotation")]=float(r["amplitude"])
                a,b=[np.array([float(r[f"{j}_{k}"]) for k in FEAT]) for j in ("a","b")]
                rows.append(observation(case,"single_axis",r["pose"],None,p,int(r["target"]),a,b,int(r["seed"]),
                                        "replayed Exp. 0 observed features"))
    append_rows(output/"observations.csv",rows)


def observation(case,kind,name,time,pose,count,ref,moved,seed,source,**extra):
    return {"phantom":case,"kind":kind,"pose":name,"time_s":"" if time is None else time,"target":count,
            "seed":seed,"source":source,
            **{f"gt_{k}":x for k,x in zip(PARAM,pose,strict=True)},
            **{f"a_{k}":x for k,x in zip(FEAT,ref,strict=True)},
            **{f"b_{k}":x for k,x in zip(FEAT,moved,strict=True)},
            "frame_start_s":extra.get("frame_start_s",""),"frame_end_s":extra.get("frame_end_s",""),
            "intraframe_rms_tre_mm":extra.get("intraframe_rms_tre_mm",""),
            "intraframe_max_tre_mm":extra.get("intraframe_max_tre_mm",""),
            "midpoint_gt":extra.get("midpoint_gt",""),"projection_runtime_s":extra.get("projection_runtime_s","")}


def dynamic(scanner,image,base,center,case,output,ref_sampler,ref_feature,trajectories,points,rng):
    load_single_axis(case,output)
    tasks=[]
    for name,(path,times,midpoint) in trajectories.items():
        tasks.extend(("temporal_instant",name,t,path(t),None) for t in times)
        tasks.extend(("temporal_integrated",name,midpoint,path(midpoint),width) for width in (.1,1.,5.))
    # Additional independent combined static perturbations inside the local range.
    combined=np.random.default_rng(SEED+8).uniform(-1,1,(8,6))*np.array([4,4,5,4,4,4])
    tasks.extend(("independent_combined",f"combined_{i}",None,rigid(x,center),None) for i,x in enumerate(combined))
    for kind,name,t,pose,width in tasks:
        started=clock()
        extra={}
        if width is None:
            warped=scanner.warp(image,pose)
            p=vector(pose)
        else:
            a,b=t-width/2,t+width/2
            edges=motion_integration_edges(trajectories[name][0],[a,b],min(.1,width/4))
            mids=(edges[:-1]+edges[1:])/2
            weight=np.diff(edges)/width
            path=trajectories[name][0]
            warped=cp.zeros_like(image)
            all_pose=[path(tt) for tt in mids]
            for w,q in zip(weight,all_pose):
                warped+=np.float32(w)*scanner.warp(image,q)
            rotations=Rotation.from_matrix([p.matrix()[:3,:3] for p in all_pose])
            mean_rotation=rotations.mean(weights=weight).as_euler("xyz",degrees=True)
            p=np.r_[weight@np.asarray([q.translation_mm for q in all_pose]),mean_rotation]
            mean=rigid(p,center)
            displacement=np.array([tre(q,mean,points) for q in all_pose])
            extra=dict(frame_start_s=a,frame_end_s=b,intraframe_rms_tre_mm=np.sqrt(weight@(displacement**2)),
                       intraframe_max_tre_mm=displacement.max(),midpoint_gt=" ".join(map(str,vector(pose))))
        count_levels=COUNTS if width is None else (int(300_000*width),)
        if np.allclose(p,0,rtol=0,atol=1e-12) and width is None:
            sampler=ref_sampler
            f=ref_feature
        else:
            print(case,kind,name,t,width,flush=True)
            moments,sampler,elapsed=scanner.full(warped,distribution=True)
            f=f9(moments)
            np.testing.assert_allclose(moments[0],scanner.mass(warped),rtol=3e-5)
        rt=clock()-started
        extra["projection_runtime_s"]=rt
        records=[observation(case,kind,name,t,p,0,ref_feature,f,0,"image-warp A",**extra)]
        for count in count_levels:
            for repeat in range(3 if width is None else 5):
                seed=int(rng.integers(0,2**32))
                g=np.random.default_rng(seed)
                a,ya=sample(scanner,ref_sampler,count,g)
                b,yb=sample(scanner,sampler,count*float(sampler[1][-1])/base,g)
                records.append(observation(case,kind,name,t,p,count,scanner.feature_sample(a,ya),
                                            scanner.feature_sample(b,yb),seed,"image-warp A, paired independent draws",**extra))
                # Retain a single integrated-frame draw for local sparse refinement.
                if width is not None and repeat==0:
                    np.savez_compressed(output/f"events_{name}_{count}.npz",idx=b,y=cp.asnumpy(yb),seed=seed)
        append_rows(output/"observations.csv",records)
        del sampler
        cp.get_default_memory_pool().free_all_blocks()


def run(case,output):
    env=snapshot()
    assert read_json(ENV/"reports/environment_validation.json")["configuration"]==env
    center=env["phantom"]["rotation_center_mm"]
    cfg=read_json(PILOT/"config.json")
    output.mkdir(parents=True,exist_ok=False)
    t=clock()
    scanner=Scanner()
    image_nii=nib.load(ENV/"phantoms"/case/"activity.nii.gz")
    np.testing.assert_allclose(image_nii.affine,scanner.grid.affine,atol=1e-6)
    native=image_nii.get_fdata(dtype=np.float32)
    points=support_points(native,scanner.grid)
    np.save(output/"tre_points.npy",points)
    image=cp.asarray(native,order="C")
    frozen=np.load(ENV/"projections"/case/"reference_vrp.npy",mmap_mode="r")
    moments,ref_sampler,_=scanner.full(cached=frozen,distribution=True)
    base=moments[0]
    np.testing.assert_allclose(base,scanner.mass(image),rtol=3e-5)
    ref_feature=f9(moments)
    append_rows(output/"runtime_memory.csv",[timing(case,"shared precompute","scanner, cached reference, sensitivity",total_s=clock()-t)])
    trajectories=inspect_trajectory(center,points)
    checks=[(info,pose) for info,pose in pose_list(cfg,center)]
    for name,(path,times,_) in trajectories.items():
        checks.extend(({"family":"trajectory","axis":"","amplitude":float(np.linalg.norm(vector(path(t)))),
                        "pose":f"{name}_{t:.8f}"},path(t)) for t in times)
    rng=np.random.default_rng(SEED+CASES.index(case))
    figure=output/"projection_example.npz"
    for info,pose in checks:
        rows,rt=rows_accuracy(scanner,image,pose,case,info,figure if info["pose"]=="translation_Z_+5" else None)
        append_rows(output/"modeling_accuracy.csv",rows)
        append_rows(output/"runtime_memory.csv",[rt])
    print(case,"A complete",flush=True)
    likelihoods(scanner,image,base,center,case,output,ref_sampler,rng)
    print(case,"B complete",flush=True)
    calibration(scanner,image,center,case,output,ref_sampler,rng,base)
    print(case,"C calibration complete",flush=True)
    dynamic(scanner,image,base,center,case,output,ref_sampler,ref_feature,trajectories,points,rng)
    write_json(output/"complete.json",{"status":"PASS","case":case})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom",choices=CASES,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.phantom,args.output)
