"""Streaming physical aggregation and Fisher information for Vision VRP data."""

from dataclasses import dataclass

import cupy as cp
import numpy as np

from ..exp01_motion_modeling.run import clock, rigid

BG=.002
STEP=.5
REFERENCE_COUNT=300_000
# Parameter coordinates are one mm and one degree, respectively.
PARAMETER_SCALE=np.ones(6)
AXIAL_KERNEL=cp.RawKernel(r"""
extern "C" __global__ void planes(const float* x,const int* order,const int* offsets,
 float* output,int groups,int rows,int input_planes,int channels) {
    const long i=(long)blockIdx.x*blockDim.x+threadIdx.x;
    const long batch=(long)rows*groups*channels;
    if(i>=batch) return;
    const int channel=i%channels, group=(i/channels)%groups, row=i/channels/groups;
    double s=0;
    for(int j=offsets[group];j<offsets[group+1];++j) {
        s+=x[((long)row*input_planes+order[j])*channels+channel];
    }
    output[i]=s;
}
""","planes")


@dataclass(frozen=True)
class Grouping:
    name: str
    view_factor: int
    radial_factor: int
    plane: np.ndarray

    @property
    def planes(self):
        return int(self.plane.max())+1

    def ids(self,flat,scanner):
        v,rem=cp.divmod(flat,scanner.nr*scanner.np)
        r,p=cp.divmod(rem,scanner.np)
        nr=(scanner.nr+self.radial_factor-1)//self.radial_factor
        return ((v//self.view_factor*nr+r//self.radial_factor)*self.planes+cp.asarray(self.plane)[p]).astype(cp.int32)

    def vrp_shape(self,scanner):
        return ((scanner.nv+self.view_factor-1)//self.view_factor,
                (scanner.nr+self.radial_factor-1)//self.radial_factor,self.planes)


def table(scanner):
    z=cp.asnumpy(scanner.z)
    rd=scanner.d.end_plane_index-scanner.d.start_plane_index
    fine_z=np.rint(z*1000).astype(int)

    def plane(mid,ring):
        return np.unique(np.stack((mid,ring),axis=1),axis=0,return_inverse=True)[1].astype(np.int32)

    unit=np.arange(scanner.np,dtype=np.int32)
    zbin=lambda mm: np.floor(z/mm+.5).astype(int)
    rings=lambda n: np.sign(rd)*((np.abs(rd)+n-1)//n)
    result=[Grouping("original",1,1,unit)]
    for factor in (2,4,8):
        result.extend((Grouping(f"radial_x{factor}",1,factor,unit),
                       Grouping(f"angular_x{factor}",factor,1,unit)))
    result.extend((Grouping("axial_midpoint",1,1,plane(zbin(8),rd)),
                   Grouping("signed_ring_difference",1,1,plane(fine_z,rings(4))),
                   Grouping("midpoint_ssrb",1,1,plane(zbin(4),np.zeros_like(rd))),
                   Grouping("combined",4,4,plane(zbin(8),rings(8))),
                   Grouping("combined_strong",8,8,plane(zbin(16),rings(16)))))
    return result


class Aggregator:
    def __init__(self,g,scanner):
        self.g=g
        self.scanner=scanner
        self.members=cp.bincount(cp.asarray(g.plane),minlength=g.planes).astype(cp.float32)
        self.order=cp.asarray(np.argsort(g.plane,kind="stable").astype(np.int32))
        self.offset=cp.concatenate((cp.zeros(1,dtype=cp.int32),cp.cumsum(self.members,dtype=cp.int32)))
        self.identity=np.array_equal(g.plane,np.arange(scanner.np))

    def transaxial(self,x):
        v,r=x.shape[:2]
        a,b=self.g.view_factor,self.g.radial_factor
        if a==b==1:
            return x
        if (-v)%a or (-r)%b:
            x=cp.pad(x,[(0,(-v)%a),(0,(-r)%b),*[(0,0)]*(x.ndim-2)])
        shape=(x.shape[0]//a,a,x.shape[1]//b,b,*x.shape[2:])
        return x.reshape(shape).sum(axis=(1,3),dtype=x.dtype)

    def reduce(self,block):
        pooled=cp.ascontiguousarray(self.transaxial(block))
        if self.identity:
            return pooled
        rows=pooled.shape[0]*pooled.shape[1]
        channels=pooled.shape[-1]
        out=cp.empty((*pooled.shape[:2],self.g.planes,channels),dtype=cp.float32)
        AXIAL_KERNEL(((out.size+255)//256,), (256,),
                     (pooled,self.order,self.offset,out,np.int32(self.g.planes),np.int32(rows),
                      np.int32(self.scanner.np),np.int32(channels)))
        return out

    def valid(self,section):
        mask=cp.asarray(self.scanner.d.valid[section],dtype=cp.float32)
        return self.transaxial(mask)[...,None]*self.members


def slabs(scanner,images,reference=None):
    """Project each image on the same LOR slab. Stream synthetic zero outside support."""
    support=cp.zeros(images[0].shape[:2],dtype=cp.bool_)
    for image in images:
        support|=cp.any(image>0,axis=2)
    xy=np.argwhere(cp.asnumpy(support))*scanner.grid.spacing[:2]+scanner.grid.origin[:2]
    radius=np.linalg.norm(xy,axis=1).max()+np.linalg.norm(scanner.grid.spacing[:2])+.01
    mask=scanner.d.valid & (scanner.line_radius<=radius)
    p=scanner.p
    planes=cp.arange(scanner.np)
    for section in p.batches():
        views,rad=np.nonzero(mask[section])
        start,end=scanner.d.coordinates((views+section.start)[:,None],rad[:,None],planes)
        op=scanner.op((start.reshape(-1,3),end.reshape(-1,3)))
        shape=(section.stop-section.start,scanner.nr,scanner.np)
        values=[]
        if reference is not None:
            values.append(cp.asarray(reference[section],dtype=cp.float32))
        for image in images:
            block=cp.zeros(shape,dtype=cp.float32)
            block[views,rad]=op(image).reshape(len(views),-1)
            values.append(block)
        yield section,values


def gram(mu,j):
    weight=cp.where(mu>0,cp.sqrt(cp.maximum(mu,1.e-30)),1.)
    w=cp.where((mu>0)[:,None],j/weight[:,None],0.)
    return cp.asnumpy((w.T@w).astype(cp.float64))


def fisher(scanner,image,center,base,aggregators,stored,local_names):
    start=clock()
    plusminus=[]
    for k in range(6):
        d=np.eye(6)[k]*STEP*PARAMETER_SCALE[k]
        plusminus.extend((scanner.warp(image,rigid(d,center)),scanner.warp(image,rigid(-d,center))))
    result={a.g.name:{"gram":np.zeros((6,6)),"valid_bins":0,"pure_zero_bins":0,
                      "pure_zero_sensitive_bins":0,"density":np.zeros(3),"mass":0.} for a in aggregators}
    local={k:[] for k in local_names}
    scale=(1-BG)*REFERENCE_COUNT/base
    noise=BG*REFERENCE_COUNT/scanner.nvalid
    native_mass=0.
    maps=[]
    for section,vs in slabs(scanner,plusminus,stored):
        ref=vs[0]
        native_mass+=float(ref.sum(dtype=cp.float64))
        block=cp.stack([ref,*[(vs[i]-vs[i+1])/(2*STEP) for i in range(1,13,2)]],axis=-1)
        del vs
        direct=scanner.direct
        maps.append(cp.asnumpy(block[:,:,direct,1:]))
        for aggregation in aggregators:
            x=aggregation.reduce(block)
            valid=aggregation.valid(section)
            entry=result[aggregation.g.name]
            entry["valid_bins"]+=int(cp.count_nonzero(valid))
            mass=float(x[...,0].sum(dtype=cp.float64))
            entry["mass"]+=mass
            np.testing.assert_allclose(mass,float(ref.sum(dtype=cp.float64)),rtol=4e-6,atol=.1)
            base_mu=x[...,0]*np.float32(scale)
            j=x[...,1:].reshape(-1,6)*np.float32(scale)
            zero=(valid>0)&(base_mu==0)
            entry["pure_zero_bins"]+=int(cp.count_nonzero(zero))
            entry["pure_zero_sensitive_bins"]+=int(cp.count_nonzero(zero&(cp.max(cp.abs(x[...,1:]),axis=-1)>0)))
            mu=base_mu+valid*np.float32(noise)
            entry["gram"]+=gram(mu.ravel(),j)
            for k,n in enumerate((30_000,300_000,1_500_000)):
                entry["density"][k]+=float((-cp.expm1(-mu*np.float32(n/REFERENCE_COUNT))).sum(dtype=cp.float64))
            if aggregation.g.name in local:
                local[aggregation.g.name].append(cp.concatenate((mu[...,None],x[...,1:]*np.float32(scale)),axis=-1)
                                                 .reshape(-1,7))
    assert abs(native_mass/base-1)<1e-5
    for entry in result.values():
        np.testing.assert_allclose(entry["mass"],base,rtol=5e-6)
    native=result["original"]
    assert native["valid_bins"]==scanner.nvalid
    for name,entry in result.items():
        # Information of every deterministic Poisson sum is bounded by native information.
        diff=native["gram"]-entry["gram"]
        eig=np.linalg.eigvalsh(diff)
        assert eig.min()>=-8e-5*np.linalg.norm(native["gram"],ord=2)
    local={k:cp.concatenate(v) for k,v in local.items()}
    return result,local,np.concatenate(maps),clock()-start


def toy_validation():
    class Fake:
        nv,nr,np=5,7,6

    g=Grouping("toy",2,4,np.array([0,1,0,2,1,2],dtype=np.int32))
    agg=Aggregator(g,Fake())
    x=np.arange(5*7*6*7,dtype=np.float32).reshape(5,7,6,7)
    exact=np.zeros((3,2,3,7))
    for a,b,c in np.ndindex(x.shape[:3]):
        exact[a//2,b//4,g.plane[c]]+=x[a,b,c]
    actual=cp.asnumpy(agg.reduce(cp.asarray(x)))
    np.testing.assert_array_equal(actual,exact)
    np.testing.assert_array_equal(actual.sum(axis=(0,1,2),dtype=np.float64),x.sum(axis=(0,1,2),dtype=np.float64))
    observed=cp.arange(np.prod(x.shape[:3]),dtype=cp.int32)
    flat=agg.g.ids(observed,Fake())
    grouped=cp.bincount(flat,minlength=np.prod(exact.shape[:3]))
    np.testing.assert_array_equal(cp.asnumpy(grouped).reshape(exact.shape[:3]),cp.asnumpy(
        agg.reduce(cp.ones(x.shape[:3]+(1,),dtype=cp.float32))[...,0]))
    n,j=cp.asarray(x[...,0].ravel()+1),cp.asarray(x[...,1:].reshape(-1,6))
    pooled=cp.asarray(actual).reshape(-1,7)
    good=gram(n,j)-gram(pooled[:,0]+grouped,pooled[:,1:])
    assert np.linalg.eigvalsh(good).min()>-.1
    return {"pool_sums":True,"partial_spatial_edges":True,"poisson_Fisher_data_processing":True}


def compressed_image(scanner,volume,aggregation,scale):
    chunks=[]
    for section,values in slabs(scanner,[volume]):
        x=aggregation.reduce(values[0][...,None])[...,0]
        background=aggregation.valid(section)*np.float32(BG*REFERENCE_COUNT/scanner.nvalid)
        chunks.append((x*np.float32(scale)+background).reshape(-1))
    return cp.concatenate(chunks)
