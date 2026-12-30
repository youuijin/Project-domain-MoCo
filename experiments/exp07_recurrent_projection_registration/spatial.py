"""Physical projection grids and a non-learned correspondence gate."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import cupy as cp
from simulation_environment.common import ENV, write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid, sample
from ..exp02_projection_compression.compression import slabs,gram
from ..exp04_accelerated_estimation.run import Case, metric
from ..exp03_conventional_comparison.run import make_reference

HERE=Path(__file__).resolve().parent
SEED=72027
LAYOUTS=((8,8,16,3),(16,6,8,5),(32,3,4,5))
PRIMARY=LAYOUTS[1]
COUNTS=(30000,300000,1500000)


class Grid:
    def __init__(self,s,spec):
        self.s=s
        a,r,z,o=spec
        c=np.load(ENV/"reports/detector_and_vrp_coordinates.npz")
        self.angular=(np.asarray(c["central_view_angle_mod_180_deg"]).reshape(-1)*a/180).astype(int)%a
        assert self.angular.shape==(s.nv,)
        theta=np.deg2rad(c["central_view_angle_mod_180_deg"])
        radius_sign=np.where(np.cos(np.deg2rad(c["oriented_normal_deg"])-theta[:,None])>=0,1,-1)
        radius=c["signed_radial_mm"]*radius_sign
        xy=c["endpoints_mm"][0,:,:2]
        raw=xy[c["end_crystal"]]-xy[c["start_crystal"]]
        direction=np.stack((np.sin(theta),-np.cos(theta)),axis=1)
        signs=np.sign(np.sum(raw*direction[:,None,:],axis=2))
        valid=c["geometry_valid_vr"]
        self.flip=np.array([int(signs[v,valid[v]][0]<0) for v in range(s.nv)])
        assert np.all((signs[valid]<0)==np.broadcast_to(self.flip[:,None],valid.shape)[valid])
        self.rad=np.digitize(radius,np.arange(-120,121,r))
        self.ax=np.digitize(cp.asnumpy(s.z),np.arange(-128,129,z))
        cuts=(-8,9) if o==3 else (-24,-8,9,25)
        self.ob=np.stack([np.digitize(sign*c["signed_ring_difference"],cuts) for sign in (1,-1)])
        self.shape=(a,len(np.arange(-120,121,r))+1,
                    len(np.arange(-128,129,z))+1,o)
        self.size=int(np.prod(self.shape))
        self.nz=self.shape[2]*o
        self.vr=cp.asarray(self.angular[:,None]*self.shape[1]+self.rad,dtype=cp.int32)
        self.ap=cp.asarray(self.ax[None,:]*o+self.ob,dtype=cp.int32)
        self.flip_device=cp.asarray(self.flip)
        self.ax_mat=(self.ap[:,:,None]==cp.arange(self.nz)).astype(cp.float32)

    def block(self,section,y):
        result=cp.zeros(self.size,dtype=cp.float64)
        for flip in (0,1):
            use=np.flatnonzero(self.flip[section]==flip)
            if len(use):
                spatial=(y[use].reshape(-1,self.s.np)@self.ax_mat[flip])
                flat=self.vr[section][use].reshape(-1,1)*self.nz+cp.arange(self.nz)
                result+=cp.bincount(flat.ravel(),weights=spatial.ravel(),minlength=self.size)
        return result

    def valid_counts(self,section):
        result=cp.zeros(self.size,dtype=cp.float64)
        for i in (0,1):
            use=np.flatnonzero(self.flip[section]==i)
            if len(use):
                mask=cp.asarray(self.s.d.valid[section][use],dtype=cp.float64)
                vr=cp.bincount(self.vr[section][use].ravel(),weights=mask.ravel(),
                               minlength=self.shape[0]*self.shape[1])
                axial=cp.bincount(self.ap[i],minlength=self.nz)
                result+=(vr[:,None]*axial[None,:]).ravel()
        return result

    def sample(self,idx,y):
        idx=cp.asarray(idx)
        v,rem=cp.divmod(idx,self.s.nr*self.s.np)
        r,p=cp.divmod(rem,self.s.np)
        return cp.bincount(self.vr[v,r]*self.nz+self.ap[self.flip_device[v],p],weights=y.astype(cp.float64),
                           minlength=self.size).reshape(self.shape)

    def exact(self,image):
        total=cp.zeros(self.size,dtype=cp.float64)
        def receive(section,block):
            total[:]+=self.block(section,block)
        moments,_,_=self.s.full(image,on_block=receive)
        np.testing.assert_allclose(float(total.sum()),moments[0],rtol=2e-6)
        return cp.asnumpy(total.reshape(self.shape))


def fisher(case,ref,grids,out):
    s=case.scanner
    image=ref["image"]
    steps=np.eye(6)*.5
    images=[image]+[s.warp(image,rigid(sign*d,case.center)) for d in steps for sign in (1,-1)]
    totals=[cp.zeros((7,g.size),dtype=cp.float64) for g in grids]
    native=np.zeros((6,6))
    normalization=300000*.998/ref["alpha_base"]
    floor=600/s.nvalid
    start=clock()
    for section,blocks in slabs(s,images):
        for g,t in zip(grids,totals,strict=True):
            t[0]+=g.block(section,blocks[0])*normalization
            t[0]+=g.valid_counts(section)*floor
        # Limit temporary native Jacobian storage to one view at a time.
        for v in range(blocks[0].shape[0]):
            valid=s.d.valid[section.start+v]
            mu=blocks[0][v][valid].ravel()*normalization+floor
            j=cp.stack([(blocks[1+2*k][v][valid]-blocks[2+2*k][v][valid]).ravel()*normalization
                        for k in range(6)],axis=1)
            native+=gram(mu,j)
        for k in range(6):
            diff=(blocks[1+2*k]-blocks[2+2*k])*normalization
            for g,t in zip(grids,totals,strict=True):
                t[k+1]+=g.block(section,diff)
    rows=[]
    for spec,g,t in zip(LAYOUTS,grids,totals,strict=True):
        estimated=gram(t[0],t[1:].T)
        ret=np.diag(estimated)/np.diag(native)
        floor_rank=int(np.linalg.matrix_rank(estimated))
        rows.append(dict(phantom=case.case,layout="x".join(map(str,spec)),bins=g.size,bytes_float32=4*g.size,
                         fisher_reference="native, 0.2% uniform support floor",fisher_rank=floor_rank,
                         information_min=float(ret.min()),fisher_setup_s=clock()-start,
                         **{f"retention_{k}":v for k,v in zip(("tx","ty","tz","rx","ry","rz"),ret,strict=True)}))
    return rows


def ncc(a,b,axes=None):
    if axes is None:
        a=a.ravel()
        b=b.ravel()
        axes=0
    a=a-a.mean(axis=axes,keepdims=True)
    b=b-b.mean(axis=axes,keepdims=True)
    return np.sum(a*b,axis=axes)/np.maximum(np.sqrt(np.sum(a*a,axis=axes)*np.sum(b*b,axis=axes)),1e-12)


def phase(profile,reference,spacing):
    n=2*len(profile)
    q=np.fft.rfft(profile,n)*np.conj(np.fft.rfft(reference,n))
    corr=np.fft.irfft(q/np.maximum(abs(q),1e-12),n)
    i=int(np.argmax(corr))
    before,at,after=corr[(i-1)%n],corr[i],corr[(i+1)%n]
    adjust=.5*(before-after)/(before-2*at+after) if abs(before-2*at+after)>1e-12 else 0.
    return ((i if i<n//2 else i-n)+adjust)*spacing


def validate(case,ref,grids,out):
    rng=np.random.default_rng(SEED)
    s=case.scanner
    primary=grids[1]
    zero=primary.exact(ref["image"])
    target_poses={"translation":np.array([0.,0.,5.,0.,0.,0.]),
                  "rotation":np.array([0.,0.,0.,5.,0.,0.]),
                  "combined":np.array([3.,-2.,4.,3.,-2.,2.])}
    records=[]
    conservation={}
    for family,gt in target_poses.items():
        moved=s.warp(case.image,rigid(gt,case.center))
        exact=primary.exact(moved)
        raw,dist,_=s.full(moved,distribution=True)
        bank=np.stack([primary.exact(s.warp(ref["image"],rigid(f*gt,case.center))) if f else zero
                       for f in np.linspace(-.5,2,11)])
        for count in (0,*COUNTS):
            for rep in range(1 if count==0 else 3):
                if count:
                    idx,y=sample(s,dist,count*raw[0]/case.base,rng)
                    for spec,g in zip(LAYOUTS,grids,strict=True):
                        t=clock()
                        v=g.sample(idx,y)
                        elapsed=clock()-t
                        error=abs(float(v.sum())-float(y.sum()))
                        assert error==0
                        conservation.setdefault(spec,[]).append((elapsed,error))
                        if spec==PRIMARY:
                            obs=cp.asnumpy(v)
                else:
                    obs=exact
                for i,(fraction,pred) in enumerate(zip(np.linspace(-.5,2,11),bank,strict=True)):
                    # Local score uses radial/axial windows within each view sector.
                    local=np.array_split(np.arange(obs.shape[1]),4)
                    corr=np.mean([np.mean(ncc(obs[:,sl],pred[:,sl],axes=(1,2,3))) for sl in local])
                    o=obs/obs.sum()
                    p=pred/pred.sum()
                    hellinger=float(np.sum(np.sqrt(o*p)))
                    records.append(dict(phantom=case.case,family=family,target=count,repeat=rep,
                                        fraction=fraction,ncc=float(np.mean(ncc(obs,pred,axes=(1,2,3)))),
                                        local_ncc=corr,physical_match=hellinger,
                                        phase_axial_mm=phase(obs.sum(axis=(0,1,3))[1:-1],zero.sum(axis=(0,1,3))[1:-1],PRIMARY[2])
                                        if family=="translation" else "",**metric(fraction*gt,gt,case.points)))
        np.savez_compressed(out/f"{case.case}_{family}_pattern.npz",ref=zero,expected=exact,noisy=obs)
    append_rows(out/"correlation_analysis.csv",records)
    return conservation


def pilot(out):
    out.mkdir(exist_ok=True,parents=True)
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        grids=[Grid(case.scanner,g) for g in LAYOUTS]
        rows=fisher(case,ref,grids,out)
        timing=validate(case,ref,grids,out)
        for row,spec in zip(rows,LAYOUTS,strict=True):
            row["aggregation_median_s"]=np.median([x[0] for x in timing[spec]])
            row["max_count_error"]=max(x[1] for x in timing[spec])
        append_rows(out/"representation_analysis.csv",rows)
        print(name,"representation and correlation complete",flush=True)
        del grids,case,ref
        cp.get_default_memory_pool().free_all_blocks()
    write_json(out/"physics_complete.json",dict(status="PASS"))


def gate(out):
    with (out/"representation_analysis.csv").open() as f:
        information=[r for r in csv.DictReader(f) if r["layout"]=="16x6x8x5"]
    with (out/"correlation_analysis.csv").open() as f:
        curves=defaultdict(list)
        for r in csv.DictReader(f):
            if int(r["target"])==300000:
                curves[r["phantom"],r["family"],r["repeat"]].append(r)
    landed=defaultdict(list)
    for (_,family,_),rows in curves.items():
        best=max(rows,key=lambda r:float(r["physical_match"]))
        landed[family].append(abs(float(best["fraction"])-1)<=.5)
    hits={k:float(np.mean(v)) for k,v in landed.items()}
    passed=(len(information)==2 and min(float(r["information_min"]) for r in information)>=.02
            and len(hits)==3 and min(hits.values())>=1/3 and np.mean(list(hits.values()))>=.60)
    write_json(out/"correspondence_gate.json",dict(passed=bool(passed),recovery_within_half_magnitude=hits,
               gate="At 300k ≥60% overall and ≥1/3 per motion family within half the injected amplitude on restricted rays, all primary Fisher diagonals ≥2%"))
    return passed


def dataset(out):
    if not gate(out):
        print("Spatial correspondence gate did not pass",flush=True)
        return
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        s=case.scanner
        reference=case.refs(0.)[0]["R1"]
        independent=make_reference(s,case.recon,name,case.image,case.raw,case.still,case.stored,
                                   0.,np.random.default_rng(62040))[0]["R1"]
        g=Grid(s,PRIMARY)
        ref_start=clock()
        refs=np.stack([g.exact(reference["image"]),g.exact(independent["image"])]).astype(np.float32)
        reference_projection_s=clock()-ref_start
        rng=np.random.default_rng(SEED+(name=="brainweb"))
        items=[]
        def add(obs,gt,split,pose,seed):
            t=clock()
            arr=g.sample(obs["idx"],obs["y"])
            data=cp.asnumpy(arr).astype(np.float32)
            elapsed=clock()-t
            items.append(dict(moving=data,gt=gt,split=split,pose=pose,seed=seed,prep_s=elapsed))
        for i in range(112):
            gt=rng.uniform(-5,5,6)
            if i%4==0:
                gt[3:]=0
            if i%4==1:
                gt[:3]=0
            raw,dist,_=s.full(s.warp(case.image,rigid(gt,case.center)),distribution=True)
            seed=int(rng.integers(2**32))
            idx,y=sample(s,dist,300000*raw[0]/case.base,np.random.default_rng(seed))
            add(dict(idx=idx,y=y),gt,"train" if i<96 else "validation",f"generated_{i}",seed)
            if (i+1)%24==0:
                print(name,i+1,"generated",flush=True)
        for pose in ("tx_plus5","rz_plus5","combined_2","combined_3","sudden","gradual","complex"):
            repeat=0 if case.poses[pose][0]=="trajectory" else 4
            for obs in case.observations(pose,[(300000,repeat)],0.,"test"):
                add(obs,obs["gt"],"test",pose,obs["seed"])
        np.savez_compressed(out/f"{name}_spatial.npz",**{k:np.asarray([x[k] for x in items]) for k in items[0]},
                            refs=refs,points=case.points,center=case.center,reference_projection_s=reference_projection_s,
                            reference_reconstruction_s=independent["common_s"])
        del case,s,g,reference,independent
        cp.get_default_memory_pool().free_all_blocks()
    write_json(out/"dataset_complete.json",dict(status="PASS"))


def validation_references(out):
    records={}
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref,meta=make_reference(case.scanner,case.recon,name,case.image,case.raw,case.still,case.stored,
                                0.,np.random.default_rng(SEED+29))
        g=Grid(case.scanner,PRIMARY)
        expected=g.exact(ref["R1"]["image"])
        np.save(out/f"{name}_validation_reference.npy",expected.astype(np.float32))
        records[name]=dict(seed=SEED+29,observed=meta["reference_observed"])
        print(name,"third reference for validation complete",flush=True)
        del case,ref,g
        cp.get_default_memory_pool().free_all_blocks()
    write_json(out/"validation_references.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("physics","dataset","validation"))
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    {"physics":pilot,"dataset":dataset,"validation":validation_references}[a.stage](a.output)
