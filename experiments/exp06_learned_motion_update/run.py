"""Projection profiling and cached supervision for the Exp. 6 pilot."""
import argparse
from pathlib import Path
import numpy as np
import cupy as cp
from scipy.spatial.transform import Rotation
from simulation_environment.common import write_json
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid, sample
from ..exp04_accelerated_estimation.run import Case, original_initial, objective, metric, identities
from ..exp03_conventional_comparison import run as conventional
from ..exp02_projection_compression.compression import STEP

HERE=Path(__file__).resolve().parent
COUNTS=(30000,300000,1500000)
SEED=62027


def representation(case,obs,reference,token_sizes=(16,64,128)):
    s=case.scanner
    a,b=s.endpoints(obs["idx"])
    m=(a+b)/200
    d=b-a
    d/=cp.linalg.norm(d,axis=1)[:,None]
    # The native index fixes endpoint order. Vertical LORs keep that order.
    d*=cp.where(d[:,0]<0,-1,1)[:,None]
    view=cp.asarray(obs["idx"])//(s.nr*s.np)
    radius=cp.linalg.norm(cp.cross(m,d),axis=1)
    components=cp.column_stack((m,m*m,d,cp.cross(m,d)))
    result={}
    for n in token_sizes:
        radial=n//16
        group=(view*4//s.nv)*4+cp.clip(((m[:,2]+1.3)/.65).astype(cp.int32),0,3)
        group=group*radial+cp.clip((radius*radial/.9).astype(cp.int32),0,radial-1)
        y=obs["y"].astype(cp.float32)
        sums=cp.stack([cp.bincount(group,weights=y*c,minlength=n) for c in [cp.ones_like(y),*components.T]],axis=1)
        result[n]=cp.asnumpy(sums/cp.maximum(y.sum(),1)).astype(np.float32)
    return result


def proposal(case,ref,cdf,n):
    s=case.scanner
    idx,w=sample(s,cdf,9*n//16,np.random.default_rng(5102028),7*n//16)
    op=s.op(s.endpoints(idx))
    w=w/(9*n//16*op(ref["image"])/ref["alpha_base"]+(7*n//16)/s.nvalid)
    return op,w


def step(case,ref,ob,x,prop):
    op,w=prop
    value,g=ob.calculate(x,"analytic")
    if g is None:
        return value,None,None,0.,0.,0.
    warp=fp=0.
    def moved(q):
        nonlocal warp
        t=clock()
        a=case.scanner.warp(ref["image"],rigid(q,case.center))
        warp+=clock()-t
        return a
    def forward(a):
        nonlocal fp
        t=clock()
        y=op(a)*ob.scale
        fp+=clock()-t
        return y
    rate=forward(moved(x))
    j=cp.stack([forward(moved(x+d)-moved(x-d))/(2*STEP) for d in np.eye(6)*STEP],axis=1)
    t=clock()
    j*=cp.sqrt(w/cp.maximum(rate,.002*ob.target/case.scanner.nvalid))[:,None]
    h=cp.asnumpy(j.T@j)
    h+=np.eye(6)*(.025*np.trace(h)/6)
    return value,g*ob.target,h,warp,fp,clock()-t


def generate(case,ref,prop,out,rng):
    items=[]
    s=case.scanner
    for i in range(60):
        gt=rng.uniform(-5,5,6)
        raw,dist,_=s.full(s.warp(case.image,rigid(gt,case.center)),distribution=True)
        seed=int(rng.integers(2**32))
        idx,y=sample(s,dist,300000*raw[0]/case.base,np.random.default_rng(seed))
        obs=dict(idx=idx,y=y,target=300000,bg=0.)
        items.append((obs,gt,"train" if i<48 else "validation",f"generated_{i}",seed))
        # Consume the observation before generating another projected pose.
        yield items.pop()
    for pose in ("tx_plus5","rz_plus5","combined_2","combined_3","sudden","gradual","complex"):
        for obs in case.observations(pose,[(300000,0 if case.poses[pose][0]=="trajectory" else 4)],0.,"test"):
            yield obs,obs["gt"],"test",pose,obs["seed"]


def main(out,mode):
    out.mkdir(exist_ok=True,parents=True)
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        ref,meta=case.refs(0.)
        ref=ref["R1"]
        if mode=="cache":
            # Independent stationary reconstruction for validation and test.
            refs,meta=conventional.make_reference(case.scanner,case.recon,name,case.image,case.raw,case.still,
                                                    case.stored,0.,np.random.default_rng(SEED+13))
            independent=refs["R1"]
        t=clock()
        _,cdf,_=case.scanner.full(ref["image"],distribution=True)
        props={n:proposal(case,ref,cdf,n) for n in (4000,16000,32000)}
        setup=clock()-t
        if mode in ("profile","extend"):
            previews=[]
            for pose in ("tx_plus5","rz_plus5","combined_2","combined_3"):
                design=[(n,4) for n in COUNTS] if mode=="profile" else [(300000,0),(300000,1)]
                for obs in case.observations(pose,design,0.,"test"):
                    baseline=None
                    configurations=([(16000,k) for k in ("identity","cod","jacobian")]+[(4000,"jacobian"),(32000,"jacobian")]
                                    if mode=="profile" else [(16000,"jacobian")])
                    for n,label in configurations:
                        start=clock()
                        x=np.clip(original_initial(case,ref,obs)[label],-18,18)
                        ob=objective(case,ref,obs)
                        w=f=h=u=0.
                        nsteps=0
                        for _ in range(3):
                            nsteps+=1
                            _,g,info,dw,df,dh=step(case,ref,ob,x,props[n])
                            w+=dw; f+=df; h+=dh
                            if g is None:
                                x[:]=np.nan
                                break
                            tick=clock()
                            x=np.clip(x-.75*np.linalg.solve(info,g),-18,18)
                            u+=clock()-tick
                        end=clock()-start
                        p=ob.gradient_times
                        append_rows(out/"fisher_profile.csv",[dict(**identities(obs),proposal=n,initializer=label,
                            runtime_s=end,setup_s=setup,reference_s=ref["common_s"],warp_s=w+p["warp_s"],
                            fp_s=f+p["forward_s"],bp_s=p["backward_s"],gradient_derivative_s=p["derivative_s"],
                            likelihood_s=p["likelihood_s"],matrix_s=h,update_s=u,objective_calls=nsteps,
                            fp_calls=nsteps+7*ob.backward_calls,bp_calls=ob.backward_calls,**metric(x,obs["gt"],case.points))])
                        if mode=="extend":
                            append_rows(out/"fisher_component_audit.csv",[dict(**identities(obs),
                                sampled_warp_s=w,sampled_fp_s=f,matrix_s=h,exact_score_s=sum(p.values()),
                                exact_warp_s=p["warp_s"],exact_fp_s=p["forward_s"],exact_bp_s=p["backward_s"],
                                exact_derivative_s=p["derivative_s"],update_s=u,runtime_s=end)])
                        if n==16000 and label=="jacobian":
                            baseline=x.copy()
                    if mode=="profile" and pose=="combined_2" and obs["target"]==300000 and np.isfinite(baseline).all():
                        from motion import warp_volume_transform
                        moving=case.scanner.warp(case.image,rigid(obs["gt"],case.center))
                        registered=warp_volume_transform(moving,np.linalg.inv(rigid(baseline,case.center).matrix()),
                                                           case.scanner.grid.spacing,case.scanner.grid.origin)
                        images=[case.image,moving,registered]
                        np.savez(out/f"{name}_image_preview.npz",slices=np.array([[cp.asnumpy(v.take(v.shape[axis]//2,axis=axis))
                                                                                for axis in range(3)] for v in images]))
        else:
            s=case.scanner
            from ..exp05_methodology_exploration.compact import crop
            reference={}
            pci_reference={}
            for key,r in (("primary",ref),("independent",independent)):
                _,d,_=s.full(r["image"],distribution=True)
                idx,y=sample(s,d,300000,np.random.default_rng(SEED+7))
                reference[key]=representation(case,dict(idx=idx,y=y),None)
                pci_reference[key]=crop(r["bproj"])
                if key=="independent":
                    test_prop=proposal(case,r,d,16000)
            result=[]
            rng=np.random.default_rng(SEED+(name=="brainweb"))
            for obs,gt,split,pose,seed in generate(case,ref,props[16000],out,rng):
                key="primary" if split=="train" else "independent"
                r=ref if key=="primary" else independent
                t=clock()
                x=original_initial(case,r,obs)["jacobian"]
                tok=representation(case,obs,None)
                prep=clock()-t
                pci_t=clock()
                pci=np.stack((pci_reference[key],crop(case.recon.backproject(obs,0.)[0])))
                pci_s=clock()-pci_t
                start=clock()
                ob=objective(case,r,obs)
                q=np.clip(x+(rng.normal(0,1.2,6) if split=="train" else 0),-18,18)
                v,g,h,*_=step(case,r,ob,q,props[16000] if key=="primary" else test_prop)
                delta=np.zeros(6) if g is None else -.75*np.linalg.solve(h,g)
                to=rigid(gt,case.center).matrix()@np.linalg.inv(rigid(x,case.center).matrix())
                residual=np.r_[gt[:3]-x[:3],Rotation.from_matrix(to[:3,:3]).as_euler("xyz",degrees=True)]
                result.append(dict(split=split,pose=pose,seed=seed,gt=gt,init=x,candidate=q,residual=residual,
                    score=-g if g is not None else np.full(6,np.nan),info=h if h is not None else np.full((6,6),np.nan),
                    likelihood=v,update=delta,teacher_s=clock()-start,prep_s=prep,pci=pci,pci_s=pci_s,
                    **{f"moving{n}":tok[n] for n in tok},**{f"reference{n}":reference[key][n] for n in tok}))
                if len(result)%12==0:
                    print(name,len(result),"cached",flush=True)
            np.savez_compressed(out/f"{name}_teacher.npz",**{k:np.asarray([r[k] for r in result]) for k in result[0]},
                                points=case.points,center=case.center,independent_reference_counts=meta["reference_observed"])
        print(name,mode,"complete",flush=True)
    write_json(out/f"{mode}_complete.json",{"status":"PASS"})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("profile","cache","extend"))
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    main(a.output,a.mode)
