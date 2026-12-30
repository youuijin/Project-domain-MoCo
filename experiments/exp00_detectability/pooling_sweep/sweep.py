"""Matched sum-pooling comparison for projection-domain motion detection."""
import csv
from itertools import product
from pathlib import Path

import cupy as cp
import nibabel as nib
import numpy as np
from scipy.stats import rankdata

from simulation_environment.common import ENV
from ...exp01_motion_modeling.run import Scanner, rigid, sample

HERE=Path(__file__).resolve().parent
LAYOUTS={"original":(1,1,"native"),"2×2":(2,2,"native"),"4×4":(4,4,"native"),
         "8×8":(8,8,"native"),"16×16":(16,16,"native"),"view 8×1":(8,1,"native"),
         "radial 1×8":(1,8,"native"),"4×4 + axial 8 mm":(4,4,"axial"),
         "4×4 + axial sum":(4,4,"sum")}
METRICS=("Normalized L2","1−NCC","Count-normalized Poisson LRT")
COUNTS=(30000,300000)
CAL=TEST=96
REPS=32


def group(scanner, frame, key, planes, nplanes):
    idx,y=frame
    dv,dr,_=LAYOUTS[key]
    v,rem=cp.divmod(cp.asarray(idx),scanner.nr*scanner.np)
    r,p=cp.divmod(rem,scanner.np)
    radial=(scanner.nr+dr-1)//dr
    grouped=((v//dv)*radial+r//dr)*nplanes+planes[p]
    if key=="original":
        return grouped,y
    order=cp.argsort(grouped)
    ids=grouped[order]
    edges=cp.r_[0,cp.flatnonzero(ids[1:]!=ids[:-1])+1]
    return ids[edges],cp.add.reduceat(y[order],edges)


def score_grouped(left, right, bins):
    x,a=left
    y,b=right
    j=cp.minimum(cp.searchsorted(y,x),len(y)-1)
    hit=x==y[j]
    shared=b[j]*hit
    na,nb=a.sum(dtype=cp.float64),b.sum(dtype=cp.float64)
    aa,bb,ab=cp.sum(a*a,dtype=cp.float64),cp.sum(b*b,dtype=cp.float64),cp.sum(a*shared,dtype=cp.float64)
    l2=cp.sqrt(cp.maximum(0,aa/(na*na)+bb/(nb*nb)-2*ab/(na*nb)))/(cp.sqrt(aa)/na)
    ncc=1-(ab-na*nb/bins)/cp.sqrt((aa-na*na/bins)*(bb-nb*nb/bins))
    pooled=a+shared
    # Counts conditioned through the observed window totals, with fixed score direction.
    mixing=cp.sum(a*cp.log1p(shared/a)+shared*cp.log(pooled/cp.maximum(shared,1)),dtype=cp.float64)
    lrt=2*(-na*cp.log(na/(na+nb))-nb*cp.log(nb/(na+nb))-mixing)/(na+nb)
    return cp.stack((l2,ncc,lrt))


def scores(scanner, left, right, geometry):
    result=[]
    for key,(planes,nplanes,bins) in geometry.items():
        x,a=group(scanner,left,key,planes,nplanes)
        y,b=group(scanner,right,key,planes,nplanes)
        result.append(score_grouped((x,a),(y,b),bins))
    return cp.asnumpy(cp.stack(result))


def record(phantom,count,family,axis,amount,cal,test,moving):
    rows=[]
    for i,key in enumerate(LAYOUTS):
        for j,metric in enumerate(METRICS):
            a,b=test[:,i,j],moving[:,i,j]
            ranks=rankdata(np.r_[a,b])
            auc=(ranks[len(a):].sum()-len(b)*(len(b)+1)/2)/(len(a)*len(b))
            t=np.quantile(cal[:,i,j],.95)
            rows.append(dict(phantom=phantom,count=count,family=family,axis=axis,magnitude=amount,
                             pooling=key,metric=metric,auroc=auc,tpr=float(np.mean(b>t)),fpr=float(np.mean(a>t)),
                             threshold=t,calibration_pairs=CAL,static_test_pairs=TEST,motion_pairs=REPS))
    path=HERE/"performance.csv"
    ready=path.exists()
    with path.open("a",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not ready:
            writer.writeheader()
        writer.writerows(rows)


def layout_geometry(scanner):
    d=scanner.d
    axial=np.floor(cp.asnumpy(scanner.z)/8).astype(int)
    ring=d.end_plane_index-d.start_plane_index
    axial_ids=np.unique(np.c_[axial,ring],axis=0,return_inverse=True)[1]
    planes={"native":cp.arange(scanner.np),"axial":cp.asarray(axial_ids),"sum":cp.zeros(scanner.np,dtype=cp.int64)}
    geometry={}
    for key,(v,r,z) in LAYOUTS.items():
        p=int(planes[z].max())+1
        geometry[key]=(planes[z],p,((scanner.nv+v-1)//v)*((scanner.nr+r-1)//r)*p)
    return geometry


def run(phantom,seed):
    scanner=Scanner()
    img=cp.asarray(nib.load(ENV/"phantoms"/phantom/"activity.nii.gz").get_fdata(dtype=np.float32),order="C")
    stationary=np.load(ENV/"projections"/phantom/"reference_vrp.npy",mmap_mode="r")
    raw,reference,_=scanner.full(cached=stationary,distribution=True)
    base=raw[0]
    geometry=layout_geometry(scanner)
    seeds=np.random.SeedSequence(seed).spawn(64)
    def batch(count,dist,total,n,index):
        rng=np.random.default_rng(seeds[index])
        output=[]
        for _ in range(n):
            a=sample(scanner,reference,count,rng)
            b=sample(scanner,dist,count*total/base,rng)
            assert int(a[1].sum())>0 and int(b[1].sum())>0
            output.append(scores(scanner,a,b,geometry))
        return np.stack(output)
    static={count:np.split(batch(count,reference,base,CAL+TEST,i),[CAL]) for i,count in enumerate(COUNTS)}
    for i,(family,axis,amount) in enumerate(product(("translation","rotation"),range(3),(2,5,10))):
        pose=np.zeros(6)
        pose[axis+(3 if family=="rotation" else 0)]=amount
        raw,moving,_=scanner.full(scanner.warp(img,rigid(pose,scanner.grid.center)),distribution=True)
        for j,count in enumerate(COUNTS):
            m=batch(count,moving,raw[0],REPS,2+2*i+j)
            record(phantom,count,family,"XYZ"[axis],amount,*static[count],m)
        print(phantom,family,"XYZ"[axis],amount,flush=True)
        del moving


if __name__=="__main__":
    import sys
    phantom=sys.argv[1]
    run(phantom,192920+(phantom=="brainweb"))
