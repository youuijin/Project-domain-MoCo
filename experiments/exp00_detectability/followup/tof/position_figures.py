"""Plot matched non-TOF midpoint and TOF event-position densities without reconstruction."""

import argparse

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import nibabel as nib
import numpy as np

from configuration import snapshot
from motion import warp_volume
from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import CASES, ENV, read_json, write_csv
from ...run import HERE as PILOT, pose_list
from ..analyze import LABELS, read_rows
from ..run import HERE as FOLLOWUP, feature
from .run import HERE, WIDTH_MM, midpoint_geometry, pairs, project

TARGET = 300_000
POSE = "rotation_X_+5"
ORIGIN = -160.
STEP = 4.
BINS = 80
VIEWS = ((0,1,"Axial"),(0,2,"Coronal"),(1,2,"Sagittal"))


def render(case):
    output=HERE/"position_comparison"
    output.mkdir(exist_ok=True)
    source=(PILOT/"pairwise.cu",FOLLOWUP/"kernel.cu",HERE/"pairwise.cu",HERE/"position_histogram.cu")
    code="\n".join(file.read_text() for file in source)
    histogram=cp.RawKernel(code,"tof_position_histogram",options=("--std=c++17",))
    summary=cp.RawKernel(code,"follow_tof",options=("--std=c++17",))
    geometry=read_json(ENV/"reports"/"geometry.json")
    coords=np.load(ENV/"reports"/"detector_and_vrp_coordinates.npz")
    geom=midpoint_geometry(geometry,coords)
    previous=read_rows(HERE/"shards"/case/"pair_scores.csv")
    pair=next(r for r in previous if (r["pose"],r["target"],r["representation"],r["model"])
              ==(POSE,str(TARGET),"original","non_tof"))
    seed=int(pair["seed"])

    p,_=build_standard_projector()
    p.view_batch_size=4
    env=snapshot()
    grid=common_grid()
    x=nib.load(ENV/"phantoms"/case/"activity.nii.gz").get_fdata(dtype=np.float32)
    rigid=next(r for meta,r in pose_list(read_json(PILOT/"config.json"),tuple(env["phantom"]["rotation_center_mm"]))
               if meta["pose"]==POSE)
    moved=warp_volume(x,rigid,grid.spacing,grid.origin)
    print(case,"projecting paired frames",flush=True)
    a,b=project(p,x,[]),project(p,moved,[])
    scale=TARGET/a.total
    raw=pairs(summary,a,b,[seed],scale,geom)
    active=cp.flatnonzero(a.present|b.present).astype(cp.int32)
    maps=cp.zeros((4,3,BINS,BINS),dtype=cp.uint32)
    histogram(((len(active)+127)//128,),(128,),
              (a.cdf,a.slots,a.offsets,b.cdf,b.slots,b.offsets,active,np.int32(len(active)),
               np.int32(a.planes),np.int32(a.width),*geom,np.float64(WIDTH_MM),np.float64(scale),
               np.uint64(seed),np.int32(BINS),np.float64(ORIGIN),np.float64(STEP),maps))
    maps=cp.asnumpy(maps)
    count=np.array([raw[0,j] for j in (16,36,26,46)],dtype=int)
    np.testing.assert_array_equal(count[::2],[int(pair["count_a"]),int(pair["count_b"])])
    np.testing.assert_array_equal(maps.sum(axis=(2,3)),np.broadcast_to(count[:,None],(4,3)))
    centers=np.array([feature(raw[:,j:j+10])[0][0,:3] for j in (16,36,26,46)])
    for model,i in (("non_tof",0),("tof_5bin",1)):
        recorded=next(r for r in previous if (r["seed"],r["representation"],r["model"])
                      ==(str(seed),"original",model))
        np.testing.assert_allclose(centers[i+2]-centers[i],[float(recorded[f"delta_{k}"]) for k in "xyz"],
                                   atol=1e-8,rtol=0)
    axes=[o+np.arange(n)*s for o,n,s in zip(grid.origin,grid.shape,grid.spacing,strict=True)]
    fig,plots=plt.subplots(3,4,figsize=(12.3,9.3),layout="constrained")
    labels=("Stationary · non-TOF","Stationary · 5-bin TOF","X +5° · non-TOF","X +5° · 5-bin TOF")
    for i,(u,v,view) in enumerate(VIEWS):
        vmax=maps[:,i].max()
        for j,label in enumerate(labels):
            ax=plots[i,j]
            img=ax.imshow(maps[j,i].T,origin="lower",extent=(ORIGIN,-ORIGIN,ORIGIN,-ORIGIN),
                          cmap="magma",norm=PowerNorm(gamma=.6,vmin=0,vmax=vmax),interpolation="nearest")
            truth=(x if j<2 else moved).sum(axis=3-u-v)
            ax.contour(axes[u],axes[v],truth.T,levels=[.07*truth.max()],colors="white",linewidths=.7,alpha=.8)
            ax.scatter(*centers[j,[u,v]],marker="+",color="#66edff",s=80,linewidths=1.5)
            ax.set(xlim=(-130,130),ylim=(-130,130))
            if i==0: ax.set_title(label)
            if j==0: ax.set_ylabel(f"{view}\n{'xyz'[v]} (mm)")
            ax.set_xlabel(f"{'xyz'[u]} (mm)")
        fig.colorbar(img,ax=plots[i],shrink=.75,label="Events per 4 × 4 mm bin")
    fig.suptitle(f"{LABELS[case]} · Where the same PET events are placed\n"
                 f"{count[0]:,} stationary events and {count[2]:,} rotated events · "
                 "white phantom outline · cyan COD",fontsize=14)
    fig.savefig(output/f"{case}_positions.png",dpi=170)
    plt.close(fig)
    np.savez_compressed(output/f"{case}_positions.npz",histograms=maps,centroids_mm=centers,
                        seed=np.uint64(seed),counts=count,bin_edges_mm=ORIGIN+STEP*np.arange(BINS+1))
    summaries=[]
    for model,i in (("non_tof",0),("tof_5bin",1)):
        drift=centers[i+2]-centers[i]
        summaries.append({"phantom":case,"pose":POSE,"model":model,"seed":seed,"count_a":count[i],
                          "count_b":count[i+2],**{f"delta_{k}_mm":w for k,w in zip("xyz",drift,strict=True)},
                          "cod_mm":np.linalg.norm(drift)})
    write_csv(output/f"{case}_cod.csv",summaries)
    print(case,"PASS: exact replay of counts and COD",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phantom",choices=CASES,nargs="+",default=CASES)
    for case in cli.parse_args().phantom:
        render(case)
        cp.get_default_memory_pool().free_all_blocks()
