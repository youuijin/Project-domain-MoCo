"""Matched independent-reference MLEM baseline and image-space illustration."""
from pathlib import Path
import csv
import numpy as np
import cupy as cp
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from simulation_environment.common import read_json, write_json
from motion import warp_volume_transform
from ..exp00_detectability.run import append_rows
from ..exp01_motion_modeling.run import clock, rigid
from ..exp03_conventional_comparison import run as conv
from ..exp04_accelerated_estimation.run import Case,metric

HERE=Path(__file__).resolve().parent


def main():
    path=HERE/"neural_predictions.csv"
    if not path.exists():
        return
    with path.open() as f:
        predictions=list(csv.DictReader(f))
    settings=read_json(conv.HERE/"config.json")["primary_settings"]
    rows=[]
    preview=[]
    for name in ("brainweb","shepp_logan"):
        case=Case(name)
        refs,_=conv.make_reference(case.scanner,case.recon,name,case.image,case.raw,case.still,case.stored,0.,
                                   np.random.default_rng(62040))
        ref=refs["R1"]
        conv.prepare_registration_refs({"R1":ref},case.recon,settings)
        reference,prepared,setup=ref["registration_cache"][2]
        for pose in ("tx_plus5","rz_plus5","combined_2","combined_3","sudden","gradual","complex"):
            rep=0 if case.poses[pose][0]=="trajectory" else 4
            obs=next(case.observations(pose,[(300000,rep)],0.,"test"))
            start=clock()
            it=settings["mlem_iterations"]
            moving=case.recon.reconstruct(obs,2,1,(it,),0.)[it][0]
            fit=conv.reg_result(reference,moving,case.scanner.grid,case.center,settings,prepared=prepared)
            elapsed=clock()-start
            rows.append(dict(phantom=name,pose=pose,seed=obs["seed"],method="MLEM + registration",
                             runtime_s=elapsed,reference_setup_s=setup+ref["common_s"],**metric(fit["x"],obs["gt"],case.points)))
            if pose=="combined_2":
                neural=[r for r in predictions if r["phantom"]==name and r["pose"]==pose and
                        r["method"]=="guided" and r["loops"]=="4"]
                if not neural:
                    neural=[r for r in predictions if r["phantom"]==name and r["pose"]==pose and
                            r["method"]=="correlation" and r["training_poses"]=="96"]
                t=np.array([float(neural[0][f"matrix_{i}"]) for i in range(16)]).reshape(4,4)
                # Learned transforms are represented about the shared grid center.
                t[:3,3]+=case.center-t[:3,:3]@case.center
                grid=case.scanner.grid
                def align(mat):
                    return warp_volume_transform(moving,np.linalg.inv(mat),grid.spacing,grid.origin)
                img=[reference,moving,align(t),align(rigid(fit["x"],case.center).matrix()),
                     align(rigid(obs["gt"],case.center).matrix())]
                preview.append((name,neural[0]["method"],np.array([[cp.asnumpy(v.take(v.shape[i]//2,axis=i)).T
                                                                   for i in range(3)] for v in img])))
    append_rows(HERE/"mlem_results.csv",rows)
    fig,axes=plt.subplots(6,5,figsize=(12,11),layout="constrained")
    for k,(name,method,volumes) in enumerate(preview):
        for i,orientation in enumerate(("Sagittal","Coronal","Axial")):
            scale=np.quantile(volumes[1,i][volumes[1,i]>0],.99)
            for j,v in enumerate(volumes):
                ax=axes[3*k+i,j]
                vmax=scale if j else np.quantile(v[i][v[i]>0],.99)
                ax.imshow(v[i],extent=(-160,160,-160,160),origin="lower",cmap="inferno",vmin=0,vmax=vmax)
                ax.set(xlim=(-112,112),ylim=(-112,112))
                if not j:
                    ax.set_ylabel(name+" "+orientation)
                if i==0:
                    ax.set_title(("Independent reference","Moving MLEM",method+" aligned","Registration","GT aligned")[j])
    folder=HERE/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"image_alignment.png",dpi=135)
    plt.close(fig)
    write_json(HERE/"mlem_complete.json",dict(status="PASS"))


if __name__=="__main__":
    main()
