"""Construct nested projection caches, subject activity, and multi-scale perturbations."""
import argparse
import gzip
import hashlib
import json
from time import perf_counter

import cupy as cp
import numpy as np

from configuration import PROJECT
from phantom import Grid, load_ras
from simulation_environment.common import ENV
from ..contrastive_projection_representation_pilot.poses import matrix
from ..direction_aware_geometric_motion_pilot.pooling import Project
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, integrate, make_path
from ..motion_information_preservation_pilot.common import SCALE
from ..motion_information_preservation_pilot.project import axial_pair, warp
from .common import CACHE, CKPT, CONFIG, OUT, P1, P2, P3, save

SOURCE = "https://brainweb.bic.mni.mcgill.ca/anatomic_normal_20.html"
SPLIT = dict(training=CONFIG["training_subjects"],validation=[CONFIG["validation_subject"]],unseen_test=CONFIG["test_subjects"])


def geometry_files(scanner):
    initial = dict(np.load(P1 / "checkpoints/scanner_geometry.npz"))
    result = {}
    for i, key in enumerate(("coarse", "fine")):
        result[key] = {n: initial[f"{n}{i}"] for n in ("vr", "ap", "shape", "radial", "axial", "oblique")}
    views, radial, axial, obliqueness = CONFIG["intermediate_layout"]
    endpoints = cp.asnumpy(scanner.d.endpoints)[0, :, :2]
    first, last = [endpoints[i] for i in (scanner.d.start_in_ring_index, scanner.d.end_in_ring_index)]
    middle, delta = (first + last) / 2, last - first
    center = np.argmin(np.where(scanner.d.valid, np.linalg.norm(middle, axis=-1), np.inf), axis=1)
    central = delta[np.arange(scanner.nv), center]
    view = np.mod(np.arctan2(central[:, 0], -central[:, 1]), np.pi)
    angle = np.arctan2(delta[..., 0], -delta[..., 1])
    r = (middle[..., 0] * np.cos(angle) + middle[..., 1] * np.sin(angle)) * np.where(
        initial["reverse"].reshape(scanner.nv, scanner.nr), -1, 1)
    r_edges = np.linspace(-120, 120, radial - 1)
    z_edges = np.linspace(-128, 128, axial - 1)
    signed_ring = scanner.d.end_plane_index - scanner.d.start_plane_index
    vr = (np.floor(view[:, None] * views / np.pi).astype(int) * radial + np.digitize(r, r_edges))
    ap = np.stack([np.digitize(cp.asnumpy(scanner.z), z_edges) * obliqueness + np.digitize(sign * signed_ring, (-8, 9))
                   for sign in (1, -1)])
    def mid(edges):
        return (np.r_[2 * edges[0] - edges[1], edges] + np.r_[edges, 2 * edges[-1] - edges[-2]]) / 2
    result["intermediate"] = dict(vr=vr.ravel().astype(np.int32), ap=ap.astype(np.int32),
        shape=np.array([views, radial, axial, obliqueness]), radial=mid(r_edges), axial=mid(z_edges),
        oblique=np.array([-17, 0, 17]))
    for name,g in result.items():
        path = CKPT / f"geometry_{name}.npz"
        if not path.exists():
            np.savez_compressed(path, reverse=initial["reverse"], nr=initial["nr"], np=initial["np"],
                                **{f"{n}0": v for n,v in g.items()})
    return initial["reverse"], result


def activity(subject, scanner, alternative=False):
    """Replicate the repository's native labels -> legacy PET -> common grid protocol."""
    path = (PROJECT / "data/brainweb/subject_04.bin.gz" if subject=="04" else OUT / "subjects" / f"subject_{subject}.bin.gz")
    with gzip.open(path,"rb") as f:
        packed = np.frombuffer(f.read(), dtype="<u2").reshape(362,434,362)
    labels = (packed >> 4).transpose(2,1,0).astype(np.uint8)
    assert labels.max() < 12
    root=ENV / "phantoms/brainweb"
    meta=json.loads((root/"metadata.json").read_text())
    original, legacy_grid=load_ras(PROJECT/"data/brainweb/subject_04_activity.nii.gz")
    native=np.array(meta["native_affine_derived_from_legacy_roi"])
    center=native[:3,:3]@((np.array(labels.shape)-1)/2)+native[:3,3]
    sampled=native.copy()
    sampled[:3,:3]=np.diag(np.array(meta["legacy_resize_roi_shape_xyz"])*legacy_grid.spacing/np.array(labels.shape))
    sampled[:3,3]=center-sampled[:3,:3]@((np.array(labels.shape)-1)/2)
    ladder=np.array([0,0,128,32,0,0,16,0,0,0,0,0],dtype=np.float32)
    if alternative:
        ladder[[3,6]]=[40,12]
    native_pet=ladder[labels]
    if alternative:
        x,y,z=np.ogrid[:362,:434,:362]
        patch=((x-240)/54)**2+((y-240)/76)**2+((z-177)/62)**2<1
        native_pet[patch & (labels==2)]*=.75
    modeled=legacy_grid.resample(native_pet,sampled)
    if subject=="04" and not alternative:
        np.testing.assert_allclose(modeled,original,atol=1e-4)
    placed=legacy_grid.affine.copy()
    placed[:3,3]+=[0,0,14]
    common=scanner.grid.resample(modeled/128,placed).astype(np.float32)
    native[:3,3]+=[0,0,14]
    label_grid=scanner.grid.resample(labels,native,order=0)
    gm=np.argwhere((label_grid==2)|(label_grid==3))*scanner.grid.spacing+scanner.grid.origin
    homogeneous=np.c_[gm,np.ones(len(gm))]
    roi=homogeneous.T@homogeneous/len(gm)
    label=f"subject_{subject}"+("_activity_alt" if alternative else "")
    np.save(OUT/"subjects"/f"{label}_roi.npy",roi)
    return cp.asarray(common), dict(id=subject,alternative=alternative,source=str(path.relative_to(PROJECT)),
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),gm_wm_voxels=len(gm),pathway="FDG crisp labels, legacy grid resampling, common RAS +14 mm",
        data_origin=SOURCE)


def dataset_poses():
    data = json.loads((P1/"data_split_audit.json").read_text())
    base = np.load(P1/"training_cache/transforms.npy")
    old = np.load(P3/"training_cache/expanded_512.npz")
    rng=np.random.default_rng(CONFIG["pose_extension_seed"])
    count=(2048-512)//2
    anchor=matrix(np.c_[rng.uniform(-6,6,(count,3)),np.deg2rad(rng.uniform(-5,5,(count,3)))])
    transforms=np.empty((2*count,4,4))
    pairs=[]
    for i,ref in enumerate(anchor):
        axes=rng.normal(size=(2,3))
        axes/=np.linalg.norm(axes,axis=1,keepdims=True)
        family=("translation","rotation","combined")[i%3]
        h=(.25,.5,1.,2.,5.)[(i//3)%5]
        trans=0. if family=="rotation" else h if family=="translation" else h/np.sqrt(2)
        angle=2*np.arcsin(np.sqrt(max(0,h*h-trans*trans))/(2*SCALE[3]))
        transforms[2*i:2*i+2]=[ref,matrix(np.r_[trans*axes[0],angle*axes[1]])@ref]
        offset=len(base)+416+2*i
        pairs.append((offset,offset+1,family,h))
    all_poses=np.concatenate((base,old["poses"],transforms))
    assert len(np.unique(np.round(all_poses,9),axis=0))==len(all_poses)
    labels=[list(r[1:]) for r in data["pairs"] if r[0]=="train"]
    labels.extend([int(a)+len(base),int(b)+len(base),f,float(m)] for a,b,f,m in old["pairs"])
    labels.extend(pairs)
    return all_poses, labels, data


def cpu_indices(name, group):
    if name=="04":
        return np.array(group["splits"]["train"]+list(range(len(np.load(P1/"training_cache/transforms.npy")),len(np.load(P1/"training_cache/transforms.npy"))+416)))
    return np.asarray(group["splits"]["validation" if name=="06" else "test"])


def chunk_project(projector, image, ids, poses, name, store, base):
    store.mkdir(parents=True,exist_ok=True)
    for j in range(0,len(ids),8):
        indices=ids[j:j+8]
        fresh=[i for i in indices if not (store/f"{i:04d}.npz").exists()]
        if not fresh:
            continue
        rates,_=projector.run([warp(projector.s,image,poses[i]) for i in fresh],base)
        for k,i in enumerate(fresh):
            target=store/f"{i:04d}.npz"
            temp=target.with_suffix(".partial")
            with temp.open("wb") as f:
                np.savez_compressed(f,**{label:item[k] for label,item in rates.items()})
            temp.replace(target)
        if j%48==0:
            print(name,j+len(indices),"of",len(ids),flush=True)


def perturbations(scanner, geom, reverse, poses, subjects, variant):
    with np.load(P2/"training_cache/development.npz") as f:
        labels=f["labels"]
    if variant=="resolution":
        layout={n:geom[n] for n in ("intermediate","fine")}
    else:
        layout={"coarse":geom["coarse"]}
    runner=Project(scanner,reverse,layout)
    for name,image in subjects:
        for n,i in enumerate((0,12,24,36,48,60)):
            path=CACHE/f"dev_{variant}_{name}_{i}.npz"
            if not path.exists():
                if variant=="multiscale":
                    keys={}
                    for h in (.25,1.):
                        base=[poses[i],*axial_pair(poses[i],h)]
                        keys[str(h)]=runner.run([warp(scanner,image,t) for t in base],scanner.mass(image))[0]["coarse"]
                else:
                    features=[matrix(p/SCALE)@poses[i] for p in labels[n]]
                    keys=runner.run([warp(scanner,image,t) for t in features],scanner.mass(image))[0]
                np.savez(path,**keys)
    return runner.peak


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("subjects","extended","resolution","resolution_test","small","subject_acq","activity"))
    parser.add_argument("--maximum",type=int,choices=(512,1024,2048),default=2048)
    args=parser.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    CKPT.mkdir(exist_ok=True,parents=True)
    (OUT/"subjects").mkdir(exist_ok=True)
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    clock=perf_counter()
    scanner=AcquisitionScanner("brainweb",{"view_batch_size":8})
    reverse,geom=geometry_files(scanner)
    poses, pairs, split=dataset_poses()
    if not (CACHE/"poses.npz").exists():
        np.savez(CACHE/"poses.npz",poses=poses,training=np.asarray(pairs))
    if args.stage=="subjects":
        runner=Project(scanner,reverse,{"coarse":geom["coarse"]})
        _,base=activity("04",scanner)
        records=[base]
        all_subjects=("06","18","20","05")
        for name in all_subjects:
            if not (OUT/"subjects"/f"subject_{name}.bin.gz").exists():
                continue
            image,info=activity(name,scanner)
            records.append(info)
            if name=="05":
                # Subject 05 uses the same underlying pose bank as 04 at the same total budget.
                ids=[*split["splits"]["train"],*range(len(np.load(P1/"training_cache/transforms.npy")),
                            len(np.load(P1/"training_cache/transforms.npy"))+args.maximum//2-96)]
            else:
                ids=cpu_indices(name,split)
            chunk_project(runner,image,ids,poses,name,CACHE/f"subject_{name}",scanner.mass(image))
        alt, info=activity("04",scanner,alternative=True)
        records.append(info)
        chunk_project(runner,alt,split["splits"]["test"],poses,"04 activity holdout",CACHE/"activity_alt",scanner.mass(alt))
        save("subject_split_audit.json",dict(split=SPLIT,received=records,training_pose_budget_control=True,
            validation_subject_overlap=False,test_subject_overlap=False,activity_variant_training=False))
        peak=runner.peak
    elif args.stage=="extended":
        runner=Project(scanner,reverse,{"coarse":geom["coarse"]})
        n=len(np.load(P1/"training_cache/transforms.npy"))+416
        ids=range(n,n+args.maximum-512)
        chunk_project(runner,scanner.image,ids,poses,"nested 04",CACHE/"extended_04",scanner.base)
        peak=runner.peak
    elif args.stage=="resolution":
        runner=Project(scanner,reverse,{n:geom[n] for n in ("intermediate","fine")})
        ids=list(cpu_indices("04",split))+split["splits"]["validation"]+split["splits"]["test"]
        chunk_project(runner,scanner.image,ids,poses,"higher resolution 04",CACHE/"resolution_04",scanner.base)
        peak=max(runner.peak,perturbations(scanner,geom,reverse,poses,[("04",scanner.image)],"resolution"))
    elif args.stage=="small":
        peak=perturbations(scanner,geom,reverse,poses,[("04",scanner.image)],"multiscale")
    elif args.stage=="resolution_test":
        from .resolution_data import run
        peak=run(scanner,poses,split)
    elif args.stage=="activity":
        runner=Project(scanner,reverse,{"coarse":geom["coarse"]})
        records=[]
        for name in ("04","18"):
            image,info=activity(name,scanner,alternative=True)
            records.append(info)
            folder="activity_alt" if name=="04" else f"activity_{name}_alt"
            chunk_project(runner,image,split["splits"]["test"],poses,f"{name} activity holdout",CACHE/folder,scanner.mass(image))
        save("activity_split_audit.json",dict(test_only=True,distributions=records))
        peak=runner.peak
    else:
        from .subject_acquisition import run
        peak=run(scanner,reverse,geom["coarse"],activity)
    save(f"projection_{args.stage}_resources.json",dict(wall_s=perf_counter()-clock,device_peak_mib=peak,maximum=args.maximum))


if __name__=="__main__":
    main()
