"""Image-domain translation and rigid registration."""

import numpy as np
from scipy.ndimage import center_of_mass, gaussian_filter
from scipy.optimize import minimize

from motion import RigidPose, warp_volume


def register_frame(reference, moving, spacing, origin, *, mode):
    """Fit a moving-to-reference transform using image correlation."""
    spacing = np.asarray(spacing)
    center = tuple(np.asarray(origin) + (np.asarray(reference.shape) - 1) * spacing / 2)
    # Estimate motion on images smoothed in physical units, then warp the original reconstruction.
    fixed = gaussian_filter(reference, 3.5 / spacing)[::2, ::2, ::2].copy(order="C")
    source = gaussian_filter(moving, 3.5 / spacing)[::2, ::2, ::2].copy(order="C")
    coarse_spacing = 2 * spacing
    initial = np.clip(
        (np.asarray(center_of_mass(fixed)) - center_of_mass(source)) * coarse_spacing, -25, 25
    )
    bounds = [(-25, 25)] * 3
    if mode == "rigid":
        initial = np.r_[initial, np.zeros(3)]
        bounds += [(-25, 25)] * 3

    def pose_at(parameters):
        angles = tuple(parameters[3:]) if mode == "rigid" else (0.0, 0.0, 0.0)
        return RigidPose(tuple(parameters[:3]), angles, center)

    fixed -= fixed.mean()
    fixed_norm = np.linalg.norm(fixed.ravel())
    if fixed_norm == 0:
        raise ValueError("The reference frame has no image contrast for registration")

    def objective(parameters):
        warped = warp_volume(source, pose_at(parameters), coarse_spacing, origin)
        warped -= warped.mean()
        norm = np.linalg.norm(warped.ravel()) * fixed_norm
        return -float(np.dot(fixed.ravel(), warped.ravel()) / norm) if norm > 0 else 1.0

    result = minimize(
        objective, initial, method="Powell", bounds=bounds,
        options={"maxiter": 30, "xtol": 0.05, "ftol": 1e-5},
    )
    return pose_at(result.x), float(-result.fun)


def gpu_prepare_registration(reference, spacing, origin, *, levels=(2, 1), metric="ncc"):
    """Prepare fixed physical samples once for a repeated GPU registration benchmark."""
    import cupy as cp
    from cupyx.scipy.ndimage import gaussian_filter as smooth

    spacing,origin=map(np.asarray,(spacing,origin))
    image=cp.ascontiguousarray(reference,dtype=cp.float32)
    mass=image.sum(dtype=cp.float64)
    centroid=[]
    for i,n in enumerate(image.shape):
        marginal=image.sum(axis=tuple(j for j in range(3) if j!=i),dtype=cp.float64)
        centroid.append(float(cp.dot(marginal,cp.arange(n,dtype=cp.float64))/mass))
    prepared=[]
    for level in levels:
        blur_mm=3.5 if level==2 else 1.8
        volume=smooth(image,blur_mm/spacing,mode="constant")
        step=max(2,int(np.ceil(2*level/float(np.min(spacing)))))
        raster=volume[::step,::step,::step]
        keep=cp.argwhere(raster>0.055*raster.max())
        if len(keep)<30:
            raise ValueError("Reference has inadequate sampled contrast")
        if len(keep)>9_000:
            keep=keep[cp.linspace(0,len(keep)-1,9_000,dtype=cp.int32)]
        value=raster[tuple(keep.T)]
        points=cp.ascontiguousarray(keep.astype(cp.float32)*cp.asarray(step*spacing,dtype=cp.float32)
                                    +cp.asarray(origin,dtype=cp.float32))
        fixed=value-value.mean()
        quantized=(cp.minimum((value/cp.maximum(value.max(),1e-12)*31).astype(cp.int32),31)
                   if metric=="mi" else None)
        prepared.append((blur_mm,step,points,fixed,cp.linalg.norm(fixed),quantized))
    return np.asarray(centroid)*spacing+origin,prepared


def gpu_rigid_registration(reference, moving, spacing, origin, center, fit, *,
                           metric="ncc", initialization="centroid", levels=(2, 1), bounds=18.,
                           budgets=(55, 65), prepared=None):
    """Estimate reference-to-scanner motion at fixed reference points on the GPU."""
    import cupy as cp
    from cupyx.scipy.ndimage import gaussian_filter as smooth
    from cupyx.scipy.ndimage import map_coordinates

    spacing, origin, center = map(np.asarray, (spacing, origin, center))
    moving = cp.ascontiguousarray(moving, dtype=cp.float32)
    if metric not in ("ncc","mi") or initialization not in ("identity","centroid"):
        raise ValueError("Expected NCC or MI and identity or centroid initialization")
    if prepared is None:
        prepared=gpu_prepare_registration(reference,spacing,origin,levels=levels,metric=metric)
    fixed_center,pyramids=prepared
    choice=np.zeros(6)
    if initialization=="centroid":
        mass=moving.sum(dtype=cp.float64)
        centroid=[]
        for i,n in enumerate(moving.shape):
            marginal=moving.sum(axis=tuple(j for j in range(3) if j!=i),dtype=cp.float64)
            centroid.append(float(cp.dot(marginal,cp.arange(n,dtype=cp.float64))/mass))
        choice[:3]=np.clip(np.asarray(centroid)*spacing+origin-fixed_center,-bounds,bounds)
    all_trace=[]
    outcome=None
    scale=cp.asarray(spacing,dtype=cp.float32)
    offset=cp.asarray(origin,dtype=cp.float32)
    for (blur_mm,step,points,fixed,norm,qa),budget in zip(pyramids,budgets,strict=True):
        b=smooth(moving,blur_mm/spacing,mode="constant")
        if metric=="mi":
            vmax=cp.quantile(b[::step,::step,::step],.995)

        def objective(x):
            mat=RigidPose(tuple(x[:3]),tuple(x[3:]),tuple(center)).matrix()
            rot=cp.asarray(mat[:3,:3],dtype=cp.float32)
            shift=cp.asarray(mat[:3,3],dtype=cp.float32)
            coords=(((points@rot.T+shift)-offset)/scale).T
            sample=map_coordinates(b,coords,order=1,mode="constant",cval=0.)
            if metric=="mi":
                qb=cp.clip((sample/cp.maximum(vmax,1e-12)*31).astype(cp.int32),0,31)
                hist=cp.bincount(qa*32+qb,minlength=1024).reshape(32,32)
                prob=hist/hist.sum()
                independent=prob.sum(axis=1)[:,None]*prob.sum(axis=0)[None,:]
                positive=prob>0
                return -float(cp.sum(prob[positive]*cp.log(prob[positive]/independent[positive])))
            residual=sample-sample.mean()
            denom=norm*cp.linalg.norm(residual)
            return -float(cp.dot(fixed,residual)/cp.maximum(denom,1e-12))

        outcome=fit(objective,choice,budget,bounds)
        choice=outcome["x"]
        all_trace.extend(outcome["trace"])
    outcome["trace"]=all_trace
    return outcome
