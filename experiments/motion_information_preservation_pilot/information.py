"""Local empirical sensitivity of the fixed Pilot 1 preprocessing and checkpoints."""

import numpy as np
import torch
from torch.nn import functional as F

from ..contrastive_projection_representation_pilot.encoder import Encoder, head, pair_features
from .common import AXES, CACHE, CFG, OUT, PILOT, full_matrix, spectrum, write
from .models import GroupedEncoder

OLD = ("R1_M1_coarse", "R1_M1_fine", "R1_M4_coarse", "R1_M4_fine", "R2_M1", "R2_M5")


def restore(name, geometry, device="cuda:0", root=None):
    root = PILOT / "checkpoints" if root is None else root
    saved = torch.load(root / f"{name}.pt", map_location=device, weights_only=True)
    if "input_mode" in saved:
        model=GroupedEncoder(saved["dim"],geometry,saved["layout"],saved["input_mode"]).to(device).eval()
    else:
        model=Encoder(saved["representation"],saved["dim"],geometry,saved["layout"]).to(device).eval()
    model.load_state_dict(saved["encoder"])
    reg = None
    if saved["joint_head"] is not None:
        reg = head(saved["dim"]).to(device).eval()
        reg.load_state_dict(saved["joint_head"])
    return model, reg, saved["layout"]


def noise_information(feature, h, shrinkage=.25):
    # feature coordinates are [base, tx-, tx+, ..., rz-, rz+], sharing no noise.
    n = feature.shape[1]
    mu = feature.mean(axis=1)
    jac = (mu[2::2] - mu[1::2]).T / (2*h)
    cov = np.atleast_2d(np.cov(feature[0], rowvar=False, ddof=1))
    regularizer=max(np.trace(cov)/len(cov)*1e-5,1e-14)
    stabilized=(1-shrinkage)*cov+shrinkage*np.diag(np.diag(cov))+np.eye(len(cov))*regularizer
    info=jac.T@np.linalg.solve(stabilized,jac)
    _,singular,right = np.linalg.svd(jac,full_matrices=False)
    sign=np.sign(right[np.arange(len(right)),np.argmax(np.abs(right),axis=1)])
    right*=sign[:,None]
    return info, dict(noise_rms=np.sqrt(np.trace(cov)), covariance_shrinkage=shrinkage,
        covariance_regularizer=regularizer, repeats=n, **{f"jac_s{i+1}": v for i,v in enumerate(singular)},
        **{f"jac_right_s{i+1}_{axis}": right[i,j] for i in range(len(right)) for j,axis in enumerate(AXES)})


def transform(x, rule):
    count=x.sum(-1,keepdim=True).clamp_min(1.)
    if rule=="raw_counts_exposure":
        return x
    if rule=="exposure_normalized":
        return x  # Fixed 1 s throughout this audit.
    if rule=="sqrt_counts":
        return torch.sqrt(x)
    if rule=="normalized_plus_total":
        return torch.cat((x/count,torch.log(count)),dim=-1)
    if rule=="encoder_sqrt_plus_total":
        return torch.cat((torch.sqrt(x/count),torch.log(count)),dim=-1)
    if rule=="total_normalized":
        return x/count
    raise ValueError(rule)


def normalization_readout(rates, obs, h, rule):
    # Score-aligned readout. High-dimensional input covariance is estimated after
    # reduction, using independently drawn observations, not inverted at cell count.
    expected = transform(rates,rule)
    values = transform(obs,rule)
    keep = rates[0] >= .02
    if expected.shape[-1] > len(keep):
        keep = torch.cat((keep,torch.ones(1,device=rates.device,dtype=torch.bool)))
    expected=expected[:,keep]
    values=values[:,:,keep]
    d=(expected[2::2]-expected[1::2]).T/(2*h)
    variance=torch.var(values[0,:32],dim=0).clamp_min(1e-14)
    floor=variance[variance>1e-13].median().clamp_min(1e-14)*.02
    sd=(variance+floor).sqrt()
    # SVD handles the (possibly) dependent directions of normalized inputs.
    direction=torch.linalg.svd(d/sd[:,None],full_matrices=False).U
    return (((values[:,32:]-expected[0])/sd)@direction).cpu().double().numpy()


def sample(rates, n, generator):
    return torch.poisson(rates[:,None,:].expand(-1,n,-1),generator=generator)


def selected_latents(rates, obs, model, head_model, ref_generator):
    width=obs.shape[-1]
    per=len(obs[0])
    latent=[]
    for part in obs.reshape(-1,width).split(48):
        latent.append(model(part,torch.ones(len(part),device=part.device)))
    z=torch.cat(latent).reshape(13,per,-1)
    if head_model is None:
        return z,None
    references=torch.poisson(rates[0][None].expand(13*per,-1),generator=ref_generator)
    a=[]
    for part in references.split(48):
        a.append(model(part,torch.ones(len(part),device=part.device)))
    prediction=head_model(pair_features(torch.cat(a),z.reshape(13*per,-1))).reshape(13,per,6)
    return z,prediction


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device="cuda:0"
    geometry=dict(np.load(PILOT/"checkpoints/scanner_geometry.npz"))
    models={name:restore(name,geometry) for name in OLD}
    rows, norm_rows, stages, weak=[],[],[],[]
    for target in sorted(CACHE.glob("diagnostic_*.npz")):
        parts=target.stem.removeprefix("diagnostic_")
        phantom,pose=parts.rsplit("_",1)
        print("Local information",phantom,pose,flush=True)
        with np.load(target) as packed:
            native=packed["native"][0]
            for j,h in enumerate(CFG["information_steps_mm"]):
                for layout,key in enumerate(("coarse","fine")):
                    rates=torch.as_tensor(packed[key][j],device=device)
                    obs=sample(rates,CFG["poisson_repeats"]+32,
                               torch.Generator(device).manual_seed(CFG["seed"]+j+int(pose)*10+layout))
                    tag=dict(phantom=phantom,pose_id=int(pose),displacement_mm=h,layout=key,nominal_count=300000)
                    r=rates.cpu().numpy().astype(np.float64)
                    y=r[0]
                    jac=(r[2::2]-r[1::2]).T/(2*h)
                    positive=y>0
                    weighted=jac[positive]/np.sqrt(y[positive,None])
                    raw=weighted.T@weighted
                    derivative_total=jac[positive].sum(0)
                    total_info=np.outer(derivative_total,derivative_total)/y.sum()
                    analytic=tag|dict(kind="conditional_positive_support_poisson")
                    norm_rows.append(full_matrix(analytic|dict(stage="raw_counts_poisson"),raw))
                    norm_rows.append(full_matrix(analytic|dict(stage="shape_conditioned_on_observed_total"),raw-total_info))
                    norm_rows.append(full_matrix(analytic|dict(stage="total_count_only",total_fraction_trace=np.trace(total_info)/np.trace(raw)),total_info))
                    if h==.25:
                        stages.append(full_matrix(tag|dict(stage=f"expected_{key}",kind="poisson"),raw,native))
                        q,v=spectrum(raw)
                        weak.append(tag|dict(stage=f"expected_{key}",min_eigen=q[0],
                            **{a:v[i,0] for i,a in enumerate(AXES)}))
                        if layout==0:
                            stages.append(full_matrix(tag|dict(stage="expected_native",kind="poisson"),native,native))
                            q,v=spectrum(native)
                            weak.append(tag|dict(stage="expected_native",min_eigen=q[0],
                                **{a:v[i,0] for i,a in enumerate(AXES)}))
                    for rule in ("raw_counts_exposure","total_normalized","sqrt_counts","normalized_plus_total",
                                 "exposure_normalized","encoder_sqrt_plus_total"):
                        read=normalization_readout(rates,obs,h,rule)
                        info,extra=noise_information(read,h)
                        output=full_matrix(tag|extra|dict(stage=rule,kind="empirical_score_readout"),info)
                        norm_rows.append(output)
                        if h==.25 and rule=="encoder_sqrt_plus_total":
                            stages.append(output)
                    for name,(model,reg,m) in models.items():
                        if layout!=m:
                            continue
                        z,pred=selected_latents(rates,obs[:,32:],model,reg,
                            torch.Generator(device).manual_seed(CFG["seed"]+391+int(pose)*10+j))
                        for stage,value in ((f"{name}_latent",z),(f"{name}_head",pred)):
                            if value is None:
                                continue
                            values=value.cpu().double().numpy()
                            for n,shrink in ((128,.25),(64,.25),(32,.25),(128,.10),(128,.75)):
                                info,extra=noise_information(values[:,:n],h,shrink)
                                row=full_matrix(tag|extra|dict(stage=stage,kind="empirical_latent_or_head"),info)
                                rows.append(row)
                                if n==128 and shrink==.25 and h==.25:
                                    stages.append(row)
                                    q,v=spectrum(info)
                                    weak.append(tag|dict(stage=stage,min_eigen=q[0],
                                        **{a:v[i,0] for i,a in enumerate(AXES)},
                                        **{f"raw_svd_{a}": extra[f"jac_right_s6_{a}"] for a in AXES}))
    write("information_loss_by_stage.csv",stages)
    write("normalization_ablation.csv",norm_rows)
    write("latent_local_sensitivity.csv",rows)
    write("weak_motion_directions.csv",weak)


if __name__=="__main__":
    main()
