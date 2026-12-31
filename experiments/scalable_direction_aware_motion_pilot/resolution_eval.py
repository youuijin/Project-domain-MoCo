"""Evaluation of matched native test observations at each input resolution."""
import numpy as np
import torch

from ..contrastive_projection_representation_pilot.evaluate import specs
from ..contrastive_projection_representation_pilot.learn import Data
from ..direction_aware_geometric_motion_pilot.evaluate import restore
from ..motion_information_preservation_pilot.information import noise_information
from .common import CACHE, CKPT, P2, write
from .evaluate import checkpoints, stats


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    data=Data("cuda:0")
    rows=[r for r in specs(data,"test",4) if r[4]==r[5]==300000]
    a,b,rep=np.array([(r[0],r[1],r[6]) for r in rows]).T
    truth=data.transforms[b]@np.linalg.inv(data.transforms[a])
    results=[]
    information=[]
    with np.load(P2/"training_cache/development.npz") as f:
        coarse=f["rates"][:, :13]
    for tag,resolution in (("A4_fixed","coarse"),("res_intermediate","intermediate"),("res_fine","fine")):
        if tag not in checkpoints():
            continue
        geometry=dict(np.load(CKPT/f"geometry_{resolution}.npz"))
        base={}
        for i in data.audit["splits"]["test"]:
            with np.load(CACHE/"resolution_observed"/f"{i:04d}.npz") as f:
                base[i]=f[resolution]
        for checkpoint in checkpoints()[tag]:
            state,encoder,head=restore(checkpoint,geometry,data.device)
            encoded={}
            torch.cuda.reset_peak_memory_stats()
            for i,x in base.items():
                encoded[i]=encoder(torch.as_tensor(x,device=data.device),torch.ones(4,device=data.device))
            ref=torch.stack([encoded[i][k] for i,k in zip(a,rep)])
            mov=torch.stack([encoded[i][(k+1)%4] for i,k in zip(b,rep)])
            pred=head(ref,mov)[1]
            info=dict(model=tag,checkpoint=checkpoint.stem,layout=resolution,seed=state["seed"],
                      cells=int(np.prod(geometry["shape0"])),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                      parameters=sum(x.numel() for x in encoder.parameters())+sum(x.numel() for x in head.parameters()),
                      draws="same 4 native Poisson observations per underlying pose",training_s=state["training_s"])
            results.extend(info|r for r in stats(ref,mov,pred,truth,rows,"matched_native_test"))
            for j,anchor in enumerate((0,12,24,36,48,60)):
                if resolution=="coarse":
                    expected=coarse[j]
                else:
                    with np.load(CACHE/f"dev_resolution_04_{anchor}.npz") as f:
                        expected=f[resolution][:13]
                rate=torch.as_tensor(expected,device=data.device)
                batches=rate[:,None].expand(-1,32,-1).flatten(0,1).split(32)
                rng=data.rng(204730+anchor)
                values=[]
                for batch in batches:
                    sampled=torch.poisson(batch,generator=rng)
                    values.append(torch.nn.functional.normalize(
                        encoder(sampled,torch.ones(len(batch),device=data.device)),dim=-1))
                latent=torch.cat(values).reshape(13,32,-1).cpu().double().numpy()
                fisher,extra=noise_information(latent,.5,.25)
                information.append(info|dict(pose_id=anchor,weakest_information=np.linalg.eigvalsh(fisher)[0],
                    stationary_noise=extra["noise_rms"],weakest_jacobian_singular=extra["jac_s6"]))
    write("input_resolution_comparison.csv",results)
    write("input_resolution_empirical_information.csv",information)


if __name__=="__main__":
    main()
