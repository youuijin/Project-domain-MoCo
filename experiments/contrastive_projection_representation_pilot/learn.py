"""Matched training with independent grouped Poisson resampling."""

from pathlib import Path
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .encoder import Encoder, head, normalized, pair_features
from .poses import marker_error, vector

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SCALE = np.array([1, 1, 1, 57.15476, 57.15476, 57.15476])


class Data:
    def __init__(self, device):
        self.device = device
        self.config = json.loads((HERE / "config.json").read_text())
        self.audit = json.loads((OUT / "data_split_audit.json").read_text())
        self.geometry = dict(np.load(OUT / "checkpoints/scanner_geometry.npz"))
        self.transforms = np.load(OUT / "training_cache/transforms.npy")
        relative = self.transforms[None, :] @ np.linalg.inv(self.transforms[:, None])
        self.relative = torch.as_tensor(vector(relative) * SCALE, dtype=torch.float32, device=device)
        self.magnitude = torch.as_tensor(marker_error(relative, np.eye(4), self.config["roi_marker_radius_mm"]),
                                         dtype=torch.float32, device=device)
        self.cached = {}

    def rates(self, phantom, layout):
        key = (phantom, layout)
        if key not in self.cached:
            values = np.zeros((len(self.transforms), np.prod(self.geometry[f"shape{layout}"])), np.float32)
            index = range(len(self.transforms)) if phantom == "brainweb04" else self.audit["splits"]["test"]
            for i in index:
                with np.load(OUT / f"training_cache/{phantom}_{i:03d}.npz") as archive:
                    values[i] = archive[("coarse", "fine")[layout]]
            self.cached[key] = torch.as_tensor(values, device=self.device)
        return self.cached[key]

    def draw(self, poses, counts, layout, rng, phantom="brainweb04"):
        poses = torch.as_tensor(poses, dtype=torch.long, device=self.device)
        counts = torch.as_tensor(counts, dtype=torch.float32, device=self.device)
        rates = self.rates(phantom, layout)[poses]
        return torch.poisson(rates * counts[..., None], generator=rng), counts / self.config["nominal_rate"]

    def rng(self, number):
        return torch.Generator(device=self.device).manual_seed(number)


def plan(config):
    dim = config["primary_dimension"]
    entries = [(f"R2_{model}", "R2", model, dim, 0, False)
               for model in ("M1", "M3", "M4", "M5")]
    entries.extend((f"R2_M4_d{d}", "R2", "M4", d, 0, False)
                   for d in config["latent_dimensions"] if d != dim)
    entries.extend((f"R1_{model}_{size}", "R1", model, dim, i, False)
                   for i, size in enumerate(("coarse", "fine")) for model in ("M1", "M4"))
    entries.extend((("R3_M4", "R3", "M4", dim, 0, False),
                    ("R2_M4_equal_count", "R2", "M4", dim, 0, True)))
    return entries


def train(data, entry):
    name, representation, objective, dim, layout, equal_only = entry
    cfg = data.config
    seed = cfg["seed"]
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    noise = data.rng(seed + 1)
    encoder = Encoder(representation, dim, data.geometry, layout).to(data.device)
    live_head = head(dim).to(data.device) if objective in ("M1", "M5") else None
    params = list(encoder.parameters()) + ([] if live_head is None else list(live_head.parameters()))
    optimizer = torch.optim.AdamW(params, lr=.0015, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["fit_steps"], eta_min=.00015)
    pairs = np.array([(a, b) for section, a, b, _, _ in data.audit["pairs"] if section == "train"])
    batch_size = cfg["batch_size"]
    diag = torch.arange(batch_size, device=data.device)
    budget = cfg["fit_steps"]
    history = []
    for step in range(budget):
        labels = pairs[shuffle.choice(len(pairs), batch_size // 2, replace=False)].ravel()
        a_count = shuffle.choice(cfg["counts"], batch_size)
        if equal_only or step < budget // 3:
            b_count = a_count
        else:
            b_count = np.where(shuffle.random(batch_size) < .55, a_count, shuffle.choice(cfg["counts"], batch_size))
        obs1, exp1 = data.draw(labels, a_count, layout, noise)
        obs2, exp2 = data.draw(labels, b_count, layout, noise)
        z1, z2 = encoder(torch.cat((obs1, obs2)), torch.cat((exp1, exp2))).chunk(2)
        za, zb = normalized(z1), normalized(z2)
        magnitudes = data.magnitude[labels[:, None], labels[None, :]]
        nce = za @ zb.T / .13
        loss_contrast = (F.cross_entropy(nce, diag) + F.cross_entropy(nce.T, diag)) / 2
        dist = (za[:, None, :] - zb[None, :, :]).square().sum(-1).clamp_min(1e-8).sqrt()
        target = 1.42 * magnitudes / (magnitudes + 2.0)
        weight = 1 + 2 * (magnitudes < 5)
        metric = ((dist - target).square() * weight).mean()
        invariance = dist.diagonal().square().mean()
        loss_pose = torch.zeros((), device=data.device)
        if live_head is not None:
            # Designed hard pairs, broader independent training poses, and stationary pairs.
            swap = np.arange(batch_size) ^ 1
            permutation = shuffle.permutation(batch_size)
            selected = np.stack((swap, permutation, np.arange(batch_size)), axis=1)
            index = torch.as_tensor(selected, device=data.device)
            features = pair_features(z1[:, None, :].expand(-1, 3, -1), z2[index])
            truth = data.relative[labels[:, None], labels[selected]]
            loss_pose = F.smooth_l1_loss(live_head(features), truth, beta=.7)
        if objective == "M1":
            loss = loss_pose
        elif objective == "M3":
            loss = loss_contrast + .05 * invariance
        elif objective == "M4":
            # Weaken negative competition for very small physical differences.
            negative_factor = (.12 + .88 * magnitudes / (magnitudes + 1.0)).clamp_min(.12)
            negative_factor.fill_diagonal_(1.)
            adjusted = nce + negative_factor.log()
            soft_contrast = (F.cross_entropy(adjusted, diag) + F.cross_entropy(adjusted.T, diag)) / 2
            loss = .45 * soft_contrast + 3 * metric + .1 * invariance
        else:
            loss = loss_pose + .25 * loss_contrast + .05 * invariance
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.)
        optimizer.step()
        schedule.step()
        if step % 75 == 0 or step == budget - 1:
            history.append(dict(step=step, loss=float(loss.detach()), noise=float(invariance.detach()),
                                contrast=float(loss_contrast.detach()), motion=float(loss_pose.detach())))
    return encoder, live_head, history


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose GPU 0 only before training.")
    torch.set_float32_matmul_precision("high")
    data = Data("cuda:0")
    for entry in plan(data.config):
        name, representation, objective, dim, layout, equal_only = entry
        target = OUT / "checkpoints" / f"{name}.pt"
        if target.exists() or args.model and name not in args.model:
            continue
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        encoder, live_head, history = train(data, entry)
        torch.cuda.synchronize()
        payload = dict(name=name, representation=representation, objective=objective, dim=dim, layout=layout,
                       equal_only=equal_only, encoder=encoder.cpu().state_dict(),
                       joint_head=None if live_head is None else live_head.cpu().state_dict(),
                       training_history=history, training_s=perf_counter() - start,
                       peak_training_mib=torch.cuda.max_memory_allocated() / 2**20)
        temp = target.with_suffix(".tmp")
        torch.save(payload, temp)
        temp.replace(target)
        print(name, round(payload["training_s"], 1), round(payload["peak_training_mib"]), flush=True)


if __name__ == "__main__":
    main()
