"""Held-out Poisson, pose, count and phantom evaluation of frozen representations."""

import argparse
import csv
from itertools import product

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch
from torch.nn import functional as F

from .encoder import Conventional, Encoder, head, normalized, pair_features
from .learn import Data, OUT, SCALE, plan
from .poses import marker_error, matrix, vector


def write(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def roc(y, score):
    y, score = np.asarray(y, bool), np.asarray(score)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        return None, None
    ranks = rankdata(score)
    auc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    order = np.argsort(-score)
    cumulative = np.cumsum(y[order])
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    ap = np.sum(np.diff(np.r_[0, cumulative[ends]]) * cumulative[ends] / (ends + 1)) / n_pos
    return float(auc), float(ap)


def score(a, b, conventional):
    if not conventional:
        a, b = normalized(a), normalized(b)
    return torch.linalg.vector_norm(a - b, dim=-1)


def load(data, entry):
    name, rep, _, dim, layout, _ = entry
    payload = torch.load(OUT / "checkpoints" / f"{name}.pt", map_location=data.device, weights_only=True)
    model = Encoder(rep, dim, data.geometry, layout).to(data.device)
    model.load_state_dict(payload["encoder"])
    model.eval().requires_grad_(False)
    return model, payload


def specs(data, split, poisson_reps):
    cfg = data.config
    rates = cfg["counts"]
    pairs = [item[1:] for item in data.audit["pairs"] if item[0] == split]
    counts = [(a, a) for a in rates] + [(rates[0], rates[-1]), (rates[-1], rates[0])]
    rows = []
    for (a, b, motion, magnitude), (r, m), rep in product(pairs, counts, range(poisson_reps)):
        rows.extend(((a, a, motion, 0., r, m, rep), (a, b, motion, magnitude, r, m, rep)))
    return rows


@torch.inference_mode()
def views(data, encode, layout, rows, noise_seed, phantom="brainweb04"):
    rng = data.rng(noise_seed)
    ref, mov = [], []
    keys = np.asarray([[a, b, r, m] for a, b, _, _, r, m, _ in rows])
    for block in np.array_split(keys, max(1, (len(keys) + 47) // 48)):
        a, b, r, m = block.T
        left, le = data.draw(a, r, layout, rng, phantom)
        right, re = data.draw(b, m, layout, rng, phantom)
        ref.append(encode(left, le))
        mov.append(encode(right, re))
    return torch.cat(ref).clone(), torch.cat(mov).clone()


def additional_pairs(data, generator, size):
    idx = np.array(data.audit["splits"]["train"])
    stages = [(a, b, family, mag) for st, a, b, family, mag in data.audit["pairs"] if st == "train"]
    output = []
    for i in range(size):
        a, b, family, mag = stages[i % len(stages)]
        if i % 3 == 0:
            a, b = generator.choice(idx, 2, replace=False)
            mag = float(data.magnitude[a, b].item())
            family = "combined"
        if i % 5 == 0:
            b, mag = a, 0.
        if i % 2 == 0:
            a, b = b, a
        r, m = generator.choice(data.config["counts"], 2)
        if i % 3:
            m = r
        output.append((int(a), int(b), family, mag, int(r), int(m), i))
    return output


def probes(data, a, b, rows):
    x = pair_features(a, b).detach()
    y = data.relative[[r[0] for r in rows], [r[1] for r in rows]]
    label = torch.as_tensor([r[3] > 0 for r in rows], dtype=torch.float32, device=x.device)
    mean = x.mean(0)
    std = x.std(0).clamp_min(x.std(0).median().clamp_min(1e-5) * .25)
    x = (x - mean) / std
    x1 = torch.cat((x, torch.ones((len(x), 1), device=x.device)), dim=-1)
    xd, yd = x1.double().cpu().numpy(), y.double().cpu().numpy()
    linear = np.linalg.lstsq(xd, yd, rcond=1e-5)[0]
    gram = xd.T @ xd
    penalty = np.eye(len(gram)) * len(xd) * .01
    penalty[-1, -1] = 0
    ridge = np.linalg.solve(gram + penalty, xd.T @ yd)
    torch.manual_seed(data.config["seed"] + 601)
    linear_detect = torch.nn.Linear(x.shape[1], 1).to(x.device)
    detect = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 48), torch.nn.SiLU(), torch.nn.Linear(48, 1)).to(x.device)
    pose = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 96), torch.nn.SiLU(), torch.nn.Linear(96, 6)).to(x.device)
    gradient = torch.optim.AdamW(list(linear_detect.parameters()) + list(detect.parameters()) + list(pose.parameters()), lr=.003)
    choose = data.rng(data.config["seed"] + 602)
    for _ in range(data.config["probe_steps"]):
        idx = torch.randint(len(x), (128,), device=x.device, generator=choose)
        loss = (F.binary_cross_entropy_with_logits(detect(x[idx]).ravel(), label[idx]) +
                F.binary_cross_entropy_with_logits(linear_detect(x[idx]).ravel(), label[idx]) +
                F.smooth_l1_loss(pose(x[idx]), y[idx], beta=.5))
        gradient.zero_grad(set_to_none=True)
        loss.backward()
        gradient.step()
    return dict(mean=mean, std=std, linear=torch.as_tensor(linear, device=x.device, dtype=x.dtype),
                ridge=torch.as_tensor(ridge, device=x.device, dtype=x.dtype), logistic=linear_detect.eval(),
                detector=detect.eval(), pose=pose.eval())


@torch.inference_mode()
def predict(fit, a, b, conventional, live=None):
    x = pair_features(a, b)
    features = (x - fit["mean"]) / fit["std"]
    augmented = torch.cat((features, torch.ones((len(x), 1), device=x.device)), dim=-1)
    det = dict(distance=score(a, b, conventional), logistic=fit["logistic"](features).ravel(),
               mlp=fit["detector"](features).ravel())
    poses = dict(linear=augmented @ fit["linear"], ridge=augmented @ fit["ridge"], mlp=fit["pose"](features))
    if live is not None:
        poses["joint_head"] = live(x)
    return ({k: v.cpu().numpy() for k, v in det.items()},
            {k: matrix(v.cpu().numpy() / SCALE) for k, v in poses.items()})


def metrics(tag, y, values, truth, det, poses, radius, thresholds):
    negatives = values[~y]
    p1, p2 = [], []
    for name, value in det.items():
        auc, ap = roc(y, value)
        cutoff = np.quantile(value[~y], .95, method="higher")
        calibrated = thresholds[name]
        p1.append(tag | dict(head=name, auroc=auc, auprc=ap, sensitivity_at_matched_fpr=np.mean(value[y] > cutoff),
                             empirical_fpr=np.mean(value[~y] > cutoff), calibrated_threshold=calibrated,
                             calibrated_fpr=np.mean(value[~y] > calibrated),
                             calibrated_sensitivity=np.mean(value[y] > calibrated)))
    for name, prediction in poses.items():
        tre = marker_error(prediction, truth, radius)
        rot = vector(prediction @ np.linalg.inv(truth))[:, 3:]
        p2.append(tag | dict(head=name, median_tre_mm=np.median(tre), p95_tre_mm=np.quantile(tre, .95),
            within_1mm=np.mean(tre <= 1.), median_translation_mm=np.median(np.linalg.norm(
                prediction[:, :3, 3] - truth[:, :3, 3], axis=1)),
            median_rotation_deg=np.median(np.rad2deg(np.linalg.norm(rot, axis=1))),
            moving_median_tre_mm=np.median(tre[y])))
    noise = tag | dict(same_pairs=len(negatives), same_mean=np.mean(negatives), same_median=np.median(negatives),
        same_p95=np.quantile(negatives, .95), different_median=np.median(values[y]),
        noise_to_motion_median_ratio=np.median(negatives) / max(float(np.median(values[y])), 1e-10))
    return noise, p1, p2


def spectrum(values):
    values = values - values.mean(axis=0)
    singular = np.linalg.svd(values, compute_uv=False)
    eigenvalues = singular**2 / max(1, len(values)-1)
    probabilities = eigenvalues / max(eigenvalues.sum(), 1e-20)
    rank = np.exp(-np.sum(probabilities * np.log(probabilities.clip(1e-20))))
    return eigenvalues, rank


@torch.inference_mode()
def local(data, model, layout):
    index = np.asarray(data.audit["axes"])
    poses = np.r_[index[:, 1], index[:, 2], np.repeat(index[0, 0], 96)]
    out = []
    for counts in data.config["counts"]:
        rng = data.rng(176013 + counts)
        parts = []
        repeated = np.repeat(poses[:12], 64)
        for batch in np.array_split(np.r_[repeated, poses[12:]], 24):
            y, e = data.draw(batch, np.full(len(batch), counts), layout, rng)
            parts.append(model(y, e).cpu().numpy())
        features = np.concatenate(parts)
        means = features[:768].reshape(12, 64, -1).mean(1)
        jacobian = (means[6:] - means[:6]).T  # The full central separation is 1 mm-equivalent.
        singular = np.linalg.svd(jacobian, compute_uv=False)
        covariance = np.atleast_2d(np.cov(features[768:], rowvar=False))
        shrinkage = .25 * np.trace(covariance) / len(covariance)
        stabilized = .75 * covariance + np.eye(len(covariance)) * max(shrinkage, 1e-12)
        information = np.linalg.eigvalsh(jacobian.T @ np.linalg.solve(stabilized, jacobian))
        norm = np.linalg.norm(jacobian, axis=0)
        p = singular**2 / max(np.sum(singular**2), 1e-20)
        out.append(dict(count=counts, effective_rank=np.exp(-np.sum(p*np.log(p.clip(1e-20))))) |
                   {f"s{i+1}": v for i, v in enumerate(singular)} |
                   {f"axis_{k}": v for k, v in zip(("tx", "ty", "tz", "rx", "ry", "rz"), norm)} |
                   {f"empirical_information_eig{i+1}": v for i, v in enumerate(information)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = Data("cuda:0")
    torch.set_float32_matmul_precision("high")
    radius = data.config["roi_marker_radius_mm"]
    seed = data.config["seed"]
    output = {key: [] for key in ("latent_noise_stability", "motion_discriminability", "latent_information",
                                 "detection_probe", "pose_probe", "pairs", "representation_comparison", "local_sensitivity")}
    detailed_train = additional_pairs(data, np.random.default_rng(seed + 22), 1728)
    validations = specs(data, "validation", 2)
    known = specs(data, "train", 2)
    test = specs(data, "test", 4)
    composition = specs(data, "composition", 8)
    all_entries = plan(data.config)
    all_entries += [(f"R0_{name}", "R0", name, 0, 1, False) for name in
                    ("COD", "COD_cov", "direction", "plucker", "regional")]
    for entry in all_entries:
        name, rep, objective, dim, layout, _ = entry
        if args.model and name not in args.model:
            continue
        print("Evaluating", name, flush=True)
        conventional = rep == "R0"
        live, payload = None, {}
        if conventional:
            statistics = Conventional(data.geometry, layout, data.device)
            raw = lambda y, e: statistics.features(y, objective)
            a, b = views(data, raw, layout, detailed_train, seed + 23)
            mean, std = a.mean(0), a.std(0)
            std = std.clamp_min(std.median().clamp_min(1e-7) * .15)
            encode = lambda y, e: (raw(y, e) - mean) / std
            a, b = (a - mean) / std, (b - mean) / std
            dim = int(a.shape[-1])
            payload.update(stat_mean=mean.cpu(), stat_std=std.cpu())
        else:
            encode, payload = load(data, entry)
            a, b = views(data, encode, layout, detailed_train, seed + 23)
            if payload["joint_head"] is not None:
                live = head(dim).to(data.device)
                live.load_state_dict(payload["joint_head"])
                live.eval()
        fit = probes(data, a, b, detailed_train)
        va, vb = views(data, encode, layout, validations, seed + 31)
        expected = np.array([r[3] > 0 for r in validations])
        dv, _ = predict(fit, va, vb, conventional, live)
        thresholds = {k: float(np.quantile(v[~expected], .95, method="higher")) for k, v in dv.items()}
        payload = dict(fit={k: v.state_dict() if isinstance(v, torch.nn.Module) else v.cpu()
                            for k, v in fit.items()}, thresholds=thresholds) | {
            k: payload[k] for k in ("stat_mean", "stat_std") if k in payload}
        torch.save(payload, OUT / "checkpoints" / f"{name}_probes.pt")
        primary = []
        features, labels = [], []
        for scope, phantom, rows, e_seed in (("seen_pose", "brainweb04", known, seed + 42),
                 ("unseen_pose", "brainweb04", test, seed + 72),
                 ("unseen_axis_composition", "brainweb04", composition, seed + 80),
                 ("unseen_phantom", "modified_shepp_logan", test, seed + 93)):
            a, b = views(data, encode, layout, rows, e_seed, phantom)
            y = np.array([r[3] > 0 for r in rows])
            r_a, r_b, mags, rf, mf = (np.asarray([r[i] for r in rows]) for i in (0, 1, 3, 4, 5))
            families = np.asarray([r[2] for r in rows])
            det, poses = predict(fit, a, b, conventional, live)
            truth = data.transforms[r_b] @ np.linalg.inv(data.transforms[r_a])
            values = det["distance"]
            for r, m in sorted(set(zip(rf, mf))):
                mask = (rf == r) & (mf == m)
                for family in ("all", "translation", "rotation", "combined"):
                    select = mask if family == "all" else mask & (families == family)
                    if not select.any():
                        continue
                    tag = dict(model=name, representation=rep, objective=objective, dimension=dim, split=scope,
                               phantom=phantom, ref_count=r, moving_count=m, family=family, pairs=int(select.sum()))
                    noise, p1, p2 = metrics(tag, y[select], values[select], truth[select],
                        {k: v[select] for k, v in det.items()}, {k: v[select] for k, v in poses.items()}, radius, thresholds)
                    output["latent_noise_stability"].append(noise)
                    output["detection_probe"].extend(p1)
                    output["pose_probe"].extend(p2)
                    for magnitude in data.config["magnitudes_mm"]:
                        motion = select & np.isclose(mags, magnitude)
                        if not motion.any():
                            continue
                        same = select & (mags == 0)
                        labels_motion = np.r_[np.zeros(same.sum(), bool), np.ones(motion.sum(), bool)]
                        v = np.r_[values[same], values[motion]]
                        auc, ap = roc(labels_motion, v)
                        output["motion_discriminability"].append(tag | dict(displacement_mm=magnitude,
                            magnitude_pairs=int(motion.sum()), auroc=auc, auprc=ap, latent_median=np.median(values[motion]),
                            sensitivity_at_matched_fpr=np.mean(values[motion] > np.quantile(values[same], .95, method="higher"))))
                    if scope == "unseen_pose" and r == m == 300000 and family in ("all", "rotation"):
                        d = p1[0]
                        reg = next(item for item in p2 if item["head"] == "mlp")
                        primary.append(tag | dict(distance_auroc=d["auroc"], matched_fpr_sensitivity=d["sensitivity_at_matched_fpr"],
                            mlp_detection_auroc=p1[-1]["auroc"], mlp_pose_tre_mm=reg["median_tre_mm"],
                            mlp_moving_tre_mm=reg["moving_median_tre_mm"], noise_ratio=noise["noise_to_motion_median_ratio"],
                            magnitude_spearman=spearmanr(mags[select & y], values[select & y]).statistic,
                            parameters=0 if conventional else sum(p.numel() for p in encode.parameters())))
            if scope in ("unseen_pose", "unseen_phantom"):
                select = np.arange(len(rows))[::5]
                features.extend(b[select].cpu().numpy())
                labels.extend((phantom, int(r_b[k]), int(mf[k]), str(families[k])) for k in select)
            for idx in range(len(rows)):
                if scope != "unseen_pose" and idx % 3:
                    continue
                output["pairs"].append(dict(model=name, split=scope, family=families[idx], magnitude_mm=mags[idx],
                    ref_pose=r_a[idx], moving_pose=r_b[idx], replicate=rows[idx][-1],
                    ref_count=rf[idx], moving_count=mf[idx], distance=values[idx]))
        x = np.asarray(features)
        singular, eff = spectrum(x)
        x0 = x - x.mean(0)
        _, _, vectors = np.linalg.svd(x0, full_matrices=False)
        projected = x0 @ vectors[:2].T
        np.savez(OUT / f"latent_{name}.npz", pca=projected, labels=np.asarray(labels))
        label_array = np.asarray(labels)
        for axis, column in (("phantom", 0), ("pose_within_brainweb", 1), ("count", 2), ("family", 3)):
            selected = (label_array[:, 0] == "brainweb04") if column == 1 else np.ones(len(x), bool)
            center = x[selected].mean(axis=0)
            total = np.sum((x[selected] - center) ** 2)
            between = 0.
            for label in np.unique(label_array[selected, column]):
                group = x[selected & (label_array[:, column] == label)]
                between += len(group) * np.sum((group.mean(axis=0) - center) ** 2)
            output["latent_information"].append(dict(model=name, kind="cluster", statistic=axis,
                value=between / max(total, 1e-20), effective_rank=eff, total_variance=singular.sum()))
        output["latent_information"].extend(dict(model=name, kind="spectrum", statistic=i + 1, value=v,
            effective_rank=eff, total_variance=singular.sum()) for i, v in enumerate(singular))
        output["representation_comparison"].extend(row | dict(effective_rank=eff,
                                                               latent_total_variance=singular.sum()) for row in primary)
        if conventional and objective != "COD_cov":
            continue
        output["local_sensitivity"].extend(dict(model=name) | row for row in local(data, encode, layout))
    for key, rows in output.items():
        if rows:
            write(f"{key}.csv", rows)
    write("contrastive_ablation.csv", output["representation_comparison"])


if __name__ == "__main__":
    main()
