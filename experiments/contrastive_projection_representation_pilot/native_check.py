"""Independent native-Poisson check of small-rotation statistics and grouped encoders."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent / "results"


def simulate():
    import cupy as cp
    from scipy.spatial.transform import Rotation

    from motion import RigidPose
    from ..exp04_accelerated_estimation.features import GeometryMoments
    from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, draw
    from .prepare import grouped_sparse

    cp.get_default_memory_pool().set_limit(size=9 * 2**30)
    split = json.loads((OUT / "data_split_audit.json").read_text())
    transforms = np.load(OUT / "training_cache/transforms.npy")
    lookup = dict(np.load(OUT / "checkpoints/scanner_geometry.npz"))
    scanner = AcquisitionScanner("brainweb", {"view_batch_size": 8})
    moments = GeometryMoments(scanner)
    validation = split["splits"]["validation"][::4]
    pairs = [(a, b, v) for section, a, b, k, v in split["pairs"] if section == "test" and k == "rotation" and v <= 2]
    anchors = sorted({a for a, _, _ in pairs})[:3]
    pairs = [(a, b, v) for a, b, v in pairs if a in anchors]
    np.save(OUT / "native_rotation_pairs.npy", np.array(pairs))
    np.save(OUT / "native_validation_poses.npy", validation)
    start = perf_counter()
    for i in sorted(set(validation) | {p for a, b, _ in pairs for p in (a, b)}):
        target = OUT / "training_cache" / f"native_pose_{i:03d}.npz"
        if target.exists():
            continue
        transform = transforms[i]
        angles = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)
        pose = RigidPose(tuple(transform[:3, 3]), tuple(angles))
        image = scanner.warp(scanner.image, pose)
        count = 12 if i in anchors else 6
        rngs = [np.random.default_rng(s) for s in np.random.SeedSequence([174923, i]).spawn(count)]
        samples, expected = draw(scanner, image, 300000, rngs, lambda: None)
        coarse, fine, cov, totals = [], [], [], []
        for ids, w in samples:
            coarse.append(grouped_sparse(ids, w, lookup, 0))
            fine.append(grouped_sparse(ids, w, lookup, 1))
            cov.append(moments.for_sample(ids, cp.asarray(w), groups=(), order=2)["covariance"])
            totals.append(w.sum())
        np.testing.assert_array_equal(np.sum(coarse, axis=-1), totals)
        np.testing.assert_array_equal(np.sum(fine, axis=-1), totals)
        np.savez(target, coarse=coarse, fine=fine, covariance=cov, totals=totals, expected=expected)
        print("Independent native-Poisson pose", i, "seconds", round(perf_counter()-start, 1), flush=True)


def evaluate():
    import torch

    from .evaluate import load, roc, score, write
    from .learn import Data, plan

    torch.set_num_threads(2)
    data = Data("cuda:0")
    pairs = np.load(OUT / "native_rotation_pairs.npy")
    val = np.load(OUT / "native_validation_poses.npy")
    observations = {}
    for i in sorted(set(val) | set(pairs[:, :2].astype(int).ravel())):
        with np.load(OUT / "training_cache" / f"native_pose_{i:03d}.npz") as sample:
            observations[i] = dict(sample)
    validation_stats = np.concatenate([observations[i]["covariance"] for i in val])
    std = np.std(validation_stats, axis=0)
    rows = []
    base = {i: torch.tensor(value["covariance"] / std, dtype=torch.float32)
            for i, value in observations.items()}

    def evaluate_pairs(name, latent, conventional):
        for a, b, magnitude in pairs:
            a, b = int(a), int(b)
            reference = latent[a][:6]
            for moving, kind in ((latent[a][6:12], False), (latent[b][:6], True)):
                distances = score(reference, moving, conventional).detach().cpu().numpy()
                rows.extend(dict(model=name, anchor=a, rotation_mm=magnitude, moving=kind, repeat=r, distance=v)
                            for r, v in enumerate(distances))

    evaluate_pairs("native_COD_cov", base, True)
    for entry in plan(data.config):
        if entry[0] not in ("R2_M1", "R2_M3", "R2_M4", "R2_M5", "R1_M4_coarse", "R1_M4_fine", "R3_M4"):
            continue
        model, _ = load(data, entry)
        with torch.inference_mode():
            latent = {i: model(torch.as_tensor(sample[("coarse", "fine")[entry[4]]], device=data.device),
                               torch.ones(len(sample["totals"]), device=data.device)).cpu()
                      for i, sample in observations.items()}
        evaluate_pairs(entry[0], latent, False)
    summary = []
    for model in dict.fromkeys(r["model"] for r in rows):
        for level in (0., .25, .5, 1., 2.):
            selected = [r for r in rows if r["model"] == model and (not level or r["rotation_mm"] == level)]
            y = np.asarray([r["moving"] for r in selected], bool)
            x = np.asarray([r["distance"] for r in selected])
            auc, ap = roc(y, x)
            summary.append(dict(model=model, rotation_mm=level or "all", auroc=auc, auprc=ap,
                negative_count=int((~y).sum()), positive_count=int(y.sum()),
                sensitivity_at_matched_fpr=np.mean(x[y] > np.quantile(x[~y], .95, method="higher"))))
    write("native_rotation_pairs.csv", rows)
    write("native_rotation_check.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("simulate", "evaluate"))
    if parser.parse_args().phase == "simulate":
        simulate()
    else:
        evaluate()
