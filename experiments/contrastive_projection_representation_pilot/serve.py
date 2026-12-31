"""Standalone observed-pair inference using only scanner geometry and frozen weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .encoder import Encoder, ObservationPipeline, pair_features


def restore(checkpoints, name, device):
    with np.load(checkpoints / "scanner_geometry.npz") as archive:
        geometry = dict(archive)
    saved = torch.load(checkpoints / f"{name}.pt", map_location="cpu", weights_only=True)
    probe = torch.load(checkpoints / f"{name}_probes.pt", map_location="cpu", weights_only=True)
    dim = saved["dim"]
    model = Encoder(saved["representation"], dim, geometry, saved["layout"])
    model.load_state_dict(saved["encoder"])
    model.to(device).eval()
    statistics = probe["fit"]
    detect = torch.nn.Sequential(torch.nn.Linear(dim*4, 48), torch.nn.SiLU(), torch.nn.Linear(48, 1))
    pose = torch.nn.Sequential(torch.nn.Linear(dim*4, 96), torch.nn.SiLU(), torch.nn.Linear(96, 6))
    detect.load_state_dict(statistics["detector"])
    pose.load_state_dict(statistics["pose"])
    pipeline = ObservationPipeline(geometry, saved["layout"], model, pose.to(device).eval(), detect.to(device).eval())
    return pipeline, statistics["mean"].to(device), statistics["std"].to(device), probe["thresholds"]["mlp"]


@torch.inference_mode()
def run(checkpoints, model, ref, mov, device):
    pipeline, mean, std, threshold = restore(checkpoints, model, device)
    a, b = (pipeline.encode(*item) for item in (ref, mov))
    feature = (pair_features(a, b) - mean) / std
    logit = pipeline.detector(feature).item()
    value = pipeline.pose_head(feature).cpu().numpy().ravel()
    value[3:] /= 57.15476
    return dict(detection_logit=logit, calibrated_motion_call=logit > threshold,
        translation_mm=value[:3].tolist(), rotation_vector_rad=value[3:].tolist(),
        convention="T_moving @ inverse(T_reference)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--moving", type=Path, required=True)
    parser.add_argument("--ref-exposure", type=float, required=True)
    parser.add_argument("--moving-exposure", type=float, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    def observed(path, exposure):
        with np.load(path) as archive:
            indices, counts = archive["indices"], archive["counts"]
        if (indices.ndim != 1 or counts.shape != indices.shape or not len(indices) or
                indices.dtype.kind not in "iu" or np.any(indices < 0) or
                not np.isfinite(counts).all() or np.any(counts <= 0) or
                not np.isfinite(exposure) or exposure <= 0):
            parser.error("Provide sparse integer LOR indices, positive observed counts and positive exposure.")
        return indices, counts, exposure

    result = run(args.checkpoints, args.model, observed(args.reference, args.ref_exposure),
                 observed(args.moving, args.moving_exposure), args.device)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
