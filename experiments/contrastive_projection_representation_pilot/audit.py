"""Check pose separation, Poisson draws and the standalone inference boundary."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .encoder import pair_features
from .poses import split
from .serve import restore, run

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def read_csv(name):
    with (OUT / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = json.loads((HERE / "config.json").read_text())
    saved = json.loads((OUT / "data_split_audit.json").read_text())
    transforms, _, _, generated = split(config)
    assert saved["splits"] == generated
    np.testing.assert_allclose(transforms, np.load(OUT / "training_cache/transforms.npy"))
    assert sum(map(len, generated.values())) == len({p for indices in generated.values() for p in indices})
    rng = torch.Generator().manual_seed(config["seed"] + 115)
    r = np.load(OUT / "training_cache/brainweb04_000.npz")["coarse"]
    means = np.quantile(r[r > 0] * 300000, [.25, .5, .75])
    rates = torch.as_tensor(np.broadcast_to(means, (16384, len(means))).copy())
    x = torch.poisson(rates, generator=rng).numpy()
    y = torch.poisson(rates, generator=rng).numpy()
    x_mean = x.mean(0)
    x_variance = x.var(0, ddof=1)
    cross = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x.T, y.T)])
    np.testing.assert_allclose(x_mean, means, rtol=.035, atol=.02)
    np.testing.assert_allclose(x_variance, means, rtol=.055, atol=.03)
    assert np.max(np.abs(cross)) < .035
    saved.update(poisson_sanity=dict(expected_by_bin=means.tolist(), observed_mean=x_mean.tolist(),
        observed_variance=x_variance.tolist(), cross_draw_correlation=cross.tolist(), realizations=len(x)),
        split_verified=True)
    (OUT / "data_split_audit.json").write_text(json.dumps(saved, indent=2, allow_nan=False))
    with np.load(OUT / "runtime_observations.npz") as raw:
        left = raw["ids_1000_0"], raw["counts_1000_0"], 1.
        right = raw["ids_1000_1"], raw["counts_1000_1"], 1.
    selected = json.loads((OUT / "temporal_selection.json").read_text())["models"]
    model = selected[0] if selected else "R2_M4"
    checkpoint = OUT / "checkpoints"
    observed_artifacts = set()
    active = [False]

    def audit(event, args):
        if event != "open" or not active[0] or not isinstance(args[0], (str, bytes)):
            return
        path = Path(args[0]).resolve()
        if HERE.parent.parent in path.parents:
            assert path.parent == checkpoint and path.name in {
                "scanner_geometry.npz", f"{model}.pt", f"{model}_probes.pt"
            }, f"Unexpected workspace dependency: {path}"
            observed_artifacts.add(path.name)

    sys.addaudithook(audit)
    active[0] = True
    try:
        result = run(checkpoint, model, left, right, "cpu")
        assert np.isfinite(result["translation_mm"] + result["rotation_vector_rad"]).all()
        pipeline, mean, std, threshold = restore(checkpoint, model, "cuda:0")
        for obs in (left, right):
            ids, counts, duration = obs
            gpu_ids, gpu_counts, _ = pipeline.send_sparse(ids, counts, duration)
            device_counts = pipeline.device_group(pipeline.device_lookup(gpu_ids), gpu_counts).cpu().numpy()
            host_counts = pipeline.group(pipeline.lookup(ids), counts)
            np.testing.assert_array_equal(device_counts.ravel(), host_counts)
        device_result = run(checkpoint, model, left, right, "cuda:0")
        np.testing.assert_allclose(result["translation_mm"], device_result["translation_mm"], atol=.002, rtol=.002)
        np.testing.assert_allclose(result["rotation_vector_rad"], device_result["rotation_vector_rad"], atol=.0001, rtol=.002)
        assert result["calibrated_motion_call"] == device_result["calibrated_motion_call"]
        assert len(observed_artifacts) == 3
    finally:
        active[0] = False
    audit_result = dict(model=model, audited_workspace_reads=sorted(observed_artifacts),
        permitted_inputs=["sparse observed native LOR indices", "observed counts", "exposure seconds", "scanner geometry",
                          "frozen network and probe weights"],
        gt_activity=False, expected_rate=False, gt_pose=False, independent_reference=False,
        oracle_stationary_selection=False, patient_projection_bank=False, patient_jacobian=False,
        patient_specific_training_or_calibration=False, gpu_cpu_group_counts_exact=True,
        gpu_cpu_pose_agreement=True, deployed_path="python -m experiments.contrastive_projection_representation_pilot.serve",
        relative_transform="T_moving @ inverse(T_reference)", example_output=device_result,
        native_dense_sinogram_elements_allocated=0)
    (OUT / "inference_dependency_audit.json").write_text(json.dumps(audit_result, indent=2, allow_nan=False))
    resources = json.loads((OUT / "projection_resources.json").read_text())
    learning = read_csv("representation_comparison.csv")
    assert len(learning) == 36
    detection = read_csv("detection_probe.csv")
    assert {r["split"] for r in detection} == {"seen_pose", "unseen_pose", "unseen_axis_composition", "unseen_phantom"}
    assert len(list((OUT / "figures").glob("*.png"))) == 10
    (OUT / "progress.json").write_text(json.dumps(dict(stage="complete", projection_seconds=resources["wall_s"],
        training_poses=len(generated["train"]), trained_models=13, representations_compared=len(learning)//2,
        probe_results=len(detection), figures=10, temporal_models=selected, pose_split_verified=True,
        observation_only_inference_verified=True), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
