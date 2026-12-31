"""Evaluate frozen observation-only inference on the archived native acquisitions."""

import csv
import json
from time import perf_counter

import numpy as np
import torch

from .encoder import Conventional, ObservationPipeline, head, pair_features
from .evaluate import load, predict, roc, write
from .learn import Data, OUT, plan
from .poses import marker_error, vector


def fitted(data, entry):
    name, rep, objective, dim, _, _ = entry
    model, _ = load(data, entry)
    payload = torch.load(OUT / "checkpoints" / f"{name}_probes.pt", map_location=data.device, weights_only=True)
    fit = payload["fit"]
    architectures = dict(logistic=torch.nn.Linear(dim * 4, 1),
        detector=torch.nn.Sequential(torch.nn.Linear(dim*4, 48), torch.nn.SiLU(), torch.nn.Linear(48, 1)),
        pose=torch.nn.Sequential(torch.nn.Linear(dim*4, 96), torch.nn.SiLU(), torch.nn.Linear(96, 6)))
    for k, module in architectures.items():
        module.load_state_dict(fit[k])
        fit[k] = module.to(data.device).eval()
    return model, fit, payload["thresholds"]


def intervals(flags):
    changes = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return list(zip(changes[::2], changes[1::2]))


def event_detection(truth, called, start):
    gt_events = intervals(truth)
    detected = intervals(called)
    matched = set()
    delays = []
    for a, b in gt_events:
        options = [(abs(x-a), j, x) for j, (x, y) in enumerate(detected)
                   if j not in matched and x < b+1 and y > a-1]
        if options:
            _, j, x = min(options)
            matched.add(j)
            delays.append(float(start[x] - start[a]))
    return dict(event_precision=len(matched)/len(detected) if detected else None,
                event_recall=len(matched)/len(gt_events) if gt_events else None,
                detection_delay_s=np.median(delays) if delays else None,
                event_false_alarms_per_min=(len(detected)-len(matched))*60/len(truth),
                gt_events=len(gt_events), called_events=len(detected))


def temporals(data, entries, roi):
    rows, frame_rows = [], []
    stats = Conventional(data.geometry, 1, data.device)
    r0 = torch.load(OUT / "checkpoints/R0_COD_cov_probes.pt", map_location=data.device, weights_only=True)
    radius = data.config["roi_marker_radius_mm"]
    trajectories = ["stationary", "sudden", "gradual", "complex"]
    if (OUT / "observed_complex_random_scatter.npz").exists():
        trajectories.append("complex_random_scatter")
    for entry in entries:
        name, _, _, _, layout, _ = entry
        model, fit, thresholds = fitted(data, entry)
        for trajectory in trajectories:
            with np.load(OUT / f"observed_{trajectory}.npz") as obs:
                pooled = obs[("coarse", "fine")[layout]]
                fine = torch.as_tensor(obs["fine"], device=data.device)
                highres = obs["truth"].reshape(60, 10, 4, 4)
                frame_pose = obs["midpoint"]
            cov = ((stats.features(fine, "COD_cov") - r0["stat_mean"]) / r0["stat_std"]).cpu().numpy()
            jumps = np.linalg.norm(np.diff(cov, axis=0), axis=1)
            stable_start = min(range(16), key=lambda a: np.mean(jumps[a:a+4]))
            for strategy in ("adjacent_1s", "first_5s", "stable_5s"):
                if strategy == "adjacent_1s":
                    time = np.arange(1, 60)
                    ref = time - 1
                    observation = pooled[ref]
                    ref_seconds = 1.
                    ref_truth = frame_pose[ref]
                    ref_variability = np.max(marker_error(highres[ref], ref_truth[:, None], radius), axis=1)
                    baseline_ref = cov[ref]
                else:
                    start = 0 if strategy == "first_5s" else stable_start
                    time = np.arange(start+5, 60)
                    ref = np.full(len(time), start)
                    observation = np.repeat(pooled[start:start+5].sum(0, keepdims=True), len(time), axis=0)
                    ref_seconds = 5.
                    ref_truth = np.repeat(frame_pose[start+2:start+3], len(time), axis=0)
                    variability = np.max(marker_error(highres[start:start+5], ref_truth[0], radius))
                    ref_variability = np.full(len(time), variability)
                    with np.load(OUT / f"observed_{trajectory}.npz") as obs:
                        summed = torch.as_tensor(obs["fine"][start:start+5].sum(0, keepdims=True), device=data.device)
                    standardized = ((stats.features(summed, "COD_cov") - r0["stat_mean"]) / r0["stat_std"]).cpu().numpy()
                    baseline_ref = np.repeat(standardized, len(time), axis=0)
                a = model(torch.as_tensor(observation, device=data.device),
                          torch.full((len(time),), ref_seconds, device=data.device))
                b = model(torch.as_tensor(pooled[time], device=data.device), torch.ones(len(time), device=data.device))
                detection, estimates = predict(fit, a, b, False)
                estimate = estimates["mlp"]
                relative = frame_pose[time] @ np.linalg.inv(ref_truth)
                diameter = marker_error(relative, np.eye(4), radius)
                rotation = np.rad2deg(np.linalg.norm(vector(relative)[:, 3:], axis=1))
                pure_rotation = (rotation >= .2) & (np.linalg.norm(relative[:, :3, 3], axis=-1) < .15)
                gt_motion = diameter >= .25
                ref_points = ref_truth @ roi @ ref_truth.transpose(0, 2, 1)
                delta = estimate[:, :3] - relative[:, :3]
                tre = np.sqrt(np.maximum(0, np.einsum("nij,njk,nik->n", delta, ref_points, delta)))
                rot_geodesic = np.rad2deg(np.linalg.norm(vector(estimate @ np.linalg.inv(relative))[:, 3:], axis=1))
                translation = np.linalg.norm(delta[:, :, 3], axis=1)
                drift = None
                if strategy == "adjacent_1s":
                    cumulative = np.eye(4)
                    for t in estimate:
                        cumulative = t @ cumulative
                    cumulative_truth = frame_pose[-1] @ np.linalg.inv(frame_pose[0])
                    drift = marker_error(cumulative, cumulative_truth, radius)
                moving_variability = np.max(marker_error(highres[time], frame_pose[time, None], radius), axis=1)
                for det in ("distance", "logistic", "mlp", "COD_cov"):
                    value = (np.linalg.norm(cov[time] - baseline_ref, axis=1) if det == "COD_cov" else detection[det])
                    threshold = r0["thresholds"]["distance"] if det == "COD_cov" else thresholds[det]
                    called = value > threshold
                    auc, ap = roc(gt_motion, value)
                    row = dict(model=name, trajectory=trajectory, reference=strategy, detector=det,
                        reference_start_s=int(ref[0]), pairs=len(time), mixed_reference_pairs=int(np.sum(ref_variability > .25)),
                        mixed_frame_pairs=int(np.sum(moving_variability > .25)), pure_rotation_pairs=int(pure_rotation.sum()),
                        auroc=auc, auprc=ap, sensitivity_rotation=np.mean(called[pure_rotation]) if pure_rotation.any() else None,
                        false_alarm_frames_per_min=np.sum(called & ~gt_motion)*60/len(called),
                        median_tre_mm=np.median(tre), p95_tre_mm=np.quantile(tre, .95),
                        median_translation_mm=np.median(translation), median_rotation_deg=np.median(rot_geodesic),
                        within_1mm=np.mean(tre <= 1.), adjacent_final_drift_marker_mm=drift,
                        mixed_reference_median_tre_mm=np.median(tre[ref_variability > .25]) if np.any(ref_variability > .25) else None,
                        stable_reference_median_tre_mm=np.median(tre[ref_variability <= .25]) if np.any(ref_variability <= .25) else None)
                    if trajectory == "sudden":
                        row["sudden_transition_tre_mm"] = np.median(tre[moving_variability > .25]) if np.any(moving_variability > .25) else None
                        moved = (time >= 25) & gt_motion
                        row["sudden_postmotion_within_1mm"] = np.mean(tre[moved] <= 1.) if moved.any() else None
                    rows.append(row | event_detection(gt_motion, called, time))
                    for k, t in enumerate(time):
                        frame_rows.append(dict(model=name, detector=det, trajectory=trajectory,
                            reference=strategy, moving_s=t, ref_s=ref[k], score=value[k], call=bool(called[k]),
                            gt_radius_marker_mm=diameter[k], brain_tre_mm=tre[k], gt_rotation_deg=rotation[k],
                            ref_variability_mm=ref_variability[k], moving_variability_mm=moving_variability[k]))
    return rows, frame_rows


def extract(archive, first, size):
    offsets, indices, counts = archive
    ids = indices[offsets[first]:offsets[first+size]]
    counts = counts[offsets[first]:offsets[first+size]]
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    cut = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    return sorted_ids[cut], np.add.reduceat(counts[order], cut, dtype=np.int32)


def raw_slice(archive, first, size):
    offsets, indices, counts = archive
    region = slice(offsets[first], offsets[first+size])
    return indices[region], counts[region]


def device_timing(pipeline, model, fit, raw, first, size, reference):
    sync = torch.cuda.synchronize
    t0 = perf_counter()
    ids, counts = raw_slice(raw, first, size)
    t1 = perf_counter()
    indices, counts_gpu, e = pipeline.send_sparse(ids, counts, size / 10)
    sync()
    t2 = perf_counter()
    mapping = pipeline.device_lookup(indices)
    sync()
    t3 = perf_counter()
    pooled = pipeline.device_group(mapping, counts_gpu)
    sync()
    t4 = perf_counter()
    latent = model(pooled, e)
    sync()
    t5 = perf_counter()
    values = (pair_features(reference, latent) - fit["mean"]) / fit["std"]
    fit["detector"](values).cpu()
    t6 = perf_counter()
    fit["pose"](values).cpu()
    t7 = perf_counter()
    start = perf_counter()
    ids, counts = raw_slice(raw, first, size)
    latent = pipeline.encode(ids, counts, size / 10)
    values = (pair_features(reference, latent) - fit["mean"]) / fit["std"]
    fit["pose"](values).cpu()
    fit["detector"](values).cpu()
    end = perf_counter()
    return dict(sparse_records=len(ids), sparse_extraction_ms=(t1-t0)*1000, transfer_ms=(t2-t1)*1000,
                geometry_lookup_ms=(t3-t2)*1000, grouping_ms=(t4-t3)*1000, encoder_ms=(t5-t4)*1000,
                detection_head_ms=(t6-t5)*1000, pose_head_ms=(t7-t6)*1000, complete_ms=(end-start)*1000)


def timings(data, entries):
    root = OUT.parent.parent / "exp10_acquisition_motion_estimation/results/native/acquisitions/brainweb/complex"
    raw = tuple(np.load(root / f"{key}.npy", mmap_mode="r") for key in ("offsets", "indices", "counts"))
    stats = Conventional(data.geometry, 1, data.device)
    baseline = torch.load(OUT / "checkpoints/R0_COD_cov_probes.pt", map_location=data.device, weights_only=True)
    rows = []
    sync = torch.cuda.synchronize
    for entry in entries:
        name, _, _, dim, layout, _ = entry
        start = perf_counter()
        model, fit, _ = fitted(data, entry)
        if entry[2] == "M1":
            saved = torch.load(OUT / "checkpoints" / f"{name}.pt", map_location=data.device, weights_only=True)
            direct = head(dim).to(data.device).eval()
            direct.load_state_dict(saved["joint_head"])
            first_layer = direct[0]
            # The timing wrapper presents standardized pair features. Fold their inverse
            # affine mapping into the original first layer so it executes the direct head.
            first_layer.bias.add_(first_layer.weight @ fit["mean"])
            first_layer.weight.mul_(fit["std"])
            fit["pose"] = direct
        sync()
        load_ms = (perf_counter() - start)*1000
        pipeline = ObservationPipeline(data.geometry, layout, model)
        for size in (5, 10, 50):
            torch.cuda.reset_peak_memory_stats()
            ref_ids, ref_counts = extract(raw, 0, 10)
            start = perf_counter()
            reference = model(*pipeline.send(pipeline.group(pipeline.lookup(ref_ids), ref_counts), 1.))
            sync()
            reference_ms = (perf_counter() - start) * 1000
            raw_ids, raw_counts = raw_slice(raw, 0, 10)
            start = perf_counter()
            device_reference = pipeline.encode(raw_ids, raw_counts, 1.)
            sync()
            reference_device_ms = (perf_counter() - start) * 1000
            torch.testing.assert_close(reference, device_reference, atol=1e-6, rtol=1e-5)
            for i in range(9):
                first = (20, 210, 470)[i % 3]
                total_start = perf_counter()
                ids, counts = extract(raw, first, size)
                t0 = perf_counter()
                mapped = pipeline.lookup(ids)
                t1 = perf_counter()
                pooled = pipeline.group(mapped, counts)
                t2 = perf_counter()
                y, exposure = pipeline.send(pooled, size/10)
                sync()
                t3 = perf_counter()
                moving = model(y, exposure)
                sync()
                t4 = perf_counter()
                x = (pair_features(reference, moving) - fit["mean"]) / fit["std"]
                fit["detector"](x)
                sync()
                t5 = perf_counter()
                fit["pose"](x)
                sync()
                t6 = perf_counter()
                # A separate end-to-end run avoids inserting a GPU synchronization between stages.
                end_start = perf_counter()
                frame_ids, frame_counts = extract(raw, first, size)
                encoded = model(*pipeline.send(pipeline.group(pipeline.lookup(frame_ids), frame_counts), size/10))
                prepared = (pair_features(reference, encoded) - fit["mean"]) / fit["std"]
                fit["pose"](prepared).cpu()
                fit["detector"](prepared).cpu()
                sync()
                end = perf_counter()
                device_measured = device_timing(pipeline, model, fit, raw, first, size, device_reference)
                if i >= 3:
                    common = dict(model=name, pose_head="joint_direct" if entry[2] == "M1" else "frozen_mlp",
                        exposure_s=size/10, repeat=i-3, occupied_lors=len(ids),
                        patient_specific_setup_ms=0, model_load_ms=load_ms,
                        parameters=sum(p.numel() for p in model.parameters()),
                        latent_bytes=dim*4, scanner_lookup_bytes=sum(v.nbytes for v in data.geometry.values()))
                    rows.append(common | dict(role="cpu_merge_group", sparse_extraction_ms=(t0-total_start)*1000,
                        geometry_lookup_ms=(t1-t0)*1000, grouping_ms=(t2-t1)*1000, transfer_ms=(t3-t2)*1000,
                        encoder_ms=(t4-t3)*1000, detection_head_ms=(t5-t4)*1000, pose_head_ms=(t6-t5)*1000,
                        complete_ms=(end-end_start)*1000, reference_encode_ms=reference_ms))
                    rows.append(common | device_measured | dict(role="gpu_sparse_group", reference_encode_ms=reference_device_ms,
                        peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            if name != entries[0][0]:
                continue
            stats_pipeline = ObservationPipeline(data.geometry, 1, model)
            a = stats.features(stats_pipeline.send(stats_pipeline.group(stats_pipeline.lookup(ref_ids), ref_counts), 1.)[0], "COD_cov")
            for i in range(6):
                first = (20, 210, 470)[i % 3]
                start = perf_counter()
                ids, counts = extract(raw, first, size)
                mapped = stats_pipeline.lookup(ids)
                y, _ = stats_pipeline.send(stats_pipeline.group(mapped, counts), size/10)
                b = stats.features(y, "COD_cov")
                torch.linalg.vector_norm((a-b)/baseline["stat_std"])
                sync()
                rows.append(dict(model="R0_COD_cov", role="physical_detection", exposure_s=size/10, repeat=i,
                    occupied_lors=len(ids), complete_ms=(perf_counter()-start)*1000, patient_specific_setup_ms=0,
                    parameters=0, latent_bytes=36, scanner_lookup_bytes=sum(v.nbytes for v in data.geometry.values())))
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    data = Data("cuda:0")
    with (OUT / "representation_comparison.csv").open() as f:
        records = list(csv.DictReader(f))
    rotation = {row["model"]: float(row["distance_auroc"]) for row in records if row["family"] == "rotation"}
    candidates = [entry for entry in plan(data.config)
                  if entry[2] in ("M3", "M4", "M5") and entry[0] in rotation and
                  rotation[entry[0]] > max(.55, rotation["R0_COD_cov"])]
    candidates.sort(key=lambda entry: rotation[entry[0]], reverse=True)
    selected = candidates[:2]
    roi = np.load(OUT / "brain_roi_moments.npy")
    if selected:
        temporal, frame = temporals(data, selected, roi)
        write("temporal_evaluation.csv", temporal)
        write("temporal_frames.csv", frame)
    else:
        write("temporal_evaluation.csv", [dict(status="pilot gate not passed")])
    primary = [entry for entry in plan(data.config) if entry[0] in ("R2_M1", "R2_M4", "R2_M4_d32",
               "R2_M4_d128", "R2_M4_d256", "R1_M4_coarse", "R1_M4_fine", "R3_M4")]
    entries = list({entry[0]: entry for entry in primary + selected}.values())
    write("runtime_memory.csv", timings(data, entries))
    (OUT / "temporal_selection.json").write_text(json.dumps(dict(models=[entry[0] for entry in selected],
        rule="top two contrastive checkpoints by unseen-pose rotation distance AUROC, above both 0.55 and COD+cov"), indent=2))


if __name__ == "__main__":
    main()
