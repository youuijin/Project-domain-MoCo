"""Compare pooled MLEM with framewise MLEM and image-domain motion correction."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from listmode import bin_listmode_frames
from motion import RigidPose, warp_volume, warp_volume_transform
from nifti_io import activity_affine, save_activity_nifti
from physics import frame_prompt_corrections
from projection import compute_backend_name, projector_from_metadata, sensitivity_fov, to_numpy
from reconstruction import mlem
from registration import register_frame
from simulation import frame_truth, reference_truth
from visualization import save_comparison, save_coronal_residuals


def compare_reconstructions(run, output, *, iterations, registration, window_s=None, sensitivity_floor=None):
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    metadata = json.loads((run / "metadata.json").read_text())
    events = np.load(run / "events.npy", allow_pickle=False, mmap_mode="r")
    edges, transforms, constant_pose = frame_truth(run, metadata, window_s)
    if len(transforms) != len(edges) - 1:
        raise ValueError("Frame poses must match reconstruction windows")
    true_to_reference = transforms[0] @ np.linalg.inv(transforms)
    exposure_s = np.diff(edges)
    projector = projector_from_metadata(metadata)
    initial = sensitivity_fov(projector, sensitivity_floor)
    spacing, origin = to_numpy(projector.voxel_size), to_numpy(projector.img_origin)
    backend = compute_backend_name()
    print(f"Reconstruction backend: {backend}", flush=True)
    brainweb = metadata.get("brainweb_y_reversed", Path(metadata["phantom"]).parent.name == "brainweb")
    affine = activity_affine(spacing, origin, brainweb=brainweb)
    pooled_counts = np.zeros(projector.out_shape, dtype=np.int64)
    pooled_weights = 0.0
    pooled_background = 0.0
    corrected_sum = np.zeros(projector.in_shape, dtype=np.float32)
    true_motion_sum = np.zeros_like(corrected_sum)
    records = []

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "comparison"
        (staged / "frames").mkdir(parents=True)
        bins = bin_listmode_frames(events, edges, projector)
        corrections = frame_prompt_corrections(run, metadata, edges)
        for index, (counts, model) in enumerate(zip(bins, corrections, strict=True)):
            pooled_counts += counts
            background = model.background_rate * exposure_s[index]
            pooled_weights += model.weights * exposure_s[index]
            pooled_background += background
            reconstruction = mlem(projector, counts, iterations=iterations, initial=initial,
                                  weights=model.weights, background=background)
            if index == 0:
                reference = reconstruction / exposure_s[index]
                pose, correlation = RigidPose(), 1.0
                aligned = reconstruction
            else:
                pose, correlation = register_frame(
                    reference, reconstruction / exposure_s[index], spacing, origin, mode=registration
                )
                aligned = warp_volume(reconstruction, pose, spacing, origin)

            corrected_sum += aligned
            true_frame_to_ref = true_to_reference[index]
            oracle = (
                reconstruction if np.allclose(true_frame_to_ref, np.eye(4))
                else warp_volume_transform(reconstruction, true_frame_to_ref, spacing, origin)
            )
            true_motion_sum += oracle
            save_activity_nifti(staged / "frames" / f"frame_{index:03d}_mlem.nii.gz",
                                reconstruction / exposure_s[index], affine)
            save_activity_nifti(staged / "frames" / f"frame_{index:03d}_registered.nii.gz",
                                aligned / exposure_s[index], affine)
            estimated = pose.matrix()
            residual = estimated @ transforms[index] @ np.linalg.inv(transforms[0])
            records.append({
                "frame": index,
                "events": int(counts.sum(dtype=np.int64)),
                "correlation": correlation,
                "estimated_frame_to_ref": estimated.tolist(),
                "true_frame_to_ref": true_frame_to_ref.tolist(),
                "constant_pose_in_frame": bool(constant_pose[index]),
                "translation_error_mm": float(np.linalg.norm(residual[:3, 3])),
                "rotation_error_deg": float(np.rad2deg(Rotation.from_matrix(residual[:3, :3]).magnitude())),
            })
            print(f"Frame {index:03d} complete", flush=True)

        total_duration = float(edges[-1] - edges[0])
        pooled = mlem(projector, pooled_counts, iterations=iterations, initial=initial, background=pooled_background,
                      weights=pooled_weights / total_duration) / total_duration
        corrected = corrected_sum / total_duration
        oracle = true_motion_sum / total_duration
        save_activity_nifti(staged / "pooled_mlem.nii.gz", pooled, affine)
        save_activity_nifti(staged / "registered_mlem.nii.gz", corrected, affine)
        save_activity_nifti(staged / "true_motion_mlem.nii.gz", oracle, affine)
        volumes = {
            "Pooled MLEM": pooled, "Frame MLEM + registration": corrected, "Frame MLEM + true motion": oracle,
        }
        save_comparison(staged / "comparison.png", volumes, spacing, brainweb)
        summary = {
            "source_listmode": str(run.resolve()),
            "frame_edges_s": edges.tolist(),
            "events": len(events),
            "mlem_iterations": iterations,
            "compute_backend": backend,
            "sensitivity_floor_fraction": sensitivity_floor,
            "prompt_corrections": "pose-matched attenuation and known backgrounds" if "prompt_model" in metadata else "none",
            "registration": registration,
            "true_motion_model": "inverse of the simulated pose relative to the first reconstruction frame; midpoint pose for mixed frames",
            "mixed_pose_frames": [i for i, constant in enumerate(constant_pose) if not constant],
            "frames": records,
        }
        truth = reference_truth(metadata, projector, transforms[0], total_duration, len(events))
        if truth is not None:
            save_coronal_residuals(staged / "coronal_gt_comparison.png", truth, volumes, spacing)
            truth_norm = np.linalg.norm(truth.ravel())
            summary["nrmse_to_reference_phantom"] = {
                "pooled_mlem": float(np.linalg.norm((pooled - truth).ravel()) / truth_norm),
                "registered_mlem": float(np.linalg.norm((corrected - truth).ravel()) / truth_norm),
                "true_motion_mlem": float(np.linalg.norm((oracle - truth).ravel()) / truth_norm),
            }
        (staged / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Moving list-mode acquisition directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--window-s", type=float, help="Reconstruction window for a dynamic list-mode run")
    parser.add_argument("--sensitivity-floor", type=float, help="Restrict initialization to a fraction of peak stationary sensitivity")
    parser.add_argument("--registration", choices=("translation", "rigid"), default="rigid")
    args = parser.parse_args()
    try:
        compare_reconstructions(
            args.run, args.output, iterations=args.iterations, registration=args.registration, window_s=args.window_s,
            sensitivity_floor=args.sensitivity_floor,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)
