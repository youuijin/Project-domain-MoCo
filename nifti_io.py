"""Export motion-frame activity volumes and optional sinograms from a simulation run."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from motion import RigidPose, warp_volume


EXPORT_KINDS = ("activity", "sinogram", "all")


def activity_affine(spacing, origin, *, brainweb=False):
    affine = np.eye(4)
    affine[:3, :3] = np.diag(spacing)
    affine[:3, 3] = origin
    if brainweb:
        # BrainWeb NPZ arrays use the package's flipped y axis.
        affine[1, :] *= -1
    return affine


def save_activity_nifti(path, activity, affine):
    image = nib.Nifti1Image(activity, affine)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, code="scanner")
    image.set_sform(affine, code="scanner")
    nib.save(image, path)


def save_sinogram_nifti(path, array, axis_order):
    image = nib.Nifti1Image(array, None, dtype=array.dtype)
    image.header["descrip"] = f"Sinogram axes: {axis_order} (bin indices)"
    nib.save(image, path)


def export_run_nifti(run_dir, *, kind="activity", phantom_path=None):
    from phantom import load_reference

    """Write NIfTI copies under the run's nifti directory and return that path."""
    if kind not in EXPORT_KINDS:
        raise ValueError(f"Unknown NIfTI export kind {kind!r}")
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    frame_paths = [
        run_dir / f"frame_{index:03d}.npz"
        for index in range(len(metadata["poses"]))
    ]
    if set(frame_paths) != set(run_dir.glob("frame_*.npz")) or not frame_paths:
        raise ValueError("Frame NPZ sequence does not match the simulation metadata")

    if kind in ("activity", "all"):
        phantom_path = Path(metadata["phantom"] if phantom_path is None else phantom_path)
        reference, spacing, origin, affine = load_reference(metadata, phantom_path)

    output_dir = run_dir / "nifti"
    with TemporaryDirectory(dir=run_dir) as staging:
        staged = Path(staging)
        for index, frame_path in enumerate(frame_paths):
            with np.load(frame_path) as frame:
                if kind in ("activity", "all"):
                    pose = RigidPose(**metadata["poses"][index])
                    if not np.allclose(pose.matrix(), frame["T_ref_to_frame"]):
                        raise ValueError(f"Pose and stored transform disagree for {frame_path.name}")
                    activity = reference if index == 0 else warp_volume(reference, pose, spacing, origin)
                    save_activity_nifti(staged / f"{frame_path.stem}_activity.nii.gz", activity, affine)

                if kind in ("sinogram", "all"):
                    for key in ("projection", "counts"):
                        if key not in frame:
                            continue
                        save_sinogram_nifti(
                            staged / f"{frame_path.stem}_{key}.nii.gz",
                            frame[key],
                            metadata["sinogram_axis_order"],
                        )

        output_dir.mkdir(exist_ok=True)
        for path in staged.iterdir():
            path.replace(output_dir / path.name)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--kind", choices=EXPORT_KINDS, default="activity")
    parser.add_argument("--phantom", type=Path, help="Override the phantom NPZ path recorded in the run")
    args = parser.parse_args()
    try:
        print(export_run_nifti(args.run_dir, kind=args.kind, phantom_path=args.phantom))
    except (OSError, ValueError) as error:
        parser.error(str(error))
