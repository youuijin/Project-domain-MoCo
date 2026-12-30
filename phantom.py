"""Phantom sources, tissue maps, physical grids, and activity metadata."""

import argparse
from dataclasses import dataclass
from gzip import open as gzip_open
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from configuration import PROJECT, config, run_command
from nifti_io import activity_affine, save_activity_nifti

DATA_DIR = PROJECT / "data"
BRAINWEB_SUBJECTS = (4, 5, 6, 18, 20, 38, *range(41, 55))
DATASETS = {
    "shepp": DATA_DIR / "shepp_logan" / "shepp_logan_3d.npz",
    **{
        f"brainweb_{index}": DATA_DIR / "brainweb" / f"subject_{subject:02d}.npz"
        for index, subject in enumerate(BRAINWEB_SUBJECTS, start=1)
    },
}
BRAINWEB_DIR = DATA_DIR / "brainweb"
SHEPP_DIR = DATA_DIR / "shepp_logan"
SOURCE_DIR = PROJECT.parent / "ParallelProj" / "phantom_data"
LABELS = ("background", "CSF", "gray matter", "white matter", "fat", "muscle",
          "muscle/skin", "skull", "vessels", "connective (around fat)", "dura", "marrow")


def resolve_phantom(name_or_path):
    """Accept a dataset alias or an explicit path to a phantom NPZ."""
    name = str(name_or_path)
    path = DATASETS.get(name.lower(), Path(name))
    if not path.is_file():
        raise FileNotFoundError(f"Phantom data for {name!r} was not found at {path}")
    return path


def download_subject(subject, data_dir=BRAINWEB_DIR):
    """Return the path to a prepared subject NPZ."""
    stem = f"subject_{subject:02d}"
    data_dir = Path(data_dir)
    output = data_dir / f"{stem}.npz"
    if output.is_file():
        return output

    import brainweb

    raw_name = stem + ".bin.gz"
    url = brainweb.LINKS.get(raw_name)
    if url is None:
        raise ValueError(f"Unknown BrainWeb subject {subject}")
    data_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=data_dir) as staging_dir:
        staged = Path(staging_dir)
        cached_raw = data_dir / raw_name
        raw_file = cached_raw
        if not cached_raw.is_file():
            raw_file = staged / raw_name
            with urlopen(url.replace("http://", "https://", 1), timeout=60) as response:
                with raw_file.open("wb") as file:
                    copyfileobj(response, file)

        labels = brainweb.load_file(str(raw_file))
        activity, mu = brainweb.toPetMmr(labels, modes=[brainweb.FDG, brainweb.Mu])
        # Package arrays are axial-first. Preserve its y-axis flip and put axial last.
        activity = np.ascontiguousarray(activity[:, ::-1].transpose(2, 1, 0), dtype=np.float32)
        mu_per_mm = np.ascontiguousarray(mu[:, ::-1].transpose(2, 1, 0) * 0.1, dtype=np.float32)
        voxel_size_mm = np.asarray(brainweb.Res.mMR[::-1])
        image_origin_mm = -(np.asarray(activity.shape) - 1) * voxel_size_mm / 2

        np.savez_compressed(
            staged / output.name,
            activity=activity,
            mu_per_mm=mu_per_mm,
            voxel_size_mm=voxel_size_mm,
            image_origin_mm=image_origin_mm,
            subject=subject,
        )
        if raw_file != cached_raw:
            raw_file.replace(cached_raw)
        (staged / output.name).replace(output)
    return output


def export_nifti(phantom_path):
    """Export the activity and attenuation maps on the simulation's voxel grid."""
    phantom_path = Path(phantom_path)
    exports = {
        key: phantom_path.with_name(f"{phantom_path.stem}_{key}.nii.gz")
        for key in ("activity", "mu_per_mm")
    }
    with np.load(phantom_path) as phantom, TemporaryDirectory(dir=phantom_path.parent) as staging:
        affine = activity_affine(phantom["voxel_size_mm"], phantom["image_origin_mm"], brainweb=True)
        for key, output in exports.items():
            staged = Path(staging) / output.name
            save_activity_nifti(staged, phantom[key], affine)
            staged.replace(output)
    return tuple(exports.values())


def prepare_shepp_logan(source_dir=SOURCE_DIR, data_dir=None, *, padding_mm=0.0):
    """Save a simulation NPZ and centered NIfTI maps from the local phantom."""
    if not np.isfinite(padding_mm) or padding_mm < 0:
        raise ValueError("padding_mm must be finite and nonnegative")

    source_dir = Path(source_dir)
    activity_image = nib.load(source_dir / "activity_shepp_logan_3d.nii.gz")
    mu_image = nib.load(source_dir / "mu_shepp_logan_3d.nii.gz")
    spacing = np.asarray(activity_image.header.get_zooms())
    if (
        len(activity_image.shape) != 3
        or activity_image.shape != mu_image.shape
        or not np.allclose(activity_image.affine, mu_image.affine)
        or not np.allclose(activity_image.affine[:3, :3], np.diag(spacing))
    ):
        raise ValueError("Expected activity and mu on the same axis-aligned 3D grid")

    activity = activity_image.get_fdata(dtype=np.float32)
    # ParallelProj/phantom_MLRR.py uses attenuation coefficients in cm^-1.
    mu_per_mm = mu_image.get_fdata(dtype=np.float32) / 10
    padding_voxels = np.ceil(padding_mm / spacing).astype(int)
    if padding_mm > 0:
        pad_width = [(n, n) for n in padding_voxels]
        activity = np.pad(activity, pad_width)
        mu_per_mm = np.pad(mu_per_mm, pad_width)

    origin = -(np.asarray(activity.shape) - 1) * spacing / 2
    affine = np.eye(4)
    affine[:3, :3] = np.diag(spacing)
    affine[:3, 3] = origin

    if data_dir is None:
        data_dir = SHEPP_DIR / f"pad{padding_mm:g}mm" if padding_mm > 0 else DATA_DIR
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output = data_dir / "shepp_logan_3d.npz"
    with TemporaryDirectory(dir=data_dir) as staging_dir:
        staged = Path(staging_dir)
        np.savez_compressed(
            staged / output.name,
            activity=activity,
            mu_per_mm=mu_per_mm,
            voxel_size_mm=spacing,
            image_origin_mm=origin,
            padding_voxels_per_side=padding_voxels,
        )
        for name, array in (("activity", activity), ("mu_per_mm", mu_per_mm)):
            filename = f"shepp_logan_3d_{name}.nii.gz"
            image = nib.Nifti1Image(array, affine)
            image.header.set_xyzt_units("mm")
            image.set_sform(affine, code="scanner")
            image.set_qform(affine, code="scanner")
            nib.save(image, staged / filename)
            (staged / filename).replace(data_dir / filename)
        (staged / output.name).replace(output)
    return output


@dataclass(frozen=True)
class Grid:
    shape: tuple
    affine: np.ndarray

    @property
    def spacing(self):
        return nib.affines.voxel_sizes(self.affine)

    @property
    def origin(self):
        return self.affine[:3, 3]

    @property
    def center(self):
        return nib.affines.apply_affine(self.affine, (np.asarray(self.shape) - 1) / 2)

    @property
    def fov(self):
        return np.array(self.shape) * self.spacing

    def resample(self, array, source_affine, *, order=1):
        transform = np.linalg.solve(source_affine, self.affine)
        return affine_transform(array, transform, output_shape=self.shape, order=order, mode="constant", cval=0)

    def save(self, path, array):
        save_activity_nifti(path, array, self.affine)

def common_grid():
    cfg = config("phantom")
    shape = tuple(cfg["image_shape"])
    spacing = np.asarray(cfg["voxel_size_mm"])
    origin = np.asarray(cfg["grid_center_mm"]) - (np.asarray(shape) - 1) * spacing / 2
    return Grid(shape, activity_affine(spacing, origin))

def load_ras(path):
    image = nib.as_closest_canonical(nib.load(PROJECT / path))
    if nib.aff2axcodes(image.affine) != ("R", "A", "S") or not np.allclose(
        image.affine[:3, :3], np.diag(nib.affines.voxel_sizes(image.affine))
    ):
        raise ValueError(f"Expected an axis-aligned RAS physical grid: {path}")
    return image.get_fdata(dtype=np.float32), Grid(tuple(image.shape), image.affine)

def summarize_activity(image, grid):
    if not np.isfinite(image).all() or image.min() < 0 or image.max() <= 0:
        raise ValueError("Activity must be finite, nonnegative and nonempty")
    support = image > 0
    index = np.nonzero(support)
    minimum = np.array([i.min() for i in index])
    maximum = np.array([i.max() for i in index])
    weighted_index = np.array([np.dot(ind, image[index].astype(np.float64)) for ind in index]) / image.sum(dtype=np.float64)
    voxel_volume = float(np.prod(grid.spacing) / 1000)
    edges = (nib.affines.apply_affine(grid.affine, minimum) - grid.spacing/2,
             nib.affines.apply_affine(grid.affine, maximum) + grid.spacing/2)
    return {
        "shape": list(grid.shape), "voxel_spacing_mm": grid.spacing.tolist(), "physical_fov_mm": grid.fov.tolist(),
        "orientation": "".join(nib.aff2axcodes(grid.affine)), "image_origin_mm": grid.origin.tolist(),
        "affine": grid.affine.tolist(), "activity_support_box_ras_mm": np.asarray(edges).tolist(),
        "activity_support_extent_mm": (edges[1] - edges[0]).tolist(),
        "activity_support_ml": float(support.sum() * voxel_volume), "nonzero_voxels": int(support.sum()),
        "intensity_range": [float(image.min()), float(image.max())], "mean_activity_grid": float(image.mean(dtype=np.float64)),
        "mean_activity_support": float(image[support].mean(dtype=np.float64)),
        "integrated_activity_au_ml": float(image.sum(dtype=np.float64) * voxel_volume),
        "centroid_ras_mm": nib.affines.apply_affine(grid.affine, weighted_index).tolist(),
    }


def shepp_resample(image, source, target, support_ml):
    native_ml = float(np.count_nonzero(image) * np.prod(source.spacing) / 1000)
    approximate = (support_ml / native_ml) ** (1 / 3)
    low, high = approximate * 0.75, approximate * 1.25
    best = None
    voxel_ml = np.prod(target.spacing) / 1000
    for _ in range(12):
        scale = (low + high) / 2
        affine = source.affine.copy()
        affine[:3] *= scale
        affine[:3, 3] += source.center * (1 - scale)
        resampled = target.resample(image, affine)
        volume_ml = np.count_nonzero(resampled) * voxel_ml
        error = abs(volume_ml - support_ml)
        if best is None or error < best[0]:
            best = (error, resampled, affine, scale)
        if error < 0.5:
            break
        if volume_ml < support_ml:
            low = scale
        else:
            high = scale
    if best[0] > support_ml * 0.01:
        raise ValueError("Shepp–Logan support is more than 1% away from its target")
    return best[1:]

def brainweb_labels(case, pet_grid, original_activity):
    raw_shape = tuple(case["source_label_shape_zyx"])
    with gzip_open(PROJECT / case["labels"], "rb") as stream:
        packed = np.frombuffer(stream.read(), dtype="<u2").reshape(raw_shape)
    values, counts = np.unique(packed, return_counts=True)
    labels = (packed >> 4).transpose(2, 1, 0).astype(np.uint8)
    if labels.max() >= len(LABELS):
        raise ValueError("Unexpected BrainWeb tissue code")
    resolution = case["source_label_spacing_mm"]
    roi_shape = np.rint(np.array(labels.shape) * resolution / pet_grid.spacing).astype(int)
    left_pad = (np.array(pet_grid.shape) - roi_shape) // 2
    legacy_center = nib.affines.apply_affine(pet_grid.affine, left_pad + (roi_shape - 1) / 2)
    native_affine = np.eye(4)
    native_affine[:3, :3] *= resolution
    native_affine[:3, 3] = legacy_center - (np.array(labels.shape) - 1) * resolution / 2

    # Verify label orientation by reproducing the source activity's resize sampling.
    # The legacy array resize rounds its ROI shape; its grid-mode sampling uses N/M.
    # This affine is only for the provenance check, not for the native label export.
    legacy_raw = native_affine.copy()
    legacy_raw[:3, :3] = np.diag(roi_shape * pet_grid.spacing / np.array(labels.shape))
    legacy_raw[:3, 3] = legacy_center - legacy_raw[:3, :3] @ ((np.array(labels.shape) - 1) / 2)
    native_fdg = np.take(np.array([0, 0, 128, 32, 0, 0, 16, 0, 0, 0, 0, 0], dtype=np.float32), labels)
    reproduced = pet_grid.resample(native_fdg, legacy_raw)
    mismatch = float(np.linalg.norm(reproduced - original_activity) / np.linalg.norm(original_activity))
    if mismatch > 0.02:
        raise ValueError(f"BrainWeb native labels do not align with the existing activity map: {mismatch:.3g}")
    return labels, Grid(labels.shape, native_affine), {
        "source_kind": "crisp discrete anatomical tissue labels; raw little-endian unsigned 16-bit",
        "packed_code_counts": {str(int(v)): int(n) for v, n in zip(values, counts)},
        "native_affine_derived_from_legacy_roi": native_affine.tolist(),
        "legacy_resize_roi_shape_xyz": roi_shape.tolist(), "legacy_left_pad_xyz_before_roi": left_pad.tolist(),
        "native_label_legacy_activity_relative_l2": mismatch,
        "brainweb_package_nominal_uptake": {"gray matter": 128, "white matter": 32, "muscle/skin": 16,
                                             "CSF and all other tissues": 0},
    }


def load_reference(metadata, phantom_path):
    if str(phantom_path).endswith((".nii", ".nii.gz")):
        image = nib.load(phantom_path)
        spacing = np.asarray(metadata["voxel_size_mm"])
        origin = np.asarray(metadata["image_origin_mm"])
        padding = np.asarray(metadata.get("padding_voxels_per_side", (0, 0, 0)))
        if (not np.allclose(image.affine, activity_affine(spacing, origin + padding * spacing))
                or not np.array_equal(np.asarray(image.shape) + 2 * padding, metadata["image_shape"])):
            raise ValueError("Phantom voxel grid does not match the simulation metadata")
        activity = image.get_fdata(dtype=np.float32)
        if padding.any():
            activity = np.pad(activity, [(n, n) for n in padding])
        return activity, spacing, origin, activity_affine(spacing, origin)
    with np.load(phantom_path) as phantom:
        activity = np.ascontiguousarray(phantom["activity"], dtype=np.float32)
        spacing = np.asarray(metadata["voxel_size_mm"])
        origin = np.asarray(metadata["image_origin_mm"])
        padding = np.asarray(metadata.get("padding_voxels_per_side", (0, 0, 0)))
        if (
            not np.allclose(spacing, phantom["voxel_size_mm"])
            or not np.allclose(origin, phantom["image_origin_mm"] - padding * phantom["voxel_size_mm"])
            or not np.array_equal(np.asarray(activity.shape) + 2 * padding, metadata["image_shape"])
        ):
            raise ValueError("Phantom voxel grid does not match the simulation metadata")
        if padding.any():
            activity = np.pad(activity, [(n, n) for n in padding])

        affine = activity_affine(spacing, origin, brainweb="subject" in phantom)
    return activity, spacing, origin, affine


def brainweb_command(argv=None):
    parser = argparse.ArgumentParser(description='Download and prepare BrainWeb phantom subjects.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--subjects", nargs="+", type=int, help="Specific BrainWeb subject IDs")
    selection.add_argument(
        "--num-subjects", type=int, default=4,
        help="Number of subjects in ascending BrainWeb ID order (default: 4)",
    )
    parser.add_argument(
        "--nifti", action=argparse.BooleanOptionalAction, default=True,
        help="Export activity and mu-map NIfTI files (default: enabled)",
    )
    args = parser.parse_args(argv)
    subjects = args.subjects
    if subjects is None:
        import brainweb

        available = sorted(
            int(name.removeprefix("subject_").removesuffix(".bin.gz"))
            for name in brainweb.LINKS
        )
        if not 1 <= args.num_subjects <= len(available):
            parser.error(f"--num-subjects must be between 1 and {len(available)}")
        subjects = available[:args.num_subjects]

    for subject in subjects:
        phantom = download_subject(subject)
        print(phantom)
        if args.nifti:
            for exported in export_nifti(phantom):
                print(exported)


def shepp_command(argv=None):
    parser = argparse.ArgumentParser(description='Prepare the local Modified Shepp–Logan phantom.')
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--padding-mm", type=float, default=0.0, help="Zero padding per face in mm")
    args = parser.parse_args(argv)
    try:
        output = prepare_shepp_logan(args.source_dir, padding_mm=args.padding_mm)
    except ValueError as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    run_command(__doc__, {
        'brainweb': brainweb_command,
        'shepp-logan': shepp_command,
    })
