"""Prepare common 2-mm RAS+ phantom volumes from local sources."""

import argparse
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

from configuration import PROJECT, config, snapshot
from motion import coverage_envelope
from phantom import LABELS, brainweb_labels, common_grid, load_ras, shepp_resample, summarize_activity
from .common import CASES, ENV, write_csv, write_json


def prepare(output):
    started = perf_counter()
    target = common_grid()
    cfg, simulation = config("phantom"), config("simulation")
    center = np.asarray(cfg["rotation_center_mm"], dtype=float)
    if not np.allclose(target.center, cfg["grid_center_mm"]):
        raise ValueError("Common grid is not centered")
    table = []
    for name in CASES:
        case = cfg[name]
        path = output / "phantoms" / name
        path.mkdir(parents=True, exist_ok=True)
        original, grid = load_ras(case["activity"])
        attenuation, attenuation_grid = load_ras(case["attenuation"])
        np.testing.assert_allclose(attenuation_grid.affine, grid.affine)
        assert attenuation.shape == original.shape
        original_peak = float(original.max())
        source_image = nib.load(PROJECT / case["activity"])
        metadata = {
            "sources": case, "stored_activity_shape": list(source_image.shape),
            "stored_activity_affine": source_image.affine.tolist(),
            "stored_activity_orientation": "".join(nib.aff2axcodes(source_image.affine)),
            "original_activity_intensity_peak": original_peak,
            "normalization": "divide by original activity peak before physical resampling; no mass renormalization",
            "rotation_center_mm": center.tolist(), "original": summarize_activity(original / original_peak, grid),
        }
        if name == "shepp_logan":
            activity, placement, scale = shepp_resample(original / original_peak, grid, target, case["target_support_ml"])
            metadata["applied_isotropic_physical_scale"] = scale
            metadata["size_alone_expected_integrated_activity_au_ml"] = metadata["original"]["integrated_activity_au_ml"] * scale**3
            metadata["tissue_volumes_ml"] = None
        else:
            labels, label_grid, provenance = brainweb_labels(case, grid, original)
            shift = np.asarray(case["scanner_placement_ras_mm"])
            placement = grid.affine.copy()
            placement[:3, 3] += shift
            native_shifted = label_grid.affine.copy()
            native_shifted[:3, 3] += shift
            activity = target.resample(original / original_peak, placement)
            common_labels = target.resample(labels, native_shifted, order=0)
            # Export the decoded native labels with the derived, unshifted anatomical affine.
            label_grid.save(path / "native_tissue_labels.nii.gz", labels)
            target.save(path / "tissue_labels.nii.gz", common_labels)
            native_ml = np.bincount(labels.ravel(), minlength=len(LABELS)) * np.prod(label_grid.spacing) / 1000
            common_ml = np.bincount(common_labels.ravel(), minlength=len(LABELS)) * np.prod(target.spacing) / 1000
            tissue = [{"label": i, "tissue": tissue_name, "native_ml": float(native_ml[i]),
                       "standardized_ml": float(common_ml[i])} for i, tissue_name in enumerate(LABELS)]
            write_csv(output / "reports" / "brainweb_tissue_volumes.csv", tissue)
            metadata.update({
                **provenance, "subject": case["subject"], "source_label_shape_xyz": list(labels.shape),
                "source_label_fov_mm": label_grid.fov.tolist(), "source_label_spacing_mm": label_grid.spacing.tolist(),
                "legacy_activity_source": "download_brainweb.py: synthetic FDG from crisp labels, then mMR resize and padding",
                "applied_isotropic_physical_scale": 1.0, "scanner_placement_ras_mm": shift.tolist(),
                "size_alone_expected_integrated_activity_au_ml": metadata["original"]["integrated_activity_au_ml"],
                "tissue_volumes_ml": tissue,
                "brain_gm_wm_ml": [float((v[2] + v[3])) for v in (native_ml, common_ml)],
                "nonbackground_head_ml": [float(v[1:].sum()) for v in (native_ml, common_ml)],
                "native_head_bounds_ras_mm": summarize_activity((labels > 0).astype(np.float32), label_grid)["activity_support_box_ras_mm"],
            })
            del labels, common_labels

        metadata["applied_activity_source_affine"] = placement.tolist()
        metadata["standardized"] = summarize_activity(activity, target)
        baseline = metadata["size_alone_expected_integrated_activity_au_ml"]
        metadata["integrated_activity_resampling_change_fraction"] = metadata["standardized"]["integrated_activity_au_ml"] / baseline - 1
        mask = activity > 0
        bounds, witnesses = coverage_envelope(mask, target, center, simulation["maximum_translation_norm_mm"],
                                               simulation["maximum_net_rotation_deg"])
        lower, upper = target.origin, target.origin + (np.array(target.shape) - 1) * target.spacing
        # One source-voxel diagonal accounts for the interpolation footprint of the resampling.
        guard = float(np.linalg.norm(target.spacing))
        margin = float(min((bounds[0] - lower).min(), (upper - bounds[1]).min()))
        assert margin > guard, (name, margin)
        metadata.update({
            "motion_envelope_voxel_center_bounds_mm": bounds.tolist(),
            "minimum_image_center_boundary_margin_mm": margin, "interpolation_guard_mm": guard,
            "envelope_witness_transforms": {key: transform.tolist() for key, transform in witnesses},
        })
        target.save(path / "activity.nii.gz", activity)
        target.save(path / "support_mask.nii.gz", mask.astype(np.uint8))
        target.save(path / "mu_per_mm.nii.gz", target.resample(attenuation, placement))
        write_json(path / "metadata.json", metadata)
        for stage in ("original", "standardized"):
            fields = metadata[stage]
            table.append({"phantom": name, "stage": stage,
                          **{k: v for k, v in fields.items() if k != "affine"},
                          "brain_gm_wm_ml": (metadata["brain_gm_wm_ml"][stage == "standardized"]
                                             if name == "brainweb" else ""),
                          "head_ml": (metadata["nonbackground_head_ml"][stage == "standardized"]
                                      if name == "brainweb" else ""),
                          "rotation_center_mm": center.tolist() if stage == "standardized" else ""})
        print(name, metadata["standardized"]["activity_support_ml"], "mL",
              "motion bounds:", bounds.tolist(), flush=True)
    write_csv(output / "reports" / "phantom_parameters.csv", table)
    write_json(output / "reports" / "phantom_validation.json", {"status": "PASS", "seconds": perf_counter() - started, "configuration": snapshot()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ENV)
    prepare(parser.parse_args().output)
