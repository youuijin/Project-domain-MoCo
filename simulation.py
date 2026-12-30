"""Static and dynamic PET acquisition simulation and count sampling."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from configuration import PROJECT, config, run_command
from listmode import EVENT_DTYPE, ESTIMATION_WINDOWS_S, counts_to_endpoints, expand_counts_to_events, time_edges
from motion import (
    MOTION_PRESETS, REALISTIC_MOTION_PROFILES, KeyframedMotion, MotionKeyframe, RigidPose,
    basic_acquisition_motion, preset_trajectory, read_motion_samples, realistic_acquisition_motion,
    motion_integration_edges, warp_volume, warp_volume_transform,
)
from nifti_io import EXPORT_KINDS, activity_affine, save_activity_nifti, save_sinogram_nifti
from phantom import load_reference, resolve_phantom
from physics import SyntheticPromptModel
from projection import configured_scanner, forward_project, make_projector, scale_for_expected_counts, to_numpy
from vision import VisionProjector


ACQUISITION_DURATIONS_S = {"short": 60.0, "long": 600.0}


def poisson_view_blocks(projection, scale, seed, *, block_size=8):
    """Yield VRP Poisson blocks with the reproducible Phase 1 draw order."""
    rng = np.random.default_rng(seed)
    for first in range(0, projection.shape[0], block_size):
        view = slice(first, first + block_size)
        mean = projection[view].astype(np.float64)
        mean *= scale
        if projection.shape[-1] >= 6400:
            # NumPy's zero-mean draws consume no random numbers.
            nonzero = mean != 0
            counts = np.zeros(mean.shape, dtype=np.int32)
            counts[nonzero] = rng.poisson(mean[nonzero])
        else:
            counts = rng.poisson(mean).astype(np.int32)
        yield view, mean, counts


def simulate_motion(activity, projector, poses=(), *, count_scale=None, expected_counts=None, seed=0):
    """Yield the identity reference followed by each requested pose.

    Each item contains (projection, T_ref_to_frame, sampled_counts).
    Supply count_scale directly or set the expected total of the reference frame.
    The moving frames share the reference's scale.
    """
    for _, projection, transform, counts in _simulate_frames(
        activity, projector, poses, count_scale=count_scale, expected_counts=expected_counts, seed=seed
    ):
        yield projection, transform, counts

def _simulate_frames(activity, projector, poses, *, count_scale, expected_counts, seed):
    if count_scale is not None and (not np.isfinite(count_scale) or count_scale <= 0):
        raise ValueError("count_scale must be positive and finite")
    if expected_counts is not None:
        if count_scale is not None:
            raise ValueError("Specify either count_scale or expected_counts")
        if not np.isfinite(expected_counts) or expected_counts <= 0:
            raise ValueError("expected_counts must be positive and finite")

    rng = np.random.default_rng(seed)
    reference = forward_project(activity, projector)
    if expected_counts is not None:
        count_scale = scale_for_expected_counts(reference, expected_counts)
    counts = None if count_scale is None else rng.poisson(reference * count_scale)
    yield activity, reference, np.eye(4), counts

    for pose in poses:
        moved = warp_volume(activity, pose, to_numpy(projector.voxel_size), to_numpy(projector.img_origin))
        projection = forward_project(moved, projector)
        counts = None if count_scale is None else rng.poisson(projection * count_scale)
        yield moved, projection, pose.matrix(), counts


def simulate_static_listmode(activity, projector, *, expected_counts, duration_s, seed=0):
    """Return time-ordered events, their binned measurement, and the count scale."""
    if not np.isfinite(expected_counts) or expected_counts <= 0:
        raise ValueError("Expected counts must be positive and finite")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Acquisition duration must be positive and finite")
    if projector.tof:
        raise ValueError("Static list-mode simulation uses a non-TOF projector")

    rng = np.random.default_rng(seed)
    projection = forward_project(activity, projector)
    scale = scale_for_expected_counts(projection, expected_counts)
    if isinstance(projector, VisionProjector):
        counts = np.empty(projector.out_shape, dtype=np.int32)
        for section in projector.batches():
            means = projection[section] * scale
            support = means > 0
            values = np.zeros(means.shape, dtype=np.int32)
            values[support] = rng.poisson(means[support])
            counts[section] = values
    else:
        counts = rng.poisson(projection * scale)
    events = expand_counts_to_events(counts, projector, rng, start_s=0.0, duration_s=duration_s)
    return events, counts, scale


def simulate_dynamic_events(activity, projector, motion, edges, *, total_counts, count_mode, seed, prompt_model=None):
    """Draw event times, then sample their LORs at the corresponding midpoint poses."""
    rng = np.random.default_rng(seed)
    num_events = total_counts if count_mode == "fixed" else rng.poisson(total_counts)
    events = np.empty(num_events, dtype=EVENT_DTYPE)
    events["time_s"] = np.sort(rng.uniform(0, edges[-1], num_events))
    times = (edges[1:] + edges[:-1]) / 2
    poses = [motion(t) for t in times]
    offsets = np.searchsorted(events["time_s"], edges)
    offsets[-1] = num_events
    groups = {}
    for pose, start, stop in zip(poses, offsets[:-1], offsets[1:]):
        if start == stop and prompt_model is None:
            continue
        # Identical held poses can share a projection and one event conversion.
        key = tuple(np.round(pose.matrix().ravel(), 12))
        groups.setdefault(key, (pose, []))[1].append(np.arange(start, stop))

    for pose, ranges in groups.values():
        indices = np.concatenate(ranges)
        moved = warp_volume(activity, pose, to_numpy(projector.voxel_size), to_numpy(projector.img_origin))
        projection = forward_project(moved, projector)
        if prompt_model is None:
            supported = np.flatnonzero(projection > 0)
            probabilities = projection.ravel()[supported].astype(np.float64)
            total = probabilities.sum()
            if not np.isfinite(total) or total <= 0:
                raise ValueError("A sampled motion pose has no finite projected activity")
            sampled = rng.choice(supported, size=len(indices), p=probabilities / total)
        else:
            sampled = prompt_model.sample(pose, projection, len(indices), rng)
        if not len(indices):
            continue
        bins, counts = np.unique(sampled, return_counts=True)
        if isinstance(projector, VisionProjector):
            start_mm, end_mm = map(to_numpy, projector.expand_bins(bins, counts))
        else:
            histogram = np.zeros(projection.size, dtype=np.int32)
            histogram[bins] = counts
            start_mm, end_mm = counts_to_endpoints(histogram.reshape(projector.out_shape), projector)
        order = rng.permutation(len(indices))
        events["start_mm"][indices] = start_mm[order]
        events["end_mm"][indices] = end_mm[order]
    return events, poses, offsets, len(groups)

def simulate_temporal_trues(activity, projector, trajectory, frame_edges, *, motion_update_s,
                            reference_rate_per_s, seed, reference_projection=None):
    """Sample VRP counts with a single stationary-rate calibration and convert to timed LORs.

    The independent Poisson draws per pose block sum to a Poisson frame draw with
    mean equal to the exposure-weighted rate integral. Only observed bins expand.
    """
    if not isinstance(projector, VisionProjector) or projector.tof:
        raise ValueError("Reference-rate integration uses the non-TOF Vision VRP projector")
    if not np.isfinite(reference_rate_per_s) or reference_rate_per_s <= 0:
        raise ValueError("Reference coincidence rate must be finite and positive")
    edges = motion_integration_edges(trajectory, frame_edges, motion_update_s)
    poses = [trajectory(t) for t in (edges[:-1]+edges[1:])/2]
    xp, device = projector.xp, projector.device
    rng = np.random.default_rng(seed)
    activity = xp.asarray(activity, dtype=xp.float32, device=device)
    spacing = to_numpy(projector.voxel_size)
    origin = to_numpy(projector.img_origin)
    if reference_projection is not None and reference_projection.shape != projector.out_shape:
        raise ValueError("Stationary VRP shape differs from projector")

    class BlockSink:
        def __init__(self, consume):
            self.consume = consume

        def __setitem__(self, section, block):
            self.consume(section, block)

    def project_reference(consume):
        if reference_projection is None:
            projector.forward_into(activity, BlockSink(consume))
        else:
            for section in projector.batches():
                consume(section, xp.asarray(reference_projection[section], device=device))

    totals = []
    project_reference(lambda section, block: totals.append(float(block.sum(dtype=xp.float64))))
    reference_integral = sum(totals)
    if not np.isfinite(reference_integral) or reference_integral <= 0:
        raise ValueError("Stationary projection must have positive finite mass")
    scale = reference_rate_per_s/reference_integral
    rate = np.zeros(len(poses))
    draws = [[] for _ in poses]
    groups = {}
    for index, pose in enumerate(poses):
        key = tuple(np.round(pose.matrix().ravel(), 12))
        groups.setdefault(key, []).append(index)
    identity = tuple(np.eye(4).ravel())
    profile_size = int(np.prod(projector.out_shape[1:]))
    for key, indices in groups.items():
        def sample(section, block):
            cdf = xp.cumsum(block.reshape(-1), dtype=xp.float64)
            mass = float(cdf[-1])
            if mass <= 0:
                return
            for index in indices:
                rate[index] += mass*scale
                start, stop = edges[index:index+2]
                count = rng.poisson(mass*scale*(stop-start))
                if not count:
                    continue
                u = np.minimum(rng.random(count)*mass, np.nextafter(mass, 0))
                selected = to_numpy(xp.searchsorted(cdf, xp.asarray(u, device=device), side="right"))
                flat, multiplicity = np.unique(selected+section.start*profile_size, return_counts=True)
                a,b = map(to_numpy, projector.expand_bins(flat, multiplicity))
                batch = np.empty(count, dtype=EVENT_DTYPE)
                batch["time_s"] = rng.uniform(start, stop, count)
                batch["start_mm"], batch["end_mm"] = a,b
                draws[index].append(batch)

        if key == identity:
            project_reference(sample)
        else:
            volume = warp_volume(activity, poses[indices[0]], spacing, origin)
            projector.forward_into(volume, BlockSink(sample))

    values, counts = [], []
    for parts in draws:
        batch = np.concatenate(parts) if parts else np.empty(0, dtype=EVENT_DTYPE)
        batch.sort(order="time_s")
        values.append(batch)
        counts.append(len(batch))
    intervals = {"expected_counts":rate*np.diff(edges), "rate_counts_per_s":rate,
                 "reference_projection_integral":reference_integral,"reference_scale":scale,
                 "unique_poses":len(groups)}
    return np.concatenate(values), poses, np.r_[0,np.cumsum(counts)], edges, intervals


def save_acquisition(output, events, poses, offsets, edges, metadata, *, model_directory=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "acquisition"
        staged.mkdir()
        np.save(staged / "events.npy", events, allow_pickle=False)
        with (staged / "motion.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "start_s", "end_s", "pose_time_s", "events",
                "tx_mm", "ty_mm", "tz_mm", "rx_deg", "ry_deg", "rz_deg",
            ])
            for start, end, count, pose in zip(edges[:-1], edges[1:], np.diff(offsets), poses):
                writer.writerow([start, end, (start + end) / 2, count, *pose.translation_mm, *pose.rotation_deg])
        with (staged / "window_counts.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["requested_window_s", "start_s", "end_s", "events"])
            for width in ESTIMATION_WINDOWS_S:
                window_edges = time_edges(edges[-1], width)
                counts = np.diff(np.searchsorted(events["time_s"], window_edges))
                writer.writerows(zip([width] * len(counts), window_edges[:-1], window_edges[1:], counts))
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if model_directory is not None:
            model_directory.rename(staged / "prompt_model")
        staged.rename(output)


def frame_truth(run, metadata, window_s):
    """Return reconstruction edges and representative simulated poses."""
    if "frame_edges_s" in metadata and window_s is None:
        edges = np.asarray(metadata["frame_edges_s"])
        transforms = np.asarray(metadata["transforms_ref_to_frame"])
        return edges, transforms, np.ones(len(transforms), dtype=bool)
    if not (run / "motion.csv").is_file():
        raise ValueError("A dynamic list-mode run with motion.csv is required to set --window-s")
    if window_s is None:
        raise ValueError("Set --window-s for a dynamic list-mode acquisition")

    edges = time_edges(metadata["duration_s"], window_s)
    starts, stops, samples = read_motion_samples(run, metadata)
    midpoints = (edges[:-1] + edges[1:]) / 2
    transforms = samples[np.searchsorted(stops, midpoints, side="right")]
    tolerance = 8 * np.spacing(edges[-1])
    constant = [
        np.allclose(samples[(starts < stop - tolerance) & (stops > start + tolerance)], transform)
        for start, stop, transform in zip(edges[:-1], edges[1:], transforms)
    ]
    return edges, transforms, constant

def read_motion_samples(run, metadata):
    """Load the piecewise constant reference-to-scanner poses used for simulation."""
    center = tuple(metadata["motion_center_mm"])
    with (run / "motion.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    starts, stops = (np.array([float(row[key]) for row in rows]) for key in ("start_s", "end_s"))
    if (len(rows) == 0 or starts[0] != 0 or not np.isclose(stops[-1], metadata["duration_s"])
            or not np.allclose(starts[1:], stops[:-1], atol=1e-9, rtol=0)
            or np.any(stops <= starts)):
        raise ValueError("Saved motion intervals do not cover the acquisition")
    samples = np.array([
        RigidPose(
            tuple(float(row[key]) for key in ("tx_mm", "ty_mm", "tz_mm")),
            tuple(float(row[key]) for key in ("rx_deg", "ry_deg", "rz_deg")),
            center,
        ).matrix()
        for row in rows
    ])
    return starts, stops, samples

def reference_truth(metadata, projector, ref_to_frame, total_duration, num_events):
    if "source_run" in metadata:
        path = Path(metadata["source_run"]) / "nifti/frame_000_activity.nii.gz"
        if path.is_file():
            initial_duration = metadata["frame_edges_s"][1] - metadata["frame_edges_s"][0]
            return np.asarray(nib.load(path).dataobj) * (metadata["count_scale"] / initial_duration)
        return None
    phantom = Path(metadata["phantom"])
    if phantom.is_file():
        activity, spacing, origin, _ = load_reference(metadata, phantom)
        if not np.allclose(ref_to_frame, np.eye(4)):
            activity = warp_volume_transform(activity, ref_to_frame, spacing, origin)
        if "prompt_model" in metadata:
            return activity * metadata["prompt_model"]["activity_scale"]
        projection = forward_project(activity, projector)
        return activity * scale_for_expected_counts(projection, num_events / total_duration)
    return None


def _scanner_argument(parser):
    parser.add_argument("--scanner", choices=("vision600", "phase1"), default="vision600")


def _acquisition_input(phantom, scanner, *, attenuation=False):
    case = {"shepp": "shepp_logan", "shepp_logan": "shepp_logan",
            "brainweb": "brainweb", "brainweb_1": "brainweb"}.get(str(phantom).lower())
    if scanner == "vision600" and case is not None:
        folder = PROJECT / "simulation_environment" / "vision600" / "phantoms" / case
        path = folder / "activity.nii.gz"
        reference = nib.load(path)
        mu = nib.load(folder / "mu_per_mm.nii.gz").get_fdata(dtype=np.float32) if attenuation else None
        return (path, reference.get_fdata(dtype=np.float32), nib.affines.voxel_sizes(reference.affine),
                reference.affine[:3, 3], False, mu)
    path = resolve_phantom(phantom)
    with np.load(path) as source:
        if attenuation and "mu_per_mm" not in source:
            raise ValueError("The phantom needs a mu_per_mm map for attenuation")
        return (path, source["activity"], source["voxel_size_mm"], source["image_origin_mm"],
                "subject" in source, source["mu_per_mm"] if attenuation else None)


def _acquisition_scanner(scanner):
    return configured_scanner(profile="scanner" if scanner == "vision600" else "scanner_phase1")


def sinogram_command(argv=None):
    parser = argparse.ArgumentParser(description='Generate 3D PET sinograms at known rigid poses.')
    parser.add_argument("phantom", help="Dataset alias (e.g. Shepp, Brainweb_1) or phantom NPZ path")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    motion_options = parser.add_mutually_exclusive_group()
    motion_options.add_argument(
        "--pose", nargs=6, type=float, action="append", default=[],
        metavar=("TX", "TY", "TZ", "RX", "RY", "RZ"),
        help="Translation in mm and rotation in degrees; repeat to supply poses manually",
    )
    motion_options.add_argument("--motion-preset", choices=MOTION_PRESETS)
    motion_options.add_argument("--motion-keyframes", type=Path, help="JSON file of timed poses")
    parser.add_argument("--motion-profile", choices=("gradual", "quick"), help="Default: gradual")
    parser.add_argument("--motion-duration-s", type=float, help="Default: 12 seconds")
    parser.add_argument("--motion-frames", type=int, help="Total frames including reference (default: 13)")
    parser.add_argument("--motion-transition-s", type=float, help="Quick transition duration (default: one sixth of the run)")
    parser.add_argument("--center-mm", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    parser.add_argument(
        "--padding-mm", type=float, default=0.0,
        help="Zero padding in mm on each side of every image axis (default: 0)",
    )
    count_options = parser.add_mutually_exclusive_group()
    count_options.add_argument("--count-scale", type=float, help="Scale line integrals to Poisson means")
    count_options.add_argument(
        "--expected-counts", type=float, help="Expected total counts in the reference sinogram",
    )
    parser.add_argument(
        "--nifti", nargs="?", const="all", default="all", choices=EXPORT_KINDS,
        help="Select which NIfTI arrays to save (default: all)",
    )
    parser.add_argument("--seed", type=int, default=0)
    _scanner_argument(parser)
    args = parser.parse_args(argv)
    if not np.isfinite(args.padding_mm) or args.padding_mm < 0:
        parser.error("--padding-mm must be finite and nonnegative")

    trajectory = None
    keyframed_motion = None
    frame_times_s = None
    profile = args.motion_profile or "gradual"
    frame_poses = (RigidPose(), *(
        RigidPose(tuple(p[:3]), tuple(p[3:]), tuple(args.center_mm)) for p in args.pose
    ))
    if args.motion_preset is not None:
        try:
            trajectory = preset_trajectory(
                args.motion_preset, profile=profile,
                duration_s=12.0 if args.motion_duration_s is None else args.motion_duration_s,
                frames=13 if args.motion_frames is None else args.motion_frames,
                transition_s=args.motion_transition_s, center_mm=args.center_mm,
            )
        except ValueError as error:
            parser.error(str(error))
        frame_poses = trajectory.poses
        frame_times_s = trajectory.times_s
    elif args.motion_keyframes is not None:
        if any(value is not None for value in (
            args.motion_profile, args.motion_duration_s, args.motion_transition_s
        )):
            parser.error("Set interpolation and duration in the keyframe JSON")
        frames = 13 if args.motion_frames is None else args.motion_frames
        if frames < 2:
            parser.error("A motion trajectory needs at least two frames")
        try:
            keyframes = json.loads(args.motion_keyframes.read_text())
            keyframed_motion = KeyframedMotion(
                (MotionKeyframe(**frame) for frame in keyframes), center_mm=args.center_mm
            )
            frame_times_s = np.linspace(0, keyframed_motion.times_s[-1], frames).tolist()
            frame_poses = tuple(keyframed_motion(t) for t in frame_times_s)
        except (OSError, TypeError, ValueError) as error:
            parser.error(f"Invalid motion keyframes: {error}")
    elif any(value is not None for value in (
        args.motion_profile, args.motion_duration_s, args.motion_frames, args.motion_transition_s
    )):
        parser.error("Motion timing options require --motion-preset or --motion-keyframes")

    try:
        phantom_path, activity, spacing, origin, brainweb, _ = _acquisition_input(args.phantom, args.scanner)
    except (FileNotFoundError, OSError) as error:
        parser.error(str(error))

    padding_voxels = np.ceil(args.padding_mm / spacing).astype(int)
    if args.padding_mm > 0:
        activity = np.pad(activity, [(n, n) for n in padding_voxels])
        # Keep every original voxel at the same scanner coordinate.
        origin = origin - padding_voxels * spacing

    scanner = _acquisition_scanner(args.scanner)
    projector = make_projector(activity.shape, spacing, scanner, image_origin_mm=origin)
    affine = activity_affine(to_numpy(projector.voxel_size), to_numpy(projector.img_origin), brainweb=brainweb)
    import parallelproj

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    with TemporaryDirectory(dir=args.output.parent) as staging_dir:
        staged = Path(staging_dir) / "frames"
        staged.mkdir()
        nifti_dir = staged / "nifti"
        nifti_dir.mkdir()
        transforms = []
        effective_scale = args.count_scale
        for index, (volume, projection, transform, counts) in enumerate(_simulate_frames(
            activity, projector, frame_poses[1:], count_scale=args.count_scale,
            expected_counts=args.expected_counts, seed=args.seed,
        )):
            if index == 0 and args.expected_counts is not None:
                effective_scale = scale_for_expected_counts(projection, args.expected_counts)
            transforms.append(transform.tolist())
            stem = f"frame_{index:03d}"
            if args.nifti in ("activity", "all"):
                save_activity_nifti(nifti_dir / f"{stem}_activity.nii.gz", volume, affine)
            if args.nifti in ("sinogram", "all"):
                save_sinogram_nifti(nifti_dir / f"{stem}_projection.nii.gz", projection, "VRP")
                if counts is not None:
                    save_sinogram_nifti(nifti_dir / f"{stem}_counts.nii.gz", counts, "VRP")
        metadata = {
            "phantom": str(phantom_path.resolve()),
            "image_shape": list(activity.shape),
            "voxel_size_mm": to_numpy(projector.voxel_size).tolist(),
            "image_origin_mm": to_numpy(projector.img_origin).tolist(),
            "brainweb_y_reversed": brainweb,
            "padding_voxels_per_side": padding_voxels.tolist(),
            "scanner": asdict(scanner),
            "parallelproj_version": parallelproj.__version__,
            "sinogram_axis_order": "VRP",
            "sinogram_shape": list(projector.out_shape),
            "poses": [asdict(pose) for pose in frame_poses],
            "transforms_ref_to_frame": transforms,
            "count_scale": effective_scale,
            "reference_expected_counts": args.expected_counts,
            "seed": args.seed,
        }
        if trajectory is not None:
            metadata["motion_preset"] = args.motion_preset
            metadata["motion_profile"] = profile
            metadata["motion_transition_s"] = trajectory.transition_s
        if keyframed_motion is not None:
            metadata["motion_keyframes"] = [asdict(frame) for frame in keyframed_motion.keyframes]
        if frame_times_s is not None:
            metadata["frame_times_s"] = frame_times_s
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if args.nifti in ("activity", "all"):
            from visualization import write_motion_gifs

            write_motion_gifs(staged)
        staged.rename(args.output)
    print(args.output)


def static_command(argv=None):
    parser = argparse.ArgumentParser(description='Simulate a static non-TOF PET list-mode acquisition.')
    parser.add_argument("phantom", help="Dataset alias or phantom NPZ path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-counts", type=float)
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    _scanner_argument(parser)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    try:
        phantom_path, activity, spacing, origin, brainweb, _ = _acquisition_input(args.phantom, args.scanner)
        scanner = _acquisition_scanner(args.scanner)
        if args.expected_counts is None:
            args.expected_counts = (config("simulation")["reference_true_rate_counts_per_s"] * args.duration_s
                                    if args.scanner == "vision600" else 100_000)
        projector = make_projector(activity.shape, spacing, scanner, image_origin_mm=origin)
        events, counts, scale = simulate_static_listmode(
            activity, projector, expected_counts=args.expected_counts,
            duration_s=args.duration_s, seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import parallelproj

    metadata = {
        "phantom": str(phantom_path.resolve()),
        "image_shape": list(projector.in_shape),
        "voxel_size_mm": to_numpy(projector.voxel_size).tolist(),
        "image_origin_mm": to_numpy(projector.img_origin).tolist(),
        "brainweb_y_reversed": brainweb,
        "scanner": asdict(scanner),
        "parallelproj_version": parallelproj.__version__,
        "sinogram_axis_order": "VRP",
        "sinogram_shape": list(counts.shape),
        "tof": False,
        "duration_s": args.duration_s,
        "timestamp_model": "sorted uniform times conditional on the sampled event count",
        "expected_counts": args.expected_counts,
        "num_events": len(events),
        "count_scale": scale,
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "listmode"
        staged.mkdir()
        np.save(staged / "events.npy", events, allow_pickle=False)
        save_sinogram_nifti(staged / "sinogram_counts.nii.gz", counts, "VRP")
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(args.output)
    print(f"{args.output} ({len(events):,} events)")


def dynamic_command(argv=None):
    parser = argparse.ArgumentParser(description='Simulate a time-ordered dynamic PET acquisition.')
    parser.add_argument("phantom", help="Dataset alias or input phantom NPZ path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acquisition", choices=ACQUISITION_DURATIONS_S, default="short")
    parser.add_argument("--duration-s", type=float, help="Override the acquisition duration")
    parser.add_argument("--motion-update-s", type=float, default=0.1)
    parser.add_argument("--reference-rate-integration", action="store_true",
                        help="Integrate true-only rates with a single stationary calibration (Vision 600 Poisson mode)")
    parser.add_argument("--frame-duration-s", type=float,
                        help="Acquisition framing for reference-rate integration")
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--motion-preset", choices=MOTION_PRESETS, help="Controlled basic motion (default: translation_1d)")
    motion.add_argument("--realistic-motion", choices=REALISTIC_MOTION_PROFILES, help="Synthetic head-motion scenario")
    motion.add_argument("--step-pose", type=float, nargs=6, metavar=("TX", "TY", "TZ", "RX", "RY", "RZ"),
                        help="Step from rest to this pose (mm/degrees) halfway through acquisition")
    motion.add_argument("--motion-keyframes", type=Path, help="Timed motion keyframes exported by the preview")
    parser.add_argument("--translation-mm", type=float, default=5.0, help="Realistic motion displacement limit")
    parser.add_argument("--rotation-deg", type=float, default=3.0, help="Realistic motion angular limit")
    parser.add_argument("--center-mm", type=float, nargs=3, default=(0, 0, 0))
    parser.add_argument("--total-counts", type=int, help="Counts for the entire acquisition")
    parser.add_argument("--count-mode", choices=("fixed", "poisson"))
    parser.add_argument("--attenuation", action="store_true", help="Apply the phantom's moving mu_per_mm map")
    parser.add_argument("--scatter-fraction", type=float, default=0.0, help="Synthetic fraction of all prompts")
    parser.add_argument("--random-fraction", type=float, default=0.0, help="Synthetic fraction of all prompts")
    parser.add_argument("--seed", type=int, default=42)
    _scanner_argument(parser)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    duration = ACQUISITION_DURATIONS_S[args.acquisition] if args.duration_s is None else args.duration_s
    try:
        basic_name = args.motion_preset or "translation_1d"
        if args.motion_keyframes is not None:
            frames = json.loads(args.motion_keyframes.read_text())
            trajectory = KeyframedMotion(
                [MotionKeyframe(**frame) for frame in frames], center_mm=args.center_mm,
            )
            duration = float(trajectory.times_s[-1])
            if args.duration_s is not None and not np.isclose(args.duration_s, duration):
                raise ValueError("--duration-s must match the final keyframe time")
            family, name = "keyframed", args.motion_keyframes.stem
        elif args.step_pose is not None:
            family, name = "basic", "custom_step"
            translation, rotation = tuple(args.step_pose[:3]), tuple(args.step_pose[3:])
            trajectory = KeyframedMotion([
                MotionKeyframe(0.0),
                MotionKeyframe(duration / 2, translation, rotation, interpolation="step"),
                MotionKeyframe(duration, translation, rotation),
            ], center_mm=args.center_mm)
        elif args.realistic_motion is None:
            family, name = "basic", basic_name
            trajectory = basic_acquisition_motion(name, duration, center_mm=args.center_mm)
        else:
            family, name = "realistic", args.realistic_motion
            trajectory = realistic_acquisition_motion(
                name, duration, translation_mm=args.translation_mm, rotation_deg=args.rotation_deg,
                seed=args.seed, center_mm=args.center_mm,
            )
        edges = time_edges(duration, args.motion_update_s)
        phantom_path, activity, spacing, origin, brainweb, mu = _acquisition_input(
            args.phantom, args.scanner, attenuation=args.attenuation
        )
        scanner = _acquisition_scanner(args.scanner)
        if args.total_counts is None:
            args.total_counts = (round(config("simulation")["reference_true_rate_counts_per_s"] * duration)
                                 if args.scanner == "vision600" else 300_000)
        if not 0 < args.total_counts <= np.iinfo(np.int32).max:
            raise ValueError("Total counts must be positive and fit in int32")
        if args.count_mode is None:
            args.count_mode = "poisson" if args.scanner == "vision600" else "fixed"
        projector = make_projector(activity.shape, spacing, scanner, image_origin_mm=origin)
        prompt_model = None
        if args.frame_duration_s is not None and not args.reference_rate_integration:
            raise ValueError("--frame-duration-s requires --reference-rate-integration")
        if args.reference_rate_integration and (args.scanner != "vision600" or args.count_mode != "poisson"
                or args.attenuation or args.scatter_fraction or args.random_fraction):
            raise ValueError("Reference-rate integration requires Vision 600 Poisson trues")
        if args.attenuation or args.scatter_fraction or args.random_fraction:
            prompt_model = SyntheticPromptModel(activity, projector, args.total_counts / duration, mu=mu,
                                                scatter_fraction=args.scatter_fraction,
                                                random_fraction=args.random_fraction)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    import parallelproj

    metadata = {
        "phantom": str(phantom_path.resolve()),
        "image_shape": list(projector.in_shape),
        "voxel_size_mm": to_numpy(projector.voxel_size).tolist(),
        "image_origin_mm": to_numpy(projector.img_origin).tolist(),
        "brainweb_y_reversed": brainweb,
        "scanner": asdict(scanner),
        "parallelproj_version": parallelproj.__version__,
        "sinogram_axis_order": "VRP",
        "sinogram_shape": list(projector.out_shape),
        "tof": False,
        "acquisition_preset": args.acquisition,
        "duration_s": duration,
        "motion_family": family,
        "motion_name": name,
        "motion_update_s": args.motion_update_s,
        "motion_center_mm": list(args.center_mm),
        "motion_keyframes": [asdict(frame) for frame in trajectory.keyframes],
        "estimation_windows_s": ESTIMATION_WINDOWS_S,
        "count_mode": args.count_mode,
        "total_counts_parameter": args.total_counts,
        "nominal_event_rate_per_s": args.total_counts / duration,
        "timestamp_model": "continuous uniform arrival times conditional on the total event count",
        "lor_model": "reference phantom warped to midpoint pose, normalized detected rate per interval",
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        try:
            if prompt_model is not None:
                prompt_model.directory = Path(directory) / "prompt_model"
                prompt_model.directory.mkdir()
            if args.reference_rate_integration:
                frame_edges = time_edges(duration, 1.0 if args.frame_duration_s is None else args.frame_duration_s)
                candidate = phantom_path.parent.parent.parent / "projections" / phantom_path.parent.name / "reference_vrp.npy"
                reference = np.load(candidate, mmap_mode="r") if candidate.is_file() else None
                events, poses, offsets, edges, details = simulate_temporal_trues(
                    activity, projector, trajectory, frame_edges, motion_update_s=args.motion_update_s,
                    reference_rate_per_s=args.total_counts/duration, seed=args.seed, reference_projection=reference,
                )
                unique_poses = details["unique_poses"]
                metadata.update({"acquisition_frame_edges_s":frame_edges.tolist(),
                                 "integration_expected_counts":details["expected_counts"].tolist(),
                                 "expected_frame_counts":np.histogram((edges[1:]+edges[:-1])/2,frame_edges,
                                     weights=details["expected_counts"])[0].tolist(),
                                 "reference_scale":details["reference_scale"],
                                 "timestamp_model":"piecewise Poisson with uniform arrivals within each integration interval",
                                 "lor_model":"shared stationary scale and midpoint exposure integration"})
            else:
                events, poses, offsets, unique_poses = simulate_dynamic_events(
                    activity, projector, trajectory, edges, total_counts=args.total_counts,
                    count_mode=args.count_mode, seed=args.seed, prompt_model=prompt_model,
                )
            metadata.update({"num_events": len(events), "projected_distinct_poses": unique_poses})
            if prompt_model is not None:
                metadata["prompt_model"] = prompt_model.metadata()
                metadata["lor_model"] = "attenuated trues plus synthetic scatter and random prompts"
            save_acquisition(args.output, events, poses, offsets, edges, metadata,
                             model_directory=prompt_model.directory if prompt_model else None)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    print(f"{args.output} ({len(events):,} events, {unique_poses} distinct projected poses)")


if __name__ == "__main__":
    run_command(__doc__, {
        'sinogram': sinogram_command,
        'static': static_command,
        'dynamic': dynamic_command,
    })
