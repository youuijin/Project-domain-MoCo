"""Time framing, endpoint generation, and list-mode/sinogram conversion."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from array_api_compat import device as array_device
from scipy.spatial import cKDTree

from configuration import run_command
from nifti_io import save_sinogram_nifti
from projection import compute_backend, make_lor_projector, projector_from_metadata, to_numpy
from vision import VisionProjector


EVENT_DTYPE = np.dtype([
    ("time_s", "<f8"),
    ("start_mm", "<f4", (3,)),
    ("end_mm", "<f4", (3,)),
])

ESTIMATION_WINDOWS_S = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


def counts_to_endpoints(counts, projector):
    """Convert a non-TOF count sinogram using the installed parallelproj API."""
    if counts.max() > np.iinfo(np.int32).max:
        raise ValueError("A sinogram bin exceeds the parallelproj list-mode conversion limit")
    native = counts if isinstance(projector, VisionProjector) else projector.xp.asarray(
        counts, device=array_device(projector.img_origin)
    )
    start, end, _ = projector.convert_sinogram_to_listmode(native)
    if len(start) != len(end) or len(start) != counts.sum():
        raise ValueError("parallelproj did not convert every sampled coincidence")
    return to_numpy(start), to_numpy(end)

def expand_counts_to_events(counts, projector, rng, *, start_s, duration_s):
    """Expand binned counts and assign ordered event times within one pose window."""
    start, end = counts_to_endpoints(counts, projector)
    events = np.empty(len(start), dtype=EVENT_DTYPE)
    events["time_s"] = np.sort(rng.uniform(start_s, start_s + duration_s, len(events)))
    order = rng.permutation(len(events))
    events["start_mm"] = start[order]
    events["end_mm"] = end[order]
    return events


def make_listmode_projector(events, image_shape, voxel_size_mm, image_origin_mm):
    """Build a parallelproj operator directly from the saved event endpoint fields."""
    xp, device, _ = compute_backend()
    return make_lor_projector(
        xp.asarray(np.ascontiguousarray(events["start_mm"], dtype=np.float32), device=device),
        xp.asarray(np.ascontiguousarray(events["end_mm"], dtype=np.float32), device=device),
        image_shape=tuple(image_shape),
        voxel_size_mm=tuple(voxel_size_mm),
        image_origin_mm=np.asarray(image_origin_mm, dtype=np.float32),
    )


def time_edges(duration_s, interval_s):
    """Build half-open time bins, including a shorter final bin if needed."""
    if not np.isfinite([duration_s, interval_s]).all() or min(duration_s, interval_s) <= 0:
        raise ValueError("Duration and interval must be positive and finite")
    edges = np.arange(int(np.ceil(duration_s / interval_s))) * interval_s
    return np.r_[edges[edges < duration_s - 8 * np.spacing(duration_s)], duration_s]


def bin_listmode_frames(events, edges_s, projector, *, allow_empty=False):
    """Histogram contiguous time windows on the original detector geometry."""

    times = events["time_s"]
    edges = np.asarray(edges_s)
    if (
        edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
        or not np.isfinite(times).all() or np.any(np.diff(times) < 0)
        or (len(times) and (times[0] < edges[0] or times[-1] >= edges[-1]))
    ):
        raise ValueError("Expected ordered time windows covering the time-ordered events")
    scanner = projector.lor_descriptor.scanner
    tree = cKDTree(to_numpy(scanner.all_lor_endpoints))
    xp = projector.xp
    device = array_device(projector.img_origin)
    limits = np.searchsorted(times, edges)
    for lower, upper in zip(limits[:-1], limits[1:]):
        if lower == upper:
            if not allow_empty:
                raise ValueError("A time frame has no events")
            yield np.zeros(projector.out_shape, dtype=np.int32)
            continue
        frame = events[lower:upper]
        start_distance, start = tree.query(frame["start_mm"])
        end_distance, end = tree.query(frame["end_mm"])
        if max(start_distance.max(), end_distance.max()) > 1e-3:
            raise ValueError("An event endpoint does not match the recorded scanner geometry")
        if isinstance(projector, VisionProjector):
            yield projector.bin_endpoints(start, end)
            continue
        from parallelproj.unlist import regular_polygon_events_to_sinogram

        start_ring, start_crystal = np.divmod(start.astype(np.int32), scanner.num_lor_endpoints_per_ring)
        end_ring, end_crystal = np.divmod(end.astype(np.int32), scanner.num_lor_endpoints_per_ring)
        counts = regular_polygon_events_to_sinogram(
            projector,
            xp.asarray(start_crystal, device=device), xp.asarray(start_ring, device=device),
            xp.asarray(end_crystal, device=device), xp.asarray(end_ring, device=device),
        )
        counts = to_numpy(counts)
        if counts.sum(dtype=np.int64) != len(frame):
            raise ValueError("Some events fell outside the saved sinogram geometry")
        yield counts


def convert_frames(run, output, *, frame_duration_s, seed=0):
    if not np.isfinite(frame_duration_s) or frame_duration_s <= 0:
        raise ValueError("Frame duration must be positive and finite")
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    metadata = json.loads((run / "metadata.json").read_text())
    frame_count = len(metadata["poses"])
    if frame_count < 2:
        raise ValueError("A motion acquisition needs at least two frames")
    paths = [run / "nifti" / f"frame_{i:03d}_counts.nii.gz" for i in range(frame_count)]
    if any(not path.is_file() for path in paths):
        raise ValueError("Count NIfTIs are missing. Simulate with --expected-counts first.")

    projector = projector_from_metadata(metadata)
    edges = np.arange(frame_count + 1) * frame_duration_s
    rng = np.random.default_rng(seed)
    totals = [int(np.asanyarray(nib.load(path).dataobj).sum(dtype=np.int64)) for path in paths]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "listmode"
        staged.mkdir()
        events = np.lib.format.open_memmap(
            staged / "events.npy", mode="w+", dtype=EVENT_DTYPE, shape=(sum(totals),)
        )
        offset = 0
        for index, path in enumerate(paths):
            counts = np.asanyarray(nib.load(path).dataobj)
            if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
                raise ValueError(f"Invalid count array in {path.name}")
            rows = expand_counts_to_events(
                counts, projector, rng, start_s=edges[index], duration_s=frame_duration_s
            )
            events[offset:offset + len(rows)] = rows
            offset += len(rows)
        events.flush()
        del events
        metadata.update({
            "source_run": str(run.resolve()),
            "frame_edges_s": edges.tolist(),
            "frame_event_counts": totals,
            "num_events": offset,
            "duration_s": float(edges[-1]),
            "event_seed": seed,
            "timestamp_model": "uniform within each fixed-pose window",
        })
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(output)
    return offset


def pose_event_groups(events, starts, stops, ref_to_scanner, *, include_empty=False):
    """Group time windows with the same pose, preserving all event timestamps."""
    edges = np.r_[starts[0], stops]
    times = events["time_s"]
    if len(times) and (times[0] < edges[0] or times[-1] >= edges[-1] or np.any(np.diff(times) < 0)):
        raise ValueError("Expected sorted event times inside the recorded motion intervals")
    limits = np.searchsorted(times, edges)
    boundaries = np.r_[0, np.flatnonzero(
        np.any(np.abs(np.diff(ref_to_scanner, axis=0)) > 1e-10, axis=(1, 2))
    ) + 1, len(stops)]
    groups = {}
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        begin, end = limits[first], limits[last]
        if begin < end or include_empty:
            pose = ref_to_scanner[first]
            key = tuple(np.round(pose.ravel(), decimals=10))
            groups.setdefault(key, (pose, []))[1].append((begin, end, edges[first], edges[last]))
    for pose, ranges in groups.values():
        if len(ranges) == 1:
            selected = events[ranges[0][0]:ranges[0][1]]
        else:
            selected = np.concatenate([events[begin:end] for begin, end, _, _ in ranges])
        exposure = sum(stop - start for _, _, start, stop in ranges)
        yield pose, selected, (ranges[0][2], ranges[-1][3]), exposure


def lor_midpoints(events):
    return (events["start_mm"].astype(np.float64) + events["end_mm"]) * 0.5


def frames_command(argv=None):
    parser = argparse.ArgumentParser(description='Expand frame count sinograms into a list-mode acquisition.')
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-duration-s", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        count = convert_frames(args.run, args.output, frame_duration_s=args.frame_duration_s, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{args.output} ({count:,} events)")


def bin_command(argv=None):
    parser = argparse.ArgumentParser(description='Bin a list-mode acquisition into time-window sinograms.')
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-s", type=float, choices=ESTIMATION_WINDOWS_S, required=True)
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--stop-s", type=float, help="The default is the end of the scan")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    try:
        metadata = json.loads((args.run / "metadata.json").read_text())
        stop = metadata["duration_s"] if args.stop_s is None else args.stop_s
        if not 0 <= args.start_s < stop <= metadata["duration_s"]:
            raise ValueError("Requested interval must lie inside the acquisition")
        edges = time_edges(stop - args.start_s, args.window_s) + args.start_s
        edges[-1] = stop
        events = np.load(args.run / "events.npy", allow_pickle=False, mmap_mode="r")
        lower, upper = np.searchsorted(events["time_s"], edges[[0, -1]])
        projector = projector_from_metadata(metadata)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as directory:
            staged = Path(directory) / "counts"
            staged.mkdir()
            totals = []
            for index, counts in enumerate(bin_listmode_frames(events[lower:upper], edges, projector, allow_empty=True)):
                save_sinogram_nifti(staged / f"frame_{index:03d}_counts.nii.gz", counts, "VRP")
                totals.append(int(counts.sum(dtype=np.int64)))
            metadata.update({
                "source_listmode": str(args.run.resolve()),
                "frame_edges_s": edges.tolist(),
                "frame_event_counts": totals,
                "num_events": sum(totals),
                "binned_window_s": args.window_s,
            })
            (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            staged.rename(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    run_command(__doc__, {
        'from-frames': frames_command,
        'bin': bin_command,
    })
