"""Render ground-truth motion traces and fixed-slice GIFs for detection cases."""

import argparse
import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phantom import resolve_phantom
from motion import DETECTION_MOTION_PROFILES, RigidPose, detection_motion, random_detection_motion, warp_volume
from visualization import _save_gif, _slice_frame


def sampled_times(trajectory, step_s, *, transition=False):
    duration = trajectory.times_s[-1]
    dense = np.linspace(0, duration, int(np.ceil(duration / step_s)) + 1)
    times = np.r_[dense, trajectory.times_s]
    if transition:
        for before, after in zip(trajectory.keyframes[:-1], trajectory.keyframes[1:]):
            if before.translation_mm != after.translation_mm or before.rotation_deg != after.rotation_deg:
                times = np.r_[times, np.linspace(before.time_s, after.time_s, 6)]
    # Avoid duplicate frames caused by nearly equal floating-point times.
    times.sort()
    return times[np.r_[np.diff(times) > 8 * np.spacing(duration), True]]


def plot_traces(path, profiles, transitions):
    from matplotlib import pyplot as plt

    labels = ("X translation (mm)", "Y translation (mm)", "Z translation (mm)",
              "X rotation (°)", "Y rotation (°)", "Z rotation (°)")
    colors = {"sudden": "#20679a", "gradual": "#bf591c", "random": "#527c3a"}
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(9, 9), layout="constrained")
    peaks = np.max([np.abs(values).max(axis=0) for _, values in profiles.values()], axis=0)
    for column, ax in enumerate(axes):
        for name, start, stop in transitions:
            ax.axvspan(start, stop, color=colors[name], alpha=0.16)
        ax.axhline(0, color="0.65", linewidth=0.8)
        for name, (times, values) in profiles.items():
            style = "--" if name == "gradual" else "-"
            ax.plot(times, values[:, column], style, color=colors[name], linewidth=1.8, label=name.capitalize())
        limit = max(float(peaks[column]) * 1.18, 0.5)
        ax.set_ylim(-limit, limit)
        ax.set_ylabel(labels[column])
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    axes[-1].set(xlabel="Acquisition time (s)", xlim=(0, next(iter(profiles.values()))[0][-1]))
    fig.suptitle("Ground-truth rigid motion", fontweight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def common_crop(activity, spacing, origin, trajectories, threshold):
    """Compute a single physical crop enclosing the selected moving phantoms."""
    mask = activity >= threshold
    axes = [np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis))) for axis in range(3)]
    corners = np.array(list(product(*[(axis[0], axis[-1]) for axis in axes]))) * spacing + origin
    points = []
    for trajectory in trajectories.values():
        for time_s in sampled_times(trajectory, 0.5, transition=True):
            matrix = trajectory(time_s).matrix()
            points.append(corners @ matrix[:3, :3].T + matrix[:3, 3])
    points = np.vstack(points)
    lower = np.floor((points.min(axis=0) - origin - 8) / spacing).astype(int)
    upper = np.ceil((points.max(axis=0) - origin + 8) / spacing).astype(int) + 1
    return np.maximum(lower, 0), np.minimum(upper, activity.shape)


def render_gif(path, name, trajectory, activity, spacing, origin, low, high, brainweb, speed):
    times = sampled_times(trajectory, 0.5, transition=name != "gradual")
    reference = activity
    voxel_origin = -origin / spacing
    if brainweb:
        reference = np.flip(activity, axis=1)
        low, high = low.copy(), high.copy()
        low[1], high[1] = activity.shape[1] - high[1], activity.shape[1] - low[1]
        voxel_origin[1] = activity.shape[1] - 1 - voxel_origin[1]
    vmax, frames = float(activity.max()), []
    previous = None
    for time_s in times:
        pose = trajectory(time_s)
        matrix = pose.matrix()
        if previous is None or not np.allclose(previous, matrix, atol=1e-10, rtol=0):
            volume = warp_volume(activity, pose, spacing, origin)
            if brainweb:
                volume = np.flip(volume, axis=1)
            previous = matrix
        label = f"{name.capitalize()} motion   t = {time_s:.2f} s   |   {speed:g}x playback"
        frames.append(_slice_frame(volume, reference, spacing, low, high, voxel_origin, vmax, 0.03 * vmax, label))
    delays = np.maximum(20, np.rint(np.r_[np.diff(times) / speed, 0.6] * 1000)).astype(int)
    _save_gif(path, frames, delays.tolist())
    return len(frames)


def render_experiment(phantom_path, output, *, duration, seed, speed, final_pose, selected=DETECTION_MOTION_PROFILES):
    if output.exists() or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Use a new output directory and a positive playback speed")
    with np.load(phantom_path) as phantom:
        activity, spacing, origin = (phantom[key] for key in ("activity", "voxel_size_mm", "image_origin_mm"))
        brainweb = "subject" in phantom
    if not np.isfinite(activity).all() or activity.max() <= 0:
        raise ValueError("The phantom activity must be finite and have a positive maximum")
    trajectories, transitions, random_episodes = {}, [], []
    for name in dict.fromkeys(selected):
        if name == "random":
            trajectories[name], random_episodes = random_detection_motion(duration, seed=seed)
            transitions.extend((name, e["start_s"], e["stop_s"]) for e in random_episodes)
        else:
            trajectories[name] = detection_motion(name, duration, seed=seed, final_pose=final_pose)
            if name == "sudden":
                transitions.append((name, *trajectories[name].times_s[1:3]))
    low, high = common_crop(activity, spacing, origin, trajectories, 0.03 * activity.max())
    output.parent.mkdir(parents=True, exist_ok=True)
    profiles, records = {}, {}
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "motion"
        staged.mkdir()
        for name, trajectory in trajectories.items():
            times = sampled_times(trajectory, 0.1)
            poses = [trajectory(time_s) for time_s in times]
            values = np.array([(*pose.translation_mm, *pose.rotation_deg) for pose in poses])
            profiles[name] = (times, values)
            with (staged / f"{name}_motion.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("time_s", "tx_mm", "ty_mm", "tz_mm", "rx_deg", "ry_deg", "rz_deg"))
                writer.writerows(np.column_stack((times, values)))
            keyframes = [asdict(frame) for frame in trajectory.keyframes]
            (staged / f"{name}_keyframes.json").write_text(json.dumps(keyframes, indent=2) + "\n")
            count = render_gif(staged / f"{name}_slices.gif", name, trajectory, activity, spacing,
                               origin, low, high, brainweb, speed)
            records[name] = {"gif_frames": count, "keyframes": keyframes}
            print(f"{name}: {count} slice frames rendered", flush=True)
        plot_traces(staged / "motion_traces.png", profiles, transitions)
        metadata = {
            "phantom": str(phantom_path.resolve()),
            "duration_s": duration,
            "seed": seed,
            "playback_speed": speed,
            "sudden_transition_s": next(([start, stop] for name, start, stop in transitions if name == "sudden"), None),
            "final_pose": asdict(final_pose) if any(name != "random" for name in selected) else None,
            "random_episodes": random_episodes,
            "rotation_axes": "fixed scanner X, Y, Z in order; degrees",
            "profiles": records,
        }
        (staged / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phantom")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--playback-speed", type=float, default=4)
    parser.add_argument("--profiles", nargs="+", choices=(*DETECTION_MOTION_PROFILES, "random"),
                        default=DETECTION_MOTION_PROFILES)
    parser.add_argument("--pose", type=float, nargs=6, default=(4, 0, 13, 6, 0, 0),
                        metavar=("TX", "TY", "TZ", "RX", "RY", "RZ"))
    args = parser.parse_args()
    try:
        render_experiment(
            resolve_phantom(args.phantom), args.output, duration=args.duration_s,
            seed=args.seed, speed=args.playback_speed,
            final_pose=RigidPose(tuple(args.pose[:3]), tuple(args.pose[3:])),
            selected=args.profiles,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)
