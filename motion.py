"""Frame-wise rigid motion in the scanner's physical coordinates."""

import csv
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation, Slerp

from array_api_compat import device as array_device, get_namespace
import nibabel as nib


@dataclass(frozen=True)
class RigidPose:
    translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def matrix(self):
        """Map reference points to frame points, rotating about center before translating."""
        translation, angles, center = np.asarray(
            (self.translation_mm, self.rotation_deg, self.center_mm), dtype=float
        )
        if translation.shape != (3,) or not np.isfinite([translation, angles, center]).all():
            raise ValueError("Pose components must each contain three finite values")

        rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = center - rotation @ center + translation
        return transform


MOTION_PRESETS = {
    "translation_1d": RigidPose(translation_mm=(8.0, 0.0, 0.0)),
    "translation_2d": RigidPose(translation_mm=(8.0, -6.0, 0.0)),
    "translation_3d": RigidPose(translation_mm=(8.0, -6.0, 4.0)),
    "rotation_1d": RigidPose(rotation_deg=(0.0, 0.0, 15.0)),
    "rigid_6d": RigidPose(translation_mm=(6.0, -4.0, 4.0), rotation_deg=(3.0, -3.0, 5.0)),
}
REALISTIC_MOTION_PROFILES = ("sudden", "gradual", "random")
DETECTION_MOTION_PROFILES = ("sudden", "gradual")


@dataclass(frozen=True)
class MotionTrajectory:
    times_s: tuple[float, ...]
    poses: tuple[RigidPose, ...]
    transition_s: float


def _smooth_progress(fraction):
    # Zero velocity and acceleration at both endpoints.
    return fraction**3 * (10 + fraction * (-15 + 6 * fraction))


@dataclass(frozen=True)
class MotionKeyframe:
    time_s: float
    translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    interpolation: str = "smooth"


class KeyframedMotion:
    """Callable rigid pose as a function of time. Interpolation belongs to the end keyframe."""

    def __init__(self, keyframes, *, center_mm=(0.0, 0.0, 0.0)):
        self.keyframes = tuple(keyframes)
        self.times_s = np.asarray([frame.time_s for frame in self.keyframes], dtype=float)
        if (
            len(self.keyframes) < 2 or self.times_s.ndim != 1
            or not np.isfinite(self.times_s).all() or self.times_s[0] != 0
            or not (np.diff(self.times_s) > 0).all()
        ):
            raise ValueError("Keyframe times must be finite, start at zero and increase strictly")

        self._center_mm = tuple(center_mm)
        poses = tuple(
            RigidPose(tuple(frame.translation_mm), tuple(frame.rotation_deg), self._center_mm)
            for frame in self.keyframes
        )
        matrices = np.asarray([pose.matrix() for pose in poses])
        if not np.allclose(matrices[0], np.eye(4), atol=1e-8):
            raise ValueError("The first keyframe must be the reference pose")
        if any(frame.interpolation not in ("linear", "smooth", "step") for frame in self.keyframes):
            raise ValueError("Keyframe interpolation must be 'linear', 'smooth' or 'step'")

        self._translations = np.asarray([pose.translation_mm for pose in poses])
        self._rotation_at = Slerp(self.times_s, Rotation.from_matrix(matrices[:, :3, :3]))

    def __call__(self, time_s):
        """Evaluate a pose at a time within the keyframe interval."""
        if not np.isfinite(time_s) or not 0 <= time_s <= self.times_s[-1]:
            raise ValueError("Time is outside the keyframe interval")
        end = min(np.searchsorted(self.times_s, time_s, side="right"), len(self.times_s) - 1)
        start = end - 1
        start_s, end_s = self.times_s[[start, end]]
        fraction = (time_s - start_s) / (end_s - start_s)
        if self.keyframes[end].interpolation == "smooth":
            fraction = _smooth_progress(fraction)
        elif self.keyframes[end].interpolation == "step":
            fraction = float(time_s == end_s)
        translation = (1 - fraction) * self._translations[start] + fraction * self._translations[end]
        rotation = self._rotation_at(start_s + fraction * (end_s - start_s))
        return RigidPose(
            tuple(translation.tolist()),
            tuple(rotation.as_euler("xyz", degrees=True).tolist()),
            self._center_mm,
        )


def motion_intervals(trajectory):
    """Return intervals classified from the original keyframes, including exact jumps."""
    for a, b in zip(trajectory.keyframes[:-1], trajectory.keyframes[1:]):
        same = (tuple(a.translation_mm) == tuple(b.translation_mm)
                and tuple(a.rotation_deg) == tuple(b.rotation_deg))
        state = "stationary" if same else b.interpolation
        yield a.time_s, b.time_s, state


def retime_motion_transitions(trajectory, min_transition_s):
    """Lengthen short continuous transitions around their existing midpoints."""
    if not np.isfinite(min_transition_s) or min_transition_s <= 0:
        raise ValueError("Minimum transition duration must be positive and finite")
    from dataclasses import replace

    frames=list(trajectory.keyframes)
    segments=list(motion_intervals(trajectory))
    for i,(start,stop,state) in enumerate(segments):
        if state not in ("smooth","linear") or stop-start>=min_transition_s:
            continue
        half=min_transition_s/2
        center=(start+stop)/2
        left,right=center-half,center+half
        if i==0 or i+2==len(frames) or not frames[i-1].time_s<left<right<frames[i+2].time_s:
            raise ValueError("The requested transition does not fit between surrounding keyframes")
        if segments[i-1][2]!="stationary" or segments[i+1][2]!="stationary":
            raise ValueError("Retiming requires a stationary interval on either side")
        frames[i]=replace(frames[i],time_s=left)
        frames[i+1]=replace(frames[i+1],time_s=right)
    return KeyframedMotion(frames,center_mm=trajectory(0).center_mm)


def motion_integration_edges(trajectory, frame_edges, max_step_s):
    """Split acquisition frames at actual keyframes and subdivide moving intervals."""
    edges = np.asarray(frame_edges, dtype=float)
    duration = trajectory.times_s[-1]
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or edges[0] < 0 or edges[-1] > duration
            or not np.isfinite(max_step_s) or max_step_s <= 0):
        raise ValueError("Frame edges and motion step must define positive intervals inside the trajectory")
    result = [edges[0]]
    for start, end, state in motion_intervals(trajectory):
        lo, hi = max(start, edges[0]), min(end, edges[-1])
        if hi <= lo:
            continue
        boundaries = np.r_[lo, edges[(edges > lo) & (edges < hi)], hi]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            n = 1 if state in ("stationary", "step") else int(np.ceil((right-left)/max_step_s))
            result.extend(np.linspace(left, right, n+1)[1:])
    return np.asarray(result)


def basic_acquisition_motion(name, duration_s, *, center_mm=(0.0, 0.0, 0.0)):
    """One controlled transition between two held poses using an existing preset."""
    if name not in MOTION_PRESETS or not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Expected a basic motion preset and a positive finite acquisition duration")
    final = MOTION_PRESETS[name]
    transition = min(1.0, duration_s / 3)
    start = (duration_s - transition) / 2
    return KeyframedMotion([
        MotionKeyframe(0.0), MotionKeyframe(start),
        MotionKeyframe(start + transition, final.translation_mm, final.rotation_deg),
        MotionKeyframe(duration_s, final.translation_mm, final.rotation_deg),
    ], center_mm=center_mm)


def detection_motion(profile, duration_s, *, final_pose=RigidPose((4, 0, 13), (6, 0, 0)), seed=42):
    """Build comparable held-pose and continuous-drift cases for detection studies."""
    if profile not in DETECTION_MOTION_PROFILES or not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Expected sudden or gradual motion and a positive duration")
    translation, rotation = final_pose.translation_mm, final_pose.rotation_deg
    if profile == "sudden":
        start = float(np.random.default_rng(seed).uniform(0.2, 0.8) * duration_s)
        stop = start + min(0.5, 0.1 * duration_s)
        frames = [
            MotionKeyframe(0.0), MotionKeyframe(start),
            MotionKeyframe(stop, translation, rotation), MotionKeyframe(duration_s, translation, rotation),
        ]
    else:
        frames = [MotionKeyframe(0.0), MotionKeyframe(duration_s, translation, rotation)]
    return KeyframedMotion(frames, center_mm=final_pose.center_mm)


def random_detection_motion(duration_s, *, seed=42, center_mm=(0.0, 0.0, 0.0)):
    """Shuffle motion types and randomize their timing, amplitude, and direction."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Expected a positive, finite duration")
    rng = np.random.default_rng(seed)
    kinds = {
        "small_translation": ((1.0, 3.0), None),
        "large_translation": ((7.0, 12.0), None),
        "small_rotation": (None, (0.7, 2.0)),
        "large_rotation": (None, (4.0, 7.0)),
        "mixed": ((4.0, 9.0), (2.0, 5.0)),
    }

    def offset(bounds):
        if bounds is None:
            return np.zeros(3)
        direction = rng.normal(size=3)
        return direction * (rng.uniform(*bounds) / np.linalg.norm(direction))

    translation, rotation = np.zeros(3), Rotation.identity()
    frames, episodes = [MotionKeyframe(0.0)], []
    slot = duration_s / (len(kinds) + 1)
    for index, name in enumerate(rng.permutation(tuple(kinds)), start=1):
        shift, turn = (offset(bounds) for bounds in kinds[name])
        start = float((index + rng.uniform(-0.3, 0.3)) * slot)
        stop = start + float(rng.uniform(0.45, 0.95) * min(1, slot / 5))
        frames.append(MotionKeyframe(start, tuple(translation), tuple(rotation.as_euler("xyz", degrees=True))))
        translation = translation + shift
        rotation = Rotation.from_rotvec(turn, degrees=True) * rotation
        frames.append(MotionKeyframe(stop, tuple(translation), tuple(rotation.as_euler("xyz", degrees=True))))
        episodes.append({
            "kind": str(name), "start_s": start, "stop_s": stop,
            "translation_change_mm": shift.tolist(), "rotation_change_rotvec_deg": turn.tolist(),
            "translation_magnitude_mm": float(np.linalg.norm(shift)),
            "rotation_magnitude_deg": float(np.linalg.norm(turn)),
        })
    last = frames[-1]
    frames.append(MotionKeyframe(duration_s, last.translation_mm, last.rotation_deg))
    return KeyframedMotion(frames, center_mm=center_mm), episodes


def realistic_acquisition_motion(
    profile, duration_s, *, translation_mm=5.0, rotation_deg=3.0, seed=0,
    center_mm=(0.0, 0.0, 0.0),
):
    """Construct a synthetic multi-axis head-motion trajectory in physical time."""
    if profile not in REALISTIC_MOTION_PROFILES:
        raise ValueError(f"Unknown realistic motion profile {profile!r}")
    limits = np.asarray([translation_mm, rotation_deg], dtype=float)
    if (
        not np.isfinite(duration_s) or duration_s <= 0
        or not np.isfinite(limits).all() or np.any(limits < 0) or rotation_deg >= 180
    ):
        raise ValueError("Expected positive duration, nonnegative motion limits, and rotation below 180 degrees")
    rng = np.random.default_rng(seed)

    def keyframe(time_s, vectors):
        offsets = vectors * limits[:, None]
        angles = Rotation.from_rotvec(offsets[1], degrees=True).as_euler("xyz", degrees=True)
        return MotionKeyframe(float(time_s), tuple(offsets[0].tolist()), tuple(angles.tolist()))

    keyframes = [MotionKeyframe(0.0)]
    if profile == "random":
        # Correlated poses with a six-second time constant and smooth inter-knot motion.
        knot_times = np.linspace(0, duration_s, max(2, int(np.ceil(duration_s / 2)) + 1))
        decay = np.exp(-(knot_times[1] - knot_times[0]) / 6)
        state = np.zeros((2, 3))
        for time_s in knot_times[1:]:
            state = decay * state + np.sqrt(1 - decay**2) * rng.normal(size=state.shape)
            bounded = state / np.sqrt(1 + np.sum(state**2, axis=1, keepdims=True))
            keyframes.append(keyframe(time_s, bounded))
    else:
        previous = np.zeros((2, 3))
        if profile == "gradual":
            intervals = [(duration_s * 0.1, duration_s * 0.9)]
        else:
            transition = min(0.8, duration_s * 0.12)
            intervals = [(duration_s * f, duration_s * f + transition) for f in (0.3, 0.65)]
        for start, end in intervals:
            keyframes.append(keyframe(start, previous))
            direction = rng.normal(size=(2, 3))
            previous = direction / np.linalg.norm(direction, axis=1, keepdims=True)
            keyframes.append(keyframe(end, previous))
        keyframes.append(keyframe(duration_s, previous))
    return KeyframedMotion(keyframes, center_mm=center_mm)


def preset_trajectory(
    name, *, profile="gradual", duration_s=12.0, frames=13, transition_s=None,
    center_mm=(0.0, 0.0, 0.0),
):
    """Sample a smooth motion preset, including the identity reference at t=0."""
    if name not in MOTION_PRESETS:
        raise ValueError(f"Unknown motion preset {name!r}")
    if profile not in ("gradual", "quick"):
        raise ValueError(f"Unknown motion profile {profile!r}")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Motion duration must be positive and finite")
    if not isinstance(frames, (int, np.integer)) or frames < 2:
        raise ValueError("A motion trajectory needs at least two frames")
    center_mm = tuple(center_mm)
    if len(center_mm) != 3 or not np.isfinite(center_mm).all():
        raise ValueError("Rotation center must contain three finite coordinates")

    if profile == "gradual":
        if transition_s is not None:
            raise ValueError("A separate transition duration is only used with the quick profile")
        transition_s = duration_s
    elif transition_s is None:
        transition_s = duration_s / 6
    if not np.isfinite(transition_s) or not 0 < transition_s <= duration_s:
        raise ValueError("Transition duration must be positive and no longer than the motion duration")

    times_s = np.linspace(0, duration_s, frames)
    start_s = (duration_s - transition_s) / 2
    fraction = np.clip((times_s - start_s) / transition_s, 0, 1)
    progress = _smooth_progress(fraction)
    final_pose = MOTION_PRESETS[name]
    poses = tuple(
        RigidPose(
            translation_mm=tuple(float(amount * value) for value in final_pose.translation_mm),
            rotation_deg=tuple(float(amount * value) for value in final_pose.rotation_deg),
            center_mm=center_mm,
        )
        for amount in progress
    )
    return MotionTrajectory(tuple(times_s.tolist()), poses, float(transition_s))


def warp_volume(volume, pose, voxel_size_mm, image_origin_mm):
    """Resample the reference volume onto the same grid after applying a rigid pose."""
    return warp_volume_transform(volume, pose.matrix(), voxel_size_mm, image_origin_mm)


def warp_volume_transform(volume, source_to_target_mm, voxel_size_mm, image_origin_mm):
    """Resample on the same grid using a source-to-target homogeneous matrix."""
    xp = get_namespace(volume) if hasattr(volume, "dtype") else np
    volume = xp.asarray(volume, dtype=xp.float32)
    if volume.ndim != 3:
        raise ValueError("Expected a 3D volume")
    spacing = np.asarray(voxel_size_mm, dtype=float)
    origin = np.asarray(image_origin_mm, dtype=float)
    if (
        spacing.shape != (3,) or origin.shape != (3,)
        or not np.isfinite([spacing, origin]).all() or np.any(spacing <= 0)
    ):
        raise ValueError("Expected positive voxel sizes and a finite image origin")

    # scipy maps output voxel indices back to reference indices.
    index_to_mm = np.eye(4)
    index_to_mm[:3, :3] = np.diag(spacing)
    index_to_mm[:3, 3] = origin
    output_to_input = np.linalg.solve(index_to_mm, np.linalg.solve(source_to_target_mm, index_to_mm))
    # Snap round-off at exact voxel alignments before applying zero padding.
    output_to_input = np.round(output_to_input, decimals=12)
    if hasattr(volume, "__cuda_array_interface__"):
        from cupyx.scipy.ndimage import affine_transform as cuda_affine

        return cuda_affine(volume, xp.asarray(output_to_input), order=1, mode="constant", cval=0.0)
    return affine_transform(volume, output_to_input, order=1, mode="constant", cval=0.0)


def transform_endpoints(coordinates, source_to_target):
    """Apply a homogeneous rigid transform to points in millimetres."""
    if not hasattr(coordinates, "dtype"):
        coordinates = np.asarray(coordinates)
    xp = get_namespace(coordinates)
    device = array_device(coordinates)
    rotation = xp.asarray(source_to_target[:3, :3], dtype=xp.float32, device=device)
    translation = xp.asarray(source_to_target[:3, 3], dtype=xp.float32, device=device)
    return coordinates.astype(xp.float32, copy=False) @ rotation.T + translation


def coverage_envelope(mask, grid, center, translation, rotation_deg):
    """Coordinate-wise bounds for all rotations of net angle at most theta and all ||t||≤T."""
    points = nib.affines.apply_affine(grid.affine, np.argwhere(mask)) - center
    radius = np.linalg.norm(points, axis=1)
    angle = np.deg2rad(rotation_deg)
    cosine, sine = np.cos(angle), np.sin(angle)
    bounds, witnesses = [], []
    for axis in range(3):
        extrema = []
        for sign in (-1, 1):
            direction = np.eye(3)[axis] * sign
            axial = points @ direction
            transverse = np.sqrt(np.maximum(radius**2 - axial**2, 0))
            maximum = np.where(axial >= radius * cosine, radius, axial * cosine + transverse * sine)
            index = int(np.argmax(maximum))
            extremum = sign * (maximum[index] + translation) + center[axis]
            extrema.append(float(extremum))
            point = points[index]
            cross = np.cross(point, direction)
            norm = np.linalg.norm(cross)
            angle_needed = np.arctan2(norm, point @ direction)
            axis_angle = cross / norm * min(angle_needed, angle) if norm > 0 else np.zeros(3)
            rotate = Rotation.from_rotvec(axis_angle).as_matrix()
            transform = np.eye(4)
            transform[:3, :3] = rotate
            transform[:3, 3] = center - rotate @ center + direction * translation
            witnesses.append((f"{'XYZ'[axis]}{'+' if sign > 0 else '-'}", transform))
        bounds.append(extrema)
    return np.array(bounds).T, witnesses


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
