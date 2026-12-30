"""Known attenuation and controlled additive backgrounds for synthetic PET prompts."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from motion import read_motion_samples, warp_volume
from projection import forward_project, scale_for_expected_counts, to_numpy
from vision import VisionProjector


def pose_key(matrix):
    return "|".join(f"{value + 0.0:.9f}" for value in np.round(matrix.ravel(), 9))


@dataclass
class PromptCorrection:
    weights: np.ndarray
    background_rate: np.ndarray


class SyntheticPromptModel:
    """Attenuated trues, radial-smoothed scatter, and equal-singles randoms."""

    def __init__(self, activity, projector, prompt_rate, *, mu, scatter_fraction, random_fraction):
        fractions = np.asarray((1 - scatter_fraction - random_fraction, scatter_fraction, random_fraction))
        if not np.isfinite(fractions).all() or np.any(fractions < 0) or fractions[0] <= 0:
            raise ValueError("Scatter and random fractions must be nonnegative and sum to less than one")
        self.projector = projector
        self.prompt_rate = prompt_rate
        self.mu = mu
        self.fractions = fractions
        self.activity_scale = scale_for_expected_counts(forward_project(activity, projector), prompt_rate)
        self.directory = None
        self.records = {}

    def sample(self, pose, projection, size, rng):
        if self.mu is None:
            attenuation = np.ones_like(projection)
        else:
            moved_mu = warp_volume(
                self.mu, pose, to_numpy(self.projector.voxel_size), to_numpy(self.projector.img_origin)
            )
            attenuation = np.exp(-forward_project(moved_mu, self.projector))
        true = attenuation * projection
        gains = scale_for_expected_counts(true, self.prompt_rate * self.fractions[0])
        scatter = np.zeros_like(true)
        valid = self.projector.lor_descriptor.valid if isinstance(self.projector, VisionProjector) else None
        if self.fractions[1]:
            scatter = gaussian_filter1d(true, sigma=18, axis=1, mode="constant")
            if valid is not None:
                scatter *= valid[..., None]
            scatter *= scale_for_expected_counts(scatter, self.prompt_rate * self.fractions[1])
        accepted_bins = true.size if valid is None else int(valid.sum()) * true.shape[-1]
        random_rate_per_bin = float(self.prompt_rate * self.fractions[2] / accepted_bins)
        realized = rng.multinomial(size, self.fractions)

        def choose(values, count):
            if count == 0:
                return np.empty(0, dtype=np.intp)
            values = values.ravel()
            support = np.flatnonzero(values > 0)
            probabilities = values[support].astype(float)
            return rng.choice(support, size=count, p=probabilities / probabilities.sum())

        random = rng.integers(0, accepted_bins, size=realized[2])
        if valid is not None:
            line, plane = np.divmod(random, true.shape[-1])
            random = np.flatnonzero(valid)[line] * true.shape[-1] + plane
        sampled = np.concatenate((choose(true, realized[0]), choose(scatter, realized[1]), random))
        stem = f"pose_{len(self.records):04d}"
        attenuation_file = f"{stem}_attenuation.npy"
        scatter_file = f"{stem}_scatter_rate.npy"
        np.save(self.directory / attenuation_file, attenuation, allow_pickle=False)
        np.save(self.directory / scatter_file, scatter, allow_pickle=False)
        self.records[pose_key(pose.matrix())] = {
            "attenuation_file": attenuation_file,
            "scatter_rate_file": scatter_file,
            "random_rate_per_bin": random_rate_per_bin,
            "relative_gain": gains / self.activity_scale,
            "observed_components": dict(zip(("true", "scatter", "random"), realized.tolist())),
        }
        return sampled

    def metadata(self):
        return {
            "attenuation": "moving phantom mu_per_mm" if self.mu is not None else "none",
            "scatter": "radial Gaussian blur of attenuated trues, sigma 18 native bins",
            "random": "uniform over accepted native LORs (equal singles)",
            "prompt_fractions": dict(zip(("true", "scatter", "random"), self.fractions.tolist())),
            "activity_scale": self.activity_scale,
            "pose_models": self.records,
        }


def load_prompt_correction(run, metadata, pose, *, attenuation_pose=None):
    """Read the rates and weights in the original, physical detector-pair order."""
    models = metadata["prompt_model"]["pose_models"]
    record = models[pose_key(pose)]
    attenuation_record = record if attenuation_pose is None else models[pose_key(attenuation_pose)]
    directory = run / "prompt_model"
    transmission = np.load(directory / attenuation_record["attenuation_file"], allow_pickle=False)
    scatter = np.load(directory / record["scatter_rate_file"], allow_pickle=False)
    return PromptCorrection(transmission * record["relative_gain"], scatter + record["random_rate_per_bin"])


def frame_prompt_corrections(run, metadata, edges):
    """Average scanner-space rates over the exposure of each reconstruction frame."""
    if "prompt_model" not in metadata:
        yield from (PromptCorrection(1.0, 0.0) for _ in edges[:-1])
        return
    starts, stops, samples = read_motion_samples(run, metadata)
    keys = [pose_key(matrix) for matrix in samples]
    matrices = dict(zip(keys, samples))
    cache = {}
    for left, right in zip(edges[:-1], edges[1:]):
        overlap = np.maximum(0, np.minimum(right, stops) - np.maximum(left, starts))
        exposures = {}
        for index in np.flatnonzero(overlap > 8 * np.spacing(edges[-1])):
            key = keys[index]
            exposures[key] = exposures.get(key, 0) + overlap[index] / (right - left)
            if key not in cache:
                cache[key] = load_prompt_correction(run, metadata, matrices[key])
        if len(exposures) == 1:
            yield cache[next(iter(exposures))]
        else:
            yield PromptCorrection(
                sum(cache[key].weights * fraction for key, fraction in exposures.items()),
                sum(cache[key].background_rate * fraction for key, fraction in exposures.items()),
            )
