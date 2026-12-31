"""Observation-only change scores, development calibration and frame policies."""

from time import perf_counter
from pathlib import Path

import cupy as cp
import numpy as np

from .acquisition import merge
from ..exp04_accelerated_estimation.features import GROUP_NAMES, GeometryMoments, VARIANTS, variant
from simulation_environment.common import read_json

FEATURES = ("cod", "cod_cov", "regional", "extended", "grouped")
METHODS = ("adjacent", "running", "cusum")


def windows(length, width):
    return [(a, min(a + width, length)) for a in range(0, length, width)]


def summarize(scanner, observations, width):
    summaries, counts = [], []
    geometry = GeometryMoments(scanner)
    config = Path(__file__).resolve().parents[1]/"exp04_accelerated_estimation"/"config.json"
    extended = read_json(config)["policies"][scanner.case]["variant"]
    groups = set(VARIANTS[extended]) | {"regional", "obliquity"}
    groups = tuple(group for group in GROUP_NAMES if group in groups)
    for a, b in windows(len(observations), width):
        index, counts_at_bin = merge(observations[a:b])
        total = int(counts_at_bin.sum(dtype=np.int64))
        counts.append(total)
        if not total:
            raise ValueError("Detection window has no counts.")
        weights = cp.asarray(counts_at_bin, dtype=cp.float64)
        features = geometry.for_sample(index, weights, groups=groups, allow_empty=True)
        view, rest = np.divmod(index, scanner.nr * scanner.np)
        radial, plane = np.divmod(rest, scanner.np)
        z = cp.asnumpy(scanner.z)
        zgroup = np.clip(((z[plane] - z.min()) / max(np.ptp(z), 1.) * 8).astype(int), 0, 7)
        group = ((view * 12 // scanner.nv) * 12 + radial * 12 // scanner.nr) * 8 + zgroup
        histogram = np.bincount(group, weights=counts_at_bin, minlength=12*12*8) / total
        summaries.append((features["cod"]*100, features["covariance"]*100,
                          variant(features, "regional")*100, variant(features, extended)*100,
                          np.sqrt(histogram)))
    return dict(zip(FEATURES, map(np.asarray, zip(*summaries, strict=True)), strict=True)), np.asarray(counts)


def scores(values, counts, method, threshold=np.inf, drift=0.):
    """Emit a boundary at the start of the first observed window that fires."""
    observed = np.zeros(len(values))
    hits = []
    baseline = values[0].copy()
    mass = counts[0]
    cumulative = 0.
    for i in range(1, len(values)):
        if method == "adjacent":
            baseline, mass = values[i-1], counts[i-1]
        significance = np.sqrt(1 / (1/counts[i] + 1/mass))
        distance = np.linalg.norm(values[i]-baseline)*significance
        if method == "cusum":
            cumulative = max(0., cumulative + distance - drift)
        score = cumulative if method == "cusum" else distance
        observed[i] = score
        if score > threshold:
            hits.append(i)
            baseline, mass, cumulative = values[i].copy(), counts[i], 0.
        elif method != "adjacent":
            baseline = (baseline * mass + values[i] * counts[i]) / (mass + counts[i])
            mass += counts[i]
    return observed, hits


def match(hits, starts, tolerance):
    remaining = list(starts)
    delays = []
    for hit in hits:
        eligible = [start for start in remaining if 0 <= hit-start <= tolerance]
        if eligible:
            start = min(eligible, key=lambda value: hit-value)
            remaining.remove(start)
            delays.append(hit-start)
    precision = len(delays)/len(hits) if hits else 0.
    recall = len(delays)/len(starts) if starts else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    return precision, recall, f1, np.mean(delays).item() if delays else None


def calibrate(stationary, development, step, onset, tolerance):
    stable_features, stable_counts = stationary
    dev_features, dev_counts = development
    rules = {}
    ranking = []
    for feature in FEATURES:
        for method in METHODS:
            drift = 0.
            if method == "cusum":
                stable, _ = scores(stable_features[feature], stable_counts, "running")
                drift = float(np.quantile(stable[1:], .85))
            null, _ = scores(stable_features[feature], stable_counts, method, drift=drift)
            threshold = float(np.quantile(null[1:], .99))
            _, hits = scores(dev_features[feature], dev_counts, method, threshold, drift)
            _, _, f1, delay = match([i*step for i in hits], [onset], tolerance)
            rules[feature, method] = (threshold, drift)
            ranking.append((-f1, float("inf") if delay is None else delay,
                            len(hits), feature, method))
    return rules, min(ranking)[-2:]


def detect(features, counts, rules):
    result = {}
    for (feature, method), (threshold, drift) in rules.items():
        t = perf_counter()
        values, hits = scores(features[feature], counts, method, threshold, drift)
        result[feature, method] = (values, hits, perf_counter()-t)
    return result


def adaptive_frames(size, hits, width, observed, minimum, minimum_counts):
    edges = [0, *[i*width for i in hits if 0 < i*width < size], size]
    return [(a, b, b-a >= minimum and int(sum(observed[a:b])) >= minimum_counts)
            for a, b in zip(edges[:-1], edges[1:], strict=True)]


def select_references(frames, values, threshold, width, size, dt, counts, scale):
    intervals = {"R2": (0, min(size, round(1/dt))), "R3": (0, min(size, round(5/dt))),
                 "R7": (0, size)}
    stable = [(a, b) for a, b, eligible in frames if eligible]
    if stable:
        intervals["R4"] = stable[0]
        intervals["R5"] = max(stable, key=lambda x: x[1]-x[0])
        def quality(interval):
            a, b = interval
            noise = values[a//width+1:(b+width-1)//width]
            change = float(np.mean(noise)) if len(noise) else 0.
            return np.log1p(sum(counts[a:b])/scale) - change/max(threshold, 1e-12)
        intervals["R6"] = max(stable, key=quality)
    return intervals
