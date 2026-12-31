"""Pose split construction and scanner-coordinate SE(3) operations."""

import numpy as np
from scipy.spatial.transform import Rotation

FAMILIES = ("translation", "rotation", "combined")


def matrix(v):
    v = np.asarray(v)
    result = np.broadcast_to(np.eye(4), (*v.shape[:-1], 4, 4)).copy()
    result[..., :3, :3] = Rotation.from_rotvec(v[..., 3:].reshape(-1, 3)).as_matrix().reshape(result[..., :3, :3].shape)
    result[..., :3, 3] = v[..., :3]
    return result


def vector(t):
    r = Rotation.from_matrix(t[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(*t.shape[:-2], 3)
    return np.concatenate((t[..., :3, 3], r), axis=-1)


def marker_error(a, b, radius):
    delta = a[..., :3, :] - b[..., :3, :]
    return np.sqrt(np.sum(delta[..., :3] ** 2, axis=(-2, -1)) * radius**2 / 3 +
                   np.sum(delta[..., 3] ** 2, axis=-1))


def split(config):
    rng = np.random.default_rng(config["seed"])
    magnitudes = config["magnitudes_mm"]
    radius = config["roi_marker_radius_mm"]
    records, pairs, local = [], [], []

    def add(t, group):
        key = len(records)
        records.append(t)
        return key

    def anchor():
        return matrix(np.r_[rng.uniform(-6, 6, 3), np.deg2rad(rng.uniform(-5, 5, 3))])

    def perturb(family, magnitude):
        trans, rot = rng.normal(size=(2, 3))
        if family == "combined":
            trans *= 1 / np.sqrt(2)
        t = magnitude * trans / np.linalg.norm(trans) if family != "rotation" else np.zeros(3)
        if family == "combined":
            t /= np.sqrt(2)
        rotation_displacement = np.sqrt(max(0., magnitude**2 - t @ t))
        angle = 2 * np.arcsin(rotation_displacement / (2 * radius * np.sqrt(2 / 3)))
        return matrix(np.r_[t, angle * rot / np.linalg.norm(rot)])

    for group, size in (("train", config["train_pairs"]), ("validation", config["validation_pairs"])):
        for i in range(size):
            ref = anchor()
            family, magnitude = FAMILIES[i % 3], magnitudes[(i // 3) % len(magnitudes)]
            a = add(ref, group)
            b = add(perturb(family, magnitude) @ ref, group)
            pairs.append((group, a, b, family, magnitude))
    for _ in range(config["test_anchors"]):
        ref = anchor()
        a = add(ref, "test")
        for family in FAMILIES:
            for magnitude in magnitudes:
                b = add(perturb(family, magnitude) @ ref, "test")
                pairs.append(("test", a, b, family, magnitude))
    a = add(anchor(), "diagnostic")
    for axis in range(6):
        step = np.eye(6)[axis] * .5
        step[3:] /= radius * np.sqrt(2 / 3)
        local.append((a, add(matrix(-step) @ records[a], "diagnostic"),
                        add(matrix(step) @ records[a], "diagnostic"), axis))
    for direction in (-1, 1):
        ref = anchor()
        a = add(ref, "composition")
        for magnitude in (.5, 1., 2., 5.):
            translation = magnitude / np.sqrt(2)
            theta = 2 * np.arcsin(translation / (2 * radius * np.sqrt(2 / 3)))
            relative = matrix([direction * translation, 0, 0, 0, 0, -direction * theta])
            b = add(relative @ ref, "composition")
            pairs.append(("composition", a, b, "combined", magnitude))
    transforms = np.stack(records)
    sets = {group: sorted({idx for g, a, b, _, _ in pairs if g == group for idx in (a, b)})
            for group in ("train", "validation", "test", "composition")}
    sets["diagnostic"] = sorted({i for a, n, p, _ in local for i in (a, n, p)})
    assert len(np.unique(np.round(transforms, 9), axis=0)) == len(transforms)
    assert sum(map(len, sets.values())) == len(transforms)
    for _, a, b, _, magnitude in pairs:
        np.testing.assert_allclose(marker_error(transforms[b] @ np.linalg.inv(transforms[a]), np.eye(4), radius), magnitude)
    return transforms, pairs, local, sets
