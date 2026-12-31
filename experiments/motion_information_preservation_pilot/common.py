"""Shared conventions and result paths for the information-preservation pilot."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = OUT / "training_cache"
PILOT = HERE.parent / "contrastive_projection_representation_pilot" / "results"
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
SCALE = np.r_[np.ones(3), np.full(3, CFG["marker_radius_mm"] * np.sqrt(2 / 3))]
AXES = ("tx", "ty", "tz", "rx", "ry", "rz")


def write(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def audit_split():
    previous = json.loads((PILOT / "data_split_audit.json").read_text())
    assert set(CFG["development_pose_ids"]).issubset(previous["splits"]["train"])
    assert set(CFG["diagnostic_pose_ids"]).issubset(previous["splits"]["test"])
    return previous


def spectrum(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    for i in range(vectors.shape[1]):
        direction = vectors[:, i]
        if direction[np.argmax(np.abs(direction))] < 0:
            vectors[:, i] *= -1
    return values, vectors


def full_matrix(tag, info, native=None):
    eigenvalues, eigenvectors = spectrum(info)
    diag = np.diag(info)
    row = tag | dict(min_eigen=eigenvalues[0], max_eigen=eigenvalues[-1],
                     condition=eigenvalues[-1]/max(eigenvalues[0], 1e-15))
    row |= {f"eigen_{j+1}": v for j, v in enumerate(eigenvalues)}
    row |= {f"information_{a}_{b}": info[i, j] for i, a in enumerate(AXES) for j, b in enumerate(AXES)}
    row |= {f"eigvec{j+1}_{axis}": eigenvectors[i, j] for i, axis in enumerate(AXES) for j in range(6)}
    if native is not None:
        retention = eigh(info, native, eigvals_only=True)
        row |= {f"generalized_{i+1}": v for i, v in enumerate(retention)}
        row |= {f"retention_{axis}": v for axis, v in zip(AXES, diag/np.diag(native))}
    return row
