"""Workspace paths and serialization."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = OUT / "training_cache"
CKPT = OUT / "checkpoints"
P3 = HERE.parent / "direction_aware_geometric_motion_pilot" / "results"
P2 = HERE.parent / "motion_information_preservation_pilot" / "results"
P1 = HERE.parent / "contrastive_projection_representation_pilot" / "results"
CONFIG = json.loads((HERE / "config.json").read_text())


def write(name, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_arrays(path, **arrays):
    temporary=path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    temporary.replace(path)
