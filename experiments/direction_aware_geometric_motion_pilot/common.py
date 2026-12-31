"""Paths and serialization shared by the pilot stages."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = OUT / "training_cache"
CKPT = OUT / "checkpoints"
PILOT1 = HERE.parent / "contrastive_projection_representation_pilot" / "results"
PILOT2 = HERE.parent / "motion_information_preservation_pilot" / "results"
CFG = json.loads((HERE / "config.json").read_text())


def emit(name, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
