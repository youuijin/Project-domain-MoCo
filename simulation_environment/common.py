"""Phase 1 output paths and metadata serialization."""

import csv
import json

from configuration import PROJECT

PHASE1 = PROJECT / "simulation_environment"
ENV = PHASE1 / "vision600"
CASES = ("shepp_logan", "brainweb")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
