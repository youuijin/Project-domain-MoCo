"""Shared paths and portable artifact helpers for V-01."""
import csv
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import numpy as np

from configuration import PROJECT
from ..prototype_failure_analysis_pilot.common import OUT as PILOT6, P4 as PILOT4, P5 as PILOT5, P1 as PILOT1

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CACHE=OUT/"training_data"
CKPT=OUT/"checkpoints"
CONFIG=json.loads((HERE/"config.json").read_text())


def write(name,rows):
    rows=list(rows)
    path=OUT/name
    partial=path.with_suffix(".partial")
    with partial.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def read(name):
    with (OUT/name).open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def arrays(path,compressed=False,**kw):
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f:
        (np.savez_compressed if compressed else np.savez)(f,**kw)
    tmp.replace(path)


class InputAudit:
    """Restrict repository data reads during observed-only inference."""
    def __init__(self, paths):
        self.paths={p.resolve() for p in paths}
        self.reads=set()
        self.active=False
        cache=os.environ.get("CUPY_CACHE_DIR")
        self.cache=Path(cache).resolve() if cache else None
        sys.addaudithook(self.check)

    def check(self,event,args):
        if not self.active or event!="open" or not isinstance(args[0],str):
            return
        path=Path(args[0]).resolve()
        if PROJECT not in path.parents:
            return
        if path in self.paths or path.parent==PROJECT/"configs":
            self.reads.add(str(path.relative_to(PROJECT)))
            return
        if self.cache in path.parents and (args[2]&os.O_CREAT or path.suffix.lower() in
            (".cubin",".cu",".ptx",".h",".cuh",".log",".obj",".fatbin")):
            return
        if path.suffix in (".py",".pyc") and not args[2]&os.O_CREAT:
            return
        raise RuntimeError(f"Unexpected repository file during observed inference: {path}")

    @contextmanager
    def inference(self):
        self.active=True
        try:
            yield
        finally:
            self.active=False
