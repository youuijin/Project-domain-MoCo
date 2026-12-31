"""Pilot 6 artifacts and shared geometry-free evaluation helpers."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..scalable_direction_aware_motion_pilot.common import P1, OUT as P4, save_arrays
from ..background_robustness_comparison_pilot.common import OUT as P5

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
CHECKPOINTS=OUT/"checkpoints"
CONFIG=json.loads((HERE/"config.json").read_text())
SCENES=("stationary","sudden","gradual","complex")
ARMS=("true","combined")
MODELS=("B0","B3","B4","B4_replay")
RATE=CONFIG["nominal_true_per_second"]


def write(name,rows):
    rows=list(rows)
    with (OUT/name).open("w",newline="",encoding="utf-8") as stream:
        out=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader()
        out.writerows(rows)


def read(name):
    path=OUT/name
    if not path.exists():
        return []
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(name,item):
    (OUT/name).write_text(json.dumps(item,indent=2,allow_nan=False),encoding="utf-8")


def relative(a,b):
    return b@np.linalg.inv(a)


def xyzr(pose):
    return np.concatenate((pose[...,:3,3],Rotation.from_matrix(pose[...,:3,:3]).as_rotvec()),axis=-1)


def pose(t,r):
    ans=np.eye(4)
    ans[:3,3]=t
    ans[:3,:3]=Rotation.from_rotvec(r).as_matrix()
    return ans


def rms(a,b,roi):
    delta=a[...,:3,:]-b[...,:3,:]
    return np.sqrt(np.maximum(0.,np.einsum("...ij,...jk,...ik->...",delta,roi,delta)))


def roi_for(subject):
    loc=P1/"brain_roi_moments.npy" if subject=="04" else P4/"subjects"/f"subject_{subject}_roi.npy"
    return np.load(loc)


def labels(scene,subject="04",fresh=False):
    path=OUT/"truth"/f"{subject}_{scene}.npz" if fresh else P1/f"observed_{scene}.npz"
    with np.load(path) as f:
        return f["midpoint"],f["truth"].reshape(60,10,4,4),roi_for(subject)


def checkpoint(model,seed=184113):
    if model=="B0":
        return P4/"checkpoints"/"inference","expanded_integrated"
    if model in MODELS:
        suffix="B4_replay" if model=="B4_replay" else f"{model}_tuned"
        return P5/"checkpoints"/"inference",f"{suffix}_{seed}"
    return CHECKPOINTS,model
