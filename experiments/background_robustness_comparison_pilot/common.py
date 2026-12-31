"""Paths for Pilot 5. Training rates are separate from the frozen package."""
from pathlib import Path

from ..scalable_direction_aware_motion_pilot.common import OUT as PILOT4

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PACKAGE = OUT / "checkpoints" / "inference"
SEEDS = (184111, 184113, 184117)
RATE = 300000
PRIMARY = (.10, .20)
ARMS = {"true": (0., 0.), "random": (.10, 0.), "scatter": (0., .20), "combined": PRIMARY,
        "unseen": (.15, .25), "high": (.20, .30), "low": (.05, .10)}
