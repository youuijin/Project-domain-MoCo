"""CPU audit of the shared-Poisson-marginal counting contract."""
import numpy as np

from .common import CACHE


def check_marginals(layout):
    with np.load(CACHE/f"marginals_{layout}.npz") as maps, np.load(CACHE/"joint_brainweb04_120.npz") as d:
        sampled=np.random.default_rng(123891).poisson(d[layout])
        for which in ("base","selected"):
            pooled=np.bincount(maps[which],weights=sampled,minlength=13824)
            assert len(pooled)==13824 and pooled.sum()==sampled.sum()
