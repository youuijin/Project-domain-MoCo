"""Time Vision sparse COD/covariance and the existing OSEM + NCC baseline."""

import csv
from time import perf_counter

import cupy as cp
import numpy as np

from simulation_environment.common import read_json
from ..exp04_accelerated_estimation.features import GeometryMoments
from ..exp10_acquisition_motion_estimation.acquisition import AcquisitionScanner, StoredObservations, merge
from ..exp10_acquisition_motion_estimation.estimation import Estimation
from .prepare import NATIVE, RESULTS, temporal


def main():
    cfg = read_json(NATIVE.parents[1] / "config.json")
    cp.get_default_memory_pool().set_limit(size=9*2**30)
    scanner = AcquisitionScanner("brainweb", cfg)
    engine = Estimation(scanner, cfg, lambda: None, lambda: None)
    source = StoredObservations(NATIVE / "complex")
    stats_start = perf_counter()
    stats = GeometryMoments(scanner)
    cp.cuda.Stream.null.synchronize()
    stats_setup_ms = (perf_counter()-stats_start)*1000
    rows = []

    def native_moments(obs):
        return stats.for_sample(obs[0], cp.asarray(obs[1]), groups=(), order=2)["covariance"]

    start = perf_counter()
    ref_obs = merge(source[:10])
    fref = native_moments(ref_obs)
    cp.cuda.Stream.null.synchronize()
    ref_stat = (perf_counter()-start)*1000
    start = perf_counter()
    ref_volume, _ = engine.reconstruct(ref_obs)
    cp.cuda.Stream.null.synchronize()
    reference_ms = (perf_counter()-start)*1000
    ref = dict(image=ref_volume)
    engine.registration(ref, ref_obs, ref_volume)
    setup = ref["registration_setup_s"]*1000
    for i, first in enumerate((20, 210, 470)):
        for size in (5, 10, 50):
            start = perf_counter()
            obs = merge(source[first:first+size])
            stat = native_moments(obs)
            float(np.linalg.norm(stat-fref))
            cp.cuda.Stream.null.synchronize()
            elapsed = (perf_counter()-start)*1000
            used, total = cp.cuda.runtime.memGetInfo()
            rows.append(dict(model="native_COD_cov", exposure_s=size/10, repeat=i, occupied_lors=len(obs[0]),
                complete_ms=elapsed, reference_encode_ms=ref_stat, scanner_setup_ms=stats_setup_ms,
                patient_specific_setup_ms=0, parameters=0, latent_bytes=72, device_used_mib=(total-used)/2**20))
            start = perf_counter()
            fresh = merge(source[first:first+size])
            moving, recon_s = engine.reconstruct(fresh)
            estimate, reg_s, _ = engine.registration(ref, fresh, moving)
            cp.cuda.Stream.null.synchronize()
            elapsed = (perf_counter()-start)*1000
            used, total = cp.cuda.runtime.memGetInfo()
            rows.append(dict(model="OSEM_NCC", exposure_s=size/10, repeat=i, occupied_lors=len(fresh[0]),
                complete_ms=elapsed, reference_encode_ms=reference_ms, patient_specific_setup_ms=setup,
                osem_ms=recon_s*1000, ncc_ms=reg_s*1000, registration_success=estimate is not None,
                device_used_mib=(total-used)/2**20))
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (RESULTS / "conventional_runtime.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with np.load(RESULTS / "checkpoints/scanner_geometry.npz") as lookup:
        temporal(lookup)


if __name__ == "__main__":
    main()
