"""Replay causal trackers on a bounded excerpt around an observed change."""

import argparse
import csv
from pathlib import Path

import cupy as cp
import numpy as np

from simulation_environment.common import read_json, write_json
from ..exp01_motion_modeling.run import clock, vector
from ..exp04_accelerated_estimation.gradient import AdjointObjective
from .acquisition import AcquisitionScanner, StoredObservations, make_path, merge
from .estimation import Estimation, validate_relative_convention
from .run import Deadline, Run


def diagnose(run, engine, observations, reference, row):
    """Evaluate GT only after estimation to separate capture and support failures."""
    run.check()
    dt = run.cfg["microframe_s"]
    a, b = [round(float(row[key])/dt) for key in ("start_s","stop_s")]
    obs = engine.make_observation(merge(observations[a:b]))
    objective = AdjointObjective(engine.scanner,reference["image"],engine.center,reference["alpha_base"],obs)
    truth = np.array([float(row[f"gt{i}"]) for i in range(6)])
    gt_value, _ = objective.calculate(truth)
    x = np.array([float(row[f"est{i}"]) for i in range(6)]) if row["finite"]=="True" else None
    fitted_value = objective.calculate(x)[0] if x is not None else np.inf
    return dict(phantom=row["phantom"],trajectory=row["trajectory"],reference=row["reference"],
                method=row["method"],start_s=row["start_s"],stop_s=row["stop_s"],tre_mm=row["tre_mm"],
                gt_midpoint_exact_nll_per_count=gt_value,estimate_exact_nll_per_count=fitted_value,
                exact_nll_delta_per_count=fitted_value-gt_value if np.isfinite([fitted_value,gt_value]).all() else None,
                gt_midpoint_has_count_support=bool(np.isfinite(gt_value)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Native run output directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-seconds", type=float, default=600.)
    args = parser.parse_args()
    cfg = read_json(args.source/"config.json")
    elapsed_native = read_json(args.source/"progress.json")["wall_s"]
    cfg["maximum_wall_seconds"] = min(args.max_seconds, 7140-elapsed_native)
    if cfg["maximum_wall_seconds"] <= 0:
        parser.error("The remaining native pilot time is exhausted")
    output = args.output or args.source.with_name(args.source.name+"_tracking_excerpt")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"config.json", cfg)
    run = Run(output,cfg,False)
    validate_relative_convention()
    run.progress["relative_convention_check"] = "pass"
    run.monitor.start()
    cp.get_default_memory_pool().set_limit(size=int(cfg["projection_pool_limit_gib"]*2**30))
    dt = cfg["microframe_s"]
    with (args.source/"reference_selection.csv").open(encoding="utf-8",newline="") as stream:
        matched = {(r["phantom"],r["trajectory"]): (round(float(r["start_s"])/dt),round(float(r["stop_s"])/dt))
                   for r in csv.DictReader(stream) if r["reference"]=="R6"}
    with (args.source/"motion_estimation.csv").open(encoding="utf-8",newline="") as stream:
        fitted = [r for r in csv.DictReader(stream) if r["workflow"]=="A"]
    with (args.source/"total_runtime.csv").open(encoding="utf-8",newline="") as stream:
        measured = {(r["phantom"],r["trajectory"]): r for r in csv.DictReader(stream)}
    diagnostics = []
    run.record_progress()
    try:
        for case_dir in sorted((args.source/"acquisitions").glob("*")):
            t = clock()
            scanner = AcquisitionScanner(case_dir.name,cfg)
            engine = Estimation(scanner,cfg,run.check,run.remaining)
            scanner_setup = clock()-t
            for folder in sorted(case_dir.glob("*")):
                if not (folder/"diagnostics.npz").is_file():
                    continue
                run.check()
                name = folder.name
                path = make_path(name,cfg["duration_s"],scanner.grid.center)
                with np.load(folder/"diagnostics.npz") as data:
                    hits = np.rint(data["boundaries"]/dt).astype(int)
                if len(hits)==0:
                    run.skip(case_dir.name,name,"tracking excerpt","Detector reported no changes")
                    continue
                print(f"{case_dir.name}/{name}: replaying selected fixed-frame tracking", flush=True)
                obs = StoredObservations(folder)
                truth = scanner.image/scanner.image.sum()
                starts = [a.time_s for a,b in zip(path.keyframes,path.keyframes[1:])
                          if not np.allclose(vector(path(a.time_s)),vector(path(b.time_s)))]
                identity = dict(phantom=case_dir.name,trajectory=name)
                timing = measured[case_dir.name,name]
                common = dict(scanner_setup_s=scanner_setup, calibration_s=0., simulation_s=0.)
                common.update({k: float(timing[k]) for k in ("detection_s","feature_precomputation_s",
                                                             "framing_s","reference_selection_s")})
                run.common_runtime[case_dir.name,name] = common
                references = {"R2": (0,round(1/dt))}
                if (case_dir.name,name) in matched:
                    references["R6"] = matched[case_dir.name,name]
                for label, interval in references.items():
                    ref = engine.reference(obs,interval)
                    normalized = ref["image"]/ref["image"].sum()
                    ref["mismatch"] = float(cp.linalg.norm(normalized-truth)/cp.linalg.norm(truth))
                    if label=="R6":
                        diagnostics.extend(diagnose(run,engine,obs,ref,row) for row in fitted
                                           if row["phantom"]==case_dir.name and row["trajectory"]==name
                                           and row["reference"]==label)
                    if label=="R2" and name=="gradual":
                        run.track(identity,engine,path,obs,ref,interval,1.,hits,starts,
                                  excerpt="causal_full_1s",limit=len(obs))
                    for width_s in cfg["tracking_frames_s"]:
                        width = round(width_s/dt)
                        first = max(0,int(hits[0]//width-2)*width)
                        run.track(identity,engine,path,obs,ref,interval,width_s,hits,starts,
                                  excerpt_start=first,excerpt="first_observed_change",reference_label=label,
                                  offline=label=="R6")
                run.progress["completed"].append(f"{case_dir.name}/{name}")
                run.record()
                print(f"{case_dir.name}/{name}: tracking replay complete", flush=True)
            cp.get_default_memory_pool().free_all_blocks()
        run.progress["status"] = "complete"
    except Deadline as error:
        run.progress.update(status="time_limit",reason=str(error))
    except Exception as error:
        run.progress.update(status="failed",reason=str(error))
        raise
    finally:
        run.stop.set()
        run.monitor.join()
        run.summarize_runtime()
        run.record()
        if diagnostics:
            with (output/"postfit_diagnostics.csv").open("w",encoding="utf-8",newline="") as stream:
                writer = csv.DictWriter(stream, diagnostics[0])
                writer.writeheader()
                writer.writerows(diagnostics)


if __name__=="__main__":
    main()
