"""Bounded acquisition-driven pilot. Run from the repository root."""

import argparse
import csv
import subprocess
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import cupy as cp
import numpy as np

from simulation_environment.common import read_json, write_json
from ..exp01_motion_modeling.run import clock, rigid, support_points, vector
from .acquisition import AcquisitionScanner, draw, make_path, merge, save_observations, simulate
from .detection import adaptive_frames, calibrate, detect, match, select_references, summarize, windows
from .estimation import Estimation, evaluate, frame_indices, parameters, point_rms, validate_relative_convention, variation

HERE = Path(__file__).resolve().parent
CASES = ("brainweb", "shepp_logan")
TRAJECTORIES = ("stationary", "sudden", "gradual", "complex")
OUTPUTS = ("acquisition_validation", "detection_results", "adaptive_frames", "reference_selection",
           "motion_estimation", "temporal_tracking", "total_runtime")


class Deadline(TimeoutError):
    pass


class Run:
    def __init__(self, output, config, smoke):
        self.output, self.cfg, self.smoke = output, config, smoke
        self.started = perf_counter()
        self.rows = {name: [] for name in OUTPUTS}
        self.common_runtime = {}
        self.progress = dict(status="running", smoke=smoke, completed=[], skipped=[])
        self.stop = Event()
        self.peak = 0
        self.monitor = Thread(target=self.sample_memory, daemon=True)

    def sample_memory(self):
        while not self.stop.is_set():
            try:
                stdout = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL, timeout=2)
                self.peak = max(self.peak, int(stdout.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.stop.wait(.5)

    def remaining(self):
        return max(0., self.cfg["maximum_wall_seconds"]-(perf_counter()-self.started))

    def check(self):
        if self.remaining() <= 0:
            raise Deadline("Pilot wall-clock budget reached")

    def skip(self, case, trajectory, stage, reason):
        self.progress["skipped"].append(dict(phantom=case, trajectory=trajectory, stage=stage, reason=reason))

    def record(self):
        for name, rows in self.rows.items():
            fields = list(dict.fromkeys(("phantom", "trajectory", *(key for row in rows for key in row))))
            target = self.output/f"{name}.csv"
            staging = target.with_suffix(".tmp")
            with staging.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                writer.writerows(rows)
            staging.replace(target)
        self.record_progress()

    def record_progress(self):
        write_json(self.output/"progress.json", self.progress | {
            "wall_s": perf_counter()-self.started, "sampled_peak_device_mib": self.peak or None})

    def case(self, case, trajectories):
        print(f"{case}: setting up GPU geometry and sensitivity", flush=True)
        starts = clock()
        scanner = AcquisitionScanner(case, self.cfg, self.smoke)
        setup_s = clock()-starts
        points = support_points(cp.asnumpy(scanner.image), scanner.grid)
        dev_duration = 6. if self.smoke else 20.
        dt, rate = self.cfg["microframe_s"], self.cfg["count_rate_s"]
        width = round(self.cfg["detection_window_s"]/dt)
        stationary = make_path("stationary", dev_duration, scanner.grid.center)
        dev = make_path("development", dev_duration, scanner.grid.center)
        seed = self.cfg["seed"] + CASES.index(case)*100
        start = clock()
        controls = []
        for j, path in enumerate((stationary, dev)):
            obs, _, _ = simulate(scanner, path, dev_duration, dt, rate, seed+j, self.check)
            controls.append(summarize(scanner, obs, width))
            print(f"{case}: calibration acquisition {j+1}/2 complete", flush=True)
        rules, chosen = calibrate(*controls, width*dt, dev_duration*.35, self.cfg["sudden_match_tolerance_s"])
        self.progress.setdefault("calibration", {})[case] = {
            "chosen": list(chosen), "stationary_seed": seed, "development_seed": seed+1,
            "rules": {"/".join(key): list(rule) for key, rule in rules.items()}}
        np.testing.assert_allclose(scanner.mass(scanner.image), scanner.base)
        oracle, _ = draw(scanner, scanner.image, self.cfg["oracle_counts"],
                         [np.random.default_rng(seed+2)], self.check)
        calibration_s = clock()-start
        estimator = Estimation(scanner, self.cfg, self.check, self.remaining)
        oracle_ref = estimator.reference([], None, oracle[0])
        label = "synthetic" if self.smoke else case
        for name in trajectories:
            self.check()
            trajectory_seed = seed+10+TRAJECTORIES.index(name)
            self.trajectory(label, name, scanner, points, estimator, oracle_ref, rules, chosen, trajectory_seed,
                            setup_s, calibration_s)
            cp.get_default_memory_pool().free_all_blocks()
            self.progress["completed"].append(f"{label}/{name}")
            self.record()
            print(f"{label}/{name}: complete", flush=True)

    def trajectory(self, case, name, scanner, points, estimator, oracle_ref, rules, chosen, seed, setup_s, calibration_s):
        cfg = self.cfg
        dt, rate, duration = (cfg[key] for key in ("microframe_s", "count_rate_s", "duration_s"))
        path = make_path(name, duration, scanner.grid.center)
        identity = dict(phantom=case, trajectory=name)
        print(f"{case}/{name}: simulating shared {duration:g} s acquisition", flush=True)
        def progress(done, total, elapsed):
            self.progress["active"] = identity | dict(stage="acquisition",microframes_complete=done,
                                                     microframes_total=total,acquisition_wall_s=elapsed)
            self.record_progress()

        progress(0,round(duration/dt),0.)
        obs, expected, simulation_s = simulate(scanner, path, duration, dt, rate, seed, self.check, progress)
        observed = [int(count.sum(dtype=np.int64)) for _, count in obs]
        folder = self.output/"acquisitions"/case/name
        folder.mkdir(parents=True, exist_ok=True)
        save_observations(folder, obs)
        width = round(cfg["detection_window_s"]/dt)
        t = clock()
        features, detection_counts = summarize(scanner, obs, width)
        feature_s = clock()-t
        t = clock()
        detection = detect(features, detection_counts, rules)
        detection_s = clock()-t
        values, hits, _ = detection[chosen]
        t = clock()
        frames = adaptive_frames(len(obs), hits, width, observed, round(cfg["minimum_frame_s"]/dt),
                                 cfg["minimum_frame_counts"])
        framing_s = clock()-t
        t = clock()
        refs = select_references(frames, values, rules[chosen][0], width, len(obs), dt, observed,
                                 cfg["reference_count_scale"])
        selection_s = clock()-t
        np.savez_compressed(folder/"diagnostics.npz", time=np.arange(len(obs))*dt+dt/2,
                            truth=np.stack([vector(path((i+.5)*dt)) for i in range(len(obs))]),
                            boundaries=np.asarray(hits)*width*dt, detection_time=np.arange(len(values))*width*dt,
                            **features, detection_score=values)
        for frame_s, frame_set in [(s, windows(len(obs), round(s/dt))) for s in cfg["fixed_frames_s"]]+[
                ("adaptive", [(a,b) for a,b,_ in frames]), (dt, windows(len(obs), 1))]:
            actual_counts = sum(sum(observed[a:b]) for a,b in frame_set)
            if any(b != c for (_, b), (c, _) in zip(frame_set, frame_set[1:])) or actual_counts != sum(observed):
                raise AssertionError("Framing changed the shared acquisition.")
            for i, (a, b) in enumerate(frame_set):
                self.rows["acquisition_validation"].append(identity | dict(
                    framing_s=frame_s, frame=i, start_s=a*dt, stop_s=b*dt, observed=sum(observed[a:b]),
                    expected=sum(expected[a:b]), seed=seed, conserved=True,
                    acquisition_seconds=simulation_s, native_lor_bins=scanner.nvalid))
        starts = [a.time_s for a,b in zip(path.keyframes, path.keyframes[1:])
                  if not np.allclose(vector(path(a.time_s)), vector(path(b.time_s)))]
        for (feature, method), (score, boundaries, elapsed) in detection.items():
            times = [i*width*dt for i in boundaries]
            # A score is only available when its observation window closes.
            available = [min(duration, time+width*dt) for time in times]
            precision, recall, f1, delay = match(available, starts, cfg["sudden_match_tolerance_s"]) if name=="sudden" else (
                None, None, None, None)
            first = min(available) if available else duration
            accumulated = sum(point_rms(points, path(min(i*dt, duration)).matrix()-path((i-1)*dt).matrix())
                              for i in range(1, round(first/dt)+1)) if name=="gradual" else None
            self.rows["detection_results"].append(identity | dict(
                feature=feature, method=method, needs_reconstruction=False, selected=(feature,method)==chosen,
                threshold=rules[feature,method][0], count_windows=len(score), detections=len(times), boundary_s=times,
                precision=precision, recall=recall, f1=f1, mean_delay_s=delay,
                false_positives_per_min=len(times)*60/duration if name=="stationary" else None,
                gradual_accumulated_displacement_mm=accumulated, feature_s=feature_s, detection_s=elapsed))
        for i, (a,b,eligible) in enumerate(frames):
            self.rows["adaptive_frames"].append(identity | dict(frame=i, start_s=a*dt, stop_s=b*dt,
                duration_s=(b-a)*dt, counts=sum(observed[a:b]), eligible=eligible,
                within_frame_gt_max_rms_mm=variation(path,(a,b),points,dt)))
        self.record()
        print(f"{case}/{name}: acquisition and detection complete, {len(frames)} adaptive frames", flush=True)
        common = dict(scanner_setup_s=setup_s, calibration_s=calibration_s, simulation_s=simulation_s,
                      detection_s=detection_s, feature_precomputation_s=feature_s, framing_s=framing_s,
                      reference_selection_s=selection_s)
        self.common_runtime[case,name] = common
        self.progress["active"] = identity | dict(stage="reference and motion estimation")
        self.record_progress()
        self.estimate(identity, estimator, path, obs, frames, refs, oracle_ref, starts, hits, width, folder)
        self.progress.pop("active")

    def estimate(self, identity, engine, path, obs, frames, refs, oracle_ref, starts, hits, width, folder):
        cfg = self.cfg
        dt = cfg["microframe_s"]
        eligible = [(a,b) for a,b,ok in frames if ok]
        moving = frame_indices(eligible, cfg["maximum_adaptive_estimation_frames"])
        images, built = {}, {}
        ref_cache = {}
        for label in ("R0","R1","R2","R3","R4","R5","R6","R7"):
            if label not in ("R0","R1") and label not in refs:
                self.skip(identity["phantom"], identity["trajectory"], label, "No eligible stable interval")
                continue
            self.check()
            interval = refs.get(label)
            if label == "R1":
                ref = oracle_ref
            elif interval in ref_cache:
                ref = ref_cache[interval]
            else:
                ref = engine.reference(obs, interval)
                ref_cache[interval] = ref
            built[label] = ref
            image = ref["image"]
            truth = engine.scanner.image
            normalized = image / cp.maximum(image.sum(), 1e-20)
            expected = truth / truth.sum()
            error = float(cp.linalg.norm(normalized-expected)/cp.linalg.norm(expected))
            high = truth >= .5*truth.max()
            vals = image[high]
            noise = float(vals.std()/cp.maximum(vals.mean(),1e-20))
            row = identity | dict(reference=label, start_s=None if interval is None else interval[0]*dt,
                stop_s=None if interval is None else interval[1]*dt, counts=ref["count"],
                construction_s=ref["seconds"], normalized_image_mismatch_l2=error, high_activity_cv=noise,
                within_reference_gt_max_rms_mm=None if interval is None else variation(path,interval,engine.points,dt),
                gpu_pool_live_mib=cp.get_default_memory_pool().used_bytes()/2**20)
            self.rows["reference_selection"].append(row)
            ref["mismatch"] = error
            images[label] = cp.asnumpy(image[:, :, image.shape[2]//2])
        np.savez_compressed(folder/"reference_images.npz", **images)
        moving_cache = {}
        primary = "R6" if "R6" in built else "R2"
        # Include a short fixed-frame pair for reference feasibility when adaptation gives one long frame.
        width_fixed = round(1/dt)
        paired = frame_indices(windows(len(obs), width_fixed), cfg["maximum_adaptive_estimation_frames"])
        for label, ref in built.items():
            methods = ("exact_sparse","osem_registration")
            for frame in paired:
                self.estimate_pair(identity, engine, path, obs, frame, label, refs.get(label), ref, methods,
                                   moving_cache, starts, "reference_feasibility")
            if label==primary:
                for frame in moving:
                    self.estimate_pair(identity, engine, path, obs, frame, label, refs.get(label), ref, methods,
                                       moving_cache, starts, "A")
        successful = [r for r in self.rows["motion_estimation"] if r["phantom"]==identity["phantom"]
                      and r["trajectory"]==identity["trajectory"] and r["reference"]==primary and r["workflow"]=="A"
                      and r["method"]=="exact_sparse" and r.get("success_1mm")]
        if successful:
            ref = built[primary]
            fisher, fisher_setup = engine.fisher_setup(ref)
            self.estimate_pair_group(identity, engine, path, obs, moving, primary, refs.get(primary), ref,
                                     starts, "local_fisher", fisher, fisher_setup)
            self.interpolate(identity, engine, path, obs, moving, primary, refs.get(primary), ref,
                             starts)
        else:
            self.skip(identity["phantom"], identity["trajectory"], "Fisher and Exp. 9",
                      "Acquisition-derived reference did not reach 1 mm in the bounded exact sparse check")
        for width_s in cfg["tracking_frames_s"]:
            self.track(identity, engine, path, obs, built["R2"], refs["R2"], width_s,
                       [i*width for i in hits], starts)

    def estimate_pair(self, identity, engine, path, observations, frame, label, interval, ref, methods,
                      moving_cache, starts, workflow):
        started = clock()
        observation = merge(observations[frame[0]:frame[1]])
        obs = engine.make_observation(observation)
        preparation = clock()-started
        shared = self.overlap_count(frame, interval, observations)
        for method in methods:
            self.check()
            moving_s = 0.
            ref_prep = ref.get("registration_setup_s", 0.)
            if method == "exact_sparse":
                x, seconds, status = engine.exact(ref, obs, np.zeros(6))
            else:
                if frame not in moving_cache:
                    moving_cache[frame] = engine.reconstruct(observation)
                moving, moving_s = moving_cache[frame]
                x, seconds, status = engine.registration(ref, observation, moving=moving)
                if not ref_prep:
                    seconds -= ref["registration_setup_s"]
            self.add_estimate("motion_estimation", identity, engine,path,frame,label,interval,ref,
                              method,workflow,x,seconds+moving_s,status,obs["target"],starts,
                              preparation_s=preparation, moving_reconstruction_s=moving_s, shared_observed_counts=shared,
                              registration_setup_s=ref.get("registration_setup_s",0.) if method=="osem_registration" else 0.)

    def estimate_pair_group(self, identity, engine, path, observations, frames, label, interval, ref,
                            starts, method, setup, setup_s):
        for frame in frames:
            self.check()
            t = clock()
            obs = engine.make_observation(merge(observations[frame[0]:frame[1]]))
            prep = clock()-t
            if method == "local_fisher":
                x, seconds, status = engine.local_fisher(ref, obs, np.zeros(6), setup)
            else:
                from ..exp09_projection_transformation.fast_lookup import TiledFusedLikelihood
                from ..exp09_projection_transformation.likelihood import interp_optimize

                case, table, mass = setup
                t = clock()
                objective = TiledFusedLikelihood(case, ref, table, mass, obs)
                x, ok = interp_optimize(objective, np.zeros(6), method.endswith("few_step"))
                x, seconds, status = x if ok else None, clock()-t, "interpolation"
            self.add_estimate("motion_estimation", identity, engine,path,frame,label,interval,ref,
                              method,"A",x,seconds,status,obs["target"],starts,preparation_s=prep,
                              feature_setup_s=setup_s if method=="local_fisher" else 0.,
                              table_setup_s=setup_s if method!="local_fisher" else 0.,
                              shared_observed_counts=self.overlap_count(frame, interval, observations))

    def interpolate(self, identity, engine, path, observations, frames, label, interval, ref, starts):
        cp.get_default_memory_pool().free_all_blocks()
        free, _ = cp.cuda.runtime.memGetInfo()
        if self.smoke or free/2**30 < self.cfg["interpolation_minimum_free_gib"]:
            self.skip(identity["phantom"], identity["trajectory"], "Exp. 9 table", "Native table memory gate")
            return
        from types import SimpleNamespace
        from ..exp09_projection_transformation.fused_pilot import WideMass
        from ..exp09_projection_transformation.likelihood import MassModel, reference_table

        t = clock()
        case = SimpleNamespace(scanner=engine.scanner, center=engine.center, case=identity["phantom"])
        try:
            table = reference_table(case, ref, True)
            self.check()
            mass = WideMass(MassModel(case,ref,table,np.random.default_rng(self.cfg["seed"])),case,ref,record=False)
        except (cp.cuda.memory.OutOfMemoryError, RuntimeError) as error:
            self.skip(identity["phantom"], identity["trajectory"], "Exp. 9 table", str(error))
            return
        setup_s = clock()-t
        if not mass.passed:
            self.skip(identity["phantom"], identity["trajectory"], "Exp. 9 table", "Exp. 9 reference mass gate failed")
            return
        matching = next(row for row in self.rows["reference_selection"] if row["phantom"]==identity["phantom"]
                        and row["trajectory"]==identity["trajectory"] and row["reference"]==label)
        matching.update(table_setup_s=setup_s, table_bytes=table.data.nbytes+table.outer.data.nbytes)
        for method in ("tiled_fused_interpolated", "tiled_fused_few_step"):
            self.estimate_pair_group(identity, engine, path, observations, frames, label, interval, ref,
                                     starts, method, (case,table,mass), setup_s)

    def track(self, identity, engine, path, observations, ref, interval, width_s, hits, starts,
              *, excerpt_start=None, excerpt="prefix", reference_label="R2", offline=False, limit=None):
        dt = self.cfg["microframe_s"]
        width = round(width_s/dt)
        frames = [(a,b) for a,b in windows(len(observations),width)
                  if (offline or a>=interval[1]) and b-a==width]
        if excerpt_start is not None:
            frames = [(a,b) for a,b in frames if a>=excerpt_start]
        frames = frames[:self.cfg["maximum_tracking_frames_per_duration"] if limit is None else limit]
        if not frames:
            return
        history = {name: [] for name in ("B1","B2","B3","B4")}
        previous, accumulated = interval, np.eye(4)
        chain_valid = True
        for i, frame in enumerate(frames):
            self.check()
            t = clock()
            obs = engine.make_observation(merge(observations[frame[0]:frame[1]]))
            prep_s = clock()-t
            for mode, poses in history.items():
                initial = np.zeros(6)
                # The change decision cannot influence frames ending before that window was available.
                stride = round(self.cfg["detection_window_s"]/dt)
                reset = mode=="B4" and any(frame[0] < hit+stride <= frame[1] for hit in hits)
                if mode!="B1" and poses and poses[-1] is not None and not reset:
                    initial = poses[-1]
                    if mode=="B3" and len(poses)>=2 and poses[-2] is not None:
                        last, prior = [rigid(p,engine.center).matrix() for p in poses[-1:-3:-1]]
                        initial = parameters(last@np.linalg.inv(prior)@last, engine.center)
                x, elapsed, status = engine.exact(ref,obs,initial)
                poses.append(x)
                self.add_estimate("temporal_tracking",identity,engine,path,frame,reference_label,interval,ref,
                                  mode,"B",x,elapsed,status,obs["target"],starts,
                                  nominal_width_s=width_s,reset=reset,preparation_s=prep_s,excerpt=excerpt,
                                  causal_reference=not offline,
                                  shared_observed_counts=self.overlap_count(frame,interval,observations))
            if i < 3:
                prior = ref if i==0 else engine.reference(observations,previous)
                relative, elapsed, status = engine.exact(prior,obs,np.zeros(6))
                chain_valid &= relative is not None
                if chain_valid:
                    accumulated = rigid(relative,engine.center).matrix()@accumulated
                x = parameters(accumulated,engine.center) if chain_valid else None
                self.add_estimate("temporal_tracking",identity,engine,path,frame,reference_label,interval,ref,
                                  "B5","B",x,elapsed,status,obs["target"],starts,nominal_width_s=width_s,
                                  preparation_s=prep_s,adjacent_reference_setup_s=0. if i==0 else prior["seconds"],
                                  excerpt=excerpt,causal_reference=not offline,
                                  shared_observed_counts=self.overlap_count(frame,interval,observations))
                previous=frame
        if len(frames)>3:
            self.skip(identity["phantom"],identity["trajectory"],f"B5/{width_s}s",
                      "Feasibility restricted to three consecutive frames including each reference build")

    def add_estimate(self, output, identity, engine, path, frame, label, interval, ref, method, workflow, x,
                     seconds, status, count, starts, **more):
        dt = self.cfg["microframe_s"]
        transform = None if x is None else rigid(x,engine.center).matrix()
        metrics = evaluate(path,frame,interval,transform,engine.points,dt)
        shared = 0 if interval is None else max(0,min(frame[1],interval[1])-max(frame[0],interval[0]))*dt
        self.rows[output].append(identity | dict(
            workflow=workflow, reference=label, method=method,start_s=frame[0]*dt,stop_s=frame[1]*dt,
            counts=count, shared_count_interval_s=shared, reference_setup_s=ref["seconds"],
            reference_mismatch=ref["mismatch"], estimation_s=seconds, status=status,
            since_latest_motion_start_s=min((frame[1]*dt-onset for onset in starts if onset<=frame[1]*dt),default=None))
            | metrics | ({f"est{i}":value for i,value in enumerate(x)} if x is not None else {}) | more)

    @staticmethod
    def overlap_count(frame, interval, observations):
        if interval is None:
            return 0
        a, b = max(frame[0],interval[0]), min(frame[1],interval[1])
        return sum(int(count.sum(dtype=np.int64)) for _, count in observations[a:b])

    def summarize_runtime(self):
        for key, rows in self.common_runtime.items():
            case, trajectory = key
            for table in ("motion_estimation","temporal_tracking"):
                groups = {}
                for r in self.rows[table]:
                    if (r["phantom"],r["trajectory"])==key:
                        groups.setdefault((r["workflow"],r["reference"],r["method"],r.get("nominal_width_s"),
                                           r.get("excerpt")),[]).append(r)
                for (workflow,ref,method,width,excerpt), batch in groups.items():
                    latency = np.asarray([r["estimation_s"]+max(0,r.get("preparation_s",0.))+
                                          r.get("adjacent_reference_setup_s",0.) for r in batch])
                    table_setup = max(r.get("table_setup_s",0.) for r in batch)
                    feature_setup = max(r.get("feature_setup_s",0.) for r in batch)
                    ref_setup = batch[0]["reference_setup_s"]
                    reg_setup = max(r.get("registration_setup_s",0.) for r in batch)
                    detection_total = (rows["detection_s"]+rows["framing_s"]+rows["feature_precomputation_s"]
                                       +rows["reference_selection_s"] if workflow=="A" or method=="B4"
                                       or any(r.get("causal_reference") is False for r in batch) else 0.)
                    valid = [r["tre_mm"] for r in batch if r["finite"]]
                    recovery = [r["since_latest_motion_start_s"] for r in batch if r["success_1mm"]
                                and r["since_latest_motion_start_s"] is not None]
                    self.rows["total_runtime"].append(dict(
                        phantom=case,trajectory=trajectory,workflow=workflow,reference=ref,method=method,
                        nominal_width_s=width,excerpt=excerpt,frames=len(batch),reference_reconstruction_s=ref_setup,
                        registration_setup_s=reg_setup, feature_setup_s=feature_setup,table_setup_s=table_setup,
                        median_frame_s=float(np.median(latency)),p95_frame_s=float(np.quantile(latency,.95)),
                        actual_subset_total_s=float(sum(latency)+ref_setup+reg_setup+feature_setup+table_setup+detection_total),
                        median_tre_mm=float(np.median(valid)) if valid else None,
                        p95_tre_mm=float(np.quantile(valid,.95)) if valid else None,
                        recovery_s=min(recovery) if recovery and trajectory=="sudden" else None,
                        drift_last_minus_first_tre_mm=valid[-1]-valid[0] if len(valid)>1 else None,
                        failure_rate=1-len(valid)/len(batch),
                        success_rate=sum(r["success_1mm"] for r in batch)/len(batch),
                        sampled_peak_device_mib=self.peak or None, **rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES,"both"), default="brainweb")
    parser.add_argument("--trajectory", choices=TRAJECTORIES, action="append")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Synthetic activity and reduced scanner for functional validation")
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    cfg = read_json(HERE/"config.json")
    cfg["maximum_wall_seconds"] = min(cfg["maximum_wall_seconds"],args.max_seconds)
    if cfg["maximum_wall_seconds"] <= 0:
        parser.error("--max-seconds must be positive")
    if args.smoke:
        if args.case=="both":
            parser.error("The smoke mode uses one synthetic phantom")
        cfg.update(duration_s=6.,count_rate_s=30000,oracle_counts=90000,minimum_frame_counts=6000,
                   reference_count_scale=150000,osem_iterations=2,exact_evaluations=12,
                   maximum_adaptive_estimation_frames=2,maximum_tracking_frames_per_duration=2)
    output = args.output or (HERE/"results"/("smoke" if args.smoke else "native"))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"config.json", cfg)
    run = Run(output,cfg,args.smoke)
    validate_relative_convention()
    run.progress["relative_convention_check"] = "pass"
    run.monitor.start()
    cp.get_default_memory_pool().set_limit(size=int(cfg["projection_pool_limit_gib"]*2**30))
    try:
        for case in (CASES if args.case=="both" else (args.case,)):
            try:
                run.case(case,args.trajectory or TRAJECTORIES)
            except FileNotFoundError as error:
                run.skip(case,"all","native acquisition",str(error))
        run.progress["status"] = "complete" if run.progress["completed"] else "blocked"
    except Deadline as error:
        run.progress["status"] = "time_limit"
        run.progress["reason"] = str(error)
    except Exception as error:
        run.progress["status"] = "failed"
        run.progress["reason"] = str(error)
        raise
    finally:
        run.stop.set()
        run.monitor.join()
        run.summarize_runtime()
        run.record()
    if run.progress["status"] == "blocked":
        raise SystemExit(run.progress["skipped"][0]["reason"])


if __name__ == "__main__":
    main()
