"""Paired Complex detection check with a stationary synthetic scatter template."""

import argparse
from pathlib import Path

import numpy as np

from motion import motion_intervals
from simulation_environment.common import read_json, write_csv, write_json
from .acquisition import AcquisitionScanner, StoredObservations, make_path, merge
from .detection import FEATURES, scores, summarize
from .figures import plt, save

HERE = Path(__file__).resolve().parent
SEED = 103079
SCATTER_FRACTION = .20
RANDOM_FRACTION = .10
SCATTER_SIGMA = 18
ARMS = {"true_only": (), "random": ("random",), "scatter": ("scatter",),
        "random_scatter": ("random", "scatter")}


class PromptWindows:
    """Materialize one analysis window at a time from a shared true acquisition."""

    def __init__(self, observation, scanner, first, width, means, template, seed, components):
        self.observation, self.scanner = observation, scanner
        self.first, self.width, self.means, self.template = first, width, means, template
        self.seed, self.components = seed, components
        self.totals = dict.fromkeys(("true", "random", "scatter"), 0)
        self.offsets = np.arange(-4*SCATTER_SIGMA, 4*SCATTER_SIGMA+1)
        self.probability = np.exp(-.5*(self.offsets/SCATTER_SIGMA)**2)
        self.probability /= self.probability.sum()

    def __len__(self):
        return (len(self.observation)-self.first)//self.width

    def __getitem__(self, item):
        return [self.window(i) for i in range(*item.indices(len(self)))]

    def window(self, i):
        first = self.first + i*self.width
        trues = merge(self.observation[first:first+self.width])
        self.totals["true"] += int(trues[1].sum())
        pieces = [trues]
        for component_no, key in enumerate(("random", "scatter")):
            if key not in self.components:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, i, component_no]))
            count = rng.poisson(self.means[key])
            indices = self.randoms(rng, count) if key=="random" else self.scatter(rng, count)
            pieces.append((indices.astype(np.int32), np.ones(count, dtype=np.int32)))
            self.totals[key] += count
        return merge(pieces)

    def randoms(self, rng, count):
        s = self.scanner
        lines, planes = np.divmod(rng.integers(s.nvalid, size=count), s.np)
        return (s.v[lines]*s.nr+s.r[lines])*s.np+planes

    def scatter(self, rng, count):
        s = self.scanner
        events, cumulative = self.template
        result = np.empty(count, dtype=np.int32)
        filled = 0
        while filled < count:
            source = events[np.searchsorted(cumulative, rng.integers(cumulative[-1], size=count-filled),
                                            side="right")]
            view, within_view = np.divmod(source, s.nr*s.np)
            radial, plane = np.divmod(within_view, s.np)
            radial += rng.choice(self.offsets, size=len(source), p=self.probability)
            bounded = (radial>=0)&(radial<s.nr)
            valid = bounded & s.d.valid[view, radial.clip(0, s.nr-1)]
            take = ((view[valid]*s.nr+radial[valid])*s.np+plane[valid]).astype(np.int32)
            result[filled:filled+len(take)] = take
            filled += len(take)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE/"results"/"native")
    parser.add_argument("--output", type=Path, default=HERE/"results"/"background_pilot")
    args = parser.parse_args()
    cfg = read_json(args.source/"config.json")
    time = cfg["detection_window_s"]
    dt = cfg["microframe_s"]
    width = round(time/dt)
    template_frames = round(20/dt)
    stored = args.source/"acquisitions"/"brainweb"
    stationary = StoredObservations(stored/"stationary")
    complex_motion = StoredObservations(stored/"complex")
    stop = stationary.offsets[template_frames]
    template = stationary.indices[:stop], np.cumsum(stationary.counts[:stop], dtype=np.int64)
    prompt = cfg["count_rate_s"]*time/(1-SCATTER_FRACTION-RANDOM_FRACTION)
    means = dict(scatter=prompt*SCATTER_FRACTION, random=prompt*RANDOM_FRACTION)
    scanner = AcquisitionScanner("brainweb", cfg)
    path = make_path("complex", cfg["duration_s"], scanner.grid.center)
    intervals = [(float(a), float(b)) for a,b,state in motion_intervals(path) if state!="stationary"]
    rotation_only = [i for i,(a,b) in enumerate(intervals)
                     if np.allclose(path(a).translation_mm,path(b).translation_mm)]
    rules = read_json(args.source/"progress.json")["calibration"]["brainweb"]["rules"]
    rows, count_rows = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for arm, components in ARMS.items():
        by_trajectory = {}
        for j,(name,data,first) in enumerate((("complex",complex_motion,0),
                                              ("stationary",stationary,template_frames))):
            observations = PromptWindows(data, scanner, first, width, means, template, SEED+j, components)
            features, counts = summarize(scanner, observations, 1)
            assert int(counts.sum())==sum(observations.totals.values())
            count_rows.append(dict(condition=arm,trajectory=name,seconds=len(observations)*time,
                                   **observations.totals))
            by_trajectory[name] = features,counts,first*dt
        for feature in FEATURES:
            stationary_features, stationary_counts, _ = by_trajectory["stationary"]
            split = len(stationary_counts)//2
            calibration = stationary_features[feature][:split], stationary_counts[:split]
            stable, _ = scores(*calibration, "running")
            recalibrated_drift = float(np.quantile(stable[1:], .85))
            null, _ = scores(*calibration, "cusum", drift=recalibrated_drift)
            recalibrated = float(np.quantile(null[1:], .99)), recalibrated_drift
            rules_by_mode = {"frozen": rules[feature+"/cusum"], "matched": recalibrated}
            for mode, (threshold, drift) in rules_by_mode.items():
                rows.append(compare(arm, mode, by_trajectory, feature, threshold, drift, split, time,
                                    intervals, rotation_only))
        print(f"{arm}: complete",flush=True)
    write_csv(args.output/"detection_comparison.csv",rows)
    write_csv(args.output/"prompt_counts.csv",count_rows)
    write_json(args.output/"settings.json",dict(seed=SEED,scatter_template_s=[0,20],
               scatter="fixed empirical stationary true template, radial discrete Gaussian sigma 18 bins",
               random="uniform on accepted LORs",nominal_combined_prompt_fractions=dict(scatter=.2,random=.1),
               expected_background_counts_per_window=means,window_s=time,
               thresholds={"frozen": "Exp. 10 true-only, stationary test 20–60 s",
                           "matched": "stationary 20–40 s fit and 40–60 s test, per condition"},
               evaluation_intervals_s=intervals,rotation_only_indices=rotation_only,
               hit_rule="alert available from onset through end plus one observation window"))
    for mode in ("frozen", "matched"):
        plot(args.output, [row for row in rows if row["threshold_mode"]==mode], intervals, rotation_only, mode)


def compare(arm, mode, by_trajectory, feature, threshold, drift, split, time, intervals, rotation_only):
    boundaries = {}
    for name,(features,counts,offset) in by_trajectory.items():
        values = features[feature]
        if name=="stationary" and mode=="matched":
            values, counts = values[split:], counts[split:]
            offset += split*time
        if name=="stationary":
            null_seconds = len(counts)*time
        _, hits = scores(values,counts,"cusum",threshold,drift)
        boundaries[name] = [i*time+offset for i in hits]
    alerts = np.asarray(boundaries["complex"])+time
    hits = [bool(np.any((alerts>=a)&(alerts<=b+time))) for a,b in intervals]
    within = np.zeros(len(alerts), dtype=bool)
    for a,b in intervals:
        within |= (alerts>=a)&(alerts<=b+time)
    return dict(condition=arm,feature=feature,threshold_mode=mode,threshold=threshold,drift=drift,
                complex_alerts=len(alerts),transitions_detected=sum(hits),
                rotation_only_detected=sum(hits[i] for i in rotation_only),
                transition_hits=hits,complex_alerts_outside=int((~within).sum()),
                stationary_alerts=len(boundaries["stationary"]),
                stationary_alerts_per_min=60*len(boundaries["stationary"])/null_seconds,
                boundary_s=boundaries["complex"])


def plot(output, rows, intervals, rotation_only, mode):
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.7), sharex=True)
    for ax, feature, label in zip(axes, ("cod","cod_cov","extended"),
                                   ("COD","COD + covariance","Third-order moments"),strict=True):
        selected = [r for r in rows if r["feature"]==feature]
        for j,(a,b) in enumerate(intervals):
            ax.axvspan(a,b,color="#dfd0ef" if j in rotation_only else "#d7e9f0")
        for level,row in enumerate(selected):
            ax.vlines(row["boundary_s"], level-.29, level+.29, color="#374d69", lw=1.6)
        ax.set_yticks(range(len(ARMS)),["True only","Random added","Scatter added","Both added"])
        ax.set_ylim(len(ARMS)-.5,-.5)
        ax.set_title(label,loc="left",fontsize=11)
    axes[-1].set(xlabel="Detected boundary (s) · purple = GT rotation only",xlim=(0,60))
    title = "Frozen true-only thresholds" if mode=="frozen" else "Thresholds calibrated per background condition"
    fig.suptitle(f"BrainWeb 04 Complex · {title}")
    name = "complex_background_detection" if mode=="frozen" else "complex_background_detection_matched"
    save(fig,output,name)


if __name__=="__main__":
    main()
