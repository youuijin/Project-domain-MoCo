"""Validate sparsity and Poisson noise on the stored reference projections."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm
import numpy as np

from configuration import config
from preprocessing import group_bins
from simulation import poisson_view_blocks, scale_for_expected_counts
from .common import CASES, ENV, read_json, write_csv, write_json


NAMES = {"shepp_logan": "Modified Shepp–Logan", "brainweb": "BrainWeb 04"}
REPRESENTATIONS = {
    "original_vrp": "Original VRP",
    "direct_plane": "Direct plane",
    "oblique_plane": "Oblique plane",
    "pooled_4x4_vrp": "4×4 pooled VRP",
    "axially_summed": "Axial sum",
}


@dataclass
class BinStatistics:
    bins: int = 0
    valid: int = 0
    support: int = 0
    occupied: int = 0
    expected: float = 0.
    observed: int = 0
    expected_squared: float = 0.
    error_squared: float = 0.
    expected_poisson_zeros: float = 0.

    def add(self, mean, counts, valid):
        support = mean > 0
        occupied = counts > 0
        valid = np.broadcast_to(valid, mean.shape)
        if np.any(support & ~valid) or np.any(occupied & ~support):
            raise ValueError("A structurally invalid bin has signal, or a zero-mean bin has counts")
        self.bins += mean.size
        self.valid += int(np.count_nonzero(valid))
        self.support += int(np.count_nonzero(support))
        self.occupied += int(np.count_nonzero(occupied))
        self.expected += float(mean.sum(dtype=np.float64))
        self.observed += int(counts.sum(dtype=np.int64))
        self.expected_squared += float(np.square(mean).sum(dtype=np.float64))
        self.error_squared += float(np.square(counts - mean).sum(dtype=np.float64))
        self.expected_poisson_zeros += float(np.exp(-mean[support]).sum(dtype=np.float64))

    def row(self):
        zeros = self.bins - self.occupied
        structural = self.bins - self.valid
        support_zeros = self.valid - self.support
        poisson_zeros = self.support - self.occupied
        assert structural + support_zeros + poisson_zeros == zeros
        return {
            "total_sinogram_bins": self.bins, "valid_lor_bins": self.valid, "signal_support_bins": self.support,
            "occupied_bins": self.occupied,
            "expected_total_counts": self.expected, "observed_total_counts": self.observed,
            "mean_expected_count_per_bin": self.expected / self.bins,
            "mean_expected_count_per_valid_bin": self.expected / self.valid if self.valid else None,
            "mean_expected_count_per_signal_bin": self.expected / self.support if self.support else None,
            "mean_observed_count_per_occupied_bin": self.observed / self.occupied if self.occupied else None,
            "zero_count_fraction": zeros / self.bins, "occupied_bin_fraction": self.occupied / self.bins,
            "structural_zero_bins": structural, "phantom_support_zero_bins": support_zeros,
            "poisson_zero_bins": poisson_zeros,
            "poisson_zero_fraction_of_signal_support": poisson_zeros / self.support if self.support else None,
            "expected_poisson_zero_bins": self.expected_poisson_zeros,
            "relative_poisson_noise_typical_signal_bin": np.sqrt(self.support / self.expected) if self.expected else None,
            "relative_poisson_noise_total_count": 1. / np.sqrt(self.expected) if self.expected else None,
            "expected_relative_l2_noise": np.sqrt(self.expected / self.expected_squared) if self.expected_squared else None,
            "observed_relative_l2_error": np.sqrt(self.error_squared / self.expected_squared) if self.expected_squared else None,
        }


def validation_planes(geometry, coordinates, oblique_difference):
    differences = coordinates["signed_ring_difference"]
    midpoint = coordinates["axial_midpoint_mm"]
    direct = geometry["example_plane_by_signed_rd"]["0"]
    candidates = np.flatnonzero(differences == oblique_difference)
    if not len(candidates) or oblique_difference == 0:
        raise ValueError("Choose an oblique ring difference available in the stored geometry")
    oblique = int(candidates[np.argmin(np.abs(midpoint[candidates] - midpoint[direct]))])
    return direct, oblique


def sample_representations(projection, valid, plane_ids, alpha, seed, width, crop, *, tile_planes=None):
    nview, nradial, nplane = projection.shape
    direct, oblique = plane_ids
    block_size = 8
    if block_size % width:
        raise ValueError("Pool width must divide the view block size")
    stats = {key: BinStatistics() for key in REPRESENTATIONS}
    pooled_valid = group_bins(valid.astype(np.int32), width) > 0
    pooled_shape = pooled_valid.shape
    mean_display = {
        "vrp_view_plane": np.zeros((nview, nplane)), "direct_plane": np.zeros((nview, nradial)),
        "oblique_plane": np.zeros((nview, nradial)), "pooled_oblique": np.zeros(pooled_shape),
        "axially_summed": np.zeros((nview, nradial)),
    }
    counts_display = {key: np.zeros(value.shape, dtype=np.int64) for key, value in mean_display.items()}
    plane_counts = np.zeros(nplane, dtype=np.int64)
    plane_means = np.zeros(nplane, dtype=np.float64)
    plane_support = np.zeros(nplane, dtype=np.int64)
    plane_occupied = np.zeros(nplane, dtype=np.int64)
    tiled = slice(None) if tile_planes is None else tile_planes
    display_planes = nplane if tile_planes is None else len(tile_planes)
    cropped_counts = np.zeros((nview, crop.stop - crop.start, display_planes), dtype=np.int32)
    for views, mean, counts in poisson_view_blocks(projection, alpha, seed, block_size=block_size):
        allowed = valid[views]
        stats["original_vrp"].add(mean, counts, allowed[..., None])
        for name, plane in (("direct_plane", direct), ("oblique_plane", oblique)):
            mean_display[name][views], counts_display[name][views] = mean[..., plane], counts[..., plane]
            stats[name].add(mean[..., plane], counts[..., plane], allowed)
        pool_views = slice(views.start // width, (views.stop + width - 1) // width)
        pooled_mean, pooled_counts = group_bins(mean, width), group_bins(counts, width)
        stats["pooled_4x4_vrp"].add(pooled_mean, pooled_counts, pooled_valid[pool_views, :, None])
        mean_display["pooled_oblique"][pool_views] = pooled_mean[..., oblique]
        counts_display["pooled_oblique"][pool_views] = pooled_counts[..., oblique]
        axial_mean, axial_counts = mean.sum(axis=2), counts.sum(axis=2, dtype=np.int64)
        stats["axially_summed"].add(axial_mean, axial_counts, allowed)
        mean_display["axially_summed"][views], counts_display["axially_summed"][views] = axial_mean, axial_counts
        mean_display["vrp_view_plane"][views] = mean.sum(axis=1)
        counts_display["vrp_view_plane"][views] = counts.sum(axis=1, dtype=np.int64)
        plane_means += mean.sum(axis=(0, 1))
        plane_counts += counts.sum(axis=(0, 1), dtype=np.int64)
        plane_support += np.count_nonzero(mean > 0, axis=(0, 1))
        plane_occupied += np.count_nonzero(counts, axis=(0, 1))
        cropped_counts[views] = counts[:, crop, :][..., tiled]

    total = stats["original_vrp"].observed
    for name in ("pooled_4x4_vrp", "axially_summed"):
        assert stats[name].observed == total
        np.testing.assert_allclose(stats[name].expected, stats["original_vrp"].expected, rtol=1e-12)
    assert counts_display["vrp_view_plane"].sum() == plane_counts.sum() == total
    assert cropped_counts.sum() == plane_counts[tiled].sum()
    assert plane_support.sum() == stats["original_vrp"].support
    assert plane_occupied.sum() == stats["original_vrp"].occupied
    assert counts_display["direct_plane"].sum() == plane_counts[direct]
    assert counts_display["oblique_plane"].sum() == counts_display["pooled_oblique"].sum() == plane_counts[oblique]
    return stats, mean_display, counts_display, plane_counts, plane_means, plane_support, plane_occupied, cropped_counts


def planes_description(coordinates, plane_ids):
    return [{
        "plane": plane, "start_ring": int(coordinates["start_ring"][plane]),
        "end_ring": int(coordinates["end_ring"][plane]),
        "ring_difference": int(coordinates["signed_ring_difference"][plane]),
        "axial_midpoint_mm": float(coordinates["axial_midpoint_mm"][plane]),
    } for plane in plane_ids]


def panel_info(planes):
    direct, oblique = planes
    return {
        "vrp_view_plane": ("Original VRP · radial sum for display", "View index", "Plane index"),
        "direct_plane": (f"Direct · plane {direct['plane']}, z={direct['axial_midpoint_mm']:g} mm", "View index", "Radial bin"),
        "oblique_plane": (f"Oblique · plane {oblique['plane']}, Δring={oblique['ring_difference']:+d}, z={oblique['axial_midpoint_mm']:g} mm",
                          "View index", "Radial bin"),
        "pooled_oblique": (f"4×4 pooling · oblique plane {oblique['plane']}", "Pooled view", "Pooled radial bin"),
        "axially_summed": ("Axial sum · all planes", "View index", "Radial bin"),
    }


def panel(ax, array, norm, labels, title="", *, x_label=True):
    image = ax.imshow(array.T, origin="lower", aspect="auto", interpolation="nearest", cmap="magma", norm=norm)
    ax.set(xlabel=labels[1] if x_label else "", ylabel=labels[2] if x_label else "", title=title)
    return image


def raw_figure(path, name, time_s, target, expected, observed, info):
    fig, axes = plt.subplots(2, len(info), figsize=(16, 5.9), layout="constrained")
    for column, (key, labels) in enumerate(info.items()):
        norm = PowerNorm(.55, vmin=0, vmax=max(float(expected[key].max()), float(observed[key].max()), 1))
        panel(axes[0, column], expected[key], norm, labels, labels[0], x_label=False)
        art = panel(axes[1, column], observed[key], norm, labels)
        fig.colorbar(art, ax=axes[:, column], label="Counts/bin", shrink=.64)
    axes[0, 0].set_ylabel("Noise-free expectation\nPlane index")
    axes[1, 0].set_ylabel("Poisson draw\nPlane index")
    fig.suptitle(f"{NAMES[name]} · {time_s:g} s · {target:,} expected counts in full VRP")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def rate_figure(path, name, durations, first_means, observed_rates, info):
    fig, axes = plt.subplots(1 + len(durations), len(info), figsize=(15.8, 14.2), layout="constrained")
    for column, (key, labels) in enumerate(info.items()):
        # The same physical color range is used in every row of a representation.
        norm = PowerNorm(.55, vmin=0, vmax=max(float(first_means[key].max()), 1.e-12), clip=False)
        image = panel(axes[0, column], first_means[key], norm, labels, labels[0], x_label=False)
        for i, data in enumerate(observed_rates, start=1):
            panel(axes[i, column], data[key], norm, labels, x_label=i == len(durations))
        fig.colorbar(image, ax=axes[:, column], shrink=.58, extend="max", label="Counts/s/bin")
    for i, label in enumerate(["Noise-free rate", *[f"{t:g} s · Poisson" for t in durations]]):
        axes[i, 0].set_ylabel(label)
    fig.suptitle(f"{NAMES[name]} · Exposure-normalized comparison · Shared scale within each column")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def vrp_mosaic(volume):
    """Arrange every VRP plane as a tile, without summing or pooling bins."""
    nview, nradial, nplane = volume.shape
    nc = int(np.ceil(np.sqrt(nplane)))
    nr = (nplane + nc - 1) // nc
    tile = np.full((nr * nc, nradial + 1, nview + 1), np.nan, dtype=np.float32)
    tile[:nplane, :nradial, :nview] = volume.transpose(2, 1, 0)
    array = tile.reshape(nr, nc, nradial + 1, nview + 1).transpose(0, 2, 1, 3)
    return array.reshape(nr * (nradial + 1), nc * (nview + 1)), nc


def mosaic_page(pdf, name, t, crop, expected_mosaic, observed, nc, rate_max, *, plane_ids=None):
    observed_mosaic, _ = vrp_mosaic(observed)
    vmax = max(rate_max, 1.e-12)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout="constrained")
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#3a303e")
    norm = PowerNorm(.55, vmin=0, vmax=vmax, clip=False)
    nview, nradial, nplane = observed.shape
    for ax, values, label in zip(axes, (expected_mosaic, observed_mosaic), ("Noise-free rate", f"Poisson rate · {t:g} s")):
        image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        rows = np.arange(0, (nplane + nc - 1) // nc, 4)
        columns = np.arange(0, nc, 4)
        ax.set(xticks=columns * (nview + 1), xticklabels=columns,
               yticks=rows * (nradial + 1), yticklabels=(rows * nc if plane_ids is None else plane_ids[rows * nc]),
               xlabel="Plane tile column", ylabel="First plane index in tile row", title=label)
    bar = fig.colorbar(image, ax=axes, shrink=.65, pad=.095, extend="max", label="Counts/s/bin")
    count_axis = bar.ax.secondary_yaxis("left", functions=(lambda rate: rate * t, lambda count: count / t))
    count_axis.set_ylabel("Counts/bin")
    description = "All" if plane_ids is None else "Selected"
    fig.suptitle(f"{NAMES[name]} · {description} {nplane:,} original VRP planes, ascending row-major\n"
                 f"Each tile contains all {nview} views and radial bins {crop.start}–{crop.stop - 1}; cropped bins are zero")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def trend_figure(path, rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    for line, name in zip(axes, CASES):
        for key, label in REPRESENTATIONS.items():
            values = [row for row in rows if row["phantom"] == name and row["representation"] == key]
            x = [row["duration_s"] for row in values]
            line[0].plot(x, [100 * row["occupied_bin_fraction"] for row in values], "o-", ms=3, label=label)
            line[1].plot(x, [100 * row["expected_relative_l2_noise"] for row in values], "o-", ms=3, label=label)
        for ax, ylabel in zip(line, ("Occupied bins (%)", "Expected relative L2 noise (%)")):
            ax.set(xscale="log", yscale="log", xlabel="Exposure (s)", ylabel=ylabel, title=NAMES[name])
            ax.grid(alpha=.25, which="both")
    axes[0, 1].legend(fontsize=8)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(root, output):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()
    cfg = config("simulation")
    settings = cfg["count_validation"]
    rate, durations = cfg["reference_true_rate_counts_per_s"], settings["frame_durations_s"]
    width = settings["pool_width"]
    geom = read_json(root / "reports" / "geometry.json")
    with np.load(root / "reports" / "detector_and_vrp_coordinates.npz", allow_pickle=False) as npz:
        coordinates = {key: npz[key] for key in ("geometry_valid_vr", "signed_ring_difference",
                                                "axial_midpoint_mm", "start_ring", "end_ring")}
    valid = coordinates["geometry_valid_vr"]
    plane_ids = validation_planes(geom, coordinates, settings["representative_oblique_ring_difference"])
    planes = planes_description(coordinates, plane_ids)
    info = panel_info(planes)
    with (root / "reports" / "count_statistics.csv").open(newline="") as stream:
        archived = {(r["phantom"], float(r["frame_duration_s"])): r for r in csv.DictReader(stream)}
    tile_planes = None
    if geom["n_plane"] > 1024:
        tile_planes = np.unique(np.r_[np.linspace(0, geom["n_plane"] - 1, 64, dtype=int), plane_ids])
    rows, plane_rows, crops = [], [], {}
    used_seeds = set()

    for index, name in enumerate(CASES):
        data_path = root / "projections" / name
        projection = np.load(data_path / "reference_vrp.npy", mmap_mode="r", allow_pickle=False)
        assert list(projection.shape) == geom["sinogram_shape"]
        assert tuple(projection.shape[:2]) == valid.shape
        radial_support = np.max(projection, axis=(0, 2)) > 0
        radial = np.flatnonzero(radial_support)
        crop = slice(int(radial[0]), int(radial[-1]) + 1)
        crops[name] = [crop.start, crop.stop - 1]
        reference_sum = float(read_json(data_path / "metadata.json")["projection_sum_au"])
        alpha_rate = rate / reference_sum
        if tile_planes is None:
            rate_projection = projection[:, crop, :] * alpha_rate
        else:
            rate_projection = projection[:, crop, :][..., tile_planes] * alpha_rate
        expected_mosaic, nc = vrp_mosaic(rate_projection)
        rate_max = float(rate_projection.max())
        del rate_projection
        observed_rates = []
        case_output = output / "representations" / name
        case_output.mkdir(parents=True)
        conditions = []
        for time_s in durations:
            target = round(rate * time_s)
            previous = archived.get((name, time_s))
            if previous:
                seed = int(previous["seed"])
                assert int(previous["target_count"]) == target
            else:
                entropy = [cfg["seed"], 37001, index, round(1000 * time_s)]
                seed = int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])
            assert seed not in used_seeds
            used_seeds.add(seed)
            conditions.append((time_s, target, previous, seed, target / reference_sum))

        # Each draw has its own seed and reads the reference memmap without mutating it.
        with ThreadPoolExecutor(max_workers=4) as pool, PdfPages(
            figures / f"{name}_all_vrp_planes.pdf"
        ) as pdf, np.load(data_path / "display_planes.npz", allow_pickle=False) as archived_planes:
            futures = [pool.submit(sample_representations, projection, valid, plane_ids, alpha,
                                   seed, width, crop, tile_planes=tile_planes)
                       for _, _, _, seed, alpha in conditions]
            for (time_s, target, previous, seed, alpha), future in zip(conditions, futures, strict=True):
                (stats, expected, observed, plane_counts, plane_means,
                 plane_support, plane_occupied, cropped) = future.result()
                np.testing.assert_allclose(stats["original_vrp"].expected, target, rtol=1e-12)
                if previous:
                    assert stats["original_vrp"].observed == int(previous["observed_total"])
                    np.testing.assert_array_equal(observed["direct_plane"], archived_planes[f"count_{target}"])
                for representation, item in stats.items():
                    plane_index = dict(zip(("direct_plane", "oblique_plane"), plane_ids)).get(representation)
                    rows.append({"phantom": name, "duration_s": time_s, "target_full_count": target,
                                 "representation": representation, "plane": plane_index,
                                 "seed": seed, "replayed_reference_draw": previous is not None, "scale_alpha": alpha,
                                 **item.row()})
                for p, count in enumerate(plane_counts):
                    plane_rows.append({
                        "phantom": name, "duration_s": time_s, "target_full_count": target, "plane": p,
                        "start_ring": int(coordinates["start_ring"][p]), "end_ring": int(coordinates["end_ring"][p]),
                        "signed_ring_difference": int(coordinates["signed_ring_difference"][p]),
                        "axial_midpoint_mm": float(coordinates["axial_midpoint_mm"][p]),
                        "valid_lor_bins": int(valid.sum()), "signal_support_bins": int(plane_support[p]),
                        "expected_counts": float(plane_means[p]), "observed_counts": int(count),
                        "occupied_bins": int(plane_occupied[p]),
                        "zero_count_fraction": 1 - int(plane_occupied[p]) / valid.size,
                        "expected_fraction_of_full_count": float(plane_means[p] / target),
                        "observed_fraction_of_full_count": float(count / stats["original_vrp"].observed),
                        "relative_poisson_noise_plane_total": float(1 / np.sqrt(plane_means[p])) if plane_means[p] else None,
                    })
                observed_rate = {key: value / time_s for key, value in observed.items()}
                observed_rates.append(observed_rate)
                expected_rate = {key: value / time_s for key, value in expected.items()}
                if time_s == durations[0]:
                    first_means = expected_rate
                else:
                    for key, value in expected_rate.items():
                        np.testing.assert_allclose(value, first_means[key], rtol=2e-12)
                np.savez_compressed(case_output / f"count_{target}.npz",
                                    **{f"expected_{k}": v for k, v in expected.items()},
                                    **{f"observed_{k}": v for k, v in observed.items()},
                                    plane_expected=plane_means, plane_observed=plane_counts)
                raw_figure(figures / f"{name}_{target}_counts.png", name, time_s, target, expected, observed, info)
                mosaic_page(pdf, name, time_s, crop, expected_mosaic, cropped.astype(np.float32) / time_s, nc, rate_max, plane_ids=tile_planes)
                print(name, f"{time_s:g} s", f"{stats['original_vrp'].observed:,} observed", flush=True)
        rate_figure(figures / f"{name}_exposure_normalized.png", name, durations, first_means, observed_rates, info)

    write_csv(output / "count_statistics.csv", rows)
    write_csv(output / "plane_counts.csv", plane_rows)
    trend_figure(figures / "sparsity_and_noise.png", rows)
    summary = {"status": "PASS", "reference_source": str(root), "shape_vrp": geom["sinogram_shape"],
               "scanner_model": geom.get("model", "phase1"),
               "mosaic_plane_indices": None if tile_planes is None else tile_planes.tolist(),
               "rate_counts_per_s": rate, "durations_s": durations, "pool_width": width, "example_planes": planes,
               "radial_tile_crops_inclusive": crops, "count_conditions": len(used_seeds),
               "representations": list(REPRESENTATIONS), "ssrb": "not implemented for dense VRP in this project",
               "dense_poisson_sampling": "streamed view blocks", "listmode_events_expanded": 0,
               "replayed_reference_conditions": sum(row["replayed_reference_draw"] for row in rows if row["representation"] == "original_vrp"),
               "seconds": perf_counter() - started}
    write_report(output, rows, summary)
    write_json(output / "summary.json", summary)


def write_report(output, rows, summary):
    lookup = {(r["phantom"], r["duration_s"], r["representation"]): r for r in rows}
    direct, oblique = summary["example_planes"]
    lines = [
        "# Fully 3D PET count validation",
        "",
        f"{summary['scanner_model']} 정지 기준 VRP projection으로 두 phantom의 count sparsity와 Poisson noise를 확인했다. "
        f"Count rate는 **{summary['rate_counts_per_s']:,} true coincidences/s**로 유지했다. "
        "감쇠·scatter·random 없이 bin별 independent Poisson draw를 사용했다. "
        "Motion detection, reconstruction 및 list-mode expansion은 실행하지 않았다.",
        "",
        "## 입력과 표본",
        "",
        f"원본 shape은 `{tuple(summary['shape_vrp'])}` (view, radial, plane)이다. "
        "각 phantom의 noise-free projection을 목표 total count에 맞춰 scale했다. "
        "0.1, 0.5, 1, 5초는 표준 검증과 같은 seed를 사용했고, 저장된 direct plane과 전체 count가 일치했다. "
        "10, 30, 600초는 독립 seed다. 600초의 1억 8천만 기대 counts 역시 전체 dense bin을 view block으로 "
        "나누어 Poisson 샘플링했다. 이벤트 배열은 생성하지 않았다.",
        "",
        f"대표 direct plane은 **{direct['plane']}** (ring {direct['start_ring']} → {direct['end_ring']}, "
        f"Δring {direct['ring_difference']:+d})이고, 대표 oblique plane은 **{oblique['plane']}** "
        f"(ring {oblique['start_ring']} → {oblique['end_ring']}, Δring {oblique['ring_difference']:+d})다. "
        f"Axial midpoint는 direct **{direct['axial_midpoint_mm']:g} mm**, oblique **{oblique['axial_midpoint_mm']:g} mm**다. "
        "Pooled VRP는 view와 radial의 4×4 sum pooling으로 axial plane을 유지한다. "
        "Pooling 및 axial sum은 **같은 Poisson draw**에서 계산했고 전체 count를 보존했다. "
        "기존 코드에는 dense VRP용 SSRB가 없다. 기존 2D FBP의 중심 slab list-mode rebinning은 "
        "이 입력에 적용할 수 없어 SSRB 비교는 생략했다.",
        "",
        "## 전체 VRP와 대표 plane의 count",
        "",
        "| Phantom | 노출 (s) | 전체 기대 count | 전체 관측 count | 점유 bin | Direct 기대 / 관측 | Oblique 기대 / 관측 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CASES:
        for duration in summary["durations_s"]:
            full, d, o = (lookup[name, duration, key] for key in ("original_vrp", "direct_plane", "oblique_plane"))
            lines.append(f"| {NAMES[name]} | {duration:g} | {full['target_full_count']:,} | "
                         f"{full['observed_total_counts']:,} | {full['occupied_bin_fraction']:.3%} | "
                         f"{d['expected_total_counts']:,.1f} / {d['observed_total_counts']:,} | "
                         f"{o['expected_total_counts']:,.1f} / {o['observed_total_counts']:,} |")
    lines += [
        "",
        "[Plane별 counts와 전체 대비 비율](plane_counts.csv)은 phantom·조건·plane마다 ring pair, Δring, "
        "axial midpoint, 기대/관측 counts, signal support 및 occupied bins를 담는다.",
        "",
        "## Representation별 희소도와 노이즈",
        "",
        "| Phantom | Representation | 전체 / valid / signal-support bins | 1 s Poisson zero 비율¹ | 600 s Poisson zero 비율¹ | 상대 L2 Poisson RMS 1 s → 600 s |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in CASES:
        for key, label in REPRESENTATIONS.items():
            short = lookup[name, 1, key]
            long = lookup[name, 600, key]
            lines.append(f"| {NAMES[name]} | {label} | {short['total_sinogram_bins']:,} / "
                         f"{short['valid_lor_bins']:,} / {short['signal_support_bins']:,} | "
                         f"{short['poisson_zero_fraction_of_signal_support']:.2%} | "
                         f"{long['poisson_zero_fraction_of_signal_support']:.2%} | "
                         f"{short['expected_relative_l2_noise']:.2%} → {long['expected_relative_l2_noise']:.2%} |")
    lines += [
        "",
        "¹ 분모는 signal-support bins다. 전체 zero-count fraction과 다르다.",
        "",
    ]
    for name in CASES:
        short = lookup[name, 1, "original_vrp"]
        long = lookup[name, 600, "original_vrp"]
        pool = lookup[name, 1, "pooled_4x4_vrp"]
        ax = lookup[name, 1, "axially_summed"]
        lines.append(
            f"- **{NAMES[name]}** · 원본의 structural zero는 {short['structural_zero_bins']:,}개, "
            f"phantom-support zero는 {short['phantom_support_zero_bins']:,}개다. "
            f"1초의 Poisson zero는 {short['poisson_zero_bins']:,}개이며, 600초에는 {long['poisson_zero_bins']:,}개로 줄었다. "
            f"1초에서 4×4 pooling 후 점유율은 {pool['occupied_bin_fraction']:.2%}, axial sum 후에는 "
            f"{ax['occupied_bin_fraction']:.2%}였다."
        )
    lines += [
        "",
        "이 geometry에서는 count가 충분히 늘어도 phantom을 지나지 않는 LOR는 계속 0으로 남는다. "
        "Pooling과 axial sum은 개별 bin의 count를 늘려 상대 노이즈를 낮추지만 각각 transaxial 또는 axial 정보를 합친다. "
        "따라서 visualization에서 덜 희소하게 보이는 것과 원래 3D 정보를 유지하는 것은 별도로 평가해야 한다. "
        "이 검증으로 motion 검출에 적합한 count 기준을 정하지 않았다.",
        "",
        "### 통계 정의",
        "",
        "- **Valid bins**는 원본 detector-pair mask 기준이다. Pooling·axial sum에서 valid는 유효한 constituent가 하나 이상인 aggregate bin이다.",
        "- **Structural zero**는 기하학적으로 invalid인 bin, **phantom-support zero**는 valid지만 기대 count λ가 0인 bin, "
        "**Poisson zero**는 λ가 양수지만 실현 count가 0인 bin이다. 세 범주는 서로 겹치지 않는다.",
        "- **Mean expected count per bin**의 기본 분모는 전체 bin이며, valid와 signal-support 분모의 평균도 별도로 기록했다. "
        "**Mean count per occupied bin**은 관측 합계를 양의 관측 count를 가진 bin 수로 나눴다.",
        "- **전형적인 signal bin의 상대 Poisson SD**는 `1 / sqrt(Σλ / N_support)`다. 전체 합계의 상대 SD "
        "`1 / sqrt(Σλ)`와 구분한다. 표의 **상대 L2 Poisson RMS**는 `sqrt(Σλ) / ||λ||₂`다. "
        "실현된 샘플의 상대 L2 오차 `||y−λ||₂ / ||λ||₂`도 CSV에 있다. 노이즈 수치는 Poisson 모델의 이론값과 "
        "단일 draw의 실측을 구분한다.",
        "",
        "## 그림과 결과 파일",
        "",
        "- [count_statistics.csv](count_statistics.csv) · 14개 phantom/노출 조건과 5개 representation의 통계",
        "- [plane_counts.csv](plane_counts.csv) · 전체 1,024개 plane에 배분된 기대 count와 관측 count",
        "- [Sparsity와 기대 상대 노이즈 변화](figures/sparsity_and_noise.png)",
        "- [Shepp–Logan exposure-normalized 비교](figures/shepp_logan_exposure_normalized.png) · "
        "[BrainWeb exposure-normalized 비교](figures/brainweb_exposure_normalized.png)",
        "- [Shepp–Logan VRP mosaic](figures/shepp_logan_all_vrp_planes.pdf) · "
        "[BrainWeb VRP mosaic](figures/brainweb_all_vrp_planes.pdf)",
        "",
        "PNG의 original VRP overview는 전체 plane의 radial 방향을 합친 view×plane 표시다. "
        "별도 PDF는 averaging이나 pooling 없이 개별 plane의 원래 bin을 보여준다. "
        "Vision에서는 PDF에 균등 간격으로 고른 plane과 대표 direct/oblique plane을 표시한다. "
        "두 배열 모두 0인 바깥 radial 구간만 잘랐다. "
        "PDF colorbar 양쪽에 raw counts/bin과 exposure-normalized counts/s/bin을 함께 표시했다. "
        "Exposure-normalized 그림은 λ/t와 y/t를 같은 색상 범위로 비교한다. "
        "범위를 넘는 밝은 값은 colorbar 끝에서 포화되며 통계와 저장 배열에는 이 제한을 적용하지 않았다.",
        "",
        "| 노출 (s) | Shepp–Logan raw expected / sampled | BrainWeb raw expected / sampled |",
        "|---:|---|---|",
    ]
    for t in summary["durations_s"]:
        n = lookup["shepp_logan", t, "original_vrp"]["target_full_count"]
        lines.append(f"| {t:g} | [PNG](figures/shepp_logan_{n}_counts.png) | [PNG](figures/brainweb_{n}_counts.png) |")
    lines += ["", "표시 배열은 `representations/<phantom>/count_*.npz`에 있으며 raw 기대값·관측값을 함께 보존했다. "
              "Dense noisy 배열은 별도로 보존하지 않았다. CSV의 seed, 기준 VRP 및 view-block sampler로 재현할 수 있다.", ""]
    (output / "count_validation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ENV, help="Reference scanner outputs")
    parser.add_argument("--output", type=Path, default=ENV / "count_validation")
    args = parser.parse_args()
    run(args.root, args.output)
