"""Visualize the projection-weighted LOR midpoints for three pilot poses."""

import argparse
import csv
from pathlib import Path

import cupy as cp
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize, PowerNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import nibabel as nib
import numpy as np

from motion import warp_volume
from phantom import common_grid
from projection import build_standard_projector
from simulation_environment.common import CASES, ENV, read_json
from visualization import NAMES, VIEWS, intensity_ax
from .run import HERE, pose_list

POSES = ("static", "translation_X_+5", "rotation_X_+5")
DIRECTIONS = (("Axial", 0, 1), ("Coronal", 0, 2), ("Sagittal", 1, 2))


class MidpointDistribution:
    def __init__(self, coordinates):
        endpoints = coordinates["endpoints_mm"][0, :, :2]
        self.xy = (endpoints[coordinates["start_crystal"]] + endpoints[coordinates["end_crystal"]]) / 2
        self.valid = coordinates["geometry_valid_vr"]
        z = coordinates["axial_midpoint_mm"]
        limit = np.ceil(max(abs(self.xy).max(), abs(z).max()) / 4) * 4 + 4
        self.edges = np.arange(-limit, limit + 4, 4)
        self.z_weights = cp.asarray(np.column_stack((
            np.eye(len(self.edges) - 1, dtype=np.float32)[np.searchsorted(self.edges, z, side="right") - 1], z, z**2
        )), dtype=cp.float32)
        nbins = len(self.edges) - 1
        self.maps = np.zeros((3, nbins, nbins))
        self.total = 0.
        self.moment = np.zeros(3)
        self.second = np.zeros((3, 3))

    def __setitem__(self, section, block):
        xy = self.xy[section][self.valid[section]]
        weights = cp.asarray(block)[self.valid[section]]
        totals = cp.asnumpy(weights.sum(axis=1, dtype=cp.float64))
        axial = cp.asnumpy(weights @ self.z_weights)
        self.total += totals.sum()
        self.moment[:2] += totals @ xy
        z_weighted = axial[:, -2].astype(np.float64)
        self.moment[2] += z_weighted.sum()
        self.second[:2, :2] += xy.T @ (totals[:, None] * xy)
        self.second[:2, 2] += z_weighted @ xy
        self.second[2, :2] = self.second[:2, 2]
        self.second[2, 2] += axial[:, -1].sum(dtype=np.float64)
        self.maps[0] += np.histogram2d(xy[:, 0], xy[:, 1], bins=self.edges, weights=totals)[0]
        for axis in (0, 1):
            indices = np.searchsorted(self.edges, xy[:, axis], side="right") - 1
            np.add.at(self.maps[axis + 1], indices, axial[:, :-2])

    def finish(self):
        np.testing.assert_allclose(self.maps.sum(axis=(1, 2)), self.total, rtol=2e-6)
        center = self.moment / self.total
        covariance = self.second / self.total - np.outer(center, center)
        return 100 * self.maps / self.total, center, covariance


def render(edges, maps, centers, output, case):
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 9.1), layout="constrained")
    differences = maps[1:] - maps[0]
    base = Normalize(0, maps[0].max())
    bound = np.max(np.abs(differences))
    delta = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    titles = ("Stationary midpoint density", "X +5 mm · change from stationary",
              "X +5° · change from stationary")
    names = ("x", "y", "z")
    for row, (direction, h, v) in enumerate(DIRECTIONS):
        for col, ax in enumerate(axes[row]):
            if col == 0:
                density = ax.pcolormesh(edges, edges, maps[0, row].T, cmap="viridis", norm=base, shading="flat")
            else:
                residual = ax.pcolormesh(edges, edges, differences[col - 1, row].T, cmap="RdBu_r",
                                         norm=delta, shading="flat")
                ax.plot(centers[:, h][[0, col]], centers[:, v][[0, col]], color="#252525", linewidth=1.2)
                ax.scatter(centers[col, h], centers[col, v], marker="D", facecolors="none",
                           edgecolors="#252525", s=63, linewidths=1.2, zorder=4)
            ax.scatter(centers[0, h], centers[0, v], marker="+", color="white",
                       s=68, linewidths=3, zorder=5)
            ax.scatter(centers[0, h], centers[0, v], marker="+", color="#252525",
                       s=59, linewidths=1.25, zorder=6)
            ax.set(xlim=(-90, 90), ylim=(-132, 132) if v == 2 else (-90, 90),
                   xlabel=f"{names[h]} (mm)", ylabel=f"{names[v]} (mm)", aspect="equal")
            if row == 0:
                ax.set_title(titles[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{direction}\n{names[v]} (mm)")
    fig.colorbar(density, ax=axes[:, 0], shrink=.84, label="% of projection mass per bin")
    fig.colorbar(residual, ax=axes[:, 1:], shrink=.84, label="Change per bin (percentage points)")
    delta_mm = np.linalg.norm(centers - centers[0], axis=1)
    fig.suptitle(f"{NAMES[case]} · Noise-free LOR midpoints · COD shift {delta_mm[1]:.2f} mm (translation), "
                 f"{delta_mm[2]:.2f} mm (rotation)", fontsize=13)
    fig.legend(handles=[Line2D([], [], color="#252525", marker="+", linestyle="none", label="Stationary COD"),
                        Line2D([], [], color="#252525", marker="D", markerfacecolor="none",
                               linestyle="none", label="Motion COD")],
               loc="outside lower center", ncol=2)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def render_covariance(covariances, output, case):
    fig = plt.figure(figsize=(10.8, 7.2), layout="constrained")
    layout = fig.add_gridspec(2, 6, height_ratios=(1.1, 1))
    labels = ("Stationary", "X translation +5 mm", "X rotation +5°")
    colors = ("#303030", "#198f73", "#8659a8")
    styles = ("solid", "dashed", "dashdot")
    axis_names = ("x", "y", "z")
    limit = np.ceil(np.sqrt(np.linalg.eigvalsh(covariances).max()) / 5) * 5 + 2
    for i, (direction, h, v) in enumerate(DIRECTIONS):
        ax = fig.add_subplot(layout[0, 2*i:2*i+2])
        for matrix, color, style in zip(covariances, colors, styles, strict=True):
            values, vectors = np.linalg.eigh(matrix[np.ix_((h, v), (h, v))])
            u = vectors[:, -1]
            ax.add_patch(Ellipse((0, 0), *(2 * np.sqrt(values[::-1])),
                                 angle=np.degrees(np.arctan2(u[1], u[0])),
                                 fill=False, edgecolor=color, linestyle=style, linewidth=2))
        ax.axhline(0, color=".85", linewidth=.7)
        ax.axvline(0, color=".85", linewidth=.7)
        ax.set(title=direction, xlabel=f"Δ{axis_names[h]} (mm)", ylabel=f"Δ{axis_names[v]} (mm)",
               xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    differences = covariances[1:] - covariances[0]
    bound = np.max(np.abs(differences))
    axes = []
    for i, matrix in enumerate(differences):
        ax = fig.add_subplot(layout[1, 3*i:3*i+3])
        axes.append(ax)
        art = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
        for row, col in np.ndindex(matrix.shape):
            cell = matrix[row, col]
            ax.text(col, row, f"{cell:+.2f}", ha="center", va="center",
                    color="white" if abs(cell) > .65 * bound else "#222222")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=axis_names, yticklabels=axis_names,
               title=f"{labels[i+1]} · ΔΣ norm {np.linalg.norm(matrix):.2f} mm²")
    fig.colorbar(art, ax=axes, shrink=.75, label="Motion − stationary covariance (mm²)")
    fig.suptitle(f"{NAMES[case]} · LOR midpoint covariance · Noise-free", fontsize=14)
    fig.legend(handles=[Line2D([], [], color=c, linestyle=s, label=l)
                        for c, s, l in zip(colors, styles, labels, strict=True)],
               title="Each 1-SD ellipse is centered on its own COD", loc="outside lower center", ncol=3)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def render_rotation_distribution(activity, grid, edges, maps, centers, covariances, output, case):
    fig, axes = plt.subplots(3, 4, figsize=(14, 9.5), layout="constrained")
    reference, rotated = maps[[0, 2]]
    difference = rotated - reference
    density_norm = PowerNorm(0.45, vmin=0, vmax=max(reference.max(), rotated.max()))
    bound = np.max(np.abs(difference))
    delta_norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    titles = ("Activity phantom", "Stationary LOR midpoints", "LOR midpoints after +5° X rotation",
              "Change from stationary")
    axis_names = ("x", "y", "z")
    for row, (direction, h, v) in enumerate(DIRECTIONS):
        source = intensity_ax(axes[row, 0], activity, grid, VIEWS[row], limit=132,
                              norm=Normalize(0, np.max(activity)))
        axes[row, 0].set_ylabel(f"{direction}\n{axis_names[v]} (mm)")
        for col, array in enumerate((reference, rotated, difference), start=1):
            ax = axes[row, col]
            if col == 3:
                residual = ax.pcolormesh(edges, edges, array[row].T, cmap="RdBu_r", norm=delta_norm,
                                         shading="flat")
            else:
                density = ax.pcolormesh(edges, edges, array[row].T, cmap="viridis", norm=density_norm,
                                        shading="flat")
                condition = 0 if col == 1 else 2
                matrix = covariances[condition][np.ix_((h, v), (h, v))]
                values, vectors = np.linalg.eigh(matrix)
                direction_vector = vectors[:, -1]
                angle = np.degrees(np.arctan2(direction_vector[1], direction_vector[0]))
                ax.add_patch(Ellipse(centers[condition, [h, v]], *(2 * np.sqrt(values[::-1])), angle=angle,
                                     fill=False, edgecolor="white", linestyle="--", linewidth=1.1))
            ax.set(xlim=(-132, 132), ylim=(-132, 132), aspect="equal",
                   xlabel=f"{axis_names[h]} (mm)", ylabel=f"{axis_names[v]} (mm)")
        if row == 0:
            for ax, title in zip(axes[row], titles, strict=True):
                ax.set_title(title, fontsize=10)
    fig.suptitle(f"{NAMES[case]} · Noise-free activity and LOR midpoint distributions", fontsize=14)
    fig.colorbar(source, ax=axes[:, 0], location="bottom", shrink=.72, label="Relative activity")
    fig.colorbar(density, ax=axes[:, 1:3], location="bottom", shrink=.75,
                 label="% of projection mass per 4 mm bin · dashed outline: 1-SD ellipse")
    fig.colorbar(residual, ax=axes[:, 3], location="bottom", shrink=.76, label="Change (percentage points per bin)")
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main(output, covariance_output=None, case="shepp_logan", distribution_output=None):
    projector, _ = build_standard_projector()
    projector.view_batch_size = 4
    grid = common_grid()
    activity = nib.load(ENV / "phantoms" / case / "activity.nii.gz").get_fdata(dtype=np.float32)
    coords = np.load(ENV / "reports" / "detector_and_vrp_coordinates.npz", allow_pickle=False)
    reference = np.load(ENV / "projections" / case / "reference_vrp.npy", mmap_mode="r")
    center = tuple(read_json(ENV / "phantoms" / case / "metadata.json")["rotation_center_mm"])
    poses = {entry["pose"]: pose for entry, pose in pose_list(read_json(HERE / "config.json"), center)}
    maps, centers, covariances = [], [], []
    for name in POSES:
        distribution = MidpointDistribution(coords)
        if name == "static":
            for block in projector.batches():
                distribution[block] = reference[block]
        else:
            moved = warp_volume(activity, poses[name], grid.spacing, grid.origin)
            projector.forward_into(moved, distribution)
        mass, cod, cov = distribution.finish()
        maps.append(mass)
        centers.append(cod)
        covariances.append(cov)
    centers = np.asarray(centers)
    with (HERE / "results" / "noise_free_scores.csv").open() as file:
        expected = {(row["pose"], row["metric"]): float(row["score"]) for row in csv.DictReader(file)
                    if row["phantom"] == case and row["representation"] == "original"}
    np.testing.assert_allclose(np.linalg.norm(centers - centers[0], axis=1),
                               [expected[name, "cod_mm"] for name in POSES], atol=1e-4, rtol=0)
    covariances = np.asarray(covariances)
    np.testing.assert_allclose(np.linalg.norm(covariances - covariances[0], axis=(1, 2)),
                               [expected[name, "covariance_mm2"] for name in POSES], atol=1e-3, rtol=0)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        render(distribution.edges, np.asarray(maps), centers, output, case)
        print(output)
    if covariance_output is not None:
        covariance_output.parent.mkdir(parents=True, exist_ok=True)
        render_covariance(covariances, covariance_output, case)
        print(covariance_output)
    if distribution_output is not None:
        distribution_output.parent.mkdir(parents=True, exist_ok=True)
        render_rotation_distribution(activity, grid, distribution.edges, np.asarray(maps), centers,
                                     covariances, distribution_output, case)
        print(distribution_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phantom", choices=CASES, default="shepp_logan")
    parser.add_argument("--output", type=Path, help="Midpoint density figure")
    parser.add_argument("--covariance-output", type=Path, help="Midpoint covariance figure")
    parser.add_argument("--distribution-output", type=Path, help="Activity and midpoint density comparison")
    args = parser.parse_args()
    if args.output is None and args.covariance_output is None and args.distribution_output is None:
        filename = "11_lor_midpoints.png" if args.phantom == "shepp_logan" else f"lor_midpoints_{args.phantom}.png"
        args.output = HERE / "results" / "figures" / filename
    main(args.output, args.covariance_output, args.phantom, args.distribution_output)
