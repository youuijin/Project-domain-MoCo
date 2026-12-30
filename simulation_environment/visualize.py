"""Generate 300-dpi figures from the reference arrays and coordinates."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from configuration import config
from phantom import Grid, LABELS, common_grid, load_ras
from visualization import AXES, NAMES, VIEWS, intensity_ax, sino
from .common import CASES, ENV, read_json

COLORS = {"shepp_logan": "#156d77", "brainweb": "#b34f35"}


def save(fig, output, category, name, *, vector=False):
    folder = output / "figures" / category
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    if vector:
        fig.savefig(folder / f"{name}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def original_and_standardized(output, activities, target):
    fig, axs = plt.subplots(4, 3, figsize=(9.6, 12), layout="constrained")
    for i, name in enumerate(CASES):
        original, source = load_ras(config("phantom")[name]["activity"])
        for j, (image, grid, stage) in enumerate(((original / original.max(), source, "Source"),
                                                   (activities[name], target, "Standardized"))):
            for k, view in enumerate(VIEWS):
                title = f"{NAMES[name]} · {stage}\n{view[0]}" if k == 0 else view[0]
                art = intensity_ax(axs[2 * i + j, k], image, grid, view, title, norm=plt.Normalize(0, 1))
    fig.colorbar(art, ax=axs, label="Activity / original peak (a.u.)", shrink=.64)
    save(fig, output, "phantom", "01_original_and_standardized", vector=True)

    fig, axs = plt.subplots(2, 3, figsize=(9.5, 6.2), layout="constrained")
    for row, name in zip(axs, CASES):
        for i, (ax, view) in enumerate(zip(row, VIEWS)):
            art = intensity_ax(ax, activities[name], target, view, f"{NAMES[name]} · {view[0]}" if i == 0 else view[0],
                               norm=plt.Normalize(0, 1))
    fig.colorbar(art, ax=axs, label="Activity / original peak (a.u.)", shrink=.78)
    save(fig, output, "phantom", "02_common_space_comparison", vector=True)


def brainweb_maps(output, activities, target):
    folder = output / "phantoms" / "brainweb"
    native = nib.load(folder / "native_tissue_labels.nii.gz")
    legacy = np.asarray(native.dataobj)
    labels = np.asarray(nib.load(folder / "tissue_labels.nii.gz").dataobj)
    attenuation = nib.load(folder / "mu_per_mm.nii.gz").get_fdata(dtype=np.float32)
    palette = ListedColormap(["#090910", "#58b8dd", "#c4a181", "#eee5cd", "#d49a40", "#a63d45",
                              "#008c79", "#aeb4c2", "#e04c9a", "#d48458", "#8f73cc", "#8a7d6b"])
    label_norm = BoundaryNorm(np.arange(len(LABELS) + 1) - .5, palette.N)
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.3), layout="constrained")
    panels = [(legacy, Grid(native.shape, native.affine), "Native anatomy (crisp labels)", palette, label_norm),
              (labels, target, "Standardized tissue labels", palette, label_norm),
              (activities["brainweb"], target, "Synthetic PET activity", "inferno", plt.Normalize(0, 1)),
              (labels == 2, target, "Gray matter mask", "gray", plt.Normalize(0, 1)),
              (labels == 3, target, "White matter mask", "gray", plt.Normalize(0, 1)),
              (attenuation, target, "Attenuation map", "magma", plt.Normalize(0, .013))]
    arts = []
    for ax, (data, grid, title, palette_or_name, norm) in zip(axs.flat, panels):
        arts.append(intensity_ax(ax, data, grid, VIEWS[0], title, cmap=palette_or_name, norm=norm))
    fig.colorbar(arts[1], ax=axs[:, :2], ticks=range(len(LABELS)), label="Tissue class index", shrink=.72)
    fig.colorbar(arts[2], ax=axs[0, 2], label="a.u.", shrink=.8)
    fig.colorbar(arts[-1], ax=axs[1, 2], label="mm⁻¹", shrink=.8)
    save(fig, output, "phantom", "03_brainweb_tissue_maps")


def dimensions(output, metadata, target):
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4), layout="constrained")
    positions = np.arange(3)
    for j, name in enumerate(CASES):
        m = metadata[name]["standardized"]
        low, high = np.asarray(m["activity_support_box_ras_mm"])
        y = positions + (j - .5) * .22
        axs[0].hlines(y, low, high, colors=COLORS[name], lw=4, label=NAMES[name])
        axs[0].scatter(m["centroid_ras_mm"], y, facecolor="white", edgecolors=COLORS[name], zorder=3, s=28)
        for x, hi, pos in zip(low, high, y):
            axs[0].text(hi + 3, pos, f"{hi-x:.0f}", va="center", color=COLORS[name], fontsize=8)
    for bound in (-target.fov[0] / 2, target.fov[0] / 2):
        axs[0].axvline(bound, color=".5", linestyle="--", lw=1)
    axs[0].axvline(0, color=".25", linestyle=":", lw=1, label="Rotation center")
    axs[0].set(xlim=(-174, 174), yticks=positions, yticklabels=("R/L", "A/P", "S/I"),
               xlabel="Scanner position (mm)", title="Activity support bounding box")
    axs[0].legend(fontsize=8)
    axs[1].bar([0, 1], [metadata[name]["standardized"]["activity_support_ml"] for name in CASES],
               color=[COLORS[n] for n in CASES], width=.54, label="Activity support")
    axs[1].scatter([1, 1], [metadata["brainweb"]["brain_gm_wm_ml"][1],
                            metadata["brainweb"]["nonbackground_head_ml"][1]], c=["#000000", "#cccccc"],
                   edgecolors="#111111", s=40, zorder=3)
    axs[1].set(xticks=[0, 1], xticklabels=[NAMES[n] for n in CASES], ylabel="Volume (mL)",
               title="Activity, GM+WM and anatomical head")
    axs[1].text(1.08, metadata["brainweb"]["brain_gm_wm_ml"][1], "GM+WM", va="center")
    axs[1].text(1.08, metadata["brainweb"]["nonbackground_head_ml"][1], "Head", va="center")
    axs[1].set_xlim(-.5, 1.65)
    save(fig, output, "phantom", "04_physical_dimensions", vector=True)


def scanner_figures(output, coords, geometry, activities, target):
    endpoints = coords["endpoints_mm"]
    rings = coords["ring_z_mm"]
    det = endpoints[len(rings)//2]
    scanner_color = "#466282"
    fig = plt.figure(figsize=(13, 4.8), layout="constrained")
    trans, axial = fig.add_subplot(131), fig.add_subplot(132)
    oblique = fig.add_subplot(133, projection="3d")
    trans.scatter(det[:, 0], det[:, 1], s=4, c=scanner_color)
    for side in det.reshape(geometry["num_sides"], geometry["endpoints_per_side"], 3):
        half_pitch = (side[1] - side[0]) / 2
        edge = np.stack((side[0] - half_pitch, side[-1] + half_pitch))
        trans.plot(*edge[:, :2].T, color=scanner_color, linewidth=.65, alpha=.6)
    trans.set(xlabel=AXES[0], ylabel=AXES[1], title=f"Transaxial · {geometry['detectors_per_ring']} detector centers", aspect="equal")
    axial.scatter(endpoints[:, ::4, 0].ravel(), endpoints[:, ::4, 2].ravel(), s=2, alpha=.32, c=scanner_color)
    axial.set(xlabel=AXES[0], ylabel=AXES[2], title=f"{len(rings)} rings · {geometry['ring_spacing_mm']:.2f} mm mean pitch", aspect="equal")
    oblique.scatter(*endpoints[:, ::4].reshape(-1, 3).T, c=scanner_color, s=2, alpha=.36)
    oblique.set(xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", title="3D ring centers",
                box_aspect=(3.2, 3.2, 1))
    save(fig, output, "scanner", "05_scanner_geometry", vector=True)

    fig = plt.figure(figsize=(14, 7.2), layout="constrained")
    for j, name in enumerate(CASES):
        x = activities[name]
        color = COLORS[name]
        for k, (_, axis, (h, v)) in enumerate(VIEWS):
            ax = fig.add_subplot(2, 4, j * 4 + k + 1)
            if axis == 2:
                xy = det[:, [h, v]]
            else:
                xy = endpoints[:, ::4, [h, v]].reshape(-1, 2)
            ax.scatter(*xy.T, s=2, color=scanner_color, alpha=.35)
            edge = np.take(x > 0, target.shape[axis] // 2, axis=axis)
            dh, dv = [target.origin[a] + np.arange(target.shape[a]) * target.spacing[a] for a in (h, v)]
            ax.contour(dh, dv, edge.T, levels=[.5], colors=[color], linewidths=.8)
            ax.add_patch(Rectangle((-160, -160), 320, 320, edgecolor=".5", fill=False, linestyle=":"))
            ax.set(xlim=(-420, 420), ylim=(-420, 420), xlabel=AXES[h], ylabel=AXES[v],
                   title=f"{NAMES[name]} · {VIEWS[k][0]}", aspect="equal")
        ax = fig.add_subplot(2, 4, j * 4 + 4, projection="3d")
        surface = (x > 0) & ~binary_erosion(x > 0)
        points = nib.affines.apply_affine(target.affine, np.argwhere(surface)[::20])
        ax.scatter(*endpoints[::2, ::6].reshape(-1, 3).T, s=1, alpha=.15, color=scanner_color)
        ax.scatter(*points.T, s=1, alpha=.55, color=color)
        ax.set(xlim=(-420, 420), ylim=(-420, 420), zlim=(-160, 160), xlabel="x (mm)", ylabel="y (mm)",
               zlabel="z (mm)", title="Activity support in scanner", box_aspect=(2.6, 2.6, 1))
    save(fig, output, "scanner", "06_phantom_scanner_configuration")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    vr_center = np.nanargmin(np.abs(coords["signed_radial_mm"]), axis=1)
    views = np.arange(len(vr_center))
    first = coords["start_crystal"][views, vr_center]
    last = coords["end_crystal"][views, vr_center]
    view = np.argmax(np.abs(det[first, 0] - det[last, 0]))
    axs[0].scatter(endpoints[:, ::6, 0].ravel(), endpoints[:, ::6, 2].ravel(), s=2, color=scanner_color, alpha=.2)
    sign = coords["signed_ring_difference"]
    limit_rd = geometry["max_accepted_ring_difference"]
    for rd, color in zip((0, 1, -8, 15, limit_rd), plt.get_cmap("tab10").colors):
        candidates = np.flatnonzero(sign == rd)
        plane = candidates[np.argmin(np.abs(coords["axial_midpoint_mm"][candidates]))]
        x1 = endpoints[coords["start_ring"][plane], first[view]]
        x2 = endpoints[coords["end_ring"][plane], last[view]]
        axs[0].plot([x1[0], x2[0]], [x1[2], x2[2]], "o-", color=color, ms=3,
                    label=f"Δring {rd:+d} · plane {plane}")
        midpoint = (x1 + x2) / 2
        axs[0].scatter(midpoint[0], midpoint[2], marker="+", color=color, zorder=4)
    axs[0].set(xlabel=AXES[0], ylabel=AXES[2], title="Actual LOR endpoints and axial midpoints", aspect="equal")
    axs[0].legend(fontsize=7, loc="upper left")
    dots = axs[1].scatter(np.arange(len(sign)), coords["axial_midpoint_mm"], c=sign,
                          s=6, cmap="coolwarm", vmin=-limit_rd, vmax=limit_rd)
    axs[1].set(xlabel="VRP plane index", ylabel="Axial midpoint (mm)", title="Span-1 plane ordering")
    fig.colorbar(dots, ax=axs[1], label="End ring − start ring")
    save(fig, output, "scanner", "07_lor_and_plane_geometry", vector=True)

    sensitivity = nib.load(output / "phantoms" / "sensitivity.nii.gz").get_fdata(dtype=np.float32)
    norm = plt.Normalize(0, np.percentile(sensitivity[sensitivity > 0], 99))
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.6), layout="constrained")
    for row, name in zip(axs, CASES):
        for ax, view in zip(row, VIEWS):
            art = intensity_ax(ax, sensitivity, target, view, f"{NAMES[name]} · {view[0]}", cmap="viridis", norm=norm)
            _, axis, (h, v) = view
            xs, ys = [target.origin[a] + np.arange(target.shape[a]) * target.spacing[a] for a in (h, v)]
            ax.contour(xs, ys, np.take(activities[name] > 0, target.shape[axis] // 2, axis=axis).T,
                       levels=[.5], colors=["white"], linewidths=.6)
    fig.colorbar(art, ax=axs, label="Geometric Pᵀ1 (projector units)", shrink=.75)
    save(fig, output, "scanner", "08_sensitivity_coverage", vector=True)


def projection_figures(output, coordinates, geom):
    projections = [np.load(output / "projections" / n / "reference_vrp.npy", mmap_mode="r") for n in CASES]
    planes = geom["example_plane_by_signed_rd"]
    dr = coordinates["signed_ring_difference"]
    midz = coordinates["axial_midpoint_mm"]
    limit_rd = geom["max_accepted_ring_difference"]
    example = [planes[str(rd)] for rd in (0, 1, -1, 8, limit_rd)]
    titles = [f"Δring {dr[p]:+d}, z={midz[p]:g} mm\nPlane {p}" for p in example] + ["Mean · all axial planes"]
    images = [[*[p[..., i] for i in example], p.mean(axis=2)] for p in projections]
    fig, axs = plt.subplots(2, 6, figsize=(15.2, 5.6), layout="constrained")
    norm = plt.Normalize(0, max(np.max(x) for row in images for x in row))
    for row, row_images, name in zip(axs, images, CASES):
        for ax, image, title in zip(row, row_images, titles):
            art = sino(ax, image, title, norm=norm)
        row[0].set_ylabel(NAMES[name] + "\nRadial bin")
    fig.colorbar(art, ax=axs, shrink=.82, label="Line integral (a.u.·mm)")
    save(fig, output, "projection", "09_reference_sinograms")

    groups = (dr == 0, (abs(dr) > 0) & (abs(dr) <= 7), (abs(dr) >= 8) & (abs(dr) <= 15), abs(dr) >= 16)
    labels = ("Direct · Δring 0", "Oblique · |Δring| 1–7", "Oblique · |Δring| 8–15", f"Oblique · |Δring| 16–{limit_rd}")
    group_images = [[] for _ in projections]
    for projection, images_by_group in zip(projections, group_images, strict=True):
        for group in groups:
            frame = np.empty(projection.shape[:2], dtype=np.float64)
            for view in range(projection.shape[0]):
                block = projection[view]
                frame[view] = block[:, group].sum(axis=1, dtype=np.float64) / group.sum()
            images_by_group.append(frame)
    fig, axs = plt.subplots(2, 4, figsize=(12.2, 5.5), layout="constrained")
    norm = plt.Normalize(0, max(float(image.max()) for row in group_images for image in row))
    for row, images, name in zip(axs, group_images, CASES):
        for ax, image, label, group in zip(row, images, labels, groups):
            art = sino(ax, image, f"{label}\n{group.sum()} planes", norm=norm)
        row[0].set_ylabel(NAMES[name] + "\nRadial bin")
    fig.colorbar(art, ax=axs, shrink=.82, label="Mean line integral per plane (a.u.·mm)")
    save(fig, output, "projection", "09b_ring_difference_groups", vector=True)

    simulation = config("simulation")
    frame_counts = [round(v * simulation["reference_true_rate_counts_per_s"])
                    for v in simulation["frame_durations_s"]]
    center = planes["0"]
    fig, axs = plt.subplots(2, 6, figsize=(15.2, 5.6), layout="constrained")
    packages = [np.load(output / "projections" / n / "display_planes.npz", allow_pickle=False) for n in CASES]
    expected = [p[..., center] * (frame_counts[-1] / p.sum(dtype=np.float64)) for p in projections]
    for j, count in enumerate([None, *frame_counts]):
        imgs = expected if count is None else [v[f"count_{count}"] for v in packages]
        norm = PowerNorm(.55, vmin=0, vmax=max(float(x.max()) for x in imgs))
        for i, (ax, image) in enumerate(zip(axs[:, j], imgs)):
            title = f"Expected · {frame_counts[-1]:,}" if count is None else f"Poisson · {count:,}"
            art = sino(ax, image, title, norm=norm)
            if j == 0:
                ax.set_ylabel(NAMES[CASES[i]] + "\nRadial bin")
        fig.colorbar(art, ax=axs[:, j], shrink=.62, label="Counts/bin")
    fig.suptitle(f"Matched direct plane {center} · Δring 0 · axial midpoint {midz[center]:g} mm")
    save(fig, output, "projection", "10_count_dependent_sinograms")
    for package in packages:
        package.close()


def count_figures(output):
    with (output / "reports" / "count_statistics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {name: [r for r in rows if r["phantom"] == name] for name in CASES}
    cols = plt.get_cmap("viridis")(np.linspace(.14, .83, len(data[CASES[0]])))
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for row, name in zip(axs, CASES):
        counts = [int(r["target_count"]) for r in data[name]]
        for count, color in zip(counts, cols):
            path = output / "projections" / name / f"count_{count}_profiles.npz"
            with np.load(path) as profile:
                bins, histogram = profile["count_histogram_bin"], profile["count_histogram"]
            row[0].step(bins, histogram, where="mid", label=f"{count:,}", color=color)
        row[0].set(yscale="log", xlabel="Observed counts/bin", ylabel="Number of bins",
                   title=f"{NAMES[name]} · Counts histogram")
        row[0].legend(fontsize=7)

        categories = ("geometrically_invalid_bins", "valid_noise_free_zero_bins", "poisson_zero_bins_given_positive_mean", "occupied_bins")
        labels = ("Invalid geometry", "Valid, λ=0", "Poisson zeros", "Occupied")
        heights = np.array([[int(r[k]) for r in data[name]] for k in categories], dtype=float)
        heights /= heights.sum(axis=0)
        row[1].stackplot(counts, heights, labels=labels, colors=["#7d7d83", "#a7b6ce", "#dc9d65", "#197278"])
        row[1].set(xscale="log", ylim=(0, 1), xlabel="Expected total counts", ylabel="Bin fraction", title="Sparsity by cause")
        row[1].legend(fontsize=7, loc="upper right")
        for key, label, line in (("expected_per_total_bin", "Expected / all bins", "-"),
                                 ("expected_per_valid_bin", "Expected / valid bins", ":"),
                                 ("mean_per_occupied_bin", "Observed / occupied bins", "--")):
            row[2].plot(counts, [float(r[key]) for r in data[name]], marker="o", linestyle=line, label=label)
        row[2].set(xscale="log", yscale="log", xlabel="Expected total counts", ylabel="Counts per bin",
                   title="Expected and observed counts per bin")
        row[2].legend(fontsize=7)
    save(fig, output, "count_statistics", "11_count_distribution_and_sparsity", vector=True)

    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.5), layout="constrained")
    for name, row in zip(CASES, axs):
        for i, (entry, color) in enumerate(zip(data[name], cols)):
            count = int(entry["target_count"])
            with np.load(output / "projections" / name / f"count_{count}_profiles.npz") as p:
                for ax, xkey, ykey, xlabel in zip(row,
                       ("physical_radial_bin_centers_mm", "angular_view_deg", "axial_midpoint_mm"),
                       ("physical_radial_counts", "angular_view_counts", "axial_counts"),
                       ("Signed radial coordinate (mm)", "Central view angle (°)", "Axial midpoint (mm)")):
                    order = np.argsort(p[xkey])
                    ax.plot(p[xkey][order], p[ykey][order] / int(entry["observed_total"]), label=f"{count:,}",
                            color=color, lw=1)
                    ax.set(xlabel=xlabel, ylabel="Observed count fraction")
        row[0].set_ylabel(NAMES[name] + "\nObserved count fraction")
        row[-1].legend(fontsize=7)
    save(fig, output, "count_statistics", "13_count_profiles", vector=True)


def motion_figures(output, grid, metadata):
    with (output / "reports" / "motion_convention.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    import ast
    poses = ("reference", "translation_X", "translation_Y", "translation_Z",
             "rotation_X", "rotation_Y", "rotation_Z")
    labels = ("Reference", "Translation +6 mm X", "Translation +6 mm Y", "Translation +6 mm Z",
              "Rotation +5° X", "Rotation +5° Y", "Rotation +5° Z")
    for name in CASES:
        saved = np.load(output / "phantoms" / name / "motion_convention_slices.npz", allow_pickle=False)
        fig, axs = plt.subplots(len(poses), 3, figsize=(9.2, 16), layout="constrained")
        reference = np.asarray(metadata[name]["standardized"]["centroid_ras_mm"])
        for row, pose, label in zip(axs, poses, labels):
            row_data = next(r for r in rows if r["phantom"] == name and r["pose"] == pose)
            actual = np.asarray(ast.literal_eval(row_data["centroid_mm"]))
            for i, (ax, view) in enumerate(zip(row, VIEWS)):
                art = intensity_ax(ax, saved[f"{pose}_{view[1]}"], grid, view, f"{label} · {view[0]}" if i == 0 else view[0],
                                   norm=plt.Normalize(0, 1), limit=135)
                h, v = view[2]
                ax.scatter(0, 0, marker="+", c="white", s=20)
                ax.scatter(actual[h], actual[v], facecolor="#85dbe8", edgecolor="black", s=16, lw=.5)
                if pose != "reference":
                    ax.annotate("", xy=[actual[h], actual[v]], xytext=[reference[h], reference[v]],
                                arrowprops={"arrowstyle": "->", "color": "#85dbe8", "lw": .8})
        fig.colorbar(art, ax=axs, shrink=.62, label="Activity / original peak (a.u.)")
        fig.suptitle(NAMES[name] + " · Rotation origin (+) and projected activity centroid (●)")
        save(fig, output, "motion_convention", f"12_motion_convention_{name}")
        saved.close()


def render(output):
    target = common_grid()
    activities = {n: nib.load(output / "phantoms" / n / "activity.nii.gz").get_fdata(dtype=np.float32) for n in CASES}
    metadata = {n: read_json(output / "phantoms" / n / "metadata.json") for n in CASES}
    coordinates = np.load(output / "reports" / "detector_and_vrp_coordinates.npz", allow_pickle=False)
    geom = read_json(output / "reports" / "geometry.json")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    original_and_standardized(output, activities, target)
    brainweb_maps(output, activities, target)
    dimensions(output, metadata, target)
    scanner_figures(output, coordinates, geom, activities, target)
    projection_figures(output, coordinates, geom)
    count_figures(output)
    motion_figures(output, target, metadata)
    coordinates.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ENV)
    render(parser.parse_args().output)
