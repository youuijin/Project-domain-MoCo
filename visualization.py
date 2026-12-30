"""Shared image slices and plots for phantom, motion and reconstruction workflows."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import affine_transform, gaussian_filter

NAMES = {"shepp_logan": "Modified Shepp–Logan", "brainweb": "BrainWeb 04"}
COLORS = {"shepp_logan": "#156d77", "brainweb": "#b34f35"}
VIEWS = (("Axial", 2, (0, 1)), ("Coronal", 1, (0, 2)), ("Sagittal", 0, (1, 2)))
AXES = ("x (mm; +R)", "y (mm; +A)", "z (mm; +S)")
DIRECTION_PAIRS = (("L", "R"), ("P", "A"), ("I", "S"))


def save_comparison(path, volumes, spacing, brainweb):
    from matplotlib import pyplot as plt

    vmax = max(float(np.percentile(np.concatenate([v.ravel() for v in volumes.values()]), 99.5)), 1e-12)
    fig, axes = plt.subplots(3, len(volumes), figsize=(10, 9), layout="constrained")
    for row, (name, section) in enumerate(zip(("Sagittal", "Coronal", "Axial"), range(3))):
        horizontal, vertical = [axis for axis in range(3) if axis != section]
        for col, (label, volume) in enumerate(volumes.items()):
            cut = np.take(volume, volume.shape[section] // 2, axis=section)
            if brainweb and 1 in (horizontal, vertical):
                cut = np.flip(cut, axis=(horizontal, vertical).index(1))
            ax = axes[row, col]
            ax.imshow(cut.T, cmap="gray", origin="lower", vmin=0, vmax=vmax,
                      aspect=spacing[vertical] / spacing[horizontal])
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(name)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.savefig(path, dpi=150)
    plt.close(fig)

def save_coronal_residuals(path, truth, volumes, spacing):
    """Show the central coronal images and signed GT-minus-reconstruction residuals."""
    from matplotlib import pyplot as plt

    middle = truth.shape[1] // 2
    target = truth[:, middle, :].T
    sections = {"Ground truth": target}
    sections.update({label: volume[:, middle, :].T for label, volume in volumes.items()})
    residuals = {label: target - section for label, section in sections.items()}
    vmax = max(float(np.percentile(np.stack(list(sections.values())), 99.5)), 1e-12)
    residual_max = max(float(np.max(np.abs(list(residuals.values())))), 1e-12)
    fig, axes = plt.subplots(2, len(sections), figsize=(2.65 * len(sections) + 0.8, 5.4), layout="constrained")
    aspect = spacing[2] / spacing[0]
    for column, (label, section) in enumerate(sections.items()):
        top, bottom = axes[:, column]
        image = top.imshow(section, cmap="gray", origin="lower", vmin=0, vmax=vmax, aspect=aspect)
        error = bottom.imshow(residuals[label], cmap="RdBu_r", origin="lower",
                              vmin=-residual_max, vmax=residual_max, aspect=aspect)
        top.set_title(label, fontsize=10)
        for ax in (top, bottom):
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Coronal slice")
    axes[1, 0].set_ylabel("GT − image")
    fig.colorbar(image, ax=axes[0], label="Scaled activity / s", shrink=0.82, extend="max")
    fig.colorbar(error, ax=axes[1], label="Signed difference / s", shrink=0.82)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_progress_gif(path, images, progress, slice_mm, *, brainweb=False):
    """Show each count-normalized checkpoint beside the fixed final reconstruction."""
    positive = images[-1][images[-1] > 0]
    vmax = float(np.percentile(positive, 99.5)) if positive.size else 1.0
    size = 300

    def render(array):
        oriented = array.T if brainweb else array.T[::-1]
        pixels = np.uint8(np.clip(oriented / vmax, 0, 1) * 255)
        height, width = pixels.shape
        scale = size / max(width, height)
        tile_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return Image.fromarray(pixels).resize(tile_size, Image.Resampling.BILINEAR)

    final = render(images[-1])
    font = ImageFont.load_default(size=16)
    frames = []
    for image, record in zip(images, progress):
        canvas = Image.new("RGB", (636, 402), "#171b23")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), f"List-mode FBP   |   axial z = {slice_mm:g} mm", font=font, fill="white")
        draw.text((12, 38), f"{record['time_s']:.3f} s   |   "
                  f"{record['events_in_slab']:,} in slab / {record['events_received']:,} received", fill="white")
        for left, tile, label in ((12, render(image), "Cumulative FBP"), (324, final, "Final FBP")):
            canvas.paste(tile, (left + (size - tile.width) // 2, 62 + (size - tile.height) // 2))
            draw.text((left + size // 2, 369), label, anchor="mt", fill="white")
        draw.text((12, 387), "Shared display window, normalized to the final count level", fill="#b8c2cf")
        frames.append(canvas)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[190] * (len(frames) - 1) + [1200], loop=0)


def intensity_ax(ax, image, grid, view, title=None, *, cmap="inferno", norm=None, limit=160, labels=True):
    label, axis, (h, v) = view
    index = int(np.clip(np.rint(-grid.origin[axis] / grid.spacing[axis]), 0, grid.shape[axis] - 1))
    image = image if image.ndim == 2 else np.take(image, index, axis=axis)
    low = grid.origin - grid.spacing / 2
    high = low + grid.fov
    artist = ax.imshow(image.T, origin="lower", extent=(low[h], high[h], low[v], high[v]),
                       cmap=cmap, norm=norm, interpolation="nearest")
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    if title:
        ax.set_title(title)
    if labels:
        ax.set(xlabel=AXES[h], ylabel=AXES[v])
        ax.text(.04, .94, DIRECTION_PAIRS[h][0], transform=ax.transAxes, color="white", va="top", weight="bold")
        ax.text(.96, .94, DIRECTION_PAIRS[h][1], transform=ax.transAxes, color="white", va="top", ha="right", weight="bold")
    return artist


def sino(ax, data, title, *, norm):
    art = ax.imshow(data.T, origin="lower", aspect="auto", cmap="magma", norm=norm, interpolation="nearest")
    ax.set(title=title, xlabel="View index", ylabel="Radial bin")
    return art


def _activity_image(path):
    return nib.as_closest_canonical(nib.load(path))


GIF_AXES = (("R", "#ff8278"), ("A", "#90e2a4"), ("S", "#8bbeff"))
REFERENCE_COLOR = "#ffd373"


def _dashed_line(draw, start, end, color):
    start = np.asarray(start)
    delta = np.asarray(end) - start
    length = np.linalg.norm(delta)
    for distance in np.arange(0, length, 8):
        a = start + delta * (distance / length)
        b = start + delta * (min(distance + 4, length) / length)
        draw.line((*a, *b), fill=color)


def _outline(mask, size):
    image = Image.fromarray(mask).convert("L").resize(size, Image.Resampling.NEAREST)
    return ImageChops.subtract(image, image.filter(ImageFilter.MinFilter(3)))


def _save_gif(path, images, durations):
    # Reserve the guide colors and share a palette so the guides do not flicker.
    fixed_colors = [color for _, color in GIF_AXES] + [REFERENCE_COLOR, "white", "#171b23"]
    n = 256 - len(fixed_colors)
    colors = images[0].quantize(colors=n).getpalette()[:3 * n]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors + [value for color in fixed_colors for value in ImageColor.getrgb(color)])
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def _slice_frame(volume, reference, spacing, low, high, origin, vmax, threshold, label):
    tile = 224
    canvas = Image.new("RGB", (tile * 3, tile + 76), "#171b23")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), label, fill="white", font=ImageFont.load_default(size=16))
    for axis, name in enumerate(("Sagittal", "Coronal", "Axial")):
        axes = [i for i in range(3) if i != axis]
        index = [slice(lo, hi) for lo, hi in zip(low, high)]
        index[axis] = volume.shape[axis] // 2
        index = tuple(index)
        pixels = np.uint8(np.clip(volume[index].T[::-1] / vmax, 0, 1) * 255)
        physical_size = (high - low)[axes] * spacing[axes]
        width, height = np.maximum(1, np.rint(tile * physical_size / physical_size.max())).astype(int)
        image = Image.fromarray(pixels).resize((width, height), Image.Resampling.BILINEAR)
        left = axis * tile + (tile - width) // 2
        top = 32 + (tile - height) // 2
        canvas.paste(image, (left, top))
        outline = _outline(reference[index].T[::-1] >= threshold, (width, height))
        canvas.paste(REFERENCE_COLOR, (left, top, left + width, top + height), outline)

        h, v = axes
        x = left + (origin[h] - low[h] + 0.5) * width / (high[h] - low[h]) - 0.5
        y = top + (high[v] - origin[v] - 0.5) * height / (high[v] - low[v]) - 0.5
        h_name, h_color = GIF_AXES[h]
        v_name, v_color = GIF_AXES[v]
        if top <= y < top + height:
            _dashed_line(draw, (left, y), (left + width - 1, y), h_color)
            draw.text((left + width - 2, y - 2), h_name, anchor="rb", fill=h_color, stroke_width=1, stroke_fill="black")
        if left <= x < left + width:
            _dashed_line(draw, (x, top + height - 1), (x, top), v_color)
            draw.text((x + 3, top + 2), v_name, anchor="lt", fill=v_color, stroke_width=1, stroke_fill="black")
        draw.text((axis * tile + tile // 2, tile + 36), name, anchor="mt", fill="white")
    draw.text((12, tile + 56), "Gold outline: frame 000", fill=REFERENCE_COLOR)
    return canvas


def _surface_frame(volume, matrix, offset, threshold, label, axes, reference_outline):
    size = 144
    rotated = affine_transform(
        volume, matrix, offset, output_shape=(size, size, size), order=1, prefilter=False
    )
    # The first threshold crossing on each camera ray is the visible exterior.
    hits = rotated >= threshold
    visible = hits.any(axis=2)
    first = hits.argmax(axis=2)
    depth = first.astype(np.float32)
    above = np.take_along_axis(rotated, first[..., None], axis=2)[..., 0]
    below = np.take_along_axis(rotated, np.maximum(first - 1, 0)[..., None], axis=2)[..., 0]
    depth -= np.divide(above - threshold, above - below, out=np.zeros_like(depth), where=first > 0)
    weights = gaussian_filter(visible.astype(np.float32), 1.2)
    depth = np.divide(
        gaussian_filter(depth * visible, 1.2), weights,
        out=np.zeros_like(depth), where=weights > 0,
    )
    dy, dx = np.gradient(depth)
    light = np.clip((1 - 0.45 * dx - 0.55 * dy) / np.sqrt(1 + dx**2 + dy**2), 0, 1)
    shade = (0.28 + 0.65 * light + 0.07 * (1 - depth / size))[:, :, None]
    pixels = np.where(visible[:, :, None], shade * [145, 203, 224], [23, 27, 35])
    image = Image.fromarray(pixels.astype(np.uint8)).resize((360, 360), Image.Resampling.BILINEAR)
    if reference_outline is None:
        reference_outline = _outline(visible, image.size)
    image.paste(REFERENCE_COLOR, (0, 0, *image.size), reference_outline)
    draw = ImageDraw.Draw(image)
    for (start, end), (name, color) in zip(axes, GIF_AXES):
        _dashed_line(draw, start, end, color)
        if all(8 <= value < 352 for value in end):
            draw.text(end, name, anchor="mm", fill=color, stroke_width=1, stroke_fill="black")
    canvas = Image.new("RGB", (360, 414), "#171b23")
    canvas.paste(image, (0, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), label, fill="white", font=ImageFont.load_default(size=16))
    draw.text((12, 393), "Gold outline: frame 000", fill=REFERENCE_COLOR)
    return canvas, reference_outline


def write_motion_gifs(run_dir):
    """Write both GIFs with a common view, framing and intensity scale across time."""
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    paths = [run_dir / "nifti" / f"frame_{i:03d}_activity.nii.gz" for i in range(len(metadata["poses"]))]
    first = _activity_image(paths[0])
    reference = np.asanyarray(first.dataobj)
    spacing = np.asarray(first.header.get_zooms())
    origin = nib.affines.apply_affine(np.linalg.inv(first.affine), np.zeros(3))
    vmax = max(float(reference.max()), float(np.finfo(np.float32).eps))
    threshold = 0.03 * vmax
    low = np.array(first.shape)
    high = np.zeros(3, dtype=int)
    for path in paths:
        mask = np.asanyarray(_activity_image(path).dataobj) >= threshold
        for axis in range(3):
            extent = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
            if extent.size:
                low[axis] = min(low[axis], extent[0])
                high[axis] = max(high[axis], extent[-1] + 1)
    if (high <= low).any():
        low, high = np.zeros(3, dtype=int), np.array(first.shape)
    margin = np.ceil(8 / spacing).astype(int)
    low = np.maximum(0, low - margin)
    high = np.minimum(first.shape, high + margin)

    # Columns map image rows, columns and inward depth to a fixed oblique RAS camera.
    inward = np.array([-1.0, 2.0, -0.8])
    inward /= np.linalg.norm(inward)
    right = np.cross(inward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(inward, right)
    camera = np.column_stack((down, right, inward))
    field = max(np.abs(camera).T @ ((high - low) * spacing))
    matrix = camera * (field / 140) / spacing[:, None]
    offset = (low + high - 1) / 2 - matrix @ np.full(3, 71.5)
    # Project the scanner origin and three fixed physical axis directions into the camera.
    camera_origin = np.linalg.solve(matrix, origin - offset)
    half_axes = np.linalg.solve(matrix, np.diag((0.32 * field) / spacing))
    axis_points = np.stack((camera_origin[:, None] - half_axes, camera_origin[:, None] + half_axes))
    surface_axes = axis_points[:, [1, 0], :].transpose(2, 0, 1)
    surface_axes = (surface_axes + 0.5) * (360 / 144)

    times = metadata.get("frame_times_s")
    if times is None or len(paths) == 1:
        durations = 250
    else:
        intervals = np.diff(times)
        durations = np.clip(np.rint(np.r_[intervals, intervals[-1]] * 1000), 10, 655350).astype(int).tolist()
    slices, surfaces = [], []
    reference_outline = None
    for index, path in enumerate(paths):
        volume = np.asanyarray(_activity_image(path).dataobj)
        label = f"Frame {index:03d}"
        if times is not None:
            label += f"   t = {times[index]:.2f} s"
        slices.append(_slice_frame(volume, reference, spacing, low, high, origin, vmax, threshold, label))
        surface, reference_outline = _surface_frame(
            volume, matrix, offset, threshold, label, surface_axes, reference_outline
        )
        surfaces.append(surface)

    for filename, images in (("motion_slices.gif", slices), ("motion_surface.gif", surfaces)):
        _save_gif(run_dir / filename, images, durations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    write_motion_gifs(args.run_dir)
