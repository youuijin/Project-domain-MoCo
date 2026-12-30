"""Sinogram pooling and approximate axial-slab list-mode rebinning."""

import numpy as np


def group_bins(sinogram, width):
    """Sum neighbouring views and radial bins, keeping each axial plane separate."""
    grouped = np.add.reduceat(sinogram, np.arange(0, sinogram.shape[0], width), axis=0)
    return np.add.reduceat(grouped, np.arange(0, sinogram.shape[1], width), axis=1)


def rebin_axial_events(events, slice_mm, slab_mm, radial_step_mm, num_views):
    """Return axial-slab events and their parallel-beam radial/view bins."""
    midpoint_z = (events["start_mm"][:, 2] + events["end_mm"][:, 2]) / 2
    selected = np.flatnonzero(np.abs(midpoint_z - slice_mm) <= slab_mm / 2)
    start = events["start_mm"][selected, :2].astype(np.float64)
    direction = events["end_mm"][selected, :2] - start
    angle = np.mod(np.arctan2(direction[:, 0], -direction[:, 1]), np.pi)
    distance = start[:, 0] * np.cos(angle) + start[:, 1] * np.sin(angle)
    radial = np.rint(distance / radial_step_mm).astype(int)
    views = np.minimum((angle * (num_views / np.pi)).astype(int), num_views - 1)
    return selected, radial, views
