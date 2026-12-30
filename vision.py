"""Public-specification Biograph Vision 600 detector tables and batched VRP projector."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


@dataclass(frozen=True)
class VisionConfig:
    model: str = "vision600"
    inner_radius_mm: float = 410.0
    interaction_depth_mm: float = 7.0
    num_sides: int = 38
    endpoints_per_side: int = 20
    lor_spacing_mm: float = 3.2
    num_rings: int = 80
    rings_per_row: int = 10
    axial_center_extent_mm: float = 260.0
    max_ring_difference: int = 79
    radial_bins: int = 520

    @property
    def radius_mm(self):
        return self.inner_radius_mm + self.interaction_depth_mm

    @property
    def ring_spacing_mm(self):
        return self.axial_center_extent_mm / (self.num_rings - 1)


def detector_centers(blocks, crystals, pitch, radius):
    angle = np.arange(blocks) * (2 * np.pi / blocks)
    normal = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    tangent = np.stack((-np.sin(angle), np.cos(angle)), axis=1)
    local = (np.arange(crystals) - (crystals - 1) / 2) * pitch
    return (radius * normal[:, None] + local[None, :, None] * tangent[:, None]).reshape(-1, 2)


def detector_pairs(slots, radial_bins):
    # Interleaved STIR non-arc-corrected detector pairs, with one virtual slot per Vision block.
    view = np.arange(slots // 2)[:, None]
    radial = np.arange(radial_bins) - radial_bins // 2
    return (view + radial // 2) % slots, (view - (radial + 1) // 2 + slots // 2) % slots


def detector_tables(scanner):
    real = scanner.endpoints_per_side
    per_block = real + 1
    xy = detector_centers(scanner.num_sides, real, scanner.lor_spacing_mm, scanner.radius_mm)
    first, second = detector_pairs(scanner.num_sides * per_block, scanner.radial_bins)
    valid = (first % per_block < real) & (second % per_block < real)
    first, second = (
        np.where(valid, index // per_block * real + index % per_block, -1).astype(np.int32)
        for index in (first, second)
    )
    ring = np.arange(scanner.num_rings)
    row = ring // scanner.rings_per_row
    z = ring * scanner.lor_spacing_mm
    z += row * ((scanner.axial_center_extent_mm - z[-1]) / row[-1])
    return xy.astype(np.float32), (z - z.mean()).astype(np.float32), first, second, valid


class VisionLORDescriptor:
    view_axis_num = 0

    def __init__(self, xp, device, scanner):
        self.xp, self.device = xp, device
        xy, z, first, last, valid = detector_tables(scanner)
        ring = np.arange(scanner.num_rings, dtype=np.int32)
        starts, ends = np.meshgrid(ring, ring, indexing="ij")
        accepted = np.abs(ends - starts) <= scanner.max_ring_difference
        self.start_plane_index = starts[accepted]
        self.end_plane_index = ends[accepted]
        self.start_in_ring_index, self.end_in_ring_index = first, last
        self.valid = valid
        endpoints = np.empty((len(z), len(xy), 3), dtype=np.float32)
        endpoints[..., :2] = xy
        endpoints[..., 2] = z[:, None]
        self.scanner = SimpleNamespace(all_lor_endpoints=endpoints.reshape(-1, 3),
                                       ring_positions=z, num_lor_endpoints_per_ring=len(xy))
        self.endpoints = xp.asarray(endpoints, device=device)
        self.start_ring = xp.asarray(self.start_plane_index, device=device)
        self.end_ring = xp.asarray(self.end_plane_index, device=device)
        self.num_views, self.num_rad = valid.shape
        self.num_planes = len(self.start_plane_index)

    def coordinates(self, views, radial, planes):
        xp = self.xp
        start_crystal = xp.asarray(self.start_in_ring_index[views, radial], device=self.device)
        end_crystal = xp.asarray(self.end_in_ring_index[views, radial], device=self.device)
        return (xp.ascontiguousarray(self.endpoints[self.start_ring[planes], start_crystal]),
                xp.ascontiguousarray(self.endpoints[self.end_ring[planes], end_crystal]))

    def get_lor_coordinates(self, views=None):
        from projection import to_numpy

        views = np.arange(self.num_views) if views is None else to_numpy(views)
        view, radial = np.broadcast_arrays(views[:, None], np.arange(self.num_rad))
        planes = self.xp.arange(self.num_planes, device=self.device)
        start, end = self.coordinates(view[..., None], radial[..., None], planes)
        valid = self.xp.asarray(self.valid[views, :, None, None], device=self.device)
        return self.xp.where(valid, start, 0), self.xp.where(valid, end, 0)


class VisionProjector:
    """Project VRP view batches with bounded endpoint allocations."""

    view_batch_size = 2
    tof = False

    def __init__(self, xp, device, scanner, shape, spacing, origin):
        self.xp, self.device = xp, device
        self.in_shape = tuple(shape)
        self.voxel_size = xp.asarray(np.asarray(spacing, dtype=np.float32), device=device)
        if origin is None:
            origin = -0.5 * (np.asarray(shape) - 1) * np.asarray(spacing)
        self.img_origin = xp.asarray(origin, dtype=xp.float32, device=device)
        self.spacing = tuple(spacing)
        self.lor_descriptor = VisionLORDescriptor(xp, device, scanner)
        self.views = np.arange(self.lor_descriptor.num_views)

    @property
    def out_shape(self):
        desc = self.lor_descriptor
        return len(self.views), desc.num_rad, desc.num_planes

    def batches(self):
        for start in range(0, len(self.views), self.view_batch_size):
            yield slice(start, min(start + self.view_batch_size, len(self.views)))

    def batch_operator(self, section, selected=None):
        from projection import make_lor_projector

        xp, desc = self.xp, self.lor_descriptor
        views = self.views[section]
        local_view, radial = np.nonzero(desc.valid[views])
        if selected is None:
            planes = xp.arange(desc.num_planes, device=self.device)
            start, end = desc.coordinates(views[local_view, None], radial[:, None], planes)
        else:
            offset, planes = np.divmod(selected, desc.num_planes)
            start, end = desc.coordinates(views[local_view[offset]], radial[offset],
                                          xp.asarray(planes, device=self.device))
        operator = make_lor_projector(start.reshape(-1, 3), end.reshape(-1, 3),
                                      self.in_shape, self.spacing, self.img_origin)
        return operator, local_view, radial

    def forward_into(self, image, output):
        from projection import to_numpy

        xp = self.xp
        image = xp.asarray(image, dtype=xp.float32, device=self.device)
        for section in self.batches():
            operator, view, radial = self.batch_operator(section)
            block = xp.zeros((len(self.views[section]), *self.out_shape[1:]), dtype=xp.float32, device=self.device)
            block[view, radial] = operator(image).reshape(len(view), -1)
            output[section] = to_numpy(block) if isinstance(output, np.ndarray) else block
        return output

    def __call__(self, image):
        return self.forward_into(image, self.xp.empty(self.out_shape, dtype=self.xp.float32, device=self.device))

    def adjoint(self, data=None):
        xp = self.xp
        image = xp.zeros(self.in_shape, dtype=xp.float32, device=self.device)
        for section in self.batches():
            operator, view, radial = self.batch_operator(section)
            if data is None:
                values = xp.ones(operator.out_shape, dtype=xp.float32, device=self.device)
            else:
                values = xp.asarray(data[section][view, radial].ravel(), dtype=xp.float32, device=self.device)
            image += operator.adjoint(values)
        return image

    def convert_sinogram_to_listmode(self, counts):
        flat = np.flatnonzero(counts)
        start, end = self.expand_bins(flat, counts.ravel()[flat])
        return start, end, None

    def expand_bins(self, flat, counts):
        xp, desc = self.xp, self.lor_descriptor
        line, plane = np.divmod(flat, desc.num_planes)
        section, radial = np.divmod(line, desc.num_rad)
        if not desc.valid[self.views[section], radial].all():
            raise ValueError("Counts reference virtual detector slots")
        start, end = desc.coordinates(self.views[section], radial, xp.asarray(plane, device=self.device))
        repeats = xp.asarray(counts, dtype=xp.int64, device=self.device)
        return xp.repeat(start, repeats, axis=0), xp.repeat(end, repeats, axis=0)

    def bin_endpoints(self, start, end):
        desc = self.lor_descriptor
        n = desc.scanner.num_lor_endpoints_per_ring
        start_ring, start = np.divmod(start, n)
        end_ring, end = np.divmod(end, n)
        vr = np.full((n, n), -1, dtype=np.int32)
        view, radial = np.nonzero(desc.valid)
        vr[desc.start_in_ring_index[view, radial], desc.end_in_ring_index[view, radial]] = view * desc.num_rad + radial
        reverse = vr[start, end] < 0
        index = np.where(reverse, vr[end, start], vr[start, end])
        start_ring, end_ring = np.where(reverse, end_ring, start_ring), np.where(reverse, start_ring, end_ring)
        plane_table = np.full((len(desc.scanner.ring_positions),) * 2, -1, dtype=np.int32)
        plane_table[desc.start_plane_index, desc.end_plane_index] = np.arange(desc.num_planes)
        plane = plane_table[start_ring, end_ring]
        if np.any(index < 0) or np.any(plane < 0):
            raise ValueError("An event is outside accepted Vision detector pairs")
        counts = np.zeros(self.out_shape, dtype=np.int32)
        np.add.at(counts.reshape(-1, desc.num_planes), (index, plane), 1)
        return counts
