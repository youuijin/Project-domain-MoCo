"""3D non-TOF PET projection with a regular-polygon scanner."""

from dataclasses import dataclass
from functools import lru_cache
import os

from array_api_compat import device as array_device
import numpy as np

from vision import VisionConfig, VisionProjector


@lru_cache(maxsize=1)
def compute_backend():
    """Choose CuPy only after the installed CUDA projector can run both directions."""
    import array_api_compat.numpy as cpu

    mode = os.environ.get("PROJECTION_MOCO_DEVICE", "auto")
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("PROJECTION_MOCO_DEVICE must be auto, cpu, or cuda")
    if mode == "cpu":
        return cpu, "cpu", "CPU arrays requested"

    try:
        import array_api_compat.cupy as gpu
        from cupy.cuda import Device
        from cupy.cuda.compiler import CompileException
        from cupy.cuda.runtime import CUDARuntimeError
    except (ImportError, OSError) as error:
        reason = str(error)
    else:
        from parallelproj.projectors import ListmodePETProjector

        try:
            device = Device()
            start = gpu.asarray([[-2, 0, 0]], dtype=gpu.float32, device=device)
            end = gpu.asarray([[2, 0, 0]], dtype=gpu.float32, device=device)
            projector = ListmodePETProjector(start, end, (3, 3, 3), (1, 1, 1))
            image = gpu.ones(projector.in_shape, dtype=gpu.float32, device=device)
            if not bool(gpu.any(projector.adjoint(projector(image)) > 0)):
                raise RuntimeError("the CUDA projector probe returned zero sensitivity")
            return gpu, device, f"CUDA device {device.id}"
        except (CompileException, CUDARuntimeError, OSError, RuntimeError, ValueError) as error:
            reason = str(error)

    if mode == "cuda":
        raise ValueError(f"Cannot use CUDA reconstruction: {reason}")
    return cpu, "cpu", reason


def to_numpy(array):
    """Transfer CUDA arrays explicitly at NumPy and file I/O boundaries."""
    if hasattr(array, "__cuda_array_interface__"):
        return array.get()
    return np.asarray(array)


def compute_backend_name():
    """Report the selected array backend and legacy hybrid projection mode."""
    _, device, _ = compute_backend()
    if device != "cpu":
        return f"cuda:{device.id}"
    import parallelproj

    backend = getattr(parallelproj, "backend", None)
    if getattr(backend, "num_visible_cuda_devices", 0) > 0:
        return "hybrid"
    return "cpu"


@dataclass(frozen=True)
class ScannerConfig:
    # Transaxial geometry from ParallelProj/make_2D_dataset_wo_contam.py.
    radius_mm: float = 335.0
    num_sides: int = 56
    endpoints_per_side: int = 8
    lor_spacing_mm: float = 4.0625
    radial_trim: int = 52
    # Coarse axial sampling for initial experiments.
    num_rings: int = 33
    ring_spacing_mm: float = 8.0
    max_ring_difference: int = 2


def make_projector(image_shape, voxel_size_mm, scanner=None, *, image_origin_mm=None):
    """Build a projector from an (x0, x1, x2) image to a (view, radial, plane) sinogram."""
    from parallelproj import pet_lors, pet_scanners, projectors
    scanner = configured_scanner() if scanner is None else scanner
    xp, device, _ = compute_backend()
    if isinstance(scanner, VisionConfig):
        return VisionProjector(xp, device, scanner, image_shape, voxel_size_mm, image_origin_mm)

    if not 0 <= scanner.max_ring_difference < scanner.num_rings:
        raise ValueError("max_ring_difference must be between zero and num_rings - 1")

    ring_positions = (
        xp.arange(scanner.num_rings, dtype=xp.float32, device=device) - (scanner.num_rings - 1) / 2
    ) * scanner.ring_spacing_mm
    geometry = pet_scanners.RegularPolygonPETScannerGeometry(
        xp,
        device,
        radius=scanner.radius_mm,
        num_sides=scanner.num_sides,
        num_lor_endpoints_per_side=scanner.endpoints_per_side,
        lor_spacing=scanner.lor_spacing_mm,
        ring_positions=ring_positions,
        symmetry_axis=2,
    )
    # Since 2.x the axial layout is specified through a Michelogram.
    if hasattr(pet_lors, "Michelogram"):
        axial_layout = {
            "michelogram": pet_lors.Michelogram(
                scanner.num_rings, scanner.max_ring_difference, span=1
            )
        }
    else:
        axial_layout = {"max_ring_difference": scanner.max_ring_difference}
    lor_descriptor = pet_lors.RegularPolygonPETLORDescriptor(
        geometry,
        radial_trim=scanner.radial_trim,
        sinogram_order=pet_lors.SinogramSpatialAxisOrder.VRP,
        **axial_layout,
    )
    return projectors.RegularPolygonPETProjector(
        lor_descriptor,
        img_shape=tuple(image_shape),
        voxel_size=tuple(voxel_size_mm),
        img_origin=image_origin_mm,
    )


def forward_project(activity, projector, *, output=None):
    """Return noise-free line integrals for a nonnegative activity volume."""
    activity = np.ascontiguousarray(activity, dtype=np.float32)
    if activity.shape != projector.in_shape:
        raise ValueError(f"Expected activity shape {projector.in_shape}, got {activity.shape}")
    if not np.isfinite(activity).all() or np.any(activity < 0):
        raise ValueError("Activity must be finite and nonnegative")
    if output is not None and isinstance(projector, VisionProjector):
        if output.shape != projector.out_shape or output.dtype != np.float32:
            raise ValueError("Output must be a float32 array of the projector shape")
        return projector.forward_into(activity, output)
    xp = projector.xp
    result = to_numpy(projector(xp.asarray(activity, device=array_device(projector.img_origin))))
    if output is not None:
        output[...] = result
        return output
    return result


def projector_from_metadata(metadata):
    """Rebuild the original sinogram geometry with its parallelproj conventions."""
    import parallelproj

    if metadata["parallelproj_version"] != parallelproj.__version__:
        raise ValueError(f"This dataset was generated with parallelproj {metadata['parallelproj_version']}")
    params = metadata["scanner"]
    scanner = VisionConfig(**params) if params.get("model") == "vision600" else ScannerConfig(**params)
    projector = make_projector(
        metadata["image_shape"], metadata["voxel_size_mm"],
        scanner, image_origin_mm=metadata["image_origin_mm"],
    )
    if tuple(metadata["sinogram_shape"]) != projector.out_shape:
        raise ValueError("The rebuilt projector does not match the saved sinogram shape")
    return projector


def configured_scanner(*, profile="scanner", overrides=None):
    """Load the registered standard geometry or its archived Phase 1 profile."""
    from configuration import config

    cfg = config(profile, overrides=overrides)
    if tuple(cfg.pop(field) for field in ("span", "angular_mashing", "tof", "sinogram_axis_order")) != (1, 1, False, "VRP"):
        raise ValueError("This configuration requires span 1, mashing 1, non-TOF VRP")
    if cfg.get("model") == "vision600":
        return VisionConfig(**cfg)
    pitch = 2 * cfg["radius_mm"] * np.tan(np.pi / cfg["num_sides"]) / cfg["endpoints_per_side"]
    return ScannerConfig(radius_mm=cfg["radius_mm"], num_sides=cfg["num_sides"],
                         endpoints_per_side=cfg["endpoints_per_side"], lor_spacing_mm=float(pitch),
                         radial_trim=cfg["radial_trim"], num_rings=cfg["rings"],
                         ring_spacing_mm=cfg["ring_spacing_mm"], max_ring_difference=cfg["max_ring_difference"])


def build_standard_projector(*, profile="scanner", overrides=None):
    """Build the configured scanner on the common CUDA reference grid."""
    import parallelproj
    from phantom import common_grid

    os.environ["PROJECTION_MOCO_DEVICE"] = "cuda"
    if parallelproj.__version__ != "3.0.0":
        raise ValueError("The standard environment uses parallelproj 3.0.0")
    scanner = configured_scanner(profile=profile, overrides=overrides)
    grid = common_grid()
    projector = make_projector(grid.shape, grid.spacing, scanner, image_origin_mm=grid.origin)
    if not compute_backend_name().startswith("cuda:"):
        raise RuntimeError("CUDA backend required")
    return projector, scanner


def sensitivity_fov(projector, fraction):
    """Define a common reconstruction support from the stationary scanner geometry."""
    if fraction is None:
        return None
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Sensitivity floor must be a fraction in (0, 1]")
    xp = projector.xp
    sensitivity = projector.adjoint() if isinstance(projector, VisionProjector) else projector.adjoint(
        xp.ones(projector.out_shape, dtype=xp.float32, device=array_device(projector.img_origin))
    )
    return sensitivity >= fraction * sensitivity.max()


def make_lor_projector(start, end, image_shape, voxel_size_mm, image_origin_mm):
    """Build a projector for arbitrary continuous LOR endpoints on their current device."""
    from parallelproj.projectors import ListmodePETProjector

    return ListmodePETProjector(start, end, tuple(image_shape), tuple(voxel_size_mm), image_origin_mm)


def scale_for_expected_counts(projection, expected_counts):
    """Scale a noise-free projection to a requested total Poisson mean."""
    total = projection.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Reference projection must have a positive finite sum")
    return float(expected_counts / total)
