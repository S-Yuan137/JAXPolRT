"""Orthographic camera geometry for arbitrary sightlines on Cartesian grids."""

from dataclasses import dataclass
from math import prod
from operator import index

import numpy as np

from .cartesian_rays import RayPaths, _grid, trace_cartesian_rays


@dataclass(frozen=True, eq=False)
class ObliqueCamera:
    """Fixed sky basis, pixel edges and ordered Cartesian subpixel rays.

    Basis rows give the world directions of sky x, sky y and photon travel.
    The third row points toward the observer. Pixel coordinates are in
    metres relative to the projected box centre. Ray paths have shape
    (nx, ny, subpixels**2, nsegments) and start at the near face.
    """

    grid_shape: tuple[int, int, int]
    cell_size_m: np.ndarray
    basis: np.ndarray
    x_edges_m: np.ndarray
    y_edges_m: np.ndarray
    paths: RayPaths
    pixel_size_m: np.ndarray
    image_shape: tuple[int, int]
    subpixels: int


def _unit_vector(vector, name):
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite components")
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise ValueError(f"{name} must be nonzero")
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def _sky_basis(los, sky_up):
    if sky_up is None:
        depth_axis = int(np.argmax(np.abs(los)))
        sky_up = np.eye(3)[(depth_axis + 2) % 3]
    up = _unit_vector(sky_up, "sky_up")
    photon = -los
    sky_x = np.cross(up, photon)
    transverse_norm = np.linalg.norm(sky_x)
    if transverse_norm <= 8 * np.finfo(np.float64).eps:
        raise ValueError("sky_up must have a component across the line of sight")
    sky_x /= transverse_norm
    return np.stack((sky_x, np.cross(photon, sky_x), photon))


def _ray_entries(plane, half_extent, los):
    """Clip parallel sky rays to the centred grid and return near faces."""
    moving = los != 0
    stationary_hits = np.all((np.abs(plane) <= half_extent) | moving, axis=-1)
    incoming_face = np.where(los > 0, -half_extent, half_extent)
    near_axes = np.full(plane.shape, -np.inf)
    far_axes = np.full(plane.shape, np.inf)
    with np.errstate(over="ignore"):
        np.divide(incoming_face - plane, los, where=moving, out=near_axes)
        np.divide(-incoming_face - plane, los, where=moving, out=far_axes)
    near = near_axes.max(axis=-1)
    hit = stationary_hits & (far_axes.min(axis=-1) > near)

    # Work about the box centre to keep slab differences small, then snap
    # the entry face before handing the origin to the upstream tracer.
    origin = plane[hit] + near[hit, None] * los + half_extent
    origin = np.where(near_axes[hit] == near[hit, None], incoming_face + half_extent, origin)
    return hit, np.clip(origin, 0, 2 * half_extent)


def _subpixel_planes(x_edges, y_edges, pixel, subpixels, basis):
    sample = (np.arange(subpixels) + 0.5) / subpixels
    sky_x = x_edges[:-1, None] + pixel[0] * sample
    sky_y = y_edges[:-1, None] + pixel[1] * sample
    return (
        sky_x[:, None, :, None, None] * basis[0]
        + sky_y[None, :, None, :, None] * basis[1]
    ).reshape(-1, 3)


def prepare_oblique_camera(
    shape, cell_size, los_direction, *, sky_up=None, pixel_size_m=None, image_shape=None, subpixels=2,
) -> ObliqueCamera:
    """Build a centred sky grid and trace its subpixel midpoint rays.

    The grid starts at world (0, 0, 0), and los_direction points from the
    observer into the cloud. The projected component of sky_up defines
    positive sky y. The default uses the cyclic sky axis associated with
    the dominant line-of-sight component, matching the signed-axis camera
    when the sightline lies along a grid axis.

    Pixel spacing is the smallest cell spacing by default. Supply a
    spacing in metres or an (x, y) pair. The default image encloses the
    box projection. An explicit image_shape specifies a centred aperture
    which can also crop the projection. Each pixel has subpixels**2
    equal-area midpoint rays. Rays that miss the grid have zero lengths.
    These fixed FP64 geometry arrays are prepared outside JIT and may be
    reused in renders with different material fields.
    """
    shape, spacing = _grid(shape, cell_size)
    with np.errstate(over="ignore"):
        extent = np.asarray(shape) * spacing
    if not np.all(np.isfinite(extent)):
        raise ValueError("grid extent must be finite")
    los = _unit_vector(los_direction, "los_direction")
    basis = _sky_basis(los, sky_up)
    pixel = np.asarray(spacing.min() if pixel_size_m is None else pixel_size_m, dtype=np.float64)
    if pixel.ndim == 0:
        pixel = np.repeat(pixel, 2)
    if pixel.shape != (2,) or not np.all(np.isfinite(pixel) & (pixel > 0)):
        raise ValueError("pixel_size_m must be positive and finite with one or two components")
    if image_shape is None:
        with np.errstate(over="ignore", divide="ignore"):
            # In pixel units, one aligned cell at the same spacing is
            # exactly one pixel even when SI extent/spacing would round up.
            spans = (np.abs(basis[:2]) * spacing) @ np.asarray(shape)
            aligned = np.count_nonzero(basis[:2], axis=-1) == 1
            aligned_axis = np.argmax(np.abs(basis[:2]), axis=-1)
            count = np.where(
                aligned & (spacing[aligned_axis] == pixel), np.asarray(shape)[aligned_axis], spans / pixel,
            )
        if not np.all(np.isfinite(count)):
            raise ValueError("image dimensions must be finite")
        image_shape = tuple(max(1, int(value)) for value in np.ceil(count))
    else:
        try:
            image_shape = tuple(index(dim) for dim in image_shape)
        except TypeError as error:
            raise ValueError("image_shape must contain two positive integers") from error
    if len(image_shape) != 2 or min(image_shape) <= 0:
        raise ValueError("image_shape must contain two positive integers")
    try:
        subpixels = index(subpixels)
    except TypeError as error:
        raise ValueError("subpixels must be a positive integer") from error
    if subpixels <= 0:
        raise ValueError("subpixels must be a positive integer")
    if prod(image_shape) * subpixels**2 > np.iinfo(np.intp).max:
        raise ValueError("too many camera rays to index")

    nx, ny = image_shape
    px, py = pixel
    with np.errstate(over="ignore"):
        x_edges = (np.arange(nx + 1) - nx / 2) * px
        y_edges = (np.arange(ny + 1) - ny / 2) * py
    if not (np.all(np.isfinite(x_edges)) and np.all(np.isfinite(y_edges))):
        raise ValueError("pixel edges must be finite")
    plane = _subpixel_planes(x_edges, y_edges, pixel, subpixels, basis)
    hit, origins = _ray_entries(plane, extent / 2, los)
    traces = trace_cartesian_rays(shape, spacing, origins, -np.asarray(los_direction, dtype=np.float64))
    path_shape = (nx, ny, subpixels**2, traces.length.shape[-1])
    cells = np.zeros((hit.size, path_shape[-1]), dtype=traces.cell_index.dtype)
    lengths = np.zeros((hit.size, path_shape[-1]), dtype=np.float64)
    cells[hit] = traces.cell_index
    lengths[hit] = traces.length
    paths = RayPaths(cells.reshape(path_shape), lengths.reshape(path_shape))
    spacing = spacing.copy()
    pixel = pixel.copy()
    for array in (spacing, basis, x_edges, y_edges, pixel, *paths):
        array.setflags(write=False)
    return ObliqueCamera(shape, spacing, basis, x_edges, y_edges, paths, pixel, image_shape, subpixels)
