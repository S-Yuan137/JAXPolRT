"""Direct unresolved stellar radiance in an orthographic camera."""

from dataclasses import dataclass
from functools import partial
from math import prod

from jax import Array, checkpoint, lax, tree_util
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .cartesian_rays import RayPaths, trace_cartesian_rays
from .oblique import ObliqueCamera, _ray_entries


@partial(
    tree_util.register_dataclass,
    data_fields=("paths", "source_rows", "pixel_indices"),
    meta_fields=("grid_shape", "image_shape", "pixel_size_m", "source_count"),
)
@dataclass(frozen=True, eq=False)
class StellarCamera:
    """Fixed source-to-observer paths and pixel indices for an aperture."""

    paths: RayPaths
    source_rows: np.ndarray
    pixel_indices: np.ndarray
    grid_shape: tuple[int, int, int]
    image_shape: tuple[int, int]
    pixel_size_m: tuple[float, float]
    source_count: int


def prepare_stellar_camera(
    camera: ObliqueCamera, positions_m, *, grid_origin_m=(0.0, 0.0, 0.0),
) -> StellarCamera:
    """Project sources into half-open pixels and clip their foreground paths.

    Positions are world XYZ in metres, as (source, 3) or (3,) for one
    source. ``grid_origin_m`` is the world position of the grid lower
    corner. Sources outside the image aperture do not contribute. A ray
    that does not meet the cloud in front of its source has zero depth.
    Prepare outside JIT and reuse while camera and source positions are fixed.
    """
    positions = np.atleast_2d(np.asarray(positions_m, dtype=np.float64))
    origin = np.asarray(grid_origin_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("positions_m must have finite shape (source, 3)")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("grid_origin_m must contain three finite coordinates")

    half_extent = np.asarray(camera.grid_shape) * camera.cell_size_m / 2
    with np.errstate(over="ignore", invalid="ignore"):
        grid_positions = positions - origin
        projected = (grid_positions - half_extent) @ camera.basis[:2].T
    if not np.isfinite(projected).all():
        raise ValueError("source positions must project to finite camera coordinates")
    ix = np.searchsorted(camera.x_edges_m, projected[:, 0], side="right") - 1
    iy = np.searchsorted(camera.y_edges_m, projected[:, 1], side="right") - 1
    nx, ny = camera.image_shape
    selected = np.flatnonzero((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny))
    pixels = ix[selected] * ny + iy[selected]

    # Intersect the ray that goes through the source itself, independently
    # of the subpixel midpoint rays used to average the diffuse radiation.
    photon = camera.basis[2]
    plane = projected[selected] @ camera.basis[:2]
    hits, entries = _ray_entries(plane, half_extent, -photon)
    distance = (entries - grid_positions[selected[hits]]) @ photon
    foreground = trace_cartesian_rays(
        camera.grid_shape, camera.cell_size_m, entries, photon,
        max_distance=np.maximum(distance, 0),
    )
    shape = (selected.size, foreground.length.shape[-1])
    indices = np.zeros(shape, dtype=foreground.cell_index.dtype)
    lengths = np.zeros(shape, dtype=np.float64)
    indices[hits] = foreground.cell_index
    lengths[hits] = foreground.length
    for array in (indices, lengths, selected, pixels):
        array.setflags(write=False)
    return StellarCamera(
        RayPaths(indices, lengths), selected, pixels, camera.grid_shape, camera.image_shape,
        tuple(map(float, camera.pixel_size_m)), len(positions),
    )


def render_stellar_camera(
    luminosity_w_hz: ArrayLike, extinction_m_inv: ArrayLike, prepared: StellarCamera,
) -> Array:
    """Return direct unpolarized stellar radiance with axes (frequency, x, y, IQUV).

    The luminosity has axes (frequency, source) in W/Hz. Extinction can be
    spectral, (frequency, x, y, z), or shared by all bands, broadcastable
    to (x, y, z). It includes absorption and loss to scattering. For a
    distant observer, averaging a source over its projected pixel area
    gives ``L_nu exp(-tau) / (4 pi area)`` in W m^-2 Hz^-1 sr^-1. The same
    observer distance enters received flux and pixel solid angle. Both
    spectral luminosity and the extinction field can be differentiated.
    """
    luminosity = jnp.asarray(luminosity_w_hz)
    extinction = jnp.asarray(extinction_m_inv)
    if luminosity.ndim != 2 or luminosity.shape[0] == 0 or luminosity.shape[1] != prepared.source_count:
        raise ValueError("luminosity_w_hz must have shape (frequency, source)")
    indices = jnp.asarray(prepared.paths.cell_index)
    dtype = jnp.promote_types(jnp.result_type(extinction, luminosity, 0.0), jnp.float32)
    lengths = jnp.asarray(prepared.paths.length, dtype=dtype)
    luminosity = luminosity[:, jnp.asarray(prepared.source_rows)].astype(dtype)

    def optical_depth(field):
        rates = jnp.where(lengths > 0, field.reshape(-1)[indices], 0)
        return jnp.sum(rates * lengths, axis=-1)

    if extinction.ndim <= 3:
        depth = optical_depth(jnp.broadcast_to(extinction, prepared.grid_shape))
    else:
        field = jnp.broadcast_to(extinction, (luminosity.shape[0], *prepared.grid_shape))
        depth = lax.map(checkpoint(optical_depth), field)

    px, py = prepared.pixel_size_m
    stellar_intensity = ((luminosity / px) / py) * (jnp.exp(-depth) / (4 * jnp.pi))
    image = jnp.zeros((luminosity.shape[0], prod(prepared.image_shape)), dtype=stellar_intensity.dtype)
    intensity = image.at[:, jnp.asarray(prepared.pixel_indices)].add(stellar_intensity)
    intensity = intensity.reshape((luminosity.shape[0], *prepared.image_shape))
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, zero), axis=-1)
