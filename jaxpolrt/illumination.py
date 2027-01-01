"""Direct radiation from steady isotropic point sources on Cartesian grids."""

from operator import index
from typing import NamedTuple

from jax import Array, checkpoint, lax, shard_map, vmap
from jax.sharding import Mesh, PartitionSpec as P
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .cartesian_rays import _grid, trace_cartesian_rays
from .dust import planck_nu
from .rayleigh_cartesian import rayleigh_point_source_moments
from .streamed_cartesian import volume_point_source_block


class PointSourcePaths(NamedTuple):
    """Fixed stellar geometry, indexed by source, x, y, z, then segment or XYZ."""

    cell_index: np.ndarray
    length: np.ndarray
    distance_m: np.ndarray
    directions: np.ndarray


def blackbody_spectral_luminosity(
    frequency_hz: ArrayLike, temperature_k: ArrayLike, radius_m: ArrayLike,
) -> Array:
    """Return L_nu for spherical blackbodies in W/Hz with axes frequency, source.

    Frequencies and source properties are scalars or one-dimensional arrays.
    Temperature and radius broadcast along the source axis. The emitted
    spectral flux per unit surface is pi B_nu, integrated over 4*pi*R**2.
    When used in a point-source calculation, this radius sets luminosity.
    The angular size of the photosphere must be negligible at the targets.
    """
    frequency, temperature, radius = (
        jnp.atleast_1d(jnp.asarray(value)) for value in (frequency_hz, temperature_k, radius_m)
    )
    if frequency.ndim != 1 or temperature.ndim != 1 or radius.ndim != 1:
        raise ValueError("frequency_hz, temperature_k and radius_m must be scalars or one-dimensional")
    temperature, radius = jnp.broadcast_arrays(temperature, radius)
    return 4 * jnp.pi**2 * ((planck_nu(frequency[:, None], temperature) * radius) * radius)


def prepare_point_source_positions(
    shape, cell_size_m, source_positions_m, *, grid_origin_m=(0.0, 0.0, 0.0),
) -> np.ndarray:
    """Validate fixed stellar positions without enumerating rays or voxel centres."""
    shape, spacing = _grid(shape, cell_size_m)
    positions = np.atleast_2d(np.asarray(source_positions_m, dtype=np.float64))
    origin = np.asarray(grid_origin_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[-1] != 3 or not positions.size or not np.isfinite(positions).all():
        raise ValueError("source_positions_m must contain one or more finite XYZ positions")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("grid_origin_m must contain three finite coordinates")
    dimensions = np.asarray(shape)
    with np.errstate(over="ignore", invalid="ignore"):
        local = positions - origin
        extent = dimensions * spacing
        nearest = np.clip(np.floor(local / spacing), 0, dimensions - 1)
        farthest = np.maximum(np.abs(0.5 * spacing - local), np.abs((dimensions - 0.5) * spacing - local))
        scale = farthest.max(axis=-1)
        maximum_distance = scale * np.linalg.norm(farthest / np.where(scale > 0, scale, 1)[:, None], axis=-1)
    if not np.isfinite(extent).all():
        raise ValueError("grid extent must be finite")
    if not np.isfinite(maximum_distance).all() or np.any(np.all(local == (nearest + 0.5) * spacing, axis=-1)):
        raise ValueError("source-to-centre separations must be finite and nonzero")
    return local


def prepare_point_source_paths(
    shape, cell_size_m, source_positions_m, *, grid_origin_m=(0.0, 0.0, 0.0),
) -> PointSourcePaths:
    """Trace finite rays between point sources and voxel centres.

    Positions have shape (n_sources, 3), or (3,) for one source, in metres.
    Grid origin is the lower corner in the same Cartesian world coordinates.
    Sources may lie inside or outside the grid. Material attenuation only
    uses segments inside the box between each source and target. Directions
    are unit photon propagation vectors from each source to each cell.

    Prepare this geometry outside JIT. A source that coincides with a cell
    centre requires a resolved source model because its point flux diverges.
    """
    shape, spacing = _grid(shape, cell_size_m)
    positions = prepare_point_source_positions(shape, spacing, source_positions_m, grid_origin_m=grid_origin_m)

    centres = (np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1) + 0.5) * spacing
    delta = centres - positions[:, None, None, None, :]
    scale = np.max(np.abs(delta), axis=-1, keepdims=True)
    scaled_directions = delta / scale
    distance = scale[..., 0] * np.linalg.norm(scaled_directions, axis=-1)
    rays = trace_cartesian_rays(
        shape, spacing, centres, scaled_directions, max_distance=distance,
    )
    directions = scaled_directions / np.linalg.norm(scaled_directions, axis=-1, keepdims=True)
    return PointSourcePaths(rays.cell_index, rays.length, distance, directions)


def point_source_flux_blocked(
    spectral_luminosity_w_hz: ArrayLike,
    extinction_m_inv: ArrayLike,
    source_grid_positions_m: ArrayLike,
    cell_size_m: ArrayLike,
    *,
    ray_batch_size: int = 64,
) -> tuple[Array, Array]:
    """Return one band's scalar direct flux and directions using bounded rays.

    Extinction supplies the XYZ grid and luminosity has one entry per star.
    Prepare grid-local positions with ``prepare_point_source_positions``.
    Output shapes are ``(source, *grid_shape)`` and ``(source, *grid_shape, 3)``.
    Geometry is fixed during differentiation. Enable FP64 geometry when direct
    coordinate subtraction would be imprecise in the material dtype.
    """
    evaluate, sources, _ = _blocked_point_source_evaluator(
        spectral_luminosity_w_hz, extinction_m_inv, source_grid_positions_m, cell_size_m, ray_batch_size,
    )
    return lax.map(checkpoint(evaluate), sources)


def point_source_rayleigh_blocked(
    spectral_luminosity_w_hz: ArrayLike,
    extinction_m_inv: ArrayLike,
    source_grid_positions_m: ArrayLike,
    cell_size_m: ArrayLike,
    *,
    ray_batch_size: int = 64,
    cell_mesh=None,
) -> tuple[Array, Array]:
    """Accumulate one band's Rayleigh moments and mean intensity in the XYZ grid.

    The outputs have shapes ``(*grid_shape, 6)`` and ``grid_shape``. A scan
    sums each star's attenuated direct beam without stacking source fields.
    Checkpointing recomputes the geometry and attenuation during the adjoint
    to avoid retaining source-by-voxel fields. Geometry is fixed during AD.
    A 1D cell_mesh partitions X and sums optical depths over all slabs.
    """
    evaluate, sources, shape = _blocked_point_source_evaluator(
        spectral_luminosity_w_hz, extinction_m_inv, source_grid_positions_m, cell_size_m, ray_batch_size, cell_mesh,
    )
    dtype = sources[0].dtype
    initial = jnp.zeros((*shape, 6), dtype=dtype), jnp.zeros(shape, dtype=dtype)

    def accumulate(total, data):
        moments, flux_total = total
        flux, direction = evaluate(data)
        direct = rayleigh_point_source_moments(flux[None], direction[None])
        return (moments + direct, flux_total + flux), None

    (moments, flux), _ = lax.scan(checkpoint(accumulate), initial, sources)
    return moments, flux / (4 * jnp.pi)


def _blocked_point_source_evaluator(
    spectral_luminosity_w_hz, extinction_m_inv, source_grid_positions_m, cell_size_m, ray_batch_size, cell_mesh=None,
):
    extinction, luminosity = map(jnp.asarray, (extinction_m_inv, spectral_luminosity_w_hz))
    positions = jnp.asarray(source_grid_positions_m)
    if extinction.ndim != 3 or not extinction.size or positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("provide a nonempty XYZ grid and source positions on (source, 3)")
    if luminosity.shape != positions.shape[:1]:
        raise ValueError("spectral_luminosity_w_hz requires one spectral luminosity per source")
    shape, cells = extinction.shape, extinction.size
    batch = min(index(ray_batch_size), cells)
    if batch < 1:
        raise ValueError("ray_batch_size must be positive")
    dtype = jnp.promote_types(jnp.result_type(extinction, luminosity, 0.0), jnp.float32)
    field = extinction.reshape(-1).astype(dtype)
    if cell_mesh is not None and (
        not isinstance(cell_mesh, Mesh) or len(cell_mesh.axis_names) != 1 or shape[0] % cell_mesh.size
    ):
        raise ValueError("cell_mesh must be one-dimensional and divide X")
    devices = 1 if cell_mesh is None else cell_mesh.size
    if batch < devices:
        raise ValueError("stellar ray_batch_size must cover at least one target per device")
    span = cells // devices
    tile = batch // devices
    starts = jnp.arange(0, span, tile)

    def sweep(field, power, position):
        def block(start):
            if cell_mesh is not None:
                # One contiguous group of destinations per X owner. Trace
                # the same small tile on all devices, never the whole grid.
                targets = start + jnp.arange(tile)
                ids = jnp.arange(devices)[:, None] * span + targets
                start = jnp.where(targets < span, ids, cells).reshape(-1)
            paths, direction, distance = volume_point_source_block(
                shape, cell_size_m, position, start, tile * devices, dtype,
            )
            indices = paths.cell_index
            active = paths.length != 0
            if cell_mesh is not None:
                rt = cell_mesh.axis_names[0]
                owner = lax.axis_index(rt)
                indices = indices - owner * span
                active &= (indices >= 0) & (indices < span)
                indices = jnp.where(active, indices, 0)
            local = jnp.where(active, field[indices], 0)
            depth = jnp.sum(local * paths.length, axis=-1)
            if cell_mesh is not None:
                depth = lax.psum_scatter(depth.reshape(devices, tile), rt)
                direction = direction.reshape(devices, tile, 3)[owner]
                distance = distance.reshape(devices, tile)[owner]
            diluted = ((power / distance) / distance) / (4 * jnp.pi)
            return diluted * jnp.exp(-depth), direction

        flux, direction = lax.map(checkpoint(block), starts)
        return flux.reshape(-1)[:span], direction.reshape(-1, 3)[:span]

    if cell_mesh is not None:
        slab = P(cell_mesh.axis_names[0])
        sweep = shard_map(sweep, mesh=cell_mesh, in_specs=(slab, P(), P()), out_specs=slab, check_vma=False)

    def star(data):
        flux, direction = sweep(field, *data)
        return flux.reshape(shape), direction.reshape(*shape, 3)

    return star, (luminosity.astype(dtype), positions), shape


def point_source_flux(
    spectral_luminosity_w_hz: ArrayLike, extinction_m_inv: ArrayLike, paths: PointSourcePaths,
) -> Array:
    """Return the attenuated direct spectral flux of each source at each cell.

    Spectral luminosity has shape (n_frequencies, n_sources) in W/Hz.
    Extinction is nonnegative and broadcasts to (n_frequencies, nx, ny, nz)
    in inverse metres. Include absorption and any scattering loss from the
    original beam when constructing extinction. The output has shape
    (n_frequencies, n_sources, nx, ny, nz) in W m^-2 Hz^-1. Flux for each
    source is measured perpendicular to its own propagation direction.
    Derivatives with respect to luminosity and extinction hold paths fixed.
    """
    return _point_source_field(spectral_luminosity_w_hz, extinction_m_inv, paths, sum_sources=False)


def point_source_mean_intensity(
    spectral_luminosity_w_hz: ArrayLike, extinction_m_inv: ArrayLike, paths: PointSourcePaths,
) -> Array:
    """Sum direct contributions to J_nu in W m^-2 Hz^-1 sr^-1.

    Each point source contributes its beam flux divided by 4*pi. The array
    axes are frequency, x, y, z. The scalar mean is independent of the
    relative direction of the sources.

    For the point-source normalization see Dullemond, Radiative Transfer
    in Astrophysics, Eqs. (4.7)–(4.8). Each beam here also includes the
    attenuation along its finite path in the grid.
    """
    return _point_source_field(spectral_luminosity_w_hz, extinction_m_inv, paths, sum_sources=True) / (4 * jnp.pi)


def _point_source_field(spectral_luminosity_w_hz, extinction_m_inv, paths, *, sum_sources):
    indices = jnp.asarray(paths.cell_index)
    luminosity = jnp.asarray(spectral_luminosity_w_hz)
    extinction = jnp.asarray(extinction_m_inv)
    dtype = jnp.promote_types(jnp.result_type(extinction, luminosity, 0.0), jnp.float32)
    length = jnp.asarray(paths.length, dtype=dtype)
    distance = jnp.asarray(paths.distance_m, dtype=dtype)
    if luminosity.ndim != 2 or luminosity.shape[0] == 0 or luminosity.shape[1] != distance.shape[0]:
        raise ValueError("spectral_luminosity_w_hz must have shape (n_frequencies, n_sources)")

    def transmission(field):
        field = field.reshape(-1)

        def along_source(source):
            cell_index, ds = source
            local = jnp.where(ds != 0, field[cell_index], 0)
            tau = jnp.sum(local * ds, axis=-1)
            return jnp.exp(-tau)

        # A single gather covers one star at a time. Avoid materializing
        # the product of frequencies, stars, cells and path segments.
        return lax.map(checkpoint(along_source), (indices, length))

    def flux_at_frequency(spectral_power, attenuation):
        unattenuated = ((spectral_power[:, None, None, None] / distance) / distance) / (4 * jnp.pi)
        attenuated = unattenuated * attenuation
        return jnp.sum(attenuated, axis=0) if sum_sources else attenuated

    grid_shape = distance.shape[1:]
    if extinction.ndim <= 3:
        attenuation = transmission(jnp.broadcast_to(extinction, grid_shape))
        return vmap(flux_at_frequency, in_axes=(0, None))(luminosity, attenuation)

    def at_frequency(inputs):
        spectral_power, field = inputs
        return flux_at_frequency(spectral_power, transmission(field))

    extinction = jnp.broadcast_to(extinction, (luminosity.shape[0], *grid_shape))
    return lax.map(checkpoint(at_frequency), (luminosity, extinction))
