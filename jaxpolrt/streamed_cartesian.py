"""Bounded-storage JAX ray geometry for Cartesian volume sweeps."""

from math import prod
from operator import index
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from .cartesian_rays import RayPaths
from .rayleigh_slab import _exponential_integrals


class _VolumeRayTemplate(NamedTuple):
    offsets: jax.Array
    near: jax.Array
    length: jax.Array
    spacing: jax.Array
    direction: jax.Array


def is_cartesian_axis_rule(directions):
    """Specialize only for a fixed host quadrature of signed unit axes."""
    if not isinstance(directions, np.ndarray):
        return False
    if directions.ndim != 2 or directions.shape[1] != 3:
        return False
    return bool(np.all(np.isin(directions, (-1, 0, 1))) and np.all(np.count_nonzero(directions, axis=1) == 1))


def scalar_sweep_axis(shape, template, extinction, source, incident=None):
    """Integrate a scalar-extinction source along each axial column once."""
    half_length = template.length[0].astype(extinction.dtype)
    boundary = None if incident is None else jnp.broadcast_to(incident, source.shape)

    def along(axis):
        reverse = template.direction[axis] < 0

        def orient(values):
            return jnp.where(reverse, values[::-1], values)

        def columns(values):
            grid = values.reshape(*shape, *values.shape[1:])
            return orient(jnp.moveaxis(grid, axis, 0))

        full_length = template.spacing[axis].astype(extinction.dtype)
        alpha, emission = columns(extinction), columns(source)
        incoming = None if boundary is None else columns(boundary)
        zero_depth = None if incoming is None else jnp.zeros_like(alpha[0])

        def propagate(carry, data):
            entry, depth = carry
            opacity, emissivity, incident_at_target, last = data
            half_tau = opacity * half_length
            # The terminal target only sees its half chord. A full length
            # can overflow after casting even when this half is representable.
            length = jnp.where(last, 0, full_length)
            full_tau = opacity * length
            half_factor, _ = _exponential_integrals(half_tau)
            full_factor, _ = _exponential_integrals(full_tau)
            centre = jnp.exp(-half_tau)[..., None] * entry + (half_length * half_factor)[..., None] * emissivity
            exit_value = jnp.exp(-full_tau)[..., None] * entry + (length * full_factor)[..., None] * emissivity
            if incident_at_target is not None:
                centre += jnp.exp(-(depth + half_tau))[..., None] * incident_at_target
                depth = depth + full_tau
            return (exit_value, depth), centre

        initial = jnp.zeros_like(emission[0]), zero_depth
        last = jnp.arange(shape[axis]) == shape[axis] - 1
        _, centres = lax.scan(jax.checkpoint(propagate), initial, (alpha, emission, incoming, last))
        return jnp.moveaxis(orient(centres), 0, axis).reshape(source.shape)

    axis = jnp.argmax(jnp.abs(template.direction))
    return lax.switch(axis, tuple(lambda dim=dim: along(dim) for dim in range(3)))


def _block_cells(shape, cell_size, start, batch_size, dtype):
    shape = tuple(index(axis) for axis in shape)
    batch_size = index(batch_size)
    if len(shape) != 3 or min(shape) <= 0 or batch_size <= 0:
        raise ValueError("shape must have three positive axes and batch_size must be positive")
    dtype = jnp.dtype(dtype)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("the path length dtype must be floating point")
    n_cells = prod(shape)
    use_long_indices = n_cells > jnp.iinfo(jnp.int32).max
    if use_long_indices and not jax.config.x64_enabled:
        raise ValueError("this grid requires 64-bit Cartesian indices")
    index_dtype = jnp.int64 if use_long_indices else jnp.int32
    geometry_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    spacing = lax.stop_gradient(jnp.asarray(cell_size, dtype=geometry_dtype))
    if spacing.shape not in ((), (3,)):
        raise ValueError("cell_size must be a scalar or XYZ vector")
    spacing = jnp.broadcast_to(spacing, (3,))

    rows = jnp.asarray(start, dtype=index_dtype)
    if rows.ndim == 0:
        rows = rows + jnp.arange(batch_size, dtype=index_dtype)
    elif rows.shape != (batch_size,):
        raise ValueError("expected a scalar start or one target index per ray")
    active = (rows >= 0) & (rows < n_cells)
    padded_rows = jnp.where(active, rows, 0)
    origins = jnp.stack(jnp.unravel_index(padded_rows, shape), axis=-1)
    return shape, spacing, origins, active, dtype


def _normalize(photon):
    scale = jnp.max(jnp.abs(photon), axis=-1, keepdims=True)
    scaled = photon / jnp.where(scale > 0, scale, 1)
    norm = jnp.linalg.norm(scaled, axis=-1, keepdims=True)
    unit = scaled / jnp.where(norm > 0, norm, 1)
    return unit, (scale * norm)[..., 0]


def _trace_cells(shape, spacing, origins, active, unit, dtype, max_distance=None, *, return_near=False):
    geometry_dtype = spacing.dtype
    dims = jnp.asarray(shape, dtype=origins.dtype)
    speed = jnp.abs(unit)
    moving = speed > 0
    step = -jnp.sign(unit).astype(origins.dtype)
    lower = step < 0
    outward_face = jnp.where(lower, 0, dims - 1)
    safe_speed = jnp.where(moving, speed, 1)

    def distance_along_ray(widths):
        return jnp.where(moving, (widths * spacing) / safe_speed, jnp.inf)

    to_edge = jnp.where(lower, origins, dims - 1 - origins).astype(geometry_dtype) + 0.5
    ray_end = distance_along_ray(to_edge).min(axis=-1)
    if max_distance is not None:
        ray_end = jnp.minimum(ray_end, max_distance)
    tie_tolerance = 8 * jnp.finfo(geometry_dtype).eps

    def traverse(carry, _):
        cells, previous, running = carry
        crossed = jnp.abs(cells - origins).astype(geometry_dtype)
        next_faces = distance_along_ray(crossed + 0.5)
        crossing = next_faces.min(axis=-1)
        crossing_upper = crossing * (1 + tie_tolerance)
        hit = moving & (next_faces <= crossing_upper[:, None])
        steps_outside = jnp.any(hit & (cells == outward_face), axis=-1)
        exiting = (ray_end <= crossing_upper) | steps_outside
        end = jnp.where(exiting, ray_end, crossing)
        delta = jnp.where(running, jnp.maximum(end - previous, 0), 0)
        flat = (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2]
        segment = (jnp.where(delta > 0, flat, 0), delta)
        if return_near:
            segment += (previous,)
        running &= ~exiting
        cells += jnp.where(running[:, None] & hit, step, 0)
        previous = jnp.where(running, end, previous)
        return (cells, previous, running), segment

    zero = jnp.zeros_like(ray_end)
    _, segments = lax.scan(traverse, (origins, zero, active), None, length=sum(shape) - 2)
    indices, lengths = segments[:2]
    valid_direction = jnp.all(jnp.isfinite(unit), axis=-1) & jnp.any(moving, axis=-1)
    valid_spacing = jnp.all(jnp.isfinite(spacing) & (spacing > 0))
    valid = valid_direction & valid_spacing
    if max_distance is not None:
        valid &= jnp.isfinite(max_distance)
    lengths = jnp.where(~active | valid, lengths, jnp.nan)
    paths = RayPaths(indices.T, lengths.T.astype(dtype))
    return (paths, segments[2].T) if return_near else paths


def volume_ray_block(shape, cell_size, direction, start, batch_size, dtype):
    """Trace one block of cell-centre characteristics in an open Cartesian box.

    The photon direction points from the upstream boundary to the target
    cells. Segment order is near to far as in ``cell_center_ray_paths``.
    Targets run from ``start`` in C order. Indices and lengths have shape
    ``(batch_size, sum(shape) - 2)``. Unused segments and targets outside the
    box have index and length zero. The longest ray crosses at most one less
    than the number of cells on each axis, plus its starting cell.

    ``shape`` and ``batch_size`` are static. ``cell_size`` is a positive
    scalar or XYZ spacing in metres. The common direction is nonzero.
    Spacing and direction are treated as fixed geometry during AD. Trace in
    FP64 when enabled and store lengths in the requested floating dtype.
    """
    shape, spacing, origins, active, dtype = _block_cells(shape, cell_size, start, batch_size, dtype)
    photon = lax.stop_gradient(jnp.asarray(direction, dtype=spacing.dtype))
    if photon.shape != (3,):
        raise ValueError("direction must be an XYZ vector")
    unit, _ = _normalize(photon)
    return _trace_cells(shape, spacing, origins, active, unit, dtype)


def volume_ray_template(shape, cell_size, direction):
    """Trace the longest translating cell-centre ray for one photon direction."""
    geometry_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    shape, spacing, indices, active, dtype = _block_cells(shape, cell_size, 0, 1, geometry_dtype)
    photon = lax.stop_gradient(jnp.asarray(direction, dtype=dtype))
    if photon.shape != (3,):
        raise ValueError("direction must be an XYZ vector")
    unit, _ = _normalize(photon)
    corner = jnp.where(unit > 0, jnp.asarray(shape, dtype=indices.dtype) - 1, 0)
    paths, near = _trace_cells(shape, spacing, corner[None], active, unit, dtype, return_near=True)
    offsets = jnp.stack(jnp.unravel_index(paths.cell_index[0], shape), axis=-1) - corner
    return _VolumeRayTemplate(offsets, near[0], paths.length[0], spacing, unit)


def volume_ray_block_from_template(shape, template, start, batch_size, dtype):
    """Translate a template to cells specified by a scalar start or a vector of target indices."""
    shape, spacing, origins, active, dtype = _block_cells(shape, template.spacing, start, batch_size, dtype)
    cells = origins[:, None] + template.offsets[None]
    dims = jnp.asarray(shape, dtype=origins.dtype)
    inside = jnp.all((cells >= 0) & (cells < dims), axis=-1)
    live = active[:, None] & inside & (template.length > 0)

    speed = jnp.abs(template.direction)
    moving = speed > 0
    to_face = jnp.where(template.direction > 0, origins, dims - 1 - origins).astype(spacing.dtype) + 0.5
    ray_end = jnp.min(jnp.where(moving, (to_face * spacing) / jnp.where(moving, speed, 1), jnp.inf), axis=-1)
    # A coalesced tie can cross the outer face slightly later than the
    # template's interior crossing. Close each terminal segment at its own face.
    last = live & ~jnp.pad(live[:, 1:], ((0, 0), (0, 1)))
    lengths = jnp.where(last, ray_end[:, None] - template.near, template.length)
    lengths = jnp.where(live, jnp.maximum(lengths, 0), 0)
    geometry_valid = jnp.all(jnp.isfinite(template.length))
    lengths = jnp.where(active[:, None] & ~geometry_valid, jnp.nan, lengths)
    flat = (cells[..., 0] * shape[1] + cells[..., 1]) * shape[2] + cells[..., 2]
    return RayPaths(jnp.where(live & (lengths > 0), flat, 0), lengths.astype(dtype))


def volume_point_source_block(shape, cell_size, source_grid_position, start, batch_size, dtype):
    """Trace one point source to a block of C-order Cartesian cell centres.

    The source's XYZ position is in metres relative to the lower grid
    corner. Paths stop at the source or upstream box face. The result is
    ``(paths, photon_direction, source_distance_m)`` with one direction and
    distance per target. Padding uses zero paths, unit +x and one metre.
    A source coincident with a target centre gives an invalid path and a
    zero distance. Source and grid geometry are fixed during AD.
    """
    shape, spacing, origins, active, dtype = _block_cells(shape, cell_size, start, batch_size, dtype)
    source = lax.stop_gradient(jnp.asarray(source_grid_position, dtype=spacing.dtype))
    if source.shape != (3,):
        raise ValueError("source_grid_position must be an XYZ vector")
    # Match the rounded physical centres used by host input validation.
    # Fusing multiplication and subtraction can turn a coincident source
    # into a very small nonzero separation.
    centres = lax.optimization_barrier((origins.astype(spacing.dtype) + 0.5) * spacing)
    unit, distance = _normalize(centres - source)
    unit = jnp.where(active[:, None], unit, jnp.array([1, 0, 0], dtype=spacing.dtype))
    distance = jnp.where(active, distance, 1)
    paths = _trace_cells(shape, spacing, origins, active, unit, dtype, max_distance=distance)
    return paths, unit.astype(dtype), distance.astype(dtype)
