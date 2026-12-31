"""Bounded-storage JAX ray geometry for Cartesian volume sweeps."""

from math import isqrt, prod
from operator import index
from typing import NamedTuple

import jax
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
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


class _ChordRayTemplate(NamedTuple):
    """Shared upstream paths for fixed within-cell quadrature chords.

    Offsets count cells upstream in reflected coordinates. Near and far
    crossings, entry coordinates and advance are dimensionless. Scale
    converts crossings to metres. The target half chord is stored in metres.
    Forward stores the original direction signs before narrowing kinematics.
    Arrays can have a leading axis of quadrature chords.
    """

    offsets: jax.Array
    near: jax.Array
    far: jax.Array
    entry: jax.Array
    advance: jax.Array
    scale: jax.Array
    half_length: jax.Array
    forward: jax.Array


class _GroupedChordRayTemplate(NamedTuple):
    """Fixed chord geometry and local probabilities indexed by direction and chord."""

    chords: _ChordRayTemplate
    probabilities: jax.Array


def is_cartesian_axis_rule(directions):
    """Specialize only for a fixed host quadrature of signed unit axes."""
    if not isinstance(directions, np.ndarray):
        return False
    if directions.ndim != 2 or directions.shape[1] != 3:
        return False
    return bool(np.all(np.isin(directions, (-1, 0, 1))) and np.all(np.count_nonzero(directions, axis=1) == 1))


def map_axis_columns(shape, axis, fields, along, mesh):
    """Apply a whole-column sweep to flattened spatial fields on X slabs."""
    if mesh is None:
        return along(axis, shape, *fields)
    rt = mesh.axis_names[0]
    # Only the X sweep needs redistribution to complete columns.
    spec = P(None, rt) if axis == 0 else P(rt)

    def local(*arrays):
        dims = arrays[0].shape[:3]
        values = (x.reshape(prod(dims), *x.shape[3:]) for x in arrays)
        result = along(axis, dims, *values)
        return result.reshape(*dims, *result.shape[1:])

    arrays = (x.reshape(*shape, *x.shape[1:]) for x in fields)
    result = jax.shard_map(local, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)(*arrays)
    result = lax.with_sharding_constraint(result, NamedSharding(mesh, P(rt)))
    return result.reshape(prod(shape), *result.shape[3:])


def scalar_sweep_axis(shape, template, extinction, source, incident=None, *, cell_mesh=None):
    """Integrate a scalar-extinction source along each axial column once."""
    half_length = template.length[0].astype(extinction.dtype)
    boundary = None if incident is None else jnp.broadcast_to(incident, source.shape)

    def along(axis, shape, extinction, source, boundary=None):
        reverse = template.direction[axis] < 0

        def orient(values):
            return jnp.where(reverse, values[::-1], values)

        def columns(values):
            grid = values.reshape(*shape, *values.shape[1:])
            return orient(jnp.moveaxis(grid, axis, 0))

        alpha, emission = columns(extinction), columns(source)
        incoming = None if boundary is None else columns(boundary)
        zero_depth = None if incoming is None else jnp.zeros_like(alpha[0])

        def propagate(carry, data):
            entry, depth = carry
            opacity, emissivity, incident_at_target, last = data
            half_tau = opacity * half_length
            # The same affine half-cell map takes incoming radiation to
            # the centre and then to the exit. Avoid forming a full chord
            # for the terminal cell when it is larger than the dtype range.
            mean, _ = _exponential_integrals(half_tau)
            transmission = jnp.exp(-half_tau)[..., None]
            local = (half_length * mean)[..., None] * emissivity
            centre = transmission * entry + local
            exit_value = transmission * jnp.where(last, 0, centre) + local
            if incident_at_target is not None:
                centre += jnp.exp(-(depth + half_tau))[..., None] * incident_at_target
                depth = depth + 2 * jnp.where(last, 0, half_tau)
            return (exit_value, depth), centre

        initial = jnp.zeros_like(emission[0]), zero_depth
        last = jnp.arange(shape[axis]) == shape[axis] - 1
        _, centres = lax.scan(jax.checkpoint(propagate), initial, (alpha, emission, incoming, last))
        return jnp.moveaxis(orient(centres), 0, axis).reshape(source.shape)

    axis = jnp.argmax(jnp.abs(template.direction))
    fields = (extinction, source) if boundary is None else (extinction, source, boundary)
    return lax.switch(axis, tuple(
        lambda dim=dim: map_axis_columns(shape, dim, fields, along, cell_mesh) for dim in range(3)
    ))


def scalar_sweep_oblique(shape, template, extinction, source, incident=None):
    """Apply a translated long characteristic to all cell centres at once.

    A common direction and uniform spacing give every centre the same
    sequence of offsets, truncated at its box exit. Traverse the sequence
    backwards, indexing the carry by the *current segment's cell*. Moving
    one offset towards the target then needs just a shift by the difference
    between consecutive offsets. No interpolation between rays is involved.
    """
    offsets, near, lengths, spacing, direction = template
    speed = jnp.abs(direction)
    distances = (jnp.abs(offsets).astype(lengths.dtype) + 0.5) * spacing / jnp.where(speed > 0, speed, 1)
    faces = jnp.where(speed > 0, distances, jnp.inf)
    # Include the last crossing too. The longest ray may leave through
    # a different face of a nearly tied corner than a shorter translation.
    hit = faces <= _crossing_upper(faces.min(axis=1, keepdims=True))
    steps = jnp.where(hit, -jnp.sign(direction), 0).astype(offsets.dtype)
    grid = jnp.arange(extinction.size, dtype=offsets.dtype)
    coordinates = (grid // (shape[1] * shape[2]), grid // shape[2] % shape[1], grid % shape[2])

    def propagate(carry, segment):
        step, start, width, face = segment

        def active(state):
            emission, depth = state
            # A coalesced edge/corner crossing can reach a box face a few
            # ulps later than the first interior crossing. Close each ray at
            # its own first exterior face, as in volume_ray_block_from_template.
            end = jnp.full(extinction.shape, jnp.inf, dtype=lengths.dtype)
            for axis in range(3):
                neighbour = coordinates[axis] + step[axis]
                outside = (neighbour < 0) | (neighbour >= shape[axis])
                end = jnp.where(outside, jnp.minimum(end, face[axis]), end)
            distance = jnp.where(jnp.isinf(end), width, jnp.maximum(end - start, 0)).astype(extinction.dtype)
            tau = extinction * distance
            mean, _ = _exponential_integrals(tau)
            delta = (step[0] * shape[1] + step[1]) * shape[2] + step[2]
            interior = jnp.isinf(end)
            # Mask all wraparound, including crossings inside the flattened
            # array. Each target keeps its own incoming boundary value.
            upstream = jnp.roll(emission, -delta, axis=0)
            local = (mean * distance)[:, None] * source
            emission = local + jnp.exp(-tau)[:, None] * jnp.where(interior[:, None], upstream, 0)
            if incident is not None:
                depth = tau + jnp.where(interior, jnp.roll(depth, -delta, axis=0), 0)
            return emission, depth

        return lax.cond(width > 0, active, lambda state: state, carry), None

    # Two levels of checkpointing save the entrance to each block and
    # rematerialize its interior for the material VJP. Balance block length
    # and count so only O(sqrt(L)) grid states are needed per direction.
    block = isqrt(lengths.size - 1) + 1

    def blocks(values):
        padding = ((0, -lengths.size % block),) + ((0, 0),) * (values.ndim - 1)
        return jnp.pad(values, padding).reshape(-1, block, *values.shape[1:])

    def sweep_block(state, data):
        return lax.scan(jax.checkpoint(propagate), state, data, reverse=True)

    # Extinction can be captured from outside a manual RT axis. Allocate
    # the scan state in the sweep layout rather than inheriting its mesh.
    initial = jnp.zeros(source.shape, source.dtype), None if incident is None else jnp.zeros(extinction.shape, extinction.dtype)
    segments = tuple(map(blocks, (steps, near, lengths, faces)))
    (result, depth), _ = lax.scan(jax.checkpoint(sweep_block), initial, segments, reverse=True)
    if incident is not None:
        result += jnp.exp(-depth)[:, None] * incident
    return result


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


def _crossing_upper(distance):
    """Coalesce simultaneous edge and corner crossings within roundoff."""
    return distance * (1 + 8 * jnp.finfo(distance.dtype).eps)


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

    def traverse(carry, _):
        cells, previous, running = carry
        crossed = jnp.abs(cells - origins).astype(geometry_dtype)
        next_faces = distance_along_ray(crossed + 0.5)
        crossing = next_faces.min(axis=-1)
        crossing_upper = _crossing_upper(crossing)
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


def chord_ray_block_from_template(shape, template, start, batch_size, dtype):
    """Translate one quadrature chord to a batch of uniformly spaced targets."""
    template = jax.tree.map(lax.stop_gradient, template)
    shape, spacing, origins, active, dtype = _block_cells(shape, template.scale, start, batch_size, dtype)
    forward = template.forward
    upstream = jnp.where(forward, origins, jnp.asarray(shape, dtype=origins.dtype) - 1 - origins)
    near, far, entry, advance = (value.astype(spacing.dtype) for value in
                                 (template.near, template.far, template.entry, template.advance))
    # A crossing interval can round to zero in FP32 without ending the ray.
    live = active[:, None] & (far > 0) & jnp.all(template.offsets <= upstream[:, None], axis=-1)
    moving = advance > 0
    exit_times = (upstream + entry) / jnp.where(moving, advance, 1)
    exit_time = jnp.min(jnp.where(moving, exit_times, jnp.inf), axis=-1)
    # At a coalesced crossing a shorter translation can hit its exterior
    # face a few ulps after the longest ray's first interior crossing.
    last = live & ~jnp.pad(live[:, 1:], ((0, 0), (0, 1)))
    end = jnp.where(last, exit_time[:, None], far)
    lengths = jnp.where(live, jnp.maximum(end - near, 0) * spacing[0], 0).astype(dtype)
    strides = jnp.asarray((shape[1] * shape[2], shape[2], 1), dtype=origins.dtype)
    target = jnp.sum(origins * strides, axis=-1, dtype=origins.dtype)
    shift = jnp.sum(template.offsets * jnp.where(forward, -strides, strides), axis=-1, dtype=origins.dtype)
    cells = jnp.where(lengths > 0, target[:, None] + shift, 0)
    target_half = jnp.where(active, template.half_length.astype(dtype), 0)
    return RayPaths(
        jnp.concatenate((target[:, None], cells), axis=1),
        jnp.concatenate((target_half[:, None], lengths), axis=1),
    )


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


def map_sharded_chords(shape, template, batch, fields, integrate, mesh):
    """Group compact chords by discrete intercept, without interpolation.

    Each field has shape (cells, features). The callback receives local
    RayPaths, local target IDs and the fields including their halo. It
    returns a block with target axis first. Zero-length indices are
    unspecified. Chords sharing a direction exchange their fields once.
    """
    rt = mesh.axis_names[0]
    grouped = isinstance(template, _GroupedChordRayTemplate)
    geometry = template.chords if grouped else template
    if isinstance(geometry, _ChordRayTemplate):
        representative = jax.tree.map(lambda x: x[0], geometry) if grouped else geometry
        speed = jnp.where(representative.forward, representative.advance, -representative.advance)
        trace = chord_ray_block_from_template
        radius = 2
    else:
        speed = template.direction / template.spacing
        trace = volume_ray_block_from_template
        radius = 1
    dtype = geometry.offsets.dtype

    def sweep(along):
        across = 1 - along
        depth, width, nz = shape[along], shape[across], shape[2]
        slope = speed[across] / jnp.where(speed[along] == 0, 1, speed[along])
        shift = jnp.floor(jnp.arange(depth, dtype=speed.dtype) * slope).astype(dtype)
        rows, strips = P(rt), P(None, rt)

        # Permute each complete row locally. Wrap storage only, never rays.
        def shear(x, sign):
            start = lax.axis_index(rt) * x.shape[0]
            offsets = lax.dynamic_slice_in_dim(shift, start, x.shape[0])
            cols = (jnp.arange(width)[None, :] + sign * offsets[:, None]) % width
            return x[jnp.arange(x.shape[0])[:, None], cols]

        def forward(x):
            return shear(x, 1)

        def backward(x):
            return shear(x, -1)

        def local(*arrays):
            span = width // mesh.size
            start = lax.axis_index(rt) * span
            # A ray through a cell centre intersects cells whose transverse
            # centre displacement differs from slope * axial displacement
            # by at most (1 + abs(slope))/2. Flooring both row shifts thus
            # leaves an integer intercept difference in {-1, 0, 1}.
            # Off-centre rays can also shift within the target by half a
            # cell in each coordinate. The bound doubles before flooring.
            def halo(x):
                def neighbor(edge, step):
                    pairs = [(i, (i + step) % mesh.size) for i in range(mesh.size)]
                    return lax.ppermute(edge, rt, pairs)

                x = jnp.concatenate((neighbor(x[:, -radius:], 1), x, neighbor(x[:, :radius], -1)), axis=1)
                return x.reshape(-1, x.shape[-1])

            padded = tuple(map(halo, arrays))
            size = depth * span * nz
            block = min(batch, size)

            def tile(ids):
                row, col, z = jnp.unravel_index(ids, (depth, span, nz))
                transverse = (start + col + shift[row]) % width
                x, y = (row, transverse) if along == 0 else (transverse, row)
                target = (x * shape[1] + y) * nz + z

                def one(chord):
                    offsets = chord.offsets
                    if isinstance(chord, _ChordRayTemplate):
                        offsets = jnp.where(chord.forward, -offsets, offsets)
                        offsets = jnp.pad(offsets, ((1, 0), (0, 0)))  # target half chord
                    rays = trace(shape, chord, target, block, fields[0].dtype)
                    upstream = row[:, None] + offsets[:, along]
                    delta = offsets[:, across] + shift[row, None] - shift[upstream]
                    column = col[:, None] + radius + delta
                    indices = ((upstream * (span + 2 * radius) + column) * nz + z[:, None] + offsets[:, 2])
                    # Fail closed on any active out-of-halo segment, including
                    # an unexpected floating point crossing tie.
                    missing = (rays.length > 0) & ((column < 0) | (column >= span + 2 * radius))
                    values = integrate(RayPaths(indices, rays.length), indices[:, 0], *padded)
                    return jnp.where(jnp.any(missing), jnp.nan, values)

                if not grouped:
                    return one(geometry)
                # Keep only the per-target products for this tile. The
                # varying entrance points and segment lengths stay distinct.
                means = lax.map(jax.checkpoint(one), geometry)
                return jnp.tensordot(template.probabilities.astype(means.dtype), means, axes=1,
                                     precision=lax.Precision.HIGHEST)

            ids = jnp.minimum(jnp.arange(size + (-size) % block, dtype=dtype), size - 1)
            result = lax.map(jax.checkpoint(tile), ids.reshape(-1, block))
            return result.reshape(-1, *result.shape[2:])[:size].reshape(depth, span, nz, *result.shape[2:])

        order = jax.shard_map(forward, mesh=mesh, in_specs=rows, out_specs=rows)
        inputs = [order(x.reshape(*shape, -1).swapaxes(0, along)) for x in fields]
        means = jax.shard_map(local, mesh=mesh, in_specs=strips, out_specs=strips, check_vma=False)(*inputs)
        restored = jax.shard_map(backward, mesh=mesh, in_specs=rows, out_specs=rows)(means).swapaxes(0, along)
        restored = lax.with_sharding_constraint(restored, NamedSharding(mesh, rows))
        return restored.reshape(prod(shape), *restored.shape[3:])

    return lax.cond(jnp.abs(speed[0]) >= jnp.abs(speed[1]), lambda: sweep(0), lambda: sweep(1))
