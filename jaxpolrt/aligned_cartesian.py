"""Streamed full-Stokes transport for externally prescribed electric dipoles."""

from math import prod
from operator import index
from typing import NamedTuple

from jax import Array, checkpoint, config as jax_config, lax, vmap
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .aligned_optics import (
    AlignedMaterial,
    aligned_sky_basis,
    pack_coherency,
    propagation_coefficients,
    scattering_coherency,
    stokes_to_world,
    unpack_coherency,
    world_to_stokes,
)
from .dispersive import _dispersive_step
from .mueller_cartesian import _positive_stokes
from .rayleigh_cartesian import _angular_rule, _direction_valid, _escape_or_absorption, _resolved_local_loss
from .rayleigh_slab import _nonnegative, _normalized_weights
from ._parallel import angular_sum
from ._krylov import _solve_scattering_linear
from .stokes import (
    _SEGMENT_MAX_DOUBLINGS,
    _multiply,
    _segment_log_scale,
    _segment_response,
    propagation_matrix,
)
from .streamed_cartesian import volume_point_source_block, volume_ray_block_from_template, volume_ray_template


class AlignedCartesianResult(NamedTuple):
    """Total global radiation coherency and discrete transfer diagnostics."""

    moments: Array
    relative_residual: Array
    angular_conservation_error: Array

    @property
    def converged(self):
        """Whether the linear solve returned usable physical moments."""
        return jnp.all(jnp.isfinite(self.moments))


def _scan_rays(matrices, emissivity, paths, incident, *, return_contrast=False):
    # The stored paths start on the target side. Transfer incoming radiation
    # in reverse segment order, toward the target. Mask before matrix algebra
    # so padding never acquires coefficients or material derivatives.
    indices = jnp.moveaxis(jnp.asarray(paths.cell_index), -1, 0)
    lengths = jnp.moveaxis(jnp.asarray(paths.length, dtype=matrices.dtype), -1, 0)

    def transfer(stokes, segment):
        cells, ds = segment
        def propagate(stokes):
            present = ds > 0
            matrix = jnp.where(present[..., None, None], matrices[cells], 0)
            source = jnp.where(present[..., None], emissivity[cells], 0)
            transmission, integral = _segment_response(-ds[..., None, None] * matrix)

            def update(value, emission):
                sent = _multiply(transmission, value[..., None])[..., 0]
                emitted = _multiply(integral, (ds[..., None] * emission)[..., None])[..., 0]
                return sent + emitted

            if return_contrast:
                absolute, contrast = stokes
                contrast_source = source - _multiply(matrix, incident[..., None])[..., 0]
                return update(absolute, source), update(contrast, contrast_source)
            return update(stokes, source)

        return lax.cond(jnp.any(ds != 0), propagate, lambda stokes: stokes, stokes), None

    initial = (incident, jnp.zeros_like(incident)) if return_contrast else incident
    return lax.scan(checkpoint(transfer), initial, (indices, lengths), reverse=True)[0]


def _sweep_axis(matrices, emissivity, boundary, shape, spacing, direction):
    """March each collinear group of cell-centre rays from its upstream face."""
    geometry_dtype = jnp.float64 if jax_config.x64_enabled else jnp.float32
    spacing = lax.stop_gradient(jnp.broadcast_to(jnp.asarray(spacing, dtype=geometry_dtype), (3,)))
    valid_spacing = jnp.all(jnp.isfinite(spacing) & (spacing > 0))

    def sweep(axis):
        reversed_order = direction[axis] < 0
        width = jnp.where(valid_spacing, spacing[axis], jnp.nan)
        length, half_length = width.astype(matrices.dtype), (0.5 * width).astype(matrices.dtype)
        same_length = jnp.isfinite(length) & (2 * half_length == length)

        def orient(values):
            return jnp.where(reversed_order, values[::-1], values)

        def columns(values):
            return orient(jnp.moveaxis(values.reshape(*shape, *values.shape[1:]), axis, 0))

        rates, source = columns(matrices), columns(emissivity)
        incoming = None if boundary is None else columns(boundary)
        zero = jnp.zeros_like(source[0])
        transfer = None if boundary is None else jnp.eye(4, dtype=zero.dtype)
        if transfer is not None:
            transfer = jnp.broadcast_to(transfer, rates.shape[1:])

        def step(carry, inputs):
            emitted, upstream_transfer = carry
            matrix, source, incident, last = inputs
            half, integral = _segment_response(-half_length * matrix)
            emission = _multiply(integral, (half_length * source)[..., None])[..., 0]
            centre = _multiply(half, emitted[..., None])[..., 0] + emission
            centre_transfer = None if incident is None else _multiply(half, upstream_transfer)

            def compose():
                outgoing = _multiply(half, centre[..., None])[..., 0] + emission
                # Match the existing full-segment numerical acceptance bound.
                valid = _segment_log_scale(-length * matrix) <= _SEGMENT_MAX_DOUBLINGS
                transfer = None if incident is None else _multiply(half, centre_transfer)
                return jnp.where(valid[..., None], outgoing, jnp.nan), transfer

            def full_step():
                # At the underflow boundary, a full path can survive even
                # when its two half paths round to zero in the working dtype.
                transmission, integral = _segment_response(-length * matrix)
                outgoing = _multiply(transmission, emitted[..., None])[..., 0]
                outgoing += _multiply(integral, (length * source)[..., None])[..., 0]
                transfer = None if incident is None else _multiply(transmission, upstream_transfer)
                return outgoing, transfer

            # The last target needs only its centre value, with no full path
            # through its cell. Avoid invalidating its unused downstream state.
            downstream = lax.cond(last, lambda: carry, lambda: lax.cond(same_length, compose, full_step))
            if incident is not None:
                centre += _multiply(centre_transfer, incident[..., None])[..., 0]
            return downstream, centre

        last = jnp.arange(shape[axis]) == shape[axis] - 1
        _, stokes = lax.scan(checkpoint(step), (zero, transfer), (rates, source, incoming, last))
        return jnp.moveaxis(orient(stokes), 0, axis).reshape(-1, 4)

    return lax.switch(jnp.argmax(jnp.abs(direction)), tuple(lambda axis=axis: sweep(axis) for axis in range(3)))


def render_aligned_rays(
    extinction: ArrayLike,
    emissivity: ArrayLike,
    paths,
    *,
    incident_stokes: ArrayLike | None = None,
    return_contrast: bool = False,
) -> Array | tuple[Array, Array]:
    """Integrate prepared XYZ Stokes coefficients along near-to-far camera paths.

    Supply extinction on (x,y,z,4,4), emissivity on (x,y,z,4), and an
    optional boundary vector in the same sky basis. Every ray's boundary
    vector may be different. With return_contrast=True, compute its
    boundary-subtracted contrast by integrating j − K S_boundary directly.
    """
    extinction, emissivity = jnp.asarray(extinction), jnp.asarray(emissivity)
    if extinction.ndim != 5 or extinction.shape[-2:] != (4, 4) or emissivity.shape != (*extinction.shape[:3], 4):
        raise ValueError("expected extinction and emissivity on XYZ with trailing (4,4) and (4,)")
    if paths.length.shape != paths.cell_index.shape or not paths.length.ndim:
        raise ValueError("path indices and lengths must have matching shapes and a segment axis")
    dtype = jnp.promote_types(jnp.result_type(extinction, emissivity, paths.length, 0.0), jnp.float32)
    if incident_stokes is not None:
        incident_stokes = jnp.asarray(incident_stokes)
        if incident_stokes.shape[-1:] != (4,):
            raise ValueError("incident_stokes needs a final Stokes axis of size 4")
        dtype = jnp.result_type(dtype, incident_stokes)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise ValueError("Stokes transport coefficients and incident vectors must be real")
    incident = jnp.zeros(4, dtype=dtype) if incident_stokes is None else incident_stokes.astype(dtype)
    incident = jnp.broadcast_to(incident, (*paths.length.shape[:-1], 4))
    return _scan_rays(
        extinction.astype(dtype).reshape(-1, 4, 4), emissivity.astype(dtype).reshape(-1, 4), paths, incident,
        return_contrast=return_contrast,
    )


def aligned_cartesian_sources(
    material: AlignedMaterial,
    thermal_intensity: ArrayLike,
    moments: ArrayLike,
    direction: ArrayLike,
    *,
    sky_x: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Prepare a camera's extinction and emissivity once for its ray tiles."""
    basis = aligned_sky_basis(direction, sky_x)
    eta, rho, thermal_eta = propagation_coefficients(material, basis)
    scattered = world_to_stokes(scattering_coherency(material, moments), basis)
    return propagation_matrix(eta, rho), scattered + jnp.asarray(thermal_intensity)[..., None] * thermal_eta


def _block_starts(count, ray_batch_size):
    batch = min(count, index(ray_batch_size))
    if batch <= 0:
        raise ValueError("the Cartesian grid and ray_batch_size must be positive")
    dtype = jnp.int64 if count > jnp.iinfo(jnp.int32).max else jnp.int32
    return batch, jnp.arange((count + batch - 1) // batch, dtype=dtype) * batch


def _volume_boundary(incident_stokes, dtype, n_angles, n_cells):
    if incident_stokes is None:
        return None
    incident_stokes = jnp.asarray(incident_stokes, dtype=dtype)
    if incident_stokes.shape[-1:] != (4,):
        raise ValueError("incident_stokes needs a final Stokes axis of size 4")
    if incident_stokes.shape == (n_angles, 4):
        incident_stokes = incident_stokes[:, None, :]
    return jnp.broadcast_to(incident_stokes, (n_angles, n_cells, 4))


def _physical_moments(moments, tol):
    moments = lax.stop_gradient(moments)
    scale = jnp.max(jnp.abs(moments), axis=(-2, -1))
    floor = tol * jnp.max(scale)
    divisor = jnp.maximum(scale, floor)
    divisor = jnp.where(divisor > 0, divisor, 1)
    normalized = moments / divisor[..., None, None]
    hermitian_error = jnp.max(jnp.abs(normalized - normalized.swapaxes(-1, -2).conj()), axis=(-2, -1))
    eigenvalues = jnp.linalg.eigvalsh(normalized)
    limit = floor / divisor + 32 * jnp.finfo(moments.real.dtype).eps
    return jnp.all(jnp.isfinite(moments)) & jnp.all((eigenvalues[..., 0] >= -limit) & (hermitian_error <= limit))


def _resolved_aligned_loss(material, cell_size, directions, weighted_projectors, angular_defect):
    # Increasing scattering and decreasing absorption increases the fraction
    # scattered before leaving the cell. These extremal rates bound that
    # fraction even as the transverse polarization changes along the path.
    absorption, scattering = map(lax.stop_gradient, (material.absorption, material.scattering_loss))
    min_absorption = jnp.maximum(jnp.linalg.eigvalsh(absorption)[..., 0], 0)
    max_scattering = jnp.maximum(jnp.linalg.eigvalsh(scattering)[..., -1], 0)
    extinction = min_absorption + max_scattering
    fraction = min_absorption / jnp.where(extinction > 0, extinction, 1)
    spacing = lax.stop_gradient(jnp.asarray(cell_size, dtype=material.density.dtype))
    component = jnp.abs(directions)
    face_distances = (0.5 * spacing) / jnp.where(component > 0, component, 1)
    lengths = jnp.min(jnp.where(component > 0, face_distances, jnp.inf), axis=-1)

    def add_angle(total, data):
        length, factor = data
        loss = _escape_or_absorption(length * extinction, fraction)
        return total + loss[..., None, None] * factor, None

    projected_loss, _ = lax.scan(add_angle, jnp.zeros_like(absorption), (lengths, weighted_projectors))
    return _resolved_local_loss(projected_loss + angular_defect)


def solve_aligned_cartesian(
    material: AlignedMaterial,
    thermal_intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    cell_size: ArrayLike,
    *,
    incident_stokes: ArrayLike | None = None,
    direct_moments: ArrayLike | None = None,
    ray_batch_size: int = 64,
    tol: float | None = None,
    maxiter: int = 32,
    krylov_restart: int = 24,
    linear_solver: str = "gmres",
    angle_mesh=None,
    shard_krylov_basis: bool = False,
) -> AlignedCartesianResult:
    """Solve polarized scattering from aligned electric-dipole material.

    With angle_mesh the thermal and feedback sweeps sum weighted world
    coherencies across RT devices. Direct moments enter only once.
    The independent variables are the nine real components of the total
    global mean coherency per voxel, including any direct beams. No angular
    radiation field or volume path table is retained. Supply unit photon
    directions and positive solid-angle weights in sr. For energy-consistent
    scattering the angular rule must integrate the direction dyads exactly
    within 1e-6, or 32 machine epsilons if that is larger.

    ``thermal_intensity`` is the prescribed Planck intensity in SI units.
    Optional ``incident_stokes`` broadcasts to (angle, voxel, 4) and uses
    the canonical angular sky bases. Optional ``direct_moments`` has XYZ
    axes and a final (3,3) Hermitian coherency in world coordinates. Include
    each unscattered beam's flux divided by 4π. Grid geometry is fixed by
    ``material.density.shape`` and the scalar or XYZ ``cell_size`` in metres.
    The primal, tangent and transpose linear solves check their residuals.
    If a lower bound on projected local escape and absorption falls below
    the precision margin, the solver reports an infinite residual and
    invalid moments. Refine the spatial grid for these optically thick,
    near-conservative cells.
    """
    if shard_krylov_basis and (angle_mesh is None or linear_solver != "gmres"):
        raise ValueError("shard_krylov_basis requires angle_mesh and aligned GMRES")
    shape = material.density.shape
    if len(shape) != 3 or not material.density.size:
        raise ValueError("aligned material must define a nonempty XYZ grid")
    n_cells = prod(shape)
    dtype = material.density.dtype
    host_directions = directions if isinstance(directions, np.ndarray) else None
    directions, weights = jnp.asarray(directions, dtype=dtype), jnp.asarray(weights, dtype=dtype)
    _angular_rule(directions, weights)
    axes_only, oblique_only = False, False
    if host_directions is not None:
        # Prepared directions are fixed geometry. Only compile the necessary
        # solver when the rule is known, without fetching a device argument.
        nonzero = host_directions != 0
        cardinal = np.all(~nonzero | (np.abs(host_directions) == 1), axis=-1) & (nonzero.sum(axis=-1) == 1)
        axes_only, oblique_only = bool(cardinal.all()), bool(not cardinal.any())
    if tol is None:
        tol = 1e-10 if dtype == jnp.float64 else 1e-6
    if not 0 < tol < float("inf") or index(maxiter) < 0:
        raise ValueError("tol must be positive and finite and maxiter must be nonnegative")
    thermal = jnp.broadcast_to(jnp.asarray(thermal_intensity, dtype=dtype), shape).ravel()
    batch, starts = _block_starts(n_cells, ray_batch_size)
    incident = _volume_boundary(incident_stokes, dtype, directions.shape[0], n_cells)
    weights = weights / (4 * jnp.pi)
    zeros = jnp.zeros((n_cells, 9), dtype=dtype)
    templates = None if axes_only else vmap(lambda direction: volume_ray_template(shape, cell_size, direction))(directions)

    def sweep(world_source, *, include_thermal):
        def ordinate(carry, data):
            weight, (direction, boundary, template) = data
            basis = aligned_sky_basis(direction)
            eta, rho, absorption = propagation_coefficients(material, basis)
            matrices = propagation_matrix(eta, rho).reshape(n_cells, 4, 4)
            if include_thermal:
                source = absorption.reshape(n_cells, 4) * thermal[..., None]
            else:
                source = world_to_stokes(world_source, basis).reshape(n_cells, 4)

            def oblique():
                def ray_block(start):
                    paths = volume_ray_block_from_template(shape, template, start, batch, dtype)
                    if boundary is None:
                        incoming = jnp.zeros((batch, 4), dtype=dtype)
                    else:
                        indices = jnp.minimum(start + jnp.arange(batch), n_cells - 1)
                        incoming = boundary[indices]
                    return _scan_rays(matrices, source, paths, incoming)

                return lax.map(checkpoint(ray_block), starts).reshape(-1, 4)[:n_cells]

            def axial():
                return _sweep_axis(matrices, source, boundary, shape, cell_size, direction)

            if axes_only:
                stokes = axial()
            elif oblique_only:
                stokes = oblique()
            else:
                on_axis = jnp.all((direction == 0) | (jnp.abs(direction) == 1)) & (jnp.count_nonzero(direction) == 1)
                stokes = lax.cond(on_axis, axial, oblique)
            contribution = pack_coherency(stokes_to_world(stokes, basis))
            return carry + weight * contribution, None

        boundaries = incident if include_thermal else None
        return angular_sum(ordinate, zeros, weights, (directions, boundaries, templates), angle_mesh)

    rhs = sweep(None, include_thermal=True)
    if direct_moments is not None:
        direct_moments = jnp.broadcast_to(jnp.asarray(direct_moments), (*shape, 3, 3))
        rhs += pack_coherency(direct_moments).astype(dtype).reshape(n_cells, 9)

    def operator(vector):
        world = unpack_coherency(vector.reshape(*shape, 9))
        source = scattering_coherency(material, world)
        return vector - sweep(source, include_thermal=False).reshape(-1, 1)

    identity = jnp.eye(3, dtype=dtype)
    projectors = identity - directions[..., :, None] * directions[..., None, :]
    weighted_projectors = (1.5 * weights)[:, None, None] * projectors
    defect = identity - weighted_projectors.sum(axis=0)
    resolved = _resolved_aligned_loss(material, cell_size, directions, weighted_projectors, defect)
    angular_error = lax.stop_gradient(jnp.max(jnp.abs(defect)))
    valid = _direction_valid(directions, dtype) & _normalized_weights(weights)
    valid &= angular_error <= max(1e-6, 32 * jnp.finfo(dtype).eps)
    valid &= _nonnegative(thermal) & jnp.all(material.density >= 0)
    valid &= jnp.all(jnp.stack(tuple(jnp.isfinite(a).all() for a in material)))
    if incident is not None:
        valid &= _positive_stokes(incident)
    if direct_moments is not None:
        valid &= _physical_moments(direct_moments, tol)
    # A nonfinite RHS stops all Krylov methods before their first iteration.
    rhs *= jnp.where(valid & resolved, 1, jnp.nan)
    solution, residual = _solve_scattering_linear(
        operator, rhs.reshape(-1, 1), None, tol, maxiter, krylov_restart=krylov_restart, linear_solver=linear_solver,
        basis_mesh=angle_mesh if shard_krylov_basis else None,
    )
    moments = unpack_coherency(solution.reshape(*shape, 9))
    return AlignedCartesianResult(
        moments * jnp.where(valid & _physical_moments(moments, tol), 1, jnp.nan),
        jnp.where(valid, residual, jnp.inf), angular_error,
    )


def _direct_rays(material, basis, paths, intensity):
    """Propagate unscattered point-source light without a diffuse source term."""
    indices = jnp.moveaxis(jnp.asarray(paths.cell_index), -1, 0)
    lengths = jnp.moveaxis(jnp.asarray(paths.length, dtype=material.density.dtype), -1, 0)
    grid_dims = material.density.ndim
    flat = AlignedMaterial(*(value.reshape(-1, *value.shape[grid_dims:]) for value in material))
    incident = jnp.zeros((*intensity.shape, 4), dtype=intensity.dtype).at[..., 0].set(intensity)

    def segment(stokes, sample):
        ids, length = sample
        def propagate(stokes):
            cells = AlignedMaterial(*(value[ids] for value in flat))
            eta, rho, _ = propagation_coefficients(cells, basis)
            ds = length[..., None]
            eta, rho = jnp.where(ds > 0, eta, 0), jnp.where(ds > 0, rho, 0)
            return _dispersive_step(stokes, (eta, rho, 0, length))[0]

        return lax.cond(jnp.any(length != 0), propagate, lambda stokes: stokes, stokes), None

    return lax.scan(checkpoint(segment), incident, (indices, lengths), reverse=True)[0]


def aligned_point_sources(
    material: AlignedMaterial,
    luminosity: ArrayLike,
    positions: ArrayLike,
    cell_size: ArrayLike,
    *,
    ray_batch_size: int = 64,
) -> tuple[Array, Array]:
    """Return fixed point-source mean coherency and mean Stokes I on the grid.

    Positions are in grid-local metres. Use one spectral luminosity in W/Hz
    per source. Rays are streamed, and propagate the changing polarization
    before the beam is added to the local scattering field. Place each
    source away from cell centres so its inverse-square dilution is defined.
    """
    shape, dtype = material.density.shape, material.density.dtype
    luminosity, positions = jnp.asarray(luminosity, dtype=dtype), jnp.asarray(positions, dtype=dtype)
    if len(shape) != 3 or positions.ndim != 2 or positions.shape[-1:] != (3,) or luminosity.shape != positions.shape[:1]:
        raise ValueError("provide an XYZ grid, positions on (source,3) and one luminosity per source")
    n_cells = prod(shape)
    batch, starts = _block_starts(n_cells, ray_batch_size)
    zeros = jnp.zeros((n_cells, 9), dtype=dtype)

    def star(carry, data):
        power, position = data

        def ray_block(start):
            paths, direction, distance = volume_point_source_block(shape, cell_size, position, start, batch, dtype)
            mean_intensity = ((power / distance) / distance) / (4 * jnp.pi)**2
            basis = aligned_sky_basis(direction)
            direct = _direct_rays(material, basis, paths, mean_intensity)
            return pack_coherency(stokes_to_world(direct, basis))

        contribution = lax.map(checkpoint(ray_block), starts).reshape(-1, 9)[:n_cells]
        return carry + contribution, None

    packed = lax.scan(checkpoint(star), zeros, (luminosity, positions))[0].reshape(*shape, 9)
    return unpack_coherency(packed), jnp.sum(packed[..., :3], axis=-1)


def render_aligned_stellar_camera(
    material: AlignedMaterial,
    luminosity: ArrayLike,
    prepared,
    direction: ArrayLike,
    *,
    sky_x: ArrayLike | None = None,
) -> Array:
    """Deposit the attenuated, polarized unresolved stars in the camera."""
    luminosity = jnp.asarray(luminosity, dtype=material.density.dtype)
    if luminosity.shape != (prepared.source_count,):
        raise ValueError("luminosity requires one spectral luminosity per source")
    px, py = prepared.pixel_size_m
    intensity = ((luminosity[prepared.source_rows] / px) / py) / (4 * jnp.pi)
    stokes = _direct_rays(material, aligned_sky_basis(direction, sky_x), prepared.paths, intensity)
    image = jnp.zeros((prod(prepared.image_shape), 4), dtype=stokes.dtype)
    return image.at[prepared.pixel_indices].add(stokes).reshape(*prepared.image_shape, 4)
