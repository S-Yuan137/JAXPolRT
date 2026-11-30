"""Streamed full-Stokes transport for externally prescribed electric dipoles."""

from math import factorial, prod
from operator import index
from typing import NamedTuple

from jax import Array, checkpoint, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .aligned_optics import (
    AlignedMaterial,
    aligned_sky_basis,
    directional_coefficients,
    pack_coherency,
    propagation_coefficients,
    scattering_coherency,
    stokes_to_world,
    unpack_coherency,
    world_to_stokes,
)
from .dispersive import _dispersive_step
from .mueller_cartesian import _angular_rule, _direction_valid, _positive_stokes
from .rayleigh_slab import _solve_scattering_linear
from .stokes import propagation_matrix
from .streamed_cartesian import volume_point_source_block, volume_ray_block


class AlignedCartesianResult(NamedTuple):
    """Total global radiation coherency and discrete transfer diagnostics."""

    moments: Array
    relative_residual: Array
    angular_conservation_error: Array

    @property
    def converged(self):
        """Whether the linear solve returned usable physical moments."""
        return jnp.all(jnp.isfinite(self.moments))


def _multiply(x, y):
    return jnp.matmul(x, y, precision=lax.Precision.HIGHEST)


def _segment_response(generator):
    """Compute exp(G) and phi_1(G) without dividing by a possibly singular G."""
    identity = jnp.eye(4, dtype=generator.dtype)
    with_scale = jnp.max(jnp.sum(jnp.abs(generator), axis=-1), axis=-1)
    log_scale = jnp.ceil(jnp.log2(jnp.maximum(0.25, with_scale))) + 2
    # Scaling changes the numerical representation of the same entire matrix
    # functions. Its piecewise-constant exponent carries no physical derivative.
    max_doublings = 22
    shifts = lax.stop_gradient(jnp.clip(log_scale, 0, max_doublings).astype(jnp.int32))
    x = generator * jnp.exp2(-shifts.astype(generator.dtype))[..., None, None]
    x2 = _multiply(x, x)
    x3 = _multiply(x, x2)
    x4 = _multiply(x2, x2)

    # At ||x||∞ <= 1/4 the first omitted phi_1 term is < 1e-17.
    # Three degree-three groups require two more matrix products.
    def taylor_group(order):
        return (
            identity / factorial(order + 1) + x / factorial(order + 2)
            + x2 / factorial(order + 3) + x3 / factorial(order + 4)
        )

    integral = taylor_group(0) + _multiply(x4, taylor_group(4) + _multiply(x4, taylor_group(8)))
    transmission = identity + _multiply(x, integral)
    needed = jnp.max(shifts, initial=0)

    def double(response, level):
        def update(response):
            exp_x, phi_x = response
            mask = (shifts > level)[..., None, None]
            updated_phi = _multiply(0.5 * (identity + exp_x), phi_x)
            updated_exp = _multiply(exp_x, exp_x)
            return jnp.where(mask, updated_exp, exp_x), jnp.where(mask, updated_phi, phi_x)

        return lax.cond(level < needed, update, lambda response: response, response), None

    (transmission, integral), _ = lax.scan(
        checkpoint(double), (transmission, integral), jnp.arange(max_doublings),
    )
    accepted = (jnp.isfinite(log_scale) & (log_scale <= max_doublings))[..., None, None]
    return jnp.where(accepted, transmission, jnp.nan), jnp.where(accepted, integral, jnp.nan)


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
) -> AlignedCartesianResult:
    """Solve polarized scattering from aligned electric-dipole material.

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
    """
    shape = material.density.shape
    if len(shape) != 3 or not material.density.size:
        raise ValueError("aligned material must define a nonempty XYZ grid")
    n_cells = prod(shape)
    dtype = material.density.dtype
    directions, weights = jnp.asarray(directions, dtype=dtype), jnp.asarray(weights, dtype=dtype)
    _angular_rule(directions, weights)
    if tol is None:
        tol = 1e-10 if dtype == jnp.float64 else 1e-6
    if not 0 < tol < float("inf") or index(maxiter) < 0:
        raise ValueError("tol must be positive and finite and maxiter must be nonnegative")
    thermal = jnp.broadcast_to(jnp.asarray(thermal_intensity, dtype=dtype), shape).ravel()
    batch, starts = _block_starts(n_cells, ray_batch_size)
    incident = _volume_boundary(incident_stokes, dtype, directions.shape[0], n_cells)
    weights = weights / (4 * jnp.pi)
    zeros = jnp.zeros((n_cells, 9), dtype=dtype)

    def sweep(world_source, *, include_thermal):
        def ordinate(carry, data):
            direction, weight, boundary = data
            basis = aligned_sky_basis(direction)
            eta, rho, absorption = propagation_coefficients(material, basis)
            matrices = propagation_matrix(eta, rho).reshape(n_cells, 4, 4)
            if include_thermal:
                source = absorption.reshape(n_cells, 4) * thermal[..., None]
            else:
                source = world_to_stokes(world_source, basis).reshape(n_cells, 4)

            def ray_block(start):
                paths = volume_ray_block(shape, cell_size, direction, start, batch, dtype)
                if boundary is None:
                    incoming = jnp.zeros((batch, 4), dtype=dtype)
                else:
                    indices = jnp.minimum(start + jnp.arange(batch), n_cells - 1)
                    incoming = boundary[indices]
                stokes = _scan_rays(matrices, source, paths, incoming)
                return pack_coherency(stokes_to_world(stokes, basis))

            contribution = lax.map(checkpoint(ray_block), starts).reshape(-1, 9)[:n_cells]
            return carry + weight * contribution, None

        boundaries = incident if include_thermal else None
        return lax.scan(checkpoint(ordinate), zeros, (directions, weights, boundaries))[0]

    rhs = sweep(None, include_thermal=True)
    if direct_moments is not None:
        direct_moments = jnp.broadcast_to(jnp.asarray(direct_moments), (*shape, 3, 3))
        rhs += pack_coherency(direct_moments).astype(dtype).reshape(n_cells, 9)

    def operator(vector):
        world = unpack_coherency(vector.reshape(*shape, 9))
        source = scattering_coherency(material, world)
        return vector - sweep(source, include_thermal=False).reshape(-1, 1)

    inverse = jnp.broadcast_to(jnp.ones((1, 1), dtype=dtype), (n_cells * 9, 1, 1))
    solution, residual = _solve_scattering_linear(operator, rhs.reshape(-1, 1), inverse, tol, maxiter)
    moments = unpack_coherency(solution.reshape(*shape, 9))
    identity = jnp.eye(3, dtype=dtype)
    projectors = identity - directions[..., :, None] * directions[..., None, :]
    defect = 1.5 * jnp.einsum("a,aij->ij", weights, projectors, precision=lax.Precision.HIGHEST) - identity
    angular_error = lax.stop_gradient(jnp.max(jnp.abs(defect)))
    weight_tol = max(1e-10, 32 * jnp.finfo(dtype).eps)
    valid = _direction_valid(directions, dtype) & jnp.all(weights > 0) & (jnp.abs(weights.sum() - 1) <= weight_tol)
    valid &= angular_error <= max(1e-6, 32 * jnp.finfo(dtype).eps)
    valid &= jnp.all(jnp.isfinite(thermal) & (thermal >= 0))
    valid &= jnp.all(material.density >= 0) & jnp.all(jnp.stack(tuple(jnp.isfinite(a).all() for a in material)))
    if incident is not None:
        valid &= _positive_stokes(incident)
    if direct_moments is not None:
        valid &= _physical_moments(direct_moments, tol)
    valid &= _physical_moments(moments, tol)
    return AlignedCartesianResult(moments * jnp.where(valid, 1, jnp.nan), residual, angular_error)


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
