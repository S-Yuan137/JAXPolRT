"""Stationary non-gray dust radiative equilibrium on a Cartesian grid."""

from typing import NamedTuple

from jax import Array, checkpoint, jvp, lax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres
from jax.typing import ArrayLike

from .cartesian_rays import RayPaths
from .dust import planck_nu
from .excitation import _checked_linear_solution, _convergence_multiplier


class DustEquilibriumSolution(NamedTuple):
    """Cell temperatures, angle-averaged radiation and energy diagnostics."""

    temperature_k: Array
    mean_intensity: Array
    net_cooling_w_kg: Array
    relative_energy_error: Array
    iterations: Array
    converged: Array


def solve_dust_equilibrium(
    frequencies_hz: ArrayLike,
    frequency_weights_hz: ArrayLike,
    kappa_abs_m2_kg: ArrayLike,
    density_kg_m3: ArrayLike,
    angular_weights: ArrayLike,
    paths: RayPaths,
    incident_intensity: ArrayLike,
    *,
    initial_temperature_k: ArrayLike = 15.0,
    heating_w_kg: ArrayLike = 0.0,
    tolerance: float = 1e-7,
    max_iterations: int = 300,
    linear_tolerance: float = 1e-8,
    linear_max_iterations: int = 20,
    frequency_batch_size: int = 4,
) -> DustEquilibriumSolution:
    """Solve the dust energy equation with absorption and thermal emission.

    Supply positive frequencies and frequency integration weights in Hz,
    nonnegative dust absorption opacities in m²/kg and a three-dimensional
    density grid in kg/m³ on the same mass basis. At least one opacity must
    contribute to the quadrature. Incident specific intensity in W m⁻²
    Hz⁻¹ sr⁻¹ can be scalar, isotropic with shape (frequency,), or sampled
    with shape (frequency, angle). In the sampled case each angle uses
    the incoming photon direction, opposite the outward ray from the
    cell centre to the boundary. The value is uniform along the boundary
    for a given angle. Nonnegative deposited heat, in W/kg, and positive
    initial temperatures broadcast to the density grid.

    Prepare open cell-centre paths with cell_center_ray_paths. They have
    axes (angle, flattened XYZ cell, segment) and begin at the target.
    Angular weights are nonnegative with positive sum and are normalized
    to average over solid angle. Hold the geometry and batch and iteration
    sizes fixed under JIT.

    Each ray uses exact segment transfer of piecewise constant emission.
    The energy equation uses radiation evaluated at cell centres. Refine
    the spatial and angular quadratures for optically thick cells and
    boundary fluxes. The solve excludes scattering and transient heating.
    The reported net radiative cooling per mass is 4π ∫κ(B - J)dν. Relative
    energy error is normalized by the local emitted power or deposited
    heat, whichever is larger. Convergence also requires the local
    correction to log temperature to satisfy tolerance. This criterion
    accounts for the reduced thermal response of an opaque cell. In a
    dark scene the equilibrium is zero temperature, and differentiation
    in that branch holds the vanishing absorbed illumination and deposited
    heat fixed. A failed nonlinear solve returns NaN physical fields while
    retaining diagnostics. Derivatives of an illuminated solution use the
    implicit energy Jacobian with a matrix-free linear solve. Tangent and
    adjoint solves independently check the residual in the original
    linear equation and return NaN when it exceeds linear_tolerance.
    """
    inputs = tuple(map(jnp.asarray, (
        frequencies_hz, frequency_weights_hz, kappa_abs_m2_kg, density_kg_m3, angular_weights,
        incident_intensity, initial_temperature_k, heating_w_kg, paths.length,
    )))
    dtype = jnp.promote_types(jnp.result_type(*inputs, 0.0), jnp.float32)
    frequency, bandwidth, opacity, density, weights, incident, initial, heat, lengths = (
        value.astype(dtype) for value in inputs
    )
    if frequency.ndim != 1 or not frequency.size or bandwidth.shape != frequency.shape or opacity.shape != frequency.shape:
        raise ValueError("frequency, integration weights and opacity must be matching nonempty vectors")
    if density.ndim != 3 or min(density.shape) == 0:
        raise ValueError("density_kg_m3 must be a nonempty XYZ grid")
    indices = jnp.asarray(paths.cell_index)
    if (
        weights.ndim != 1 or not weights.size or indices.ndim != 3
        or indices.shape != lengths.shape or indices.shape[:2] != (weights.size, density.size)
        or not indices.shape[-1]
    ):
        raise ValueError("expected nonempty cell-centre paths with shape (angle, cell, segment)")
    if frequency_batch_size < 1 or max_iterations < 1 or linear_max_iterations < 1:
        raise ValueError("batch size and iteration limits must be positive")

    shape, n_cells = density.shape, density.size
    initial = jnp.broadcast_to(initial, shape).reshape(n_cells)
    heat = jnp.broadcast_to(heat, shape).reshape(n_cells)
    weights = weights / weights.sum()
    if incident.ndim < 2:
        incident_mean = jnp.broadcast_to(incident, frequency.shape)
        incident = incident_mean[:, None]
    elif incident.shape == (frequency.size, weights.size):
        incident_mean = incident @ weights
    else:
        raise ValueError("incident_intensity must broadcast to (frequency,) or have shape (frequency, angle)")
    quadrature = (4 * jnp.pi) * bandwidth * opacity
    absorbing_bands = (frequency > 0) & (quadrature > 0)
    thermal_coupling = jnp.any(absorbing_bands)
    batch = min(frequency_batch_size, frequency.size)
    tiny = jnp.finfo(dtype).tiny

    # Geometry and mass columns are frequency-independent. The exclusive
    # prefix is built directly so short near-face segments are not lost
    # to cancellation against a much longer accumulated path.
    columns = density.reshape(n_cells)[indices] * lengths
    front = jnp.pad(jnp.cumsum(columns[..., :-1], axis=-1), ((0, 0), (0, 0), (1, 0)))
    total = front[..., -1] + columns[..., -1]
    other_cells = indices != jnp.arange(n_cells)[None, :, None]

    def first_segment_escape(kappa):
        return weights @ jnp.exp(-kappa * columns[..., 0])

    # The first segment in each open ray lies in the target cell. Its
    # direct response supplies the diagonal of the Λ operator.
    local_escape = lax.map(first_segment_escape, opacity, batch_size=batch)
    escape_resolved = jnp.all(jnp.any(absorbing_bands[:, None] & (local_escape > 0), axis=0))

    def exchange_per_frequency(inputs):
        kappa, background, source = inputs
        absorptance = -jnp.expm1(-kappa * columns)
        # Self-exchange is identically zero, including in the adjoint.
        # Dropping it explicitly prevents bright trapped radiation from
        # cancelling against an equally large transpose contribution.
        response = jnp.where(other_cells, jnp.exp(-kappa * front) * absorptance, 0)
        local = source[None, :, None]
        # B - J is the net exchange with the external boundary and with
        # each source cell. Factoring the transmissions avoids subtracting
        # two almost equal absolute intensities in an opaque cell.
        cooling = jnp.exp(-kappa * total) * (local[..., 0] - background[:, None])
        exchange = jnp.sum(response * (local - source[indices]), axis=-1)
        return weights @ (cooling + exchange)

    def mean_per_frequency(inputs):
        kappa, background, source = inputs
        response = jnp.exp(-kappa * front) * -jnp.expm1(-kappa * columns)
        transmitted = jnp.exp(-kappa * total) * background[:, None]
        return weights @ (transmitted + jnp.sum(response * source[indices], axis=-1))

    def thermal(log_temperature):
        return planck_nu(frequency[:, None], jnp.exp(log_temperature)[None, :])

    def energy(source):
        exchange = lax.map(checkpoint(exchange_per_frequency), (opacity, incident, source), batch_size=batch)
        return quadrature @ exchange

    def relative_error(net, emitted):
        return jnp.abs(net - heat) / jnp.maximum(jnp.maximum(emitted, heat), tiny)

    def thermal_response(log_temperature):
        source, slope = jvp(thermal, (log_temperature,), (jnp.ones_like(log_temperature),))
        return source, quadrature @ (local_escape * slope)

    initial_log_t = jnp.log(initial)
    initial_source, initial_slope = thermal_response(initial_log_t)
    # Row equilibration keeps the root and its linearization on a useful
    # scale when the self-absorption suppresses the net exchange by many
    # orders of magnitude. Holding the scale fixed preserves the root and
    # its implicit derivative.
    reference_source = jnp.maximum(initial_source, incident_mean[:, None])
    reference_power = quadrature @ (local_escape * reference_source)
    scale = lax.stop_gradient(jnp.maximum(tiny, jnp.maximum(heat, reference_power)))

    def residual(log_temperature):
        return (energy(thermal(log_temperature)) - heat) / scale

    def convergence_error(net, emitted, slope):
        resolved = jnp.isfinite(slope) & (slope > 0)
        correction = (heat - net) / jnp.where(resolved, slope, tiny)
        log_temperature_error = jnp.where(resolved, jnp.abs(correction), jnp.inf)
        return correction, jnp.maximum(relative_error(net, emitted), log_temperature_error)

    def correction_at(log_temperature):
        source, slope = thermal_response(log_temperature)
        correction, error = convergence_error(energy(source), quadrature @ source, slope)
        return correction, jnp.max(error)

    def solve(_residual, guess):
        correction, error = correction_at(guess)

        def keep_going(state):
            iteration, _, _, error = state
            return escape_resolved & (iteration < max_iterations) & (error > tolerance)

        def update(state):
            iteration, estimate, correction, _ = state
            # Log coordinates enforce positive temperatures. A bounded
            # temperature change keeps the diagonal iteration stable
            # even when the starting Planck spectrum is very cold.
            new = estimate + jnp.clip(correction, -1.0, 1.0)
            next_correction, next_error = correction_at(new)
            return iteration + 1, new, next_correction, next_error

        iterations, temperature, _, _ = lax.while_loop(keep_going, update, (0, guess, correction, error))
        return temperature, iterations.astype(dtype)

    diag = initial_slope / scale
    inverse = lax.stop_gradient(1 / jnp.where((diag > jnp.finfo(dtype).eps) & jnp.isfinite(diag), diag, 1))

    def krylov(matvec, vector):
        magnitude = jnp.max(jnp.abs(vector))

        def nonzero(rhs):
            normalized = rhs / magnitude
            result, _ = gmres(
                lambda x: matvec(inverse * x), normalized,
                tol=linear_tolerance, maxiter=linear_max_iterations,
                restart=min(24, n_cells), solve_method="incremental",
            )
            candidate = inverse * result
            return magnitude * _checked_linear_solution(matvec, candidate, normalized, linear_tolerance)

        return lax.cond(magnitude == 0, jnp.zeros_like, nonzero, vector)

    def tangent_solve(matvec, rhs):
        return lax.custom_linear_solve(matvec, rhs, solve=krylov, transpose_solve=krylov)

    def illuminated():
        log_t, iterations = lax.custom_root(residual, initial_log_t, solve, tangent_solve, has_aux=True)
        source, slope = thermal_response(log_t)
        net, emitted = energy(source), quadrature @ source
        mean = lax.map(checkpoint(mean_per_frequency), (opacity, incident, source), batch_size=batch)
        _, error = convergence_error(net, emitted, slope)
        converged = thermal_coupling & escape_resolved & jnp.all(jnp.isfinite(error) & (error <= tolerance))
        valid = _convergence_multiplier(converged, dtype)
        return DustEquilibriumSolution(
            jnp.exp(log_t).reshape(shape) * valid, mean.reshape((frequency.size, *shape)) * valid,
            net.reshape(shape) * valid,
            lax.stop_gradient(relative_error(net, emitted).reshape(shape)),
            iterations.astype(jnp.int32), lax.stop_gradient(converged),
        )

    def dark():
        zero = jnp.zeros(shape, dtype=dtype)
        # Only transparent bands can be illuminated on this branch. Their
        # open-boundary intensity propagates uniformly through the grid.
        mean = jnp.broadcast_to(incident_mean.reshape((-1, 1, 1, 1)), (frequency.size, *shape))
        valid = _convergence_multiplier(thermal_coupling, dtype)
        return DustEquilibriumSolution(
            zero * valid, mean * valid, zero * valid, zero,
            jnp.asarray(0, dtype=jnp.int32), lax.stop_gradient(thermal_coupling),
        )

    return lax.cond(jnp.any(absorbing_bands & (incident_mean != 0)) | jnp.any(heat != 0), illuminated, dark)
