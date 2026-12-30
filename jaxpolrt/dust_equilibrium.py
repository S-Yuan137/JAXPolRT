"""Stationary non-gray dust radiative equilibrium on a Cartesian grid."""

from typing import NamedTuple

from jax import Array, checkpoint, custom_jvp, jvp, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._parallel import angular_blocks
from .cartesian_rays import RayPaths
from .dust import planck_nu
from .excitation import _convergence_multiplier, _solve_implicit_krylov


class DustEquilibriumSolution(NamedTuple):
    """Cell temperatures, angle-averaged radiation and energy diagnostics."""

    temperature_k: Array
    mean_intensity: Array
    net_cooling_w_kg: Array
    relative_energy_error: Array
    iterations: Array
    converged: Array


@custom_jvp
def _dark_zero(value, activates_heating):
    """Zero primal, with undefined sensitivity to inputs that can heat the cloud."""
    # Keep the mapped scene axis even when only the activation mask varies.
    # A literal scalar loses this axis under vmap of the conditional JVP.
    return jnp.sum(value * 0) + jnp.sum(jnp.asarray(activates_heating, value.dtype) * 0)


@_dark_zero.defjvp
def _dark_zero_jvp(primals, tangents):
    value, activates_heating = primals
    # At T=0 every positive-frequency Planck slope vanishes. A nonzero
    # power perturbation has no finite implicit temperature response.
    # Keep this linear in the tangent so transposition rejects it too.
    slope = jnp.where(activates_heating, jnp.asarray(jnp.nan, value.dtype), 0)
    return _dark_zero(value, activates_heating), jnp.sum(slope * tangents[0])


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
    angle_mesh=None,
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
    initial temperatures broadcast to the density grid. All physical
    inputs must be finite. Negative density, opacity, incident intensity,
    heat or angular weights invalidate the solve, including under JIT.
    Zero density gives the equilibrium of a test grain. Zero absorption
    in every band leaves the temperature undefined.

    Prepare open cell-centre paths with cell_center_ray_paths. They have
    axes (angle, flattened XYZ cell, segment) and begin at the target.
    Angular weights are nonnegative with positive sum and are normalized
    to average over solid angle. Hold the geometry and batch and iteration
    sizes fixed under JIT. Optional angle_mesh distributes whole rays
    along the last mesh axis. Net exchange is summed across devices
    before adding deposited heat once per cell.

    Each ray uses exact segment transfer of piecewise constant emission.
    The energy equation uses radiation evaluated at cell centres. Refine
    the spatial and angular quadratures for optically thick cells and
    boundary fluxes. The solve excludes scattering and transient heating.
    The reported net radiative cooling per mass is 4π ∫κ(B - J)dν. Relative
    energy error is normalized by the local emitted power or deposited
    heat, whichever is larger. Convergence also requires the local
    correction to log temperature to satisfy tolerance. This criterion
    accounts for the reduced thermal response of an opaque cell. In a
    dark scene the equilibrium is zero temperature. Differentiating
    temperature or radiation with respect to inputs that can turn on
    heating returns NaN at this singular boundary. Hold these inputs
    fixed to differentiate within the dark branch. A failed nonlinear
    solve returns NaN physical fields while retaining diagnostics.
    Derivatives of an illuminated solution use the implicit energy
    Jacobian with a matrix-free linear solve. Tangent and
    adjoint solves independently check the residual in the original
    linear equation and return NaN when it exceeds linear_tolerance.

    For the radiative terms in the energy balance see Steinacker, Baes
    & Gordon (2013), Eqs. (11)–(13), here integrated over frequency.
    """
    inputs = tuple(map(jnp.asarray, (
        frequencies_hz, frequency_weights_hz, kappa_abs_m2_kg, density_kg_m3, angular_weights,
        incident_intensity, initial_temperature_k, heating_w_kg, paths.length,
    )))
    dtype = jnp.promote_types(jnp.result_type(*inputs, 0.0), jnp.float32)
    inputs = tuple(value.astype(dtype) for value in inputs)
    frequency, bandwidth, opacity, density, raw_weights, incident, initial, heat, lengths = inputs
    if frequency.ndim != 1 or not frequency.size or bandwidth.shape != frequency.shape or opacity.shape != frequency.shape:
        raise ValueError("frequency, integration weights and opacity must be matching nonempty vectors")
    if density.ndim != 3 or min(density.shape) == 0:
        raise ValueError("density_kg_m3 must be a nonempty XYZ grid")
    indices = jnp.asarray(paths.cell_index)
    if (
        raw_weights.ndim != 1 or not raw_weights.size or indices.ndim != 3
        or indices.shape != lengths.shape or indices.shape[:2] != (raw_weights.size, density.size)
        or not indices.shape[-1]
    ):
        raise ValueError("expected nonempty cell-centre paths with shape (angle, cell, segment)")
    if frequency_batch_size < 1 or max_iterations < 1 or linear_max_iterations < 1:
        raise ValueError("batch size and iteration limits must be positive")

    shape, n_cells = density.shape, density.size
    initial = jnp.broadcast_to(initial, shape).reshape(n_cells)
    heat = jnp.broadcast_to(heat, shape).reshape(n_cells)
    total_weight = raw_weights.sum()
    weights = raw_weights / jnp.where(total_weight > 0, total_weight, 1)
    if incident.ndim < 2:
        incident_mean = jnp.broadcast_to(incident, frequency.shape)
        incident = incident_mean[:, None]
    elif incident.shape == (frequency.size, weights.size):
        incident_mean = incident @ weights
    else:
        raise ValueError("incident_intensity must broadcast to (frequency,) or have shape (frequency, angle)")
    quadrature = (4 * jnp.pi) * bandwidth * opacity
    absorbing_bands = (frequency > 0) & (quadrature > 0)
    # Check values inside the traced function, including the dark branch.
    # A zero density is allowed (test-grain limit), but without absorption
    # the temperature is unconstrained even in a dark scene.
    valid_inputs = (
        jnp.any(absorbing_bands) & jnp.all(jnp.isfinite(quadrature))
        & jnp.all(frequency > 0) & jnp.all(bandwidth > 0) & jnp.all(initial > 0)
        & (total_weight > 0) & jnp.isfinite(total_weight)
    )
    for value in inputs:
        valid_inputs &= jnp.all(jnp.isfinite(value) & (value >= 0))
    batch = min(frequency_batch_size, frequency.size)
    tiny = jnp.finfo(dtype).tiny

    # Geometry and mass columns are frequency-independent. The exclusive
    # prefix is built directly so short near-face segments are not lost
    # to cancellation against a much longer accumulated path.
    columns = density.reshape(n_cells)[indices] * lengths
    front = jnp.pad(jnp.cumsum(columns[..., :-1], axis=-1), ((0, 0), (0, 0), (1, 0)))
    total = front[..., -1] + columns[..., -1]
    other_cells = indices != jnp.arange(n_cells)[None, :, None]

    def escape(block):
        w, first = block
        return lax.map(lambda k: w @ jnp.exp(-k * first), opacity, batch_size=batch)

    # The first segment in each open ray lies in the target cell.
    local_escape = angular_blocks(escape, weights, columns[..., 0], angle_mesh)
    escape_resolved = jnp.all(jnp.any(absorbing_bands[:, None] & (local_escape > 0), axis=0))

    backgrounds = jnp.broadcast_to(incident.T, (weights.size, frequency.size))
    rays = columns, front, total, other_cells, indices, backgrounds

    def transport(source, *, mean=False):
        def block(data):
            w, (columns, front, total, other_cells, indices, boundary) = data

            def per_frequency(inputs):
                kappa, background, source = inputs
                if mean:
                    response = jnp.exp(-kappa * front) * -jnp.expm1(-kappa * columns)
                    transmitted = jnp.exp(-kappa * total) * background[:, None]
                    return w @ (transmitted + jnp.sum(response * source[indices], axis=-1))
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
                return w @ (cooling + exchange)

            values = lax.map(checkpoint(per_frequency), (opacity, boundary.T, source), batch_size=batch)
            # Communicate one cell vector per residual regardless of band count.
            return values if mean else quadrature @ values

        return angular_blocks(block, weights, rays, angle_mesh)

    def thermal(log_temperature):
        return planck_nu(frequency[:, None], jnp.exp(log_temperature)[None, :])

    def relative_error(net, emitted):
        return jnp.abs(net - heat) / jnp.maximum(jnp.maximum(emitted, heat), tiny)

    def thermal_response(log_temperature):
        source, slope = jvp(thermal, (log_temperature,), (jnp.ones_like(log_temperature),))
        return source, quadrature @ (local_escape * slope)

    def convergence_error(net, emitted, slope):
        resolved = jnp.isfinite(slope) & (slope > 0)
        correction = (heat - net) / jnp.where(resolved, slope, tiny)
        log_temperature_error = jnp.where(resolved, jnp.abs(correction), jnp.inf)
        return correction, jnp.maximum(relative_error(net, emitted), log_temperature_error)

    def correction_at(log_temperature):
        source, slope = thermal_response(log_temperature)
        correction, error = convergence_error(transport(source), quadrature @ source, slope)
        return correction, jnp.max(error), slope

    def illuminated():
        guess = jnp.log(initial)

        def keep_going(state):
            iteration, _, _, error, _ = state
            return escape_resolved & (iteration < max_iterations) & (error > tolerance)

        def update(state):
            iteration, estimate, correction, _, _ = state
            # Log coordinates enforce positive temperatures. A bounded
            # temperature change keeps the diagonal iteration stable
            # even when the starting Planck spectrum is very cold.
            new = estimate + jnp.clip(correction, -1.0, 1.0)
            return iteration + 1, new, *correction_at(new)

        # Differentiate the energy equation, never the iteration history.
        # The last local response is the Jacobian diagonal in log T. Dividing
        # both sides by it gives a unit diagonal even deep in the Wien tail.
        # Hold this row scaling fixed in both the tangent and adjoint systems.
        iterations, root, _, _, slope = lax.stop_gradient(
            lax.while_loop(keep_going, update, (0, guess, *correction_at(guess)))
        )
        scale = jnp.where(jnp.isfinite(slope) & (slope > 0), slope, 1)

        def residual(log_temperature):
            return (transport(thermal(log_temperature)) - heat) / scale

        def tangent_solve(matvec, rhs):
            return _solve_implicit_krylov(
                matvec, rhs, linear_tolerance, linear_max_iterations, restart=min(24, n_cells),
            )

        log_t = lax.custom_root(residual, root, lambda _, solved: solved, tangent_solve)
        source = thermal(log_t)
        net, emitted = transport(source), quadrature @ source
        mean = transport(source, mean=True)
        _, error = convergence_error(net, emitted, slope)
        converged = escape_resolved & jnp.all(jnp.isfinite(error) & (error <= tolerance))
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
        # Track each independent route out of darkness. In particular,
        # varying opacity can absorb light in a previously transparent band.
        active_angles = jnp.any(absorbing_bands[:, None] & (incident > 0), axis=0)
        # Net cooling at equilibrium still equals the deposited power.
        dark_limit = (
            _dark_zero(heat, True)
            + _dark_zero(incident, absorbing_bands[:, None] & (weights > 0))
            + _dark_zero(raw_weights, active_angles)
            + _dark_zero(opacity, incident_mean > 0)
        )
        return DustEquilibriumSolution(
            zero + dark_limit, mean + dark_limit, heat.reshape(shape), zero,
            jnp.asarray(0, dtype=jnp.int32), jnp.asarray(True),
        )

    def invalid():
        # A constant NaN would have a zero derivative. Retain dependence
        # on each continuous input when rejecting a traced trial.
        bad = jnp.asarray(jnp.nan, dtype) * sum(jnp.sum(value) for value in inputs)
        field = jnp.broadcast_to(bad, shape)
        return DustEquilibriumSolution(
            field, jnp.broadcast_to(field, (frequency.size, *shape)), field, lax.stop_gradient(field),
            jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False),
        )

    lit = jnp.any(absorbing_bands & (incident_mean != 0)) | jnp.any(heat != 0)
    return lax.cond(valid_inputs, lambda: lax.cond(lit, illuminated, dark), invalid)
