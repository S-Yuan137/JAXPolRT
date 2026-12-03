"""Non-local scalar molecular excitation in a plane-parallel slab."""

from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres
from jax.typing import ArrayLike

from .dust import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT
from .excitation import _checked_linear_solution, _convergence_multiplier
from .rayleigh_slab import _exponential_integrals
from .stokes import _mean_transmission


class NonlocalSlabSolution(NamedTuple):
    """Slab populations, radiation and statistical-equilibrium diagnostics."""

    fractions: Array
    mean_photon_occupation: Array
    emergent_intensity: Array
    emergent_contrast: Array
    optical_depth: Array
    frequency_offset_hz: Array
    iterations: Array
    relative_balance_error: Array
    converged: Array
    minimum_profile_coverage: Array


def _photon_background(frequency, temperature):
    energy_k = (_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * frequency
    present = (temperature > 0) & (energy_k < 1000 * temperature)
    x = jnp.where(present, energy_k, 1) / jnp.where(present, temperature, 1)
    return jnp.where(present, jnp.exp(-x) / -jnp.expm1(-x), 0)


def solve_nonlocal_slab(
    level_energies_k: ArrayLike,
    level_weights: ArrayLike,
    upper_level: ArrayLike,
    lower_level: ArrayLike,
    frequency_hz: ArrayLike,
    einstein_a_s: ArrayLike,
    collision_down_s: ArrayLike,
    molecule_density_m3: ArrayLike,
    cell_length_m: ArrayLike,
    sigma_velocity_m_s: ArrayLike,
    temperature_k: ArrayLike,
    *,
    velocity_m_s: ArrayLike = 0.0,
    channel_velocity_m_s: ArrayLike,
    mu: ArrayLike,
    angle_weights: ArrayLike,
    background_temperature_k: ArrayLike = 2.725,
    tolerance: float | None = None,
    max_iterations: int = 500,
    linear_tolerance: float | None = None,
    linear_max_iterations: int = 16,
) -> NonlocalSlabSolution:
    """Solve steady multilevel excitation with non-local line radiation.

    Fields have one depth axis ordered from low to high z. Densities are
    in m^-3, lengths in m, and temperatures in K. ``collision_down_s``
    ends in (from, to) with downward rates in s^-1. The same profiles feed
    excitation in all layers through the angle- and profile-averaged mean
    photon occupation. The model uses complete redistribution within each
    line and omits dust, overlapping transitions and maser saturation.

    Supply positive direction cosines ``mu`` on (0, 1] and matching
    positive quadrature weights for integration over [0, 1]. Both signs
    of mu enter the solve. Velocity is positive along +z. The increasing
    spectral coordinate ``channel_velocity_m_s`` maps to a frequency
    detuning of nu_0 * channel_velocity_m_s / c, so the local profile is
    centred at signed_mu * velocity_m_s. A blackbody at the same optional
    background temperature illuminates both faces. Einstein conversions
    and boundary occupations use each line's rest frequency.

    Fractions end in level, and mean occupations in transition. The
    emergent specific intensity and boundary-subtracted contrast in SI,
    optical depth and frequency offsets have shape (transition, channel).
    These products are for a face-on observer on the +z side. Each material
    layer is piecewise constant and its angular intensity is averaged
    exactly along each cell segment. Refine depth, angle and frequency to
    control discretization. Profile quadrature is normalized per layer and
    angle, and ``minimum_profile_coverage`` reports the smallest original
    velocity integral across their line profiles. Use a resolved frequency
    grid that spans the Doppler-shifted profiles and has coverage near one.

    The nonlinear solve uses a diagonal accelerated lambda iteration.
    Its JVP and VJP use implicit differentiation of the converged rate
    equations with a matrix-free Krylov solve. Each tangent and adjoint
    solve checks the relative residual in its original equation, with
    linear_tolerance defaulting to tolerance. Failed implicit solves
    return NaN. An unconverged or inverted slab returns NaN physical fields
    and retains the diagnostics and the channel coordinates.
    A layer with zero molecule density and zero collision rates has zero
    populations by convention and transmits the radiation unchanged.
    """
    energies, weights, upper, lower, frequency, einstein_a, down = map(jnp.asarray, (
        level_energies_k, level_weights, upper_level, lower_level, frequency_hz, einstein_a_s, collision_down_s,
    ))
    if energies.ndim != 1 or energies.size < 2 or weights.shape != energies.shape:
        raise ValueError("expected matching vectors of level energies and weights")
    if upper.ndim != 1 or not upper.size or any(x.shape != upper.shape for x in (lower, frequency, einstein_a)):
        raise ValueError("expected matching nonempty radiative transition tables")
    n_levels = energies.size
    if down.shape[-2:] != (n_levels, n_levels):
        raise ValueError("collision_down_s must end in the two level axes")

    cells = tuple(map(jnp.asarray, (molecule_density_m3, cell_length_m, sigma_velocity_m_s, temperature_k, velocity_m_s)))
    channels, mu, angular, bath = map(jnp.asarray, (channel_velocity_m_s, mu, angle_weights, background_temperature_k))
    if channels.ndim != 1 or channels.size < 2:
        raise ValueError("channel_velocity_m_s must be a vector with at least two samples")
    if mu.ndim != 1 or not mu.size or angular.shape != mu.shape:
        raise ValueError("mu and angle_weights must be matching nonempty vectors")
    if bath.ndim:
        raise ValueError("background_temperature_k must be a scalar")
    shape = jnp.broadcast_shapes((1,), down.shape[:-2], *(value.shape for value in cells))
    if len(shape) != 1 or not shape[0]:
        raise ValueError("material inputs must broadcast to one nonempty slab depth axis")
    dtype = jnp.promote_types(jnp.result_type(
        energies, weights, frequency, einstein_a, down, *cells, channels, mu, angular, bath, 0.0,
    ), jnp.float32)
    if tolerance is None:
        tolerance = 2e-10 if dtype == jnp.float64 else 2e-5
    if linear_tolerance is None:
        linear_tolerance = tolerance
    energies, weights, frequency, einstein_a, channels, mu, angular, bath = (
        x.astype(dtype) for x in (energies, weights, frequency, einstein_a, channels, mu, angular, bath)
    )
    density, length, width, kinetic, velocity = (jnp.broadcast_to(x.astype(dtype), shape) for x in cells)
    down = jnp.broadcast_to(down.astype(dtype), (*shape, n_levels, n_levels))

    empty = (density == 0) & jnp.all(down == 0, axis=(-2, -1))
    level_identity = jnp.eye(n_levels, dtype=dtype)

    ratios = weights[upper] / weights[lower]
    energy_gap = jnp.maximum(energies[None, :] - energies[:, None], 0)
    collision = down + down.swapaxes(-2, -1) * (weights[None, :] / weights[:, None]) * jnp.exp(
        -energy_gap / kinetic[:, None, None]
    )
    background = _photon_background(frequency, bath)
    rate_scale = jnp.max(collision, axis=(-2, -1)) + jnp.max(einstein_a * (1 + background))
    collision = collision / rate_scale[:, None, None]
    a_rate = einstein_a / rate_scale[:, None]

    directions = jnp.concatenate((mu, -mu))
    quadrature = jnp.concatenate((angular, angular)) / (2 * jnp.sum(angular))
    forward = directions[None, None, :, None] > 0
    step = jnp.diff(channels) / 2
    spectral_weights = jnp.concatenate((step[:1], step[:-1] + step[1:], step[-1:]))
    denominator = jnp.sqrt(2 * jnp.pi) * width

    def gaussian(direction):
        offset = (channels - velocity[:, None, None] * direction[None, :, None]) / width[:, None, None]
        return jnp.exp(-0.5 * offset**2) / denominator[:, None, None]

    profile = gaussian(directions)
    coverage = jnp.sum(profile * spectral_weights, axis=-1)
    weights_v = (profile * spectral_weights / jnp.where(coverage > 0, coverage, 1)[..., None])[:, None]
    weights_va = weights_v * quadrature[None, None, :, None]
    line_column = (density * length)[:, None] * (einstein_a * (_LIGHT_SPEED / frequency)**3 / (8 * jnp.pi))
    path_profile = line_column[:, :, None, None] * (profile / jnp.abs(directions)[None, :, None])[:, None]
    normal_profile = line_column[..., None] * gaussian(jnp.ones(1, dtype=dtype))

    def ray_order(x):
        return jnp.where(forward, x, x[::-1])

    def exchange(fractions):
        upper_fraction = fractions[:, upper]
        population_difference = ratios * fractions[:, lower] - upper_fraction
        tau = path_profile * jnp.maximum(population_difference, 0)[..., None, None]
        mean, mean_source = _exponential_integrals(tau)
        source = path_profile * upper_fraction[..., None, None]

        def traverse(incoming, layer):
            trans, mean_trans, emit = layer
            return trans * incoming + mean_trans * emit, mean_trans * incoming

        incident = jnp.broadcast_to(background[:, None, None], (frequency.size, directions.size, channels.size))
        _, incoming_mean = lax.scan(traverse, incident, (
            ray_order(jnp.exp(-tau)), ray_order(mean), ray_order(source),
        ))
        # The local lambda term is known exactly for a homogeneous segment.
        # Multiplying it by the population difference in the rate equations
        # changes spontaneous A to A times the mean segment transmission.
        escape = jnp.sum(weights_va * mean, axis=(-2, -1))
        remote = jnp.sum(weights_va * ray_order(incoming_mean), axis=(-2, -1))
        occupation = remote + jnp.sum(weights_va * mean_source * source, axis=(-2, -1))
        return escape, remote, occupation, population_difference

    def transitions(escape, photons):
        rates = collision.at[:, upper, lower].add(a_rate * (escape + photons))
        return rates.at[:, lower, upper].add(a_rate * ratios * photons)

    def balance_matrix(rates):
        generator = rates.swapaxes(-2, -1) - rates.sum(axis=-1)[..., None] * level_identity
        normalized = generator.at[:, 0, :].set(1)
        return jnp.where(empty[:, None, None], level_identity, normalized)

    target = jnp.zeros((*shape, n_levels), dtype=dtype).at[:, 0].set(~empty)

    def residual(fractions):
        escape, remote, _, _ = exchange(fractions)
        return jnp.einsum("dij,dj->di", balance_matrix(transitions(escape, remote)), fractions) - target

    def solve(_residual, initial):
        def iterate(state):
            i, fractions, _ = state
            escape, remote, _, _ = exchange(fractions)
            updated = jnp.linalg.solve(balance_matrix(transitions(escape, remote)), target[..., None])[..., 0]
            floor = jnp.finfo(dtype).eps * jnp.abs(updated).max(axis=-1, keepdims=True) + jnp.finfo(dtype).tiny
            error = jnp.max(jnp.abs(updated - fractions) / jnp.maximum(jnp.abs(updated), floor))
            return i + 1, updated, error

        i, solution, error = lax.while_loop(
            lambda state: (state[0] < max_iterations) & (state[2] > tolerance),
            iterate, (0, initial, jnp.asarray(jnp.inf, dtype=dtype)),
        )
        return solution, (i.astype(dtype), error)

    def tangent_solve(linear, rhs):
        def krylov(matvec, vector):
            scale = jnp.max(jnp.abs(vector))

            def nonzero(value):
                normalized = value / scale
                answer, _ = gmres(
                    matvec, normalized, tol=linear_tolerance, atol=0, maxiter=linear_max_iterations, restart=32,
                    solve_method="incremental",
                )
                return scale * _checked_linear_solution(matvec, answer, normalized, linear_tolerance)

            return lax.cond(scale == 0, jnp.zeros_like, nonzero, vector)

        return lax.custom_linear_solve(linear, rhs, solve=krylov, transpose_solve=krylov)

    initial = weights * jnp.exp(-(energies - energies.min()) / kinetic[:, None])
    initial = jnp.where(empty[:, None], 0, initial / initial.sum(axis=-1, keepdims=True))
    fractions, (iterations, error) = lax.custom_root(
        residual, initial, solve, tangent_solve, has_aux=True,
    )
    _, _, occupation, population_difference = exchange(fractions)
    physical_rates = transitions(1, occupation)
    inflow = jnp.einsum("dij,di->dj", physical_rates, fractions)
    outflow = fractions * physical_rates.sum(axis=-1)
    turnover = inflow + outflow
    floor = jnp.finfo(dtype).eps * turnover.max(axis=-1, keepdims=True) + jnp.finfo(dtype).tiny
    balance = (jnp.abs(inflow - outflow) / jnp.maximum(turnover, floor)).max(axis=-1)
    converged = (error <= tolerance) & jnp.all(balance <= 5 * tolerance) & jnp.all(fractions >= 0)
    converged &= jnp.all((population_difference >= 0) | (density[:, None] == 0)) & jnp.all(coverage > 0)
    converged &= jnp.all((mu > 0) & (mu <= 1) & (angular > 0)) & jnp.all(step > 0)

    # Preserve small background-subtracted signals and faint positive
    # emergent intensities with separate recurrences.
    absorption = jnp.maximum(population_difference, 0)
    normal_tau = normal_profile * absorption[..., None]
    absolute_source = normal_profile * fractions[:, upper][..., None]
    contrast_source = normal_profile * (fractions[:, upper] - absorption * background)[..., None]

    def traverse_normal(incoming, cell):
        tau, emission, excess = cell
        transmission, mean = jnp.exp(-tau), _mean_transmission(tau)
        absolute, difference = incoming
        return (transmission * absolute + mean * emission, transmission * difference + mean * excess), None

    incident = jnp.broadcast_to(background[:, None], normal_tau.shape[1:])
    (absolute, emergent), _ = lax.scan(
        traverse_normal, (incident, jnp.zeros_like(incident)), (normal_tau, absolute_source, contrast_source),
    )
    intensity_unit = (2 * _PLANCK_CONSTANT * frequency * (frequency / _LIGHT_SPEED)**2)[:, None]
    valid = _convergence_multiplier(converged, dtype)
    return NonlocalSlabSolution(
        fractions * valid, occupation * valid, intensity_unit * absolute * valid, intensity_unit * emergent * valid,
        normal_tau.sum(axis=0) * valid, (frequency / _LIGHT_SPEED)[:, None] * channels,
        iterations.astype(jnp.int32), lax.stop_gradient(balance), lax.stop_gradient(converged),
        lax.stop_gradient(coverage.min()),
    )
