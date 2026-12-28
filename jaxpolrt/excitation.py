"""Local multilevel statistical equilibrium with photon trapping."""

from math import prod
from operator import index
from typing import NamedTuple

from jax import Array, lax, vmap
from jax.core import Tracer
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve
from jax.scipy.sparse.linalg import gmres
from jax.typing import ArrayLike

from ._constants import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT
from ._krylov import row_gmres
from .stokes import _mean_transmission


class EscapeProbabilitySolution(NamedTuple):
    """Local level fractions, line-center optical depths and solver diagnostics."""

    fractions: Array
    optical_depth: Array
    iterations: Array
    relative_balance_error: Array
    converged: Array


def _convergence_multiplier(valid, dtype):
    """Invalidate failed physical values and their JVPs and VJPs."""
    return jnp.where(valid, jnp.asarray(1, dtype), jnp.asarray(jnp.nan, dtype))


def _checked_linear_solution(matvec, solution, rhs, tolerance):
    """Check the true RHS-relative residual on a unit-scale system."""
    error = jnp.linalg.norm(jnp.ravel(matvec(solution) - rhs))
    limit = tolerance * jnp.linalg.norm(jnp.ravel(rhs))
    valid = jnp.all(jnp.isfinite(solution)) & jnp.isfinite(error) & (error <= limit)
    return solution * _convergence_multiplier(valid, solution.dtype)


def _solve_implicit_linear(linear, rhs, solve_normalized, tolerance, *, transpose_solve=None):
    """Solve and validate each tangent or adjoint system at unit RHS scale."""
    def checked_solve(matvec, vector, solver):
        scale = jnp.max(jnp.abs(vector))

        def nonzero(value):
            normalized = value / scale
            solution = solver(matvec, normalized)
            physical = scale * _checked_linear_solution(matvec, solution, normalized, tolerance)
            # A finite normalized residual can still give an unrepresentable
            # physical derivative. Reject the entire vector after rescaling.
            return jnp.where(jnp.all(jnp.isfinite(physical)), physical, jnp.nan)

        def zero_or_invalid(value):
            return jnp.where(scale == 0, jnp.zeros_like(value), jnp.nan)

        return lax.cond(jnp.isfinite(scale) & (scale > 0), nonzero, zero_or_invalid, vector)

    if transpose_solve is None:
        transpose_solve = solve_normalized
    return lax.custom_linear_solve(
        linear, rhs,
        solve=lambda matvec, vector: checked_solve(matvec, vector, solve_normalized),
        transpose_solve=lambda matvec, vector: checked_solve(matvec, vector, transpose_solve),
    )


def _rate_factors(blocks):
    """Factor one normalized rate matrix per cell for use only in Krylov solves."""
    lu, pivots = lu_factor(lax.stop_gradient(blocks))
    # Skip a nonfinite or weak-pivot block instead of amplifying its error.
    # Each matrix has a normalization row of ones or is the identity.
    resolved = jnp.all(jnp.isfinite(lu), axis=(-2, -1))
    diagonal = jnp.abs(jnp.diagonal(lu, axis1=-2, axis2=-1))
    resolved &= jnp.min(diagonal, axis=-1) > jnp.sqrt(jnp.finfo(lu.dtype).eps)
    size = blocks.shape[-1]
    return (
        jnp.where(resolved[..., None, None], lu, jnp.eye(size, dtype=lu.dtype)),
        jnp.where(resolved[..., None], pivots, jnp.arange(size, dtype=pivots.dtype)),
    )


def _scaled_population_solve(linear, rhs, tolerance):
    """Use rate coordinates for a constrained single-precision tangent."""
    jacobian = vmap(linear)(jnp.eye(rhs.size, dtype=rhs.dtype)).T
    # Row zero is sum(dp), not a rate equation. Scale populations by
    # their rate-column magnitudes, then equilibrate the constraint.
    rates = jnp.max(jnp.abs(jacobian[1:]), axis=0)
    rates = jnp.where(rates > 0, rates, 1)
    rows = jnp.ones_like(rhs).at[0].set(jnp.min(rates))
    matrix = (jacobian * rows[:, None]) / rates

    def solve(matvec, vector, *, transpose=False):
        # B = R J D. Solve B y = R b and return D y. The adjoint
        # solves B.T z = D g and returns R z. Check the actual linear
        # operator in these same units, including the conservation row.
        left, right = (1 / rates, rows) if transpose else (rows, 1 / rates)
        scaled_rhs = left * vector
        scale = jnp.max(jnp.abs(scaled_rhs))
        scale = jnp.where(scale == 0, 1, scale)
        unit = scaled_rhs / scale
        factors = lu_factor(matrix)
        solution = lu_solve(factors, unit, trans=1 if transpose else 0)
        checked = _checked_linear_solution(lambda x: left * matvec(right * x), solution, unit, tolerance)
        physical = right * (scale * checked)
        # Equilibrated columns have unit maximum. Reject unresolved
        # pivots even if the current RHS misses a singular direction.
        resolved = jnp.min(jnp.abs(jnp.diag(factors[0]))) > rhs.size * jnp.finfo(rhs.dtype).eps
        return jnp.where(resolved & jnp.all(jnp.isfinite(physical)), physical, jnp.nan)

    return lax.custom_linear_solve(
        linear, rhs, solve=solve, transpose_solve=lambda op, b: solve(op, b, transpose=True),
    )


def _solve_implicit_krylov(linear, rhs, tolerance, max_iterations, *, restart=32, inverse=None,
                           rate_blocks=None, row_basis=False):
    """Use diagonal or local rate-block right preconditioning in both orientations."""
    if inverse is not None and rate_blocks is not None:
        raise ValueError("choose one right preconditioner")
    factors = None if rate_blocks is None else _rate_factors(rate_blocks)

    def solve(matvec, vector, *, transpose=False):
        def precondition(value):
            if factors is not None:
                return lu_solve(factors, value[..., None], trans=int(transpose))[..., 0]
            return value if inverse is None else inverse * value

        if row_basis:
            # This solver applies the right preconditioner to each update.
            # Its solution is already in physical coordinates. The outer
            # custom_linear_solve still checks both true residuals.
            return row_gmres(matvec, vector, precondition, tolerance, restart, max_iterations)[0]
        solution, _ = gmres(
            lambda value: matvec(precondition(value)), vector, tol=tolerance, atol=0, maxiter=max_iterations,
            restart=restart, solve_method="incremental",
        )
        return precondition(solution)

    return _solve_implicit_linear(
        linear, rhs, solve, tolerance,
        transpose_solve=lambda matvec, vector: solve(matvec, vector, transpose=True),
    )


def _blackbody_occupation(line_temperature, bath):
    """Photon occupation from broadcast-compatible hν/k and bath temperatures."""
    # At hν/kT > 1000 the occupation is below the FP64 range. Mask those
    # temperatures before dividing, including an exactly zero background.
    populated = (bath > 0) & (bath >= line_temperature / 1000)
    safe_bath = jnp.where(populated, bath, 1)
    x = jnp.where(populated, line_temperature / safe_bath, 1)
    # Negative exponents preserve the occupation derivative in the Wien tail.
    return jnp.where(populated, jnp.exp(-x) / -jnp.expm1(-x), 0)


def _collision_rates(downward, energies, weights, temperature):
    """Complete the rate matrix using detailed balance on its last two axes."""
    energy_gap = jnp.maximum(energies[None, :] - energies[:, None], 0)
    return downward + downward.swapaxes(-2, -1) * (weights[None, :] / weights[:, None]) * jnp.exp(
        -energy_gap / temperature[..., None, None],
    )


def _level_indices(upper, lower, n_levels):
    """Keep all gather/scatter indices in bounds even for invalid traced tables."""
    if any(not jnp.issubdtype(x.dtype, jnp.integer) for x in (upper, lower)):
        raise ValueError("level indices must be integers")
    valid = jnp.all((upper >= 0) & (upper < n_levels) & (lower >= 0) & (lower < n_levels))
    return jnp.where(valid, upper, 0), jnp.where(valid, lower, 0), valid


def _valid_material(energies, weights, upper, lower, frequency, einstein_a, down, density, width, kinetic, bath):
    """Validate one independent cell or the entire non-local domain."""
    def nonnegative(x):
        return jnp.all(jnp.isfinite(x) & (x >= 0))

    valid = nonnegative(density) & nonnegative(down) & nonnegative(bath) & nonnegative(einstein_a)
    for x in (width, kinetic, weights, frequency):
        valid &= jnp.all(jnp.isfinite(x) & (x > 0))
    valid &= jnp.all(jnp.isfinite(energies)) & jnp.all((upper != lower) & (energies[upper] >= energies[lower]))
    valid &= jnp.all((down == 0) | (energies[:, None] >= energies[None, :]))
    return valid & jnp.all(jnp.diagonal(down, axis1=-2, axis2=-1) == 0)


def _rate_scale(collision, spontaneous):
    # Common rate units cancel from statistical equilibrium. Their derivative
    # must not multiply a finite residual, even at a tie between rate maxima.
    scale = collision.max(axis=(-2, -1)) + spontaneous.max(axis=-1)
    return lax.stop_gradient(jnp.where(scale > 0, scale, 1))


def _normalized_generator(rates, empty):
    """Steady rate equations with a normalization row and identity in vacuum."""
    identity = jnp.eye(rates.shape[-1], dtype=rates.dtype)
    generator = rates.swapaxes(-2, -1) - rates.sum(axis=-1)[..., None, :] * identity
    return jnp.where(empty[..., None, None], identity, generator.at[..., 0, :].set(1))


def _population_balance_error(rates, fractions):
    """Largest level imbalance relative to inflow plus outflow in each cell."""
    inflow = jnp.einsum("...ij,...i->...j", rates, fractions)
    outflow = fractions * rates.sum(axis=-1)
    turnover = inflow + outflow
    precision = jnp.finfo(fractions.dtype)
    floor = precision.eps * turnover.max(axis=-1, keepdims=True) + precision.tiny
    return (jnp.abs(inflow - outflow) / jnp.maximum(turnover, floor)).max(axis=-1)


def downward_collision_rates(
    temperature_k: ArrayLike,
    collider_density_m3: ArrayLike,
    temperature_grid_k: ArrayLike,
    upper_level: ArrayLike,
    lower_level: ArrayLike,
    downward_m3_s: ArrayLike,
    *,
    n_levels: int,
) -> Array:
    """Interpolate one collision partner and scatter its downward rates.

    Temperature knots are increasing. The table is (n_transitions, n_knots)
    in m^3/s, indexed by zero-based upper and lower levels. Interpolation is
    linear in kinetic temperature and holds the endpoint rates outside the
    grid. For applications, check that the model temperatures are within the
    catalog range. The matrix ends in (from_level, to_level) and is in s^-1.
    Add matrices for different partners before solving statistical equilibrium.
    Keep n_levels static under JIT. An out-of-range level raises ValueError
    for concrete indices and invalidates the matrix with NaNs under tracing.
    """
    try:
        n_levels = index(n_levels)
    except TypeError as error:
        raise ValueError("n_levels must be a positive integer") from error
    if n_levels < 1:
        raise ValueError("n_levels must be a positive integer")
    temperature, density, grid, upper, lower, table = (
        jnp.asarray(value)
        for value in (
            temperature_k, collider_density_m3, temperature_grid_k,
            upper_level, lower_level, downward_m3_s,
        )
    )
    if grid.ndim != 1 or grid.size < 2 or upper.ndim != 1 or lower.shape != upper.shape:
        raise ValueError("expected a temperature grid and matching transition index vectors")
    if table.shape != (upper.size, grid.size):
        raise ValueError("downward_m3_s must be (n_transitions, n_temperatures)")
    upper, lower, valid = _level_indices(upper, lower, n_levels)
    if not isinstance(valid, Tracer) and not valid:
        raise ValueError("collision level indices must be in [0, n_levels)")
    temperature, density = jnp.broadcast_arrays(temperature, density)
    interpolated = vmap(lambda row: jnp.interp(temperature, grid, row))(table)
    rates = density[..., None] * jnp.moveaxis(interpolated, 0, -1)
    matrix = jnp.zeros((*temperature.shape, n_levels, n_levels), rates.dtype).at[..., upper, lower].add(rates)
    return matrix * _convergence_multiplier(valid, matrix.dtype)


def solve_escape_probability(
    level_energies_k: ArrayLike,
    level_weights: ArrayLike,
    upper_level: ArrayLike,
    lower_level: ArrayLike,
    frequency_hz: ArrayLike,
    einstein_a_s: ArrayLike,
    collision_down_s: ArrayLike,
    molecule_density_m3: ArrayLike,
    escape_length_m: ArrayLike,
    sigma_velocity_m_s: ArrayLike,
    temperature_k: ArrayLike,
    background_temperature_k: ArrayLike = 2.725,
    *,
    background_occupation: ArrayLike | None = None,
    tolerance: float = 2e-6,
    max_iterations: int = 100,
    linear_tolerance: float | None = None,
) -> EscapeProbabilitySolution:
    """Solve multilevel statistical equilibrium for a finite local column.

    See van der Tak et al. (2007), Eqs. 12–15, 18 and 21,
    doi:10.1051/0004-6361:20066820. The finite-column prescription and
    collision data sources are described in docs/references/excitation.md.

    Energies are divided by Boltzmann's constant. Radiative data are matching
    vectors over transitions with zero-based level indices. The input
    collision matrix has downward rates in s^-1 with shape (..., n, n)
    in (from, to) order. Upward rates follow detailed balance at temperature_k.
    The other cell quantities broadcast over the leading axes.

    Uses beta = (1 - exp(-tau)) / tau at line-center optical depth through
    the supplied escape length, and an isotropic Planck background by
    default. To prescribe angle-averaged photon occupations in the same
    radiative-transition order, pass background_occupation. It replaces
    the Planck background and broadcasts to (..., n_transitions). Both
    upward and downward radiative rates are weighted by beta. The
    length represents a local velocity-coherent column. It is independent
    of the observer's ray path. The approximation omits intercell radiative
    coupling, overlap and maser feedback. Inverted or unconverged cells
    return NaN fractions and optical depths, with the diagnostics retained.
    A negative or nonfinite prescribed occupation also invalidates its cell.

    Tolerance controls the relative fractional population change. The
    returned relative_balance_error compares the rate imbalance to the
    total inflow and outflow at each level. The derivative is implicit at
    the converged statistical equilibrium. The tangent and adjoint solves
    each check their relative residual. In float32 the check uses
    equilibrated rate coordinates and the corresponding dual coordinates
    for the adjoint. The nonlinear balance check is unchanged. A failed solve
    returns NaN. The default linear tolerance is the larger of tolerance
    and 50 machine epsilons.
    """
    energies, weights, upper, lower, frequency, einstein_a, down = (
        jnp.asarray(value)
        for value in (
            level_energies_k, level_weights, upper_level, lower_level,
            frequency_hz, einstein_a_s, collision_down_s,
        )
    )
    if energies.ndim != 1 or energies.size < 2 or weights.shape != energies.shape:
        raise ValueError("level energies and weights must be matching vectors of at least two entries")
    if upper.ndim != 1 or not upper.size or any(value.shape != upper.shape for value in (lower, frequency, einstein_a)):
        raise ValueError("the radiative transition tables must be matching nonempty vectors")
    n_levels = energies.size
    upper, lower, valid_indices = _level_indices(upper, lower, n_levels)
    if down.shape[-2:] != (n_levels, n_levels):
        raise ValueError("collision_down_s must end in (n_levels, n_levels)")
    cells = tuple(jnp.asarray(value) for value in (
        molecule_density_m3, escape_length_m, sigma_velocity_m_s, temperature_k,
    ))
    if background_occupation is None:
        radiation = jnp.asarray(background_temperature_k)
        radiation_shape, transition_shape = radiation.shape, ()
    else:
        radiation = jnp.atleast_1d(jnp.asarray(background_occupation))
        if not (jnp.issubdtype(radiation.dtype, jnp.floating) or jnp.issubdtype(radiation.dtype, jnp.integer)):
            raise ValueError("background_occupation must be real-valued")
        if radiation.shape[-1] not in (1, upper.size):
            raise ValueError("background_occupation must be scalar or end in the radiative-transition axis")
        radiation_shape, transition_shape = radiation.shape[:-1], (upper.size,)
    inputs = (energies, weights, frequency, einstein_a, down, *cells, radiation)
    if any(not (jnp.issubdtype(x.dtype, jnp.floating) or jnp.issubdtype(x.dtype, jnp.integer)) for x in inputs):
        raise ValueError("physical inputs must be real-valued")
    dtype = jnp.promote_types(jnp.result_type(*inputs, 0.0), jnp.float32)
    if linear_tolerance is None:
        linear_tolerance = max(tolerance, 50 * jnp.finfo(dtype).eps)
    shape = jnp.broadcast_shapes(down.shape[:-2], radiation_shape, *(value.shape for value in cells))
    count = prod(shape)
    down = jnp.broadcast_to(down.astype(dtype), (*shape, n_levels, n_levels)).reshape(count, n_levels, n_levels)
    density, length, sigma, temperature = (
        jnp.broadcast_to(value.astype(dtype), shape).reshape(count) for value in cells
    )
    background = jnp.broadcast_to(radiation.astype(dtype), (*shape, *transition_shape)).reshape(count, *transition_shape)
    energies, weights, frequency, einstein_a = (
        value.astype(dtype) for value in (energies, weights, frequency, einstein_a)
    )
    energies = energies - jnp.min(energies)
    ratio = weights[upper] / weights[lower]
    line_temperature = (_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * frequency
    opacity_per_column = einstein_a * (_LIGHT_SPEED / frequency)**3 / (8 * jnp.pi * jnp.sqrt(2 * jnp.pi))

    def solve_cell(collision, n_molecule, escape_length, width, kinetic, local_background):
        valid_inputs = valid_indices & _valid_material(
            energies, weights, upper, lower, frequency, einstein_a, collision, n_molecule, width, kinetic, local_background,
        )
        valid_inputs &= jnp.isfinite(escape_length) & (escape_length >= 0)
        collision = _collision_rates(collision, energies, weights, kinetic)
        if background_occupation is None:
            photon = _blackbody_occupation(line_temperature, local_background)
        else:
            photon = local_background
        spontaneous = einstein_a * (1 + photon)
        stimulated = einstein_a * ratio * photon
        depth_factor = opacity_per_column * (n_molecule * escape_length / width)
        scale = _rate_scale(collision, spontaneous)
        collision, spontaneous, stimulated = collision / scale, spontaneous / scale, stimulated / scale

        def optical_depth(fractions):
            return depth_factor * (ratio * fractions[lower] - fractions[upper])

        def rates(fractions):
            depth = optical_depth(fractions)
            beta = _mean_transmission(jnp.where(depth >= 0, depth, 0))
            transitions = collision.at[upper, lower].add(beta * spontaneous)
            return transitions.at[lower, upper].add(beta * stimulated)

        def system(transitions):
            generator = transitions.T - jnp.diag(transitions.sum(axis=-1))
            return generator.at[0, :].set(1)

        target = jnp.zeros_like(energies).at[0].set(1)

        def residual(fractions):
            return system(rates(fractions)) @ fractions - target

        def solve(_residual, initial):
            def continue_loop(state):
                iteration, _, error = state
                return valid_inputs & (iteration < max_iterations) & (error > tolerance)

            def update(state):
                iteration, fractions, _ = state
                updated = jnp.linalg.solve(system(rates(fractions)), target)
                change = updated - fractions
                floor = jnp.finfo(dtype).eps * jnp.max(jnp.abs(updated))
                relative_change = jnp.abs(change) / jnp.maximum(jnp.abs(updated), floor)
                error = jnp.max(relative_change)
                # Damping a converged update can leave spurious populations in
                # exactly dark levels. Accept the full step, then check balance.
                next_fractions = jnp.where(error <= tolerance, updated, fractions + 0.7 * change)
                return iteration + 1, next_fractions, error

            iteration, fractions, error = lax.while_loop(
                continue_loop, update, (0, initial, jnp.asarray(jnp.inf, dtype)),
            )
            return fractions, (iteration.astype(dtype), error)

        def tangent_solve(linear, rhs):
            if dtype == jnp.float32:
                return _scaled_population_solve(linear, rhs, linear_tolerance)

            def direct(matvec, vector):
                jacobian = vmap(matvec)(jnp.eye(n_levels, dtype=dtype)).T
                return jnp.linalg.solve(jacobian, vector)

            return _solve_implicit_linear(linear, rhs, direct, linear_tolerance)

        initial = weights * jnp.exp(-energies / kinetic)
        fractions, (iterations, update_error) = lax.custom_root(
            residual, initial / initial.sum(), solve, tangent_solve, has_aux=True,
        )
        depth = optical_depth(fractions)
        transitions = rates(fractions)
        balance = _population_balance_error(transitions, fractions)
        balance = jnp.where(valid_inputs & jnp.isfinite(balance), balance, jnp.inf)
        balance_tolerance = jnp.maximum(5 * tolerance, 50 * jnp.finfo(dtype).eps)
        converged = (
            valid_inputs & jnp.isfinite(tolerance) & (tolerance > 0)
            & (update_error <= tolerance) & (balance <= balance_tolerance)
            & (jnp.abs(fractions.sum() - 1) <= balance_tolerance)
            & jnp.all(jnp.isfinite(depth) & (depth >= 0)) & jnp.all(jnp.isfinite(fractions) & (fractions >= 0))
        )
        valid = _convergence_multiplier(converged, dtype)
        return fractions * valid, depth * valid, iterations.astype(jnp.int32), lax.stop_gradient(balance), converged

    fractions, depth, iterations, balance, converged = vmap(solve_cell)(
        down, density, length, sigma, temperature, background,
    )
    return EscapeProbabilitySolution(
        fractions.reshape(*shape, n_levels),
        depth.reshape(*shape, upper.size),
        iterations.reshape(shape),
        balance.reshape(shape),
        converged.reshape(shape),
    )
