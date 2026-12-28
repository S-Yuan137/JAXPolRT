"""Primal, tangent and adjoint convergence checks for equilibrium solvers."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import (
    cell_center_ray_paths,
    config_from_mapping,
    planck_nu,
    population_line_coefficients,
    prepare_line_catalogs,
    render_forward,
    render_gaussian_line,
    solve_dust_equilibrium,
    solve_escape_probability,
    solve_nonlocal_slab,
)


_H = 6.62607015e-34
_K = 1.380649e-23
_C = 299792458.0
_FREQUENCY = np.array([115.271e9, 230.538e9])
_ENERGY = np.concatenate(([0.0], np.cumsum(_H * _FREQUENCY / _K)))
_WEIGHTS = np.array([1.0, 3.0, 5.0])
_UPPER, _LOWER = np.array([1, 2]), np.array([0, 1])
_A = np.array([7.2e-8, 6.9e-7])
_DOWN = np.array([[0.0, 0.0, 0.0], [9.4e-8, 0.0, 0.0], [3.1e-8, 2.6e-7, 0.0]])
_DENSITY = np.array([2900.0, 4100.0, 3500.0])
_LENGTH = np.array([3e14, 4e14, 2e14])
_KINETIC = np.array([15.2, 8.7, 21.6])
_WIDTH = np.array([52.0, 70.0, 58.0])


def _molecular_model(model):
    nodes, weights = np.polynomial.legendre.leggauss(4)

    def solve(parameters, max_iterations, linear_tolerance):
        gas = (
            _ENERGY, _WEIGHTS, _UPPER, _LOWER, _FREQUENCY, _A, _DOWN,
            _DENSITY * jnp.exp(parameters[0]), _LENGTH, _WIDTH, _KINETIC * jnp.exp(parameters[1]),
        )
        options = dict(max_iterations=max_iterations, tolerance=2e-10, linear_tolerance=linear_tolerance)
        if model == "local":
            return solve_escape_probability(*gas, **options)
        return solve_nonlocal_slab(
            *gas, **options, channel_velocity_m_s=np.linspace(-520.0, 520.0, 35),
            mu=(nodes + 1) / 2, angle_weights=weights / 2, velocity_m_s=np.array([-67.0, 31.0, 84.0]),
        )

    return solve, "fractions", "relative_balance_error"


def _dust_model():
    spacing = 4e14
    density = (1 + np.arange(12).reshape(3, 2, 2) / 10) * 1e-17
    frequencies = np.array([1e12, 2e12, 3e12, 4e12])
    widths = np.array([0.5e12, 1e12, 1e12, 0.5e12])
    opacity = np.array([20.0, 35.0, 60.0, 90.0])
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    paths = cell_center_ray_paths(density.shape, spacing, directions)
    angular = np.full(6, 4 * np.pi / 6)

    def solve(parameters, max_iterations, linear_tolerance):
        spectrum = 0.35 * planck_nu(frequencies, 26.0) * jnp.exp(parameters[1])
        return solve_dust_equilibrium(
            frequencies, widths, opacity, density * jnp.exp(parameters[0]), angular, paths, spectrum,
            initial_temperature_k=13.0, max_iterations=max_iterations, tolerance=2e-11,
            linear_tolerance=linear_tolerance,
        )

    return solve, "temperature_k", "relative_energy_error"


@pytest.mark.parametrize("model", ["local", "nonlocal", "dust"])
def test_primal_and_derivative_failures_are_independent(model):
    solve, physical_name, residual_name = _dust_model() if model == "dust" else _molecular_model(model)
    parameters = jnp.zeros(2)
    direction = jnp.array([0.31, -0.23])

    def objective(max_iterations, linear_tolerance):
        def observe(p):
            values = getattr(solve(p, max_iterations, linear_tolerance), physical_name)
            weights = jnp.linspace(0.21, 1.77, values.size)
            return jnp.sum(values.reshape(-1) * weights)

        return jax.jit(observe)

    nominal = solve(parameters, 300, 2e-10)
    assert np.all(nominal.converged)
    assert np.all(np.isfinite(getattr(nominal, physical_name)))
    valid = objective(300, 2e-10)
    _, tangent = jax.jvp(valid, (parameters,), (direction,))
    adjoint = jax.grad(valid)(parameters)
    step = 2e-4
    finite_difference = (valid(parameters + step * direction) - valid(parameters - step * direction)) / (2 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=2e-6)
    np.testing.assert_allclose(adjoint @ direction, finite_difference, rtol=2e-6)

    failed = solve(parameters, 1, 2e-10)
    assert not np.any(failed.converged)
    assert np.all(np.isfinite(getattr(failed, residual_name)))
    assert np.all(np.isnan(getattr(failed, physical_name)))
    bad_primal = objective(1, 2e-10)
    assert jnp.isnan(jax.jvp(bad_primal, (parameters,), (direction,))[1])
    assert jnp.all(jnp.isnan(jax.grad(bad_primal)(parameters)))

    # Require a residual far below FP64 rounding to exercise failure in
    # the independent linear solves without perturbing the converged primal.
    bad_linear = objective(300, 1e-24)
    np.testing.assert_allclose(bad_linear(parameters), valid(parameters))
    assert jnp.isnan(jax.jvp(bad_linear, (parameters,), (direction,))[1])
    assert jnp.all(jnp.isnan(jax.grad(bad_linear)(parameters)))


def test_local_linearization_residual_against_independent_balance():
    temperature = _KINETIC[0]
    column = _DENSITY[0] * _LENGTH[0]
    ratio = _WEIGHTS[_UPPER] / _WEIGHTS[_LOWER]
    photon = 1 / np.expm1(_H * _FREQUENCY / (_K * 2.725))
    rate_scale = np.max(_DOWN) + np.max(_A * (1 + photon))
    energy_gap = np.maximum(_ENERGY[None] - _ENERGY[:, None], 0)
    collider = _DOWN + _DOWN.T * _WEIGHTS[None] / _WEIGHTS[:, None] * np.exp(-energy_gap / temperature)
    depth_scale = _A * (_C / _FREQUENCY)**3 * column / (8 * np.pi * np.sqrt(2 * np.pi) * _WIDTH[0])

    def balance(fractions, log_density):
        tau = depth_scale * jnp.exp(log_density) * (ratio * fractions[_LOWER] - fractions[_UPPER])
        escape = -jnp.expm1(-tau) / tau
        rates = jnp.asarray(collider).at[_UPPER, _LOWER].add(escape * _A * (1 + photon))
        rates = rates.at[_LOWER, _UPPER].add(escape * _A * ratio * photon)
        turnover = rates.T @ fractions - fractions * jnp.sum(rates, axis=-1)
        return (turnover / rate_scale).at[0].set(jnp.sum(fractions) - 1)

    def fractions(log_density):
        return solve_escape_probability(
            _ENERGY, _WEIGHTS, _UPPER, _LOWER, _FREQUENCY, _A, _DOWN, _DENSITY[0] * jnp.exp(log_density),
            _LENGTH[0], _WIDTH[0], temperature, tolerance=2e-12,
        ).fractions

    log_density = jnp.asarray(0.0)
    population, tangent = jax.jvp(fractions, (log_density,), (jnp.asarray(1.0),))
    matrix, parameter = jax.jacfwd(balance, argnums=(0, 1))(population, log_density)
    residual = np.linalg.norm(matrix @ tangent + parameter) / np.linalg.norm(parameter)
    assert residual < 3e-12

    weight = np.array([-0.2, 0.7, 1.3])
    multiplier = np.linalg.solve(matrix.T, weight)
    adjoint = jax.grad(lambda p: weight @ fractions(p))(log_density)
    np.testing.assert_allclose(adjoint, -parameter @ multiplier, rtol=3e-12)


def test_dust_tangent_and_adjoint_against_independent_radiative_balance():
    shape = (2, 2, 2)
    density = (0.8 + np.arange(8).reshape(shape) / 7) * 1e-17
    frequency = np.array([1e12, 2e12, 3e12, 4e12])
    bandwidth = np.array([0.5e12, 1e12, 1e12, 0.5e12])
    opacity = np.array([20.0, 35.0, 60.0, 90.0])
    direction = np.concatenate((np.eye(3), -np.eye(3)))
    paths = cell_center_ray_paths(shape, 4e14, direction)
    incident = np.asarray(0.35 * planck_nu(frequency, 26.0))
    spectral_weight = 4 * np.pi * bandwidth * opacity

    # Assemble the finite-dimensional transport independently as a dense
    # cell-to-cell Lambda matrix, one physical ray segment at a time.
    transport = np.zeros((frequency.size, density.size, density.size))
    transmission = np.zeros((frequency.size, density.size))
    flat_density = density.reshape(-1)
    for ray in range(direction.shape[0]):
        for target in range(density.size):
            attenuation = np.ones(frequency.size)
            for source, length in zip(paths.cell_index[ray, target], paths.length[ray, target], strict=True):
                optical_depth = opacity * flat_density[source] * length
                transport[:, target, source] += attenuation * -np.expm1(-optical_depth) / direction.shape[0]
                attenuation *= np.exp(-optical_depth)
            transmission[:, target] += attenuation / direction.shape[0]

    @jax.jit
    def temperatures(log_illumination):
        return solve_dust_equilibrium(
            frequency, bandwidth, opacity, density, np.ones(direction.shape[0]), paths,
            incident * jnp.exp(log_illumination), initial_temperature_k=13.0, tolerance=2e-11,
            linear_tolerance=2e-11,
        ).temperature_k.reshape(-1)

    point = jnp.asarray(0.0)
    temperature, tangent = jax.jvp(temperatures, (point,), (jnp.asarray(1.0),))
    temperature = np.asarray(temperature)
    x = _H * frequency[:, None] / (_K * temperature[None])
    source = 2 * _H * frequency[:, None]**3 / (_C**2 * np.expm1(x))
    slope = source * x / (temperature[None] * -np.expm1(-x))
    illumination = spectral_weight @ (transmission * incident[:, None])
    emitted = spectral_weight @ source
    balance = spectral_weight @ (source - np.einsum("fij,fj->fi", transport, source)) - illumination
    assert np.max(np.abs(balance) / emitted) < 2e-11
    jacobian = np.diag(spectral_weight @ slope) - np.einsum("f,fij,fj->ij", spectral_weight, transport, slope)
    np.testing.assert_allclose(jacobian @ tangent, illumination, rtol=3e-10, atol=0)

    weight = np.linspace(0.2, 1.4, density.size)
    multiplier = np.linalg.solve(jacobian.T, weight)
    np.testing.assert_allclose(jacobian.T @ multiplier, weight, rtol=2e-14, atol=0)
    adjoint = jax.grad(lambda p: weight @ temperatures(p))(point)
    np.testing.assert_allclose(adjoint, illumination @ multiplier, rtol=3e-10)


def test_additive_molecular_density_derivative_at_transparent_cell():
    temperature = _KINETIC[0]
    photon = 1 / np.expm1(_H * _FREQUENCY / (_K * 2.725))
    energy_gap = np.maximum(_ENERGY[None] - _ENERGY[:, None], 0)
    rates = _DOWN + _DOWN.T * _WEIGHTS[None] / _WEIGHTS[:, None] * np.exp(-energy_gap / temperature)
    rates[_UPPER, _LOWER] += _A * (1 + photon)
    rates[_LOWER, _UPPER] += _A * (_WEIGHTS[_UPPER] / _WEIGHTS[_LOWER]) * photon
    balance = rates.T - np.diag(rates.sum(axis=-1))
    balance[0] = 1
    transparent_fractions = np.linalg.solve(balance, [1, 0, 0])
    width_hz = _WIDTH[0] * _FREQUENCY[0] / _C

    def observe(number_density):
        solution = solve_escape_probability(
            _ENERGY, _WEIGHTS, _UPPER, _LOWER, _FREQUENCY, _A, _DOWN, number_density,
            _LENGTH[0], _WIDTH[0], temperature, tolerance=2e-12,
        )
        lower, upper = number_density * solution.fractions[:2]
        alpha, emission = population_line_coefficients(lower, upper, 3, _FREQUENCY[0], _A[0])
        return render_gaussian_line(0, 0, width_hz, alpha, emission, _LENGTH[0])

    zero = jnp.asarray(0.0)
    exact_slope = _H * _FREQUENCY[0] * _A[0] * transparent_fractions[1] * _LENGTH[0] / (
        4 * np.pi * np.sqrt(2 * np.pi) * width_hz
    )
    brightness, tangent = jax.jvp(observe, (zero,), (jnp.ones_like(zero),))
    assert brightness == 0
    np.testing.assert_allclose(tangent, exact_slope, rtol=3e-12)
    np.testing.assert_allclose(jax.grad(observe)(zero), exact_slope, rtol=3e-12)


def test_dust_illumination_confined_to_transparent_bins():
    grid_shape = (2, 1, 1)
    density = np.full(grid_shape, 1e-17)
    directions = np.array([[1, 0, 0], [-1, 0, 0]])
    paths = cell_center_ray_paths(grid_shape, 4e14, directions)
    incident = np.array([1e-18, 0.0])

    def solve(opacity):
        return solve_dust_equilibrium([1e12, 2e12], [1e12, 1e12], opacity, density, [1, 1], paths, incident)

    temperature = solve([0, 20])
    assert temperature.converged
    np.testing.assert_array_equal(temperature.temperature_k, 0)
    np.testing.assert_array_equal(
        temperature.mean_intensity, np.broadcast_to(incident[:, None, None, None], (2, *grid_shape)),
    )
    unconstrained = solve([0, 0])
    assert not unconstrained.converged
    assert np.all(np.isnan(unconstrained.temperature_k))


@pytest.mark.parametrize("metastable", [False, True])
def test_named_line_additive_gas_derivative_at_vacuum(tmp_path, metastable):
    catalog = tmp_path / "vacuum_limit.dat"
    level_rows = "1 0 1\n2 4 3\n" + ("3 7 5\n" if metastable else "")
    collisions = "1 2 1 8e-11\n" + ("2 3 1 1e-10\n" if metastable else "")
    catalog.write_text(
        f"Test molecule\n28\n{3 if metastable else 2}\n{level_rows}1\n1 2 1 7e-8 119.9169832\n"
        f"1\n1\n{2 if metastable else 1}\n1\n10\n{collisions}", encoding="utf-8",
    )
    rest, a_rate, kinetic, abundance, length = 119.9169832e9, 7e-8, 15.0, 2e-5, 2e14
    config = config_from_mapping({
        "input": {"cell_size_m": length},
        "observation": {
            "los_axis": "+z", "line_velocity_min_m_s": -160, "line_velocity_max_m_s": 160, "line_channels": 3,
        },
        "lines": {"mol": {
            "mode": "escape_probability", "catalog": str(catalog), "transitions": [1],
            "temperature_k": kinetic, "micro_sigma_m_s": 32.0, "abundance_per_h2": abundance,
            "escape_length_m": length, "collider_fractions": {"1": 1.0},
        }},
    })
    tables = prepare_line_catalogs(config)

    @jax.jit
    def intensity(scale):
        result = render_forward(config, {
            "density": (scale * 1e8 * 2.8 * 1.6735575e-27).reshape(1, 1, 1),
            "velocity": jnp.zeros(3), "mol_boundary_iquv": jnp.zeros(4),
        }, line_catalogs=tables)
        return result["line_mol_iquv"][0, 1, 0, 0, 0]

    upper_ratio = 3 * np.exp(-_H * rest / (_K * 2.725))
    metastable_ratio = 5 * np.exp(-7 * 100 * _H * _C / (_K * kinetic)) if metastable else 0.0
    upper_fraction = upper_ratio / (1 + upper_ratio + metastable_ratio)
    sigma = (rest / _C) * np.sqrt(_K * kinetic / (28 * 1.66053906892e-27) + 32.0**2)
    exact = _H * rest * a_rate * (1e8 * abundance) * upper_fraction * length / (4 * np.pi * np.sqrt(2 * np.pi) * sigma)
    zero = jnp.asarray(0.0)
    value, tangent = jax.jvp(intensity, (zero,), (jnp.asarray(1.0),))
    assert value == 0
    np.testing.assert_allclose(tangent, exact, rtol=3e-11)
    np.testing.assert_allclose(jax.grad(intensity)(zero), exact, rtol=3e-11)
    np.testing.assert_allclose(intensity(jnp.asarray(1e-6)) / 1e-6, exact, rtol=2e-5)
    if metastable:
        disconnected = replace(config, lines=(replace(config.lines[0], collider_fractions=()),))
        result = render_forward(disconnected, {
            "density": jnp.zeros((1, 1, 1)), "velocity": jnp.zeros(3), "mol_boundary_iquv": jnp.zeros(4),
        }, line_catalogs=prepare_line_catalogs(disconnected))
        assert not np.any(result["line_mol_excitation_converged"])
        assert np.all(np.isinf(result["line_mol_excitation_relative_balance_error"]))
        assert np.all(np.isnan(result["line_mol_iquv"]))


@pytest.mark.parametrize("row_basis", (False, True))
def test_implicit_rate_blocks_check_both_orientations_and_physical_scale(row_basis):
    """A single GMRES step suffices only with the correctly oriented blocks."""
    from jaxpolrt.excitation import _solve_implicit_krylov

    # The first rate matrix has a normalization row and is nonsymmetric.
    # The second, singular preconditioner must fall back to identity.
    blocks = jnp.array([[[1., 1.], [0., -0.125]], [[1., 1.], [0., 0.]]])
    matrix = blocks.at[1].set(jnp.eye(2))

    @jax.jit
    def solve(rhs):
        return _solve_implicit_krylov(
            lambda x: jnp.einsum("cij,cj->ci", matrix, x), rhs, 1e-12, 1, restart=1, rate_blocks=blocks,
            row_basis=row_basis,
        )

    rhs = jnp.array([[0., 1.], [1., 0.]])
    expected = jnp.array([[8., -8.], [1., 0.]])
    adjoint = jnp.array([[0., -8.], [1., 0.]])
    value, pullback = jax.vjp(solve, rhs)
    np.testing.assert_allclose(value, expected, atol=1e-13)
    np.testing.assert_allclose(pullback(rhs)[0], adjoint, atol=1e-13)
    # At this scale the normalized solve is finite but the rescaled
    # tangent and adjoint each contain a component above FP64's range.
    large = rhs * (jnp.finfo(rhs.dtype).max / 4)
    assert jnp.all(jnp.isnan(jax.jvp(solve, (rhs,), (large,))[1]))
    assert jnp.all(jnp.isnan(pullback(large)[0]))


@pytest.mark.parametrize("dtype,tolerance", [(np.float32, 6e-6), (np.float64, 2e-11)])
def test_rate_coordinates_and_dual_residual(dtype, tolerance):
    from jaxpolrt.excitation import _scaled_population_solve

    # Two slow levels and two fast decays. The normalization row
    # replaces the redundant ground-state equation.
    matrix = np.array([[1, 1, 1, 1], [2e-7, -5e-7, .1, .6],
                       [1e-7, 2e-7, -.8, .1], [3e-8, 2e-8, .2, -.9]], dtype)
    rhs = np.array([0., 1e-7, -2e-8, 4e-8], dtype)
    probe = np.array([.4, -.6, .9, .1], dtype)

    def evaluate(a, tol):
        def solve(b):
            return _scaled_population_solve(lambda x: a @ x, b, tol)

        answer, pull = jax.vjp(solve, jnp.asarray(rhs))
        return np.asarray(answer), np.asarray(pull(jnp.asarray(probe))[0])

    forward, reverse = evaluate(matrix, tolerance)
    a = matrix.astype(float)
    rate = np.max(abs(a[1:]), axis=0)
    row = np.array([rate.min(), 1., 1., 1.])
    assert np.linalg.cond(a) > 1e6
    assert np.linalg.cond(a * row[:, None] / rate) < 10
    np.testing.assert_allclose(forward, np.linalg.solve(a, rhs), rtol=tolerance / 2)
    np.testing.assert_allclose(reverse, np.linalg.solve(a.T, probe), rtol=tolerance / 2)
    assert abs(forward.sum()) < 1e-7
    assert np.linalg.norm(row * (a @ forward - rhs)) < tolerance * np.linalg.norm(row * rhs)
    assert np.linalg.norm((a.T @ reverse - probe) / rate) < tolerance * np.linalg.norm(probe / rate)

    # Scaling cannot restore a missing independent balance equation.
    singular = matrix.copy()
    singular[3] = singular[2]
    for pair in (evaluate(matrix, 1e-25), evaluate(singular, tolerance)):
        assert all(np.isnan(value).all() for value in pair)


def test_fp32_radio_and_fast_decay_population_derivatives():
    # Optically thin three-level ladder. Each link has zero net flow,
    # so adjacent population ratios follow directly from the two rates.
    frequency = np.array([1.667359e9, 2.5e12])
    gap = _H * frequency / _K
    spontaneous = np.array([7.663e-11, .08])
    collision = np.array([3e-8, 8e-8])
    photon = 1 / np.expm1(gap / 2.725)
    down = np.diag(collision, -1)

    def exact(t):
        upward = collision * np.exp(-gap / t) + spontaneous * photon
        ratios = upward / (collision + spontaneous * (1 + photon))
        fractions = np.cumprod(np.r_[1., ratios])
        return fractions / fractions.sum()

    def fractions(t, iterations=100):
        return solve_escape_probability(
            np.r_[0., gap.cumsum()].astype(np.float32), np.ones(3, np.float32), _UPPER, _LOWER,
            frequency.astype(np.float32), spontaneous.astype(np.float32), down.astype(np.float32),
            100., 0., 150., t, tolerance=2e-6, max_iterations=iterations,
        ).fractions

    t = jnp.float32(18.)
    p, dp = jax.jvp(fractions, (t,), (jnp.float32(1.),))
    assert p.dtype == jnp.float32
    slope = (exact(18.001) - exact(17.999)) / .002
    np.testing.assert_allclose(p, exact(18.), rtol=1e-5)
    np.testing.assert_allclose(dp, slope, rtol=1e-4)
    adjoint = jax.grad(lambda temp: fractions(temp)[1])(t)
    np.testing.assert_allclose(adjoint, slope[1], rtol=1e-4)
    assert np.isnan(fractions(t, iterations=1)).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_window_pullbacks_check_before_summing(dtype):
    from jaxpolrt.excitation import _solve_implicit_linear
    from jaxpolrt.line_model import _independent_pullbacks

    # A controlled inexact solver is exact on the first axis only.
    # Two failures can cancel, or one failure can hide under a larger RHS.
    def solve(b):
        return _solve_implicit_linear(lambda x: x, b, lambda op, x: x.at[1].set(0.), 1e-5)

    @jax.jit
    def evaluate(g, h):
        _, pull = jax.vjp(_independent_pullbacks(solve, 2), jnp.zeros(2, dtype))
        return pull((g, h))[0]

    g = jnp.array([0., 1e-6], dtype)
    h = jnp.array([1., 0.], dtype)
    assert np.isnan(evaluate(g, -g)).all()
    assert np.isnan(evaluate(g, h)).all()
    np.testing.assert_array_equal(evaluate(h, h), 2 * h)
