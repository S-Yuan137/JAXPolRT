"""Analytic molecular limits for weak signals and their derivatives."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import render_gaussian_spectrum, solve_escape_probability


def test_two_level_excitation_background_derivative_in_wien_limit():
    line_temperature, kinetic_temperature = 2400.0, 350.0
    h_over_k = 6.62607015e-34 / 1.380649e-23
    rate, einstein_a, weight_ratio = 1e-4, 5e-4, 3.0

    @jax.jit
    def upper_fraction(bath):
        solution = solve_escape_probability(
            [0.0, line_temperature], [1.0, weight_ratio], [1], [0],
            [line_temperature / h_over_k], [einstein_a], [[0.0, 0.0], [rate, 0.0]],
            1e4, 0.0, 100.0, kinetic_temperature, bath, tolerance=1e-13,
        )
        return solution.fractions[1]

    upward_collision = rate * weight_ratio * np.exp(-line_temperature / kinetic_temperature)
    for x in (1e-4, 10.0, 600.0, 880.0, np.inf):
        bath = jnp.asarray(line_temperature / x)
        photon = np.exp(-x) / -np.expm1(-x)
        slope = (x**2 / line_temperature) * photon * (1 + photon) if np.isfinite(x) else 0.0
        upward = upward_collision + einstein_a * weight_ratio * photon
        downward = rate + einstein_a * (1 + photon)
        expected = upward / (upward + downward)
        expected_slope = einstein_a * (weight_ratio - (1 + weight_ratio) * expected) * slope / (upward + downward)

        actual, tangent = jax.jvp(upper_fraction, (bath,), (jnp.ones_like(bath),))
        adjoint = jax.grad(upper_fraction)(bath)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose([tangent, adjoint], expected_slope, rtol=5e-11, atol=0)


def test_blocked_gaussian_transfer_keeps_wings_in_working_precision():
    offsets = np.array([-20.0, 0.0, 20.0], dtype=np.float32)
    actual = jax.jit(lambda channels: render_gaussian_spectrum(
        channels, np.float32(0), np.float32(1), np.float64(2), np.float64(1), np.float32(1e3),
        channel_batch_size=2,
    ))(offsets)
    profile = np.exp(-0.5 * offsets.astype(np.float64)**2) / np.sqrt(2 * np.pi)
    expected = -0.5 * np.expm1(-2e3 * profile)
    np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=0)
