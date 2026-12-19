"""Analytic molecular limits for weak signals and their derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import (
    config_from_mapping, prepare_line_catalogs, render_forward, render_gaussian_spectrum, solve_escape_probability,
)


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


@pytest.mark.smoke
def test_two_windows_padded_channels_preserve_polarized_incidence_and_adjoint(tmp_path):
    """Compare every physical channel against independent constant-cell transfer."""
    catalog = tmp_path / "two_lines.dat"
    catalog.write_text(
        "Demo\n28\n3\n1 0 1\n2 4 3\n3 12 5\n2\n1 2 1 7e-8 119.9169832\n2 3 2 7e-7 239.8339664\n0\n",
        encoding="utf-8",
    )
    populations = np.array([3e4, 1e4, 2e3])
    length, scale = 2e14, 1e-18
    incident = np.linspace(0.1, 0.4, 2 * 13 * 4).reshape(2, 13, 4) * np.array([10, -1, 1, -0.5])
    weights = np.linspace(-1, 1, incident.size).reshape(incident.shape)
    fields = {
        "density": np.full((1, 1, 1), 1e-17), "gas_temperature_k": 10.0, "velocity": np.zeros(3),
        "demo_populations_m3": populations,
    }

    h, k, c = 6.62607015e-34, 1.380649e-23, 299792458.0
    nu, a = np.array([119.9169832e9, 239.8339664e9]), np.array([7e-8, 7e-7])
    extinction = a * (c / nu)**2 / (8 * np.pi) * (populations[:2] * [3, 5 / 3] - populations[1:])
    source = h * nu * a * populations[1:] / (4 * np.pi * extinction * scale)
    sigma = np.sqrt(k * 10 / (28 * 1.66053906892e-27) + 32**2)
    profile = np.exp(-0.5 * (np.linspace(-180, 180, 13) / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
    tau = (length * extinction * c / nu)[:, None, None] * profile[:, None]
    emitted = -source[:, None, None] * [1, 0, 0, 0] * np.expm1(-tau)

    for direct in (False, True):
        config = config_from_mapping({
            "input": {"cell_size_m": length},
            "lines": {"demo": {
                "mode": "populations", "catalog": str(catalog), "transitions": [1, 2],
                "line_channels": 13, "line_velocity_min_m_s": -180.0, "line_velocity_max_m_s": 180.0,
                "micro_sigma_m_s": 32.0,
            }},
            "observation": {"los_axis": "+z", "output_contrast": direct},
            "run": {"channel_batch_size": 5},  # Three blocks with two padded channels per window.
        })
        lines = prepare_line_catalogs(config)

        def loss(boundary):
            inputs = {**fields, "demo_boundary_iquv": scale * boundary}
            result = render_forward(config, inputs, line_catalogs=lines)
            key = "line_demo_contrast_iquv" if direct else "line_demo_iquv"
            image = result[key][:, :, 0, 0, :] / scale
            return (weights * image).sum(), image

        (_, image), gradient = jax.jit(jax.value_and_grad(loss, has_aux=True))(incident)
        response = np.expm1(-tau) if direct else np.exp(-tau)
        np.testing.assert_allclose(image, incident * response + emitted, atol=2e-15, rtol=2e-14)
        np.testing.assert_allclose(gradient, weights * response, atol=2e-15, rtol=2e-14)
