"""Absolute radiance and direct contrast across an absorbing cloud."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import config_from_mapping, prepare_forward_camera, render_forward


def test_native_radiance_with_bright_background_and_direct_contrast():
    frequency = 1e13
    cold, warm = 10.0, 100.0
    cell_size = 1e13
    speed = 299792458.0
    velocity_sigma = 120.0
    dust_depth, line_depth = 36.0, 4.0
    scene = {
        "input": {"cell_size_m": cell_size},
        "dust": {
            "temperature_k": cold,
            "background_temperature_k": warm,
            "kappa_i_m2_kg": dust_depth + line_depth,
        },
        "zeeman": {
            "rest_frequency_hz": frequency,
            "coefficient_hz_per_t": 0.0,
            "sigma_velocity_m_s": velocity_sigma,
            "integrated_extinction_hz_m2_kg": line_depth * np.sqrt(2 * np.pi) * frequency * velocity_sigma / speed,
            "temperature_k": cold,
            "background_temperature_k": warm,
            "dust_kappa_i_m2_kg": dust_depth,
        },
    }
    sampling = {
        "dust_frequencies_hz": [frequency],
        "line_velocity_min_m_s": -velocity_sigma,
        "line_velocity_max_m_s": velocity_sigma,
        "line_channels": 3,
        "output_contrast": True,
    }

    def blackbody(temperature):
        h, k = 6.62607015e-34, 1.380649e-23
        return (2 * h * frequency**3 / speed**2) / np.expm1(h * frequency / (k * temperature))

    outgoing = blackbody(cold) - (blackbody(cold) - blackbody(warm)) * np.exp(-(dust_depth + line_depth))
    derivative = (blackbody(cold) - blackbody(warm)) * (dust_depth + line_depth) * np.exp(-(dust_depth + line_depth))
    shifted = (blackbody(cold) - blackbody(warm)) * -np.expm1(-(dust_depth + line_depth))

    for camera in ({"los_axis": "+z"}, {"oblique": {"los_direction": [0, 0, 1], "subpixels": 2}}):
        config = config_from_mapping({**scene, "observation": {**sampling, **camera}})
        geometry = prepare_forward_camera(config, {"density": np.ones((1, 1, 1))})

        def model(column):
            products = render_forward(config, {
                "density": jnp.full((1, 1, 1), column / cell_size),
                "magnetic_field": jnp.zeros(3),
                "velocity": jnp.zeros(3),
            }, camera=geometry)
            return jnp.stack((
                products["dust_iquv"][0, 0, 0, 0], products["zeeman_iquv"][1, 0, 0, 0],
                products["dust_contrast_iquv"][0, 0, 0, 0], products["zeeman_contrast_iquv"][1, 0, 0, 0],
            ))

        np.testing.assert_allclose(model(1.0), [outgoing, outgoing, shifted, shifted], rtol=2e-13, atol=0)
        if "los_axis" in camera:
            physical = jax.jit(lambda column: model(column)[:2] / outgoing)
            _, tangent = jax.jvp(physical, (1.0,), (1.0,))
            adjoint = jax.grad(lambda column: physical(column).sum())(1.0)
            np.testing.assert_allclose(tangent, [derivative / outgoing] * 2, rtol=2e-11, atol=0)
            np.testing.assert_allclose(adjoint, 2 * derivative / outgoing, rtol=2e-11, atol=0)
