"""Absolute radiance and direct contrast across an absorbing cloud."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_line_catalogs, render_forward


def test_native_radiance_with_bright_background_and_direct_contrast(tmp_path):
    frequency = 1e13
    cold, warm = 10.0, 100.0
    cell_size = 1e13
    speed = 299792458.0
    h, k = 6.62607015e-34, 1.380649e-23
    velocity_sigma = 120.0
    dust_depth, line_depth = 36.0, 4.0
    total_depth = dust_depth + line_depth
    abundance = 1e-4
    boltzmann = np.exp(-h * frequency / (k * cold))
    lower_column = abundance / (2.8 * 1.6735575e-27 * (1 + 3 * boltzmann))
    width = frequency / speed * np.sqrt(velocity_sigma**2 + k * cold / (28 * 1.66053906892e-27))
    unit_opacity = 3 * lower_column * (1 - boltzmann) * (speed / frequency)**2 / (8 * np.pi)
    einstein_a = total_depth * np.sqrt(2 * np.pi) * width / unit_opacity
    catalog = tmp_path / "scalar.dat"
    catalog.write_text(
        f"Scalar reference\n28\n2\n1 0 1\n2 {frequency / (100 * speed)} 3\n"
        f"1\n1 2 1 {einstein_a} {frequency / 1e9}\n0\n",
        encoding="utf-8",
    )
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
        "lines": {"scalar": {
            "mode": "lte", "catalog": str(catalog), "transitions": [1],
            "temperature_k": cold, "background_temperature_k": warm, "micro_sigma_m_s": velocity_sigma,
            "abundance_per_h2": abundance,
        }},
    }
    sampling = {
        "dust_frequencies_hz": [frequency],
        "line_velocity_min_m_s": -velocity_sigma,
        "line_velocity_max_m_s": velocity_sigma,
        "line_channels": 3,
        "output_contrast": True,
    }

    def blackbody(temperature):
        return (2 * h * frequency**3 / speed**2) / np.expm1(h * frequency / (k * temperature))

    outgoing = blackbody(cold) - (blackbody(cold) - blackbody(warm)) * np.exp(-total_depth)
    derivative = (blackbody(cold) - blackbody(warm)) * total_depth * np.exp(-total_depth)
    shifted = (blackbody(cold) - blackbody(warm)) * -np.expm1(-total_depth)

    for camera in ({"los_axis": "+z"}, {"oblique": {"los_direction": [0, 0, 1], "subpixels": 2}}):
        config = config_from_mapping({**scene, "observation": {**sampling, **camera}})
        geometry = prepare_forward_camera(config, {"density": np.ones((1, 1, 1))})
        line_catalogs = prepare_line_catalogs(config)

        def model(column):
            products = render_forward(config, {
                "density": jnp.full((1, 1, 1), column / cell_size),
                "magnetic_field": jnp.zeros(3),
                "velocity": jnp.zeros(3),
            }, camera=geometry, line_catalogs=line_catalogs)
            return jnp.stack((
                products["dust_iquv"][0, 0, 0, 0], products["zeeman_iquv"][1, 0, 0, 0],
                products["line_scalar_iquv"][0, 1, 0, 0, 0],
                products["dust_contrast_iquv"][0, 0, 0, 0], products["zeeman_contrast_iquv"][1, 0, 0, 0],
                products["line_scalar_contrast_iquv"][0, 1, 0, 0, 0],
            ))

        np.testing.assert_allclose(model(1.0), [outgoing] * 3 + [shifted] * 3, rtol=2e-13, atol=0)
        if "los_axis" in camera:
            probes = jnp.array([0, 1, 2, 5])
            physical = jax.jit(lambda column: model(column)[probes] / outgoing)
            _, tangent = jax.jvp(physical, (1.0,), (1.0,))
            adjoint = jax.grad(lambda column: physical(column).sum())(1.0)
            np.testing.assert_allclose(tangent, [derivative / outgoing] * 4, rtol=2e-11, atol=0)
            np.testing.assert_allclose(adjoint, 4 * derivative / outgoing, rtol=2e-11, atol=0)
