"""Differentiation through physical and receiver parameters at fixed configuration."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import config_from_mapping, forward_parameters, planck_nu, render_forward


def test_forward_parameter_tree_matches_legacy_and_directional_finite_difference():
    config = config_from_mapping({
        "input": {"cell_size_m": [1e14, 1.6e14, 2e14]},
        "dust": {
            "kappa_i_m2_kg": 0.8, "kappa_p_m2_kg": 0.14, "alignment": 0.81,
            "temperature_k": 15.0, "background_temperature_k": 4.0,
        },
        "zeeman": {
            "rest_frequency_hz": 1.667359e9, "coefficient_hz_per_t": 9.81e9,
            "temperature_k": 12.0, "background_temperature_k": 6.0, "sigma_velocity_m_s": 90.0,
            "abundance_per_h2": 3e-7, "einstein_a_s": 7.78e-11,
            "level_energies_k": [0.0, 0.08002], "level_weights": [3.0, 3.0],
            "upper_level": 1, "lower_level": 0,
        },
        "observation": {
            "los_axis": "+z", "dust_frequencies_hz": [350e9],
            "line_velocity_min_m_s": -310, "line_velocity_max_m_s": 340, "line_channels": 9,
            "beam_fwhm_arcsec": [22., 13.], "beam_position_angle_deg": 28,
            "distance_m": 4e18, "receiver_velocity_edges_m_s": [-285., -71., 103., 288.],
            "output_contrast": True, "beam_half_width": 3,
        },
    })
    cells = np.arange(12).reshape(2, 3, 2)
    fields = {
        "density": (1.0 + cells / 6) * 1e-15,
        "magnetic_field": (np.array([2.1, 1.1, -2.0]) + cells[..., None] * np.array([0.04, 0.06, 0.1])) * 1e-9,
        "velocity": cells[..., None] * np.array([0., 0., 12.]),
    }
    parameters = forward_parameters(config)
    reference = render_forward(config, fields)
    through_tree = jax.jit(lambda q: render_forward(config, fields, parameters=q))(parameters)
    for key in ("dust_beam_iquv", "zeeman_receiver_iquv"):
        peak = np.max(np.abs(reference[key]))
        np.testing.assert_allclose(through_tree[key] / peak, reference[key] / peak, atol=3e-14, rtol=0)

    ray_weight = np.linspace(0.4, 1.2, 6).reshape(2, 3)
    dust_scale = planck_nu(350e9, 15.0)
    line_scale = planck_nu(1.667359e9, 12.0)

    @jax.jit
    def observable(q):
        output = render_forward(config, fields, parameters=q)
        dust = output["dust_beam_iquv"][0] @ jnp.array([1.0, -0.9, 0.3, 0.0])
        line = output["zeeman_receiver_iquv"][1] @ jnp.array([0.6, 0.0, 0.0, 0.4])
        return jnp.sum(ray_weight * (dust / dust_scale + line / line_scale))

    def perturb(tree, factor):
        return jax.tree.map(lambda q, v: q + factor * v, parameters, tree)

    direction = jax.tree.map(lambda value: 0.0 * value, parameters)
    direction["dust"].update(kappa_i_m2_kg=0.13, kappa_p_m2_kg=-0.02, alignment=0.05, background_temperature_k=-0.4)
    direction["zeeman"].update(abundance_per_h2=0.3e-7, background_temperature_k=0.3)
    direction["observation"].update(
        beam_fwhm_arcsec=(0.9, -1.3), beam_position_angle_deg=1.8, distance_m=-0.2e18,
        receiver_velocity_edges_m_s=(0.0, 5.0, -6.0, 0.0),
    )

    _, tangent = jax.jvp(observable, (parameters,), (direction,))
    adjoint = jax.grad(observable)(parameters)
    dot = sum(g * v for g, v in zip(jax.tree.leaves(adjoint), jax.tree.leaves(direction), strict=True))
    step = 1e-4
    difference = (observable(perturb(direction, step)) - observable(perturb(direction, -step))) / (2 * step)
    np.testing.assert_allclose([tangent, dot], difference, rtol=4e-8)
    assert float(jnp.abs(tangent)) > 1e-3
    for section, name in (
        ("dust", "kappa_i_m2_kg"), ("dust", "kappa_p_m2_kg"), ("dust", "alignment"),
        ("dust", "background_temperature_k"), ("zeeman", "abundance_per_h2"),
        ("observation", "beam_fwhm_arcsec"), ("observation", "receiver_velocity_edges_m_s"),
    ):
        leaves = np.asarray(adjoint[section][name])
        assert np.all(np.isfinite(leaves)) and np.any(leaves != 0)
