"""A resolving absorption probe of a dark three-level Lambda molecule."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import config_from_mapping, prepare_line_catalogs, render_forward


def test_dark_lambda_vacuum_response_and_invalid_diagnostics(tmp_path):
    catalog = tmp_path / "lambda.dat"
    # Two lower levels with no direct collisional link. Transfer between
    # them needs collisional excitation followed by radiative branching.
    catalog.write_text(
        "Lambda\n28\n3\n1 0 1\n2 1 1\n3 4 1\n"
        "2\n1 3 1 3e-7 119.9169832\n2 3 2 1e-7 89.9377374\n"
        "1\n1\n2\n1\n10\n1 3 1 4e-11\n2 3 2 1e-11\n",
        encoding="utf-8",
    )
    length = 2e14
    cfg = config_from_mapping({
        "input": {"cell_size_m": length},
        "observation": {"los_axis": "+z", "line_velocity_min_m_s": -50,
                        "line_velocity_max_m_s": 50, "line_channels": 3},
        "lines": {"mol": {
            "mode": "escape_probability", "catalog": str(catalog), "transitions": [1, 2],
            "temperature_k": 10., "abundance_per_h2": 1e-5, "escape_length_m": length,
            "collider_fractions": {"1": 1.}, "excitation_radiation": "prescribed",
        }},
    })
    catalogs = prepare_line_catalogs(cfg)

    @jax.jit
    def run(scale, bath, collider):
        return render_forward(cfg, {
            "density": jnp.full((1, 1, 1), scale * (1e5 * 2.8 * 1.6735575e-27)),
            "velocity": jnp.zeros(3), "mol_excitation_mean_intensity": bath,
            "mol_boundary_iquv": jnp.array([1., 0., 0., 0.]),
        }, line_catalogs=catalogs, parameters={"lines": {"mol": {"collider_fractions": {"1": collider}}}})

    vacuum = run(0., 0., 1.)
    assert vacuum["line_mol_excitation_converged"].all()
    assert (vacuum["line_mol_population_fraction"] == 0).all()

    # At zero density there is no spontaneous emission to first order.
    # The lower-level ratio is (C13 * A32)/(C23 * A31), including
    # detailed balance of the upward collisional rates.
    c, k, h = 299792458., 1.380649e-23, 6.62607015e-34
    ratio = 4 / 3 * np.exp(-100 * c * h / (10 * k))
    populations = np.array([1., ratio]) / (1 + ratio)
    wavelengths = c / np.array([119.9169832e9, 89.9377374e9])
    sigma = np.sqrt(k * 10 / (28 * 1.66053906892e-27))
    expected = -length * populations * np.array([3e-7, 1e-7]) * wavelengths**3 / (
        8 * np.pi * np.sqrt(2 * np.pi) * sigma
    )

    def centers(scale):
        return run(scale, 0., 1.)["line_mol_iquv"][:, 1, 0, 0, 0]

    _, derivative = jax.jvp(centers, (0.,), (1.,))
    np.testing.assert_allclose(derivative, expected, rtol=2e-12)
    np.testing.assert_allclose(jax.grad(lambda x: centers(x).sum())(0.), expected.sum(), rtol=2e-12)

    # No collider leaves the dark lower-level ratio undefined. A negative
    # radiation bath is also invalid even in an otherwise empty cell.
    for result in (run(0., 0., 0.), run(0., -1e-19, 1.)):
        assert not result["line_mol_excitation_converged"].any()
        assert jnp.isinf(result["line_mol_excitation_relative_balance_error"]).all()
        assert jnp.isnan(result["line_mol_population_fraction"]).all()
        assert jnp.isnan(result["line_mol_iquv"][..., 0]).all()
