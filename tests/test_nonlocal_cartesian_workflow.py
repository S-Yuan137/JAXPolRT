"""Exercise the 3D excitation tutorial and the thermal equilibrium limit."""

import json
from pathlib import Path
import runpy

import jax
import numpy as np
import pytest

from jaxpolrt import load_config, prepare_chord_quadrature, prepare_nonlocal_geometry, solve_nonlocal_cartesian
from jaxpolrt.workflow import main


def test_nonlocal_tutorial_archives_two_views_and_rejects_an_unresolved_grid(tmp_path, monkeypatch, capsys):
    examples = Path(__file__).resolve().parents[1] / "examples"
    runpy.run_path(str(examples / "nonlocal_cartesian_scene.py"))["make_scene"](tmp_path)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "products.npz"
    args = [
        "forward", "--config", str(examples / "nonlocal_cartesian.toml"),
        "--set", f"input.path={json.dumps(str(tmp_path / 'cloud.npz'))}",
        "--set", f"lines.co.catalog={json.dumps(str(tmp_path / 'co_tutorial.dat'))}",
        "--set", "lines.co.nonlocal_excitation.spectral_batch_size=23",
        "--set", "lines.co.nonlocal_excitation.krylov_restart=12",
    ]
    main([*args, "--set", f"run.output={json.dumps(str(output))}"])
    with np.load(output, allow_pickle=False) as products:
        metadata = json.loads(products["metadata_json"].item())
        assert metadata["config"]["lines"]["co"]["mode"] == "nonlocal"
        assert metadata["config"]["lines"]["co"]["nonlocal_excitation"]["spectral_batch_size"] == 23
        assert metadata["products"]["line_co_excitation_converged"]["axes"] == []
        assert metadata["config"]["lines"]["co"]["nonlocal_excitation"]["krylov_restart"] == 12
        assert products["view_pz__line_co_iquv"].shape == (1, 65, 3, 2, 4)
        assert products["view_px__line_co_iquv"].shape == (1, 65, 2, 4, 4)
        assert np.isfinite(products["view_pz__line_co_iquv"]).all()
        assert np.isfinite(products["view_px__line_co_iquv"]).all()
        assert products["line_co_excitation_converged"].item()
        assert products["line_co_excitation_relative_balance_error"].max() < 1e-9
        assert products["line_co_excitation_minimum_profile_coverage"].item() >= 0.995
        assert products["line_co_excitation_maximum_profile_coverage"].item() <= 1.005
        np.testing.assert_allclose(products["line_co_population_fraction"].sum(axis=-1), 1, atol=2e-14)

    rejected = tmp_path / "rejected.npz"
    with pytest.raises(SystemExit) as error:
        main([
            *args, "--set", f"run.output={json.dumps(str(rejected))}",
            "--set", "lines.co.nonlocal_excitation.velocity_min_m_s=-40.0",
            "--set", "lines.co.nonlocal_excitation.velocity_max_m_s=40.0",
        ])
    assert error.value.code == 2
    assert "non-local excitation profile integrals" in capsys.readouterr().err
    assert not rejected.exists()


def test_chord_settings_and_default_geometry():
    path = Path(__file__).resolve().parents[1] / "examples" / "nonlocal_cartesian.toml"
    fields = {"density": np.ones((2, 1, 3)), "cell_size_m": 1.}
    assert prepare_nonlocal_geometry(load_config(path), fields)["co"].chord_paths is None
    for setting in ("chord_order=0", "chord_order=7", "chord_order=true", "chord_order=2.5",
                    'chord_layout="explicit"', 'chord_layout="grouped"'):
        with pytest.raises(ValueError, match="chord_"):
            load_config(path, ["lines.co.nonlocal_excitation." + setting])

    rule = ((2, 1, 3), 1., [[1., 2., 3.]], [1.])
    for order, layout in ((1, "grouped"), (2, "explicit"), (7, "compact"), (True, "compact")):
        with pytest.raises(ValueError, match="order|layout"):
            prepare_chord_quadrature(*rule, order=order, layout=layout)
    geometry = prepare_nonlocal_geometry(load_config(path, ["lines.co.nonlocal_excitation.chord_order=2"]), fields)
    assert geometry["co"].directions.shape[0] > 12
    np.testing.assert_allclose(geometry["co"].weights.sum(), 4 * np.pi)


@pytest.mark.parametrize(("oblique", "restart", "layout"), [
    (False, None, None), (True, None, None), (True, 8, None), (True, 8, "compact"), (True, 8, "grouped"),
])
def test_streamed_thermal_balance_in_every_cell(oblique, restart, layout):
    """Detailed balance fixes both the level ratio and the photon occupation."""
    # A two-level CO-like molecule in a Planck bath. Check the faces and
    # interior, including partial batches of rays and frequency channels.
    frequency = 115.271e9
    spacing_k = 6.62607015e-34 * frequency / 1.380649e-23
    density = np.geomspace(1e2, 2e5, 24).reshape(3, 2, 4)
    vectors = np.array([[1., 2., -3.], [-1., 1., 2.], [2., -3., -1.]]) if oblique else np.eye(3)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    directions = np.concatenate((vectors, -vectors))

    spacing = np.array([2., 3., 4.]) * 1e14
    weights_sr = np.ones(6)
    geometry = {"cell_size_m": spacing}
    if layout:
        directions, weights_sr, paths = prepare_chord_quadrature(
            density.shape, spacing, directions, weights_sr, order=2, layout=layout,
        )
        geometry = {"paths": paths}

    def solve(temperature):
        solution = solve_nonlocal_cartesian(
            [0., spacing_k], [1., 3.], [1], [0], [frequency], [7.2e-8],
            np.array([[0., 0.], [1e-7, 0.]]), density, 90., temperature,
            background_temperature_k=temperature, channel_velocity_m_s=np.linspace(-800., 800., 41),
            directions=directions, angle_weights=weights_sr, **geometry,
            ray_batch_size=5, spectral_batch_size=17, krylov_restart=restart,
        )
        return solution.fractions[..., 1], solution.mean_photon_occupation[..., 0]

    temperature = 5.
    (upper, photons), (d_upper, d_photons) = jax.jit(
        lambda t: jax.jvp(solve, (t,), (1.,))
    )(temperature)
    excitation = spacing_k / temperature
    expected_upper = 3 / (3 + np.exp(excitation))
    occupation = 1 / np.expm1(excitation)
    np.testing.assert_allclose(upper, expected_upper, rtol=1e-10)
    np.testing.assert_allclose(photons, occupation, rtol=1e-10)
    np.testing.assert_allclose(d_upper, expected_upper * (1 - expected_upper) * excitation / temperature, rtol=1e-8)
    np.testing.assert_allclose(d_photons, occupation * (1 + occupation) * excitation / temperature, rtol=1e-8)
    if restart is not None:
        # An independent analytic adjoint for a nonuniform cotangent.
        weights = np.linspace(-.5, 1., density.size).reshape(density.shape)
        derivative = jax.jit(jax.grad(lambda t: (solve(t)[0] * weights).sum()))(temperature)
        np.testing.assert_allclose(derivative, weights.sum() * expected_upper * (1 - expected_upper)
                                   * excitation / temperature, rtol=1e-8)


@pytest.mark.parametrize("fail_primal", [True, False])
def test_exhausted_cartesian_solve_invalidates_both_derivatives(fail_primal):
    """A converged primal alone cannot certify a one-vector Krylov solve."""
    density = np.geomspace(50., 2000., 6).reshape(2, 1, 3)
    temperature = np.linspace(6., 16., 6).reshape(density.shape)
    limits = ({"max_iterations": 1} if fail_primal else
              {"linear_max_iterations": 1, "krylov_restart": 1, "linear_tolerance": 1e-11})

    def solve(scale):
        solution = solve_nonlocal_cartesian(
            [0., 5.53], [1., 3.], [1], [0], [115.271e9], [7.2e-8],
            np.array([[0., 0.], [1e-7, 0.]]), density * scale, 90., temperature,
            channel_velocity_m_s=np.linspace(-800., 800., 41),
            directions=np.array([[.6, 0., .8], [-.6, 0., -.8]]), angle_weights=np.ones(2),
            cell_size_m=1e14, **limits,
        )
        return solution.fractions[..., 1].sum(), solution.converged

    value, tangent, valid = jax.jit(lambda s: jax.jvp(solve, (s,), (1.,), has_aux=True))(1.)
    adjoint = jax.jit(jax.grad(lambda s: solve(s)[0]))(1.)
    assert bool(valid) == (not fail_primal)
    assert bool(np.isfinite(value)) == bool(valid)
    assert np.isnan(tangent) and np.isnan(adjoint)
