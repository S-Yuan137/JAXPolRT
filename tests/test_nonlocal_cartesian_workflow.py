"""Exercise the 3D excitation tutorial and the thermal equilibrium limit."""

import json
from pathlib import Path
import runpy

import jax
import numpy as np
import pytest

from jaxpolrt import solve_nonlocal_cartesian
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


@pytest.mark.parametrize(("oblique", "restart"), [(False, None), (True, None), (True, 8)])
def test_streamed_thermal_balance_in_every_cell(oblique, restart):
    """Detailed balance fixes both the level ratio and the photon occupation."""
    # A two-level CO-like molecule in a Planck bath. Check the faces and
    # interior, including partial batches of rays and frequency channels.
    frequency = 115.271e9
    spacing_k = 6.62607015e-34 * frequency / 1.380649e-23
    density = np.geomspace(1e2, 2e5, 24).reshape(3, 2, 4)
    vectors = np.array([[1., 2., -3.], [-1., 1., 2.], [2., -3., -1.]]) if oblique else np.eye(3)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    directions = np.concatenate((vectors, -vectors))

    def solve(temperature):
        solution = solve_nonlocal_cartesian(
            [0., spacing_k], [1., 3.], [1], [0], [frequency], [7.2e-8],
            np.array([[0., 0.], [1e-7, 0.]]), density, 90., temperature,
            background_temperature_k=temperature, channel_velocity_m_s=np.linspace(-800., 800., 41),
            directions=directions, angle_weights=np.ones(6), cell_size_m=np.array([2., 3., 4.]) * 1e14,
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
