"""World-frame unresolved velocity tensors across excitation and imaging."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, solve_nonlocal_cartesian
from jaxpolrt.workflow import load_forward_fields, main


COV = np.array([[6400., -1800., 800.], [-1800., 3600., 600.], [800., 600., 4900.]])
KEY = "velocity_covariance_m2_s2"


def excitation(direction, width=85., **kwargs):
    return solve_nonlocal_cartesian(
        [0., 5.53], [1., 3.], [1], [0], [115.27e9], [7.2e-8],
        np.array([[0., 0.], [1e-7, 0.]]), np.full((1, 1, 1), 1e4), width, 12.,
        channel_velocity_m_s=np.linspace(-900., 900., 61),
        directions=jnp.stack([direction, -direction]), angle_weights=np.ones(2),
        cell_size_m=2e14, spectral_batch_size=16, ray_batch_size=1, **kwargs)


def test_projected_width_and_implicit_derivative():
    direction = np.array([1., 2., -3.]) / np.sqrt(14)
    change = np.array([[0., 900., 0.], [900., 0., 0.], [0., 0., 0.]])

    @jax.jit
    def upper(n, cov):
        return excitation(n, **{KEY: cov}).fractions[0, 0, 0, 1]

    expected = excitation(direction, np.sqrt(85.**2 + direction @ COV @ direction))
    assert expected.converged
    value, slope = jax.jvp(lambda x: upper(direction, x), (COV,), (change,))
    np.testing.assert_allclose(value, expected.fractions[0, 0, 0, 1], rtol=1e-11)
    perm = [1, 2, 0]
    np.testing.assert_allclose(upper(direction[perm], COV[np.ix_(perm, perm)]), value, rtol=1e-11)
    diagonal = excitation(direction, velocity_variance_m2_s2=np.diag(COV))
    np.testing.assert_allclose(upper(direction, np.diag(np.diag(COV))), diagonal.fractions[0, 0, 0, 1], rtol=1e-11)
    assert abs(slope) > 1e-6
    gradient = jax.grad(upper, argnums=1)(direction, COV)
    np.testing.assert_allclose(np.sum(gradient * change), slope, rtol=1e-7)
    for h in (.002, .001):
        fd = (upper(direction, COV + h * change) - upper(direction, COV - h * change)) / (2 * h)
        np.testing.assert_allclose(slope, fd, rtol=1e-6)
    # Zero unresolved dispersion is common on native grids. The feasible
    # one-sided derivative must agree with an independent width perturbation.
    zero = jnp.zeros((3, 3))
    _, right = jax.jvp(lambda x: upper(direction, x), (zero,), (jnp.eye(3),))
    adjoint = jnp.trace(jax.grad(upper, argnums=1)(direction, zero))
    h = 1.
    samples = [excitation(direction, np.sqrt(85.**2 + i * h)).fractions[0, 0, 0, 1] for i in range(3)]
    one_sided = (-3 * samples[0] + 4 * samples[1] - samples[2]) / (2 * h)
    assert abs(one_sided) > 1e-8
    np.testing.assert_allclose([right, adjoint], one_sided, rtol=1e-6)
    assert np.isnan(upper(direction, -COV))
    assert np.isnan(upper(direction, COV * np.nan))
    assert np.isfinite(upper(direction, np.ones((3, 3)) * 1000))
    with pytest.raises(ValueError, match="only one"):
        excitation(direction, velocity_variance_m2_s2=0., **{KEY: COV})


@pytest.mark.parametrize("matrix", [
    np.ones(3), np.ones((2, 3, 3)), np.eye(3) * np.nan, np.eye(3, dtype=complex),
    np.tril(COV), np.diag([1., 0., -1.]), np.array([[1., 2., 0.], [2., 1., 0.], [0., 0., 1.]]),
])
def test_npz_rejects_bad_covariance(tmp_path, matrix):
    path = tmp_path / "bad.npz"
    np.savez(path, density=np.ones((1, 1, 1)), **{KEY: matrix})
    config = config_from_mapping({"input": {"format": "npz", "path": str(path)},
                                  "dust": {"temperature_k": 10., "kappa_i_m2_kg": .01},
                                  "observation": {"dust_frequencies_hz": [1e11]}})
    with pytest.raises(ValueError, match=KEY):
        load_forward_fields(config)


def test_cli_tensor_changes_excitation_but_keeps_axial_width(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from examples.nonlocal_cartesian_scene import make_scene
    make_scene(tmp_path)
    with np.load(tmp_path / "cloud.npz") as source:
        fields = dict(source)

    def run(name, **moments):
        path = tmp_path / "input.npz"
        output = tmp_path / f"{name}.npz"
        np.savez(path, **fields, **moments)
        main(["forward", "--config", str(root / "examples/nonlocal_cartesian.toml"),
              "--set", f"input.path={json.dumps(str(path))}",
              "--set", f"lines.co.catalog={json.dumps(str(tmp_path / 'co_tutorial.dat'))}",
              "--set", f"run.output={json.dumps(str(output))}"])
        with np.load(output) as products:
            assert products["line_co_excitation_converged"]
            return products["line_co_population_fraction"], products["view_pz__line_co_iquv"]

    vector = run("vector", velocity_variance_m2_s2=np.diag(COV))
    diagonal = run("diagonal", **{KEY: np.diag(np.diag(COV))})
    full = run("full", **{KEY: COV})
    for old, same, changed in zip(vector, diagonal, full, strict=True):
        np.testing.assert_allclose(same, old, rtol=1e-11)
        assert np.max(np.abs(changed - old)) > 1e-7 * np.max(np.abs(old))


def test_cats_full_moments_and_rotation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.cats_co_scene import scene_fields
    from jaxpolrt._velocity import projected_variance

    native = scene_fields(16)
    rho = native["density"].reshape((4, 4) * 3)
    v = native["velocity"].reshape((4, 4) * 3 + (3,))
    rotation, _ = np.linalg.qr(np.array([[1., 2., 3.], [2., 3., 1.], [3., 1., 2.]]))
    n = np.array([1., -2., 3.]) / np.sqrt(14)
    fields = scene_fields(4, full_covariance=True)
    cov = fields[KEY]
    np.testing.assert_allclose(np.diagonal(cov, axis1=-2, axis2=-1), scene_fields(4)["velocity_variance_m2_s2"])
    mean = fields["velocity"] @ n
    residual = v @ n - mean[:, None, :, None, :, None]
    axes = (1, 3, 5)
    expected = (rho * residual**2).sum(axis=axes) / rho.sum(axis=axes)
    for matrix, direction in ((cov, n), (rotation @ cov @ rotation.T, rotation @ n), (cov, -n)):
        np.testing.assert_allclose(projected_variance(matrix, direction, full=True), expected, rtol=1e-12)


def test_single_precision_broadcast_and_null_direction():
    from jaxpolrt._velocity import covariance_field, projected_variance

    @jax.jit
    def project(matrix):
        field = covariance_field(matrix, (2, 1, 3), jnp.float32)
        direction = jnp.array([1., -1., 0.], dtype=jnp.float32) / jnp.sqrt(jnp.float32(2))
        return projected_variance(field, direction, full=True)

    # Last spatial extent 3 must remain distinct from the two XYZ axes.
    matrices = np.stack((COV, np.ones((3, 3)), np.eye(3))).astype(np.float32)
    value = project(matrices)
    assert value.dtype == np.float32 and value.shape == (2, 1, 3)
    np.testing.assert_allclose(value, np.broadcast_to([6800., 0., 1.], value.shape), rtol=3e-7, atol=1e-6)
    matrices[2, 0, 1] = 2.
    assert np.isnan(project(matrices)).all()
