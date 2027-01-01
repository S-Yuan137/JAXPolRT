"""Local pumping in a fixed sky frame, including memory of upstream U."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from jaxpolrt._overlap import _ordered_modes
from test_rotor import A, F, RATES


def test_ordered_modes():
    # Three foreground cells. Even a zero-contrast intermediate cell must
    # carry the incident linear polarization in the original sky basis.
    alpha = np.array([[.1, .3, .4, .8], [.8, .9, .4, .2]])
    emission = np.array([[.1, .2, .1, 1.], [.5, .1, .1, .2]])
    angle = np.array([.7, -.3, .1, .9])
    spin = np.stack([np.cos(2*angle), np.sin(2*angle)], axis=1)

    def evaluate(order):
        idx = np.tile(order, (4, 1))
        ds = np.ones_like(idx, dtype=float)
        ds[:, 0] = .5
        result = _ordered_modes(jnp.array(alpha[..., None]), jnp.array(emission[..., None]),
                                jnp.array([.1]), jnp.array(idx), jnp.array(ds), jnp.array(spin))
        state = np.array([.1, 0., 0., 1.])
        for i in reversed(order):
            op = np.zeros((7, 7))
            op[:3, :3] = -np.eye(3)*alpha[:, i].mean()
            op[0, 1:3] = op[1:3, 0] = np.diff(alpha[:, i])*spin[i]/2
            op[0, 3] = emission[:, i].mean()
            op[1:3, 3] = -np.diff(emission[:, i])*spin[i]/2
            op[4:, :3] = np.eye(3)
            step = expm(op)[:, :4]@state
            state = step[:4]
        mean = step[4:]
        expected = mean[0]+np.array([1., -1.])*(mean[1:]@spin[0])
        np.testing.assert_allclose(result[:, 0, 0], expected, rtol=1e-13)
        return expected

    assert np.max(abs(evaluate([0, 1, 2, 3])-evaluate([0, 3, 2, 1]))) > .01


def test_rotating_field(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.rotor_field import scene, solver
    density, field, rays, weights, paths = scene((1, 1, 2))
    solve = solver((F, A, RATES), density, weights, paths)
    # Includes exact poles where the projected field angle is undefined.
    axis = np.array([0., 0., 1.])
    fixed = solve(axis, rays)
    tiled = solve(np.broadcast_to(axis, field.shape), rays)
    assert fixed.converged and tiled.converged
    np.testing.assert_allclose(tiled.fractions, fixed.fractions, rtol=1e-11)
    base = solve(field, rays)
    assert base.converged
    assert not solve(2*field, rays).converged
    rotation = Rotation.from_rotvec([-.2, 1.3, .4]).as_matrix()
    reversed_axis = field * np.array([1., -1.])[:, None]
    for other in [solve(field@rotation, rays@rotation), solve(reversed_axis, rays)]:
        assert other.converged
        np.testing.assert_allclose(other.fractions, base.fractions, rtol=1e-11)

    def upstream(t):
        # Vary the first axis, measure the second cell's m imbalance.
        b = jnp.array([jnp.cos(t), jnp.sin(t), 0.])
        axes = jnp.array(field).at[0, 0, 0].set(b)
        fractions = solve(axes, rays).fractions[0, 0, 1]
        return fractions[1]-.5*fractions[2]

    t = .41
    _, derivative = jax.jvp(upstream, (t,), (1.,))
    assert abs(derivative) > 1e-8
    np.testing.assert_allclose(jax.grad(upstream)(t), derivative, rtol=1e-6)
    np.testing.assert_allclose((upstream(t+1e-4)-upstream(t-1e-4))/2e-4, derivative, rtol=2e-5)


def test_isotropic_bath_and_inversion_guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.rotor_field import scene
    from jaxpolrt import (SharedSpectrum, rotor_rate_table, shared_frequency_grid,
                          solve_nonlocal_cartesian)
    _, field, rays, weights, paths = scene((1, 1, 2))
    grid = SharedSpectrum(*shared_frequency_grid(F, 1600., 120.))

    @jax.jit
    def solve(down, bath):
        return solve_nonlocal_cartesian(
            *rotor_rate_table(F, A, down, 1e-8), np.full((1, 1, 2), 1e-4), 200., 30.,
            directions=rays, angle_weights=weights, paths=paths, dipole_axis=field,
            shared_spectrum=grid, background_temperature_k=bath, tolerance=1e-11)

    rates = RATES*2.1e9
    result = solve(rates, 30.)
    energy, weight = rotor_rate_table(F, A, rates, 1e-8)[:2]
    expected = weight*jnp.exp(-energy/30.)
    assert result.converged
    np.testing.assert_allclose(result.fractions, np.broadcast_to(expected/expected.sum(), result.fractions.shape),
                               rtol=1e-10)
    # Artificially pump 0 -> 2 with collisions and let 2 -> 1 decay rapidly.
    rates[:] = 0.
    rates[2, 0] = 1e-5
    rejected = solve(rates, 0.)
    assert not rejected.converged
    assert rejected.inverted[..., :2].all()
    assert np.isnan(rejected.fractions).all()
