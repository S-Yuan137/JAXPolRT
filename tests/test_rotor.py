"""Unresolved CO sublevel populations and signed linear polarization."""

import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, dipole_rate_table,
                      rotor_line_coefficients, rotor_rate_table, shared_frequency_grid,
                      solve_nonlocal_cartesian)

# PyRaTE CO file, transitions 1..3, 30 K, 70 percent para-H2.
F = np.array([115.2712018e9, 230.538e9, 345.7959899e9])
A = np.array([7.203e-8, 6.91e-7, 2.497e-6])
RATES = np.zeros((4, 4))
RATES[np.tril_indices(4, -1)] = np.array([3.3, 3.74, 6.13, .645, 5.91, 6.73])*1e-17


def test_rotor_sum_rules():
    down = RATES*1e9
    for x, y in zip(rotor_rate_table(F[:1], A[:1], down[:2, :2], .1),
                    dipole_rate_table(F[0], A[0], down[1, 0], .1), strict=True):
        np.testing.assert_allclose(x, y)
    _, g, u, l, _, a, rates = rotor_rate_table(F, A, down, .1)
    j, m = np.tril_indices(4)
    np.testing.assert_array_equal(g, 1+(m > 0))
    np.testing.assert_allclose(np.bincount(u, weights=a)[1:], A[j[1:]-1])
    np.testing.assert_allclose(a[u == 3]/A[1], [2/3, 1/3])
    assert np.all(abs(m[u]-m[l]) <= 1)
    for level in range(3):
        mask = j > level
        np.testing.assert_allclose(rates[mask][:, j == level].sum(-1), down[j[mask], level])
    assert jnp.isnan(rotor_rate_table(F, A, down, -1.)[-1]).all()


def test_isotropic_cube():
    # Each orbit has an isotropic second moment and identical path lengths.
    axes = np.vstack([np.eye(3), -np.eye(3)])
    diagonals = np.array(list(itertools.product([-1., 1.], repeat=3)))/np.sqrt(3.)
    rays = np.vstack([axes, diagonals])
    weights = np.repeat([1/15, 3/40], [6, 8])
    shape = (1, 1, 1)
    paths = cell_center_ray_paths(shape, [1e14]*3, rays)
    grid = SharedSpectrum(*shared_frequency_grid(F, 1600., 80.))
    down = RATES*2.1e9
    table = rotor_rate_table(F, A, down, 1e-7)
    j, m = np.tril_indices(4)
    scalar = table[0][m == 0], np.arange(1, 8, 2), np.arange(1, 4), np.arange(3), F, A, down

    def run(args, weight, axis=None):
        return solve_nonlocal_cartesian(
            *args, np.full(shape, 1e5), 200., 30., directions=rays, angle_weights=weight,
            paths=paths, shared_spectrum=grid, dipole_axis=axis, tolerance=1e-11)

    solve = jax.jit(lambda w: run(table, w, np.array([0., 0., 1.])))
    rotor = solve(weights)
    base = jax.jit(lambda: run(scalar, weights))()
    assert rotor.converged and base.converged
    np.testing.assert_allclose(rotor.fractions.ravel(), base.fractions.ravel()[j]*table[1]/(2*j+1),
                               rtol=1e-9)
    # Equal weights integrate mu^2 exactly but fail on mu^4.
    assert not solve(np.ones_like(weights)).converged


def test_weak_flip_rotation_and_derivatives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.rotor_co import slab
    solve = slab((F, A, RATES))

    def signal(factor, angle=0.):
        x = solve(2.1e10, 1e19, factor).fractions.ravel()
        axis = jnp.array([jnp.cos(angle), jnp.sin(angle), 0.])
        _, s = rotor_line_coefficients(x, F, A, axis)
        return s[0, 1:3]/s[0, 0]

    assert signal(.1)[0] > 1e-4
    q = lambda t: signal(t)[0]
    assert -4e-5 < q(1.) < -2e-5
    np.testing.assert_allclose(signal(1., np.pi/4), [0., q(1.)], atol=1e-14)
    _, tangent = jax.jvp(q, (1.,), (1.,))
    assert abs(tangent) > 1e-6
    np.testing.assert_allclose(jax.grad(q)(1.), tangent, rtol=1e-6)
    np.testing.assert_allclose((q(1.0001)-q(.9999))/.0002, tangent, rtol=1e-5)
