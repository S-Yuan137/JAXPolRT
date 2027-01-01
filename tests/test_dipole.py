"""Rapid-precession sublevel balance and signed polarized transfer."""

from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.constants import h, k

from jaxpolrt import rotate_stokes


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import dipole_slab
    return dipole_slab


def test_isotropic_and_quadrupole(example):
    b = example
    grid = b.slab(6)
    # In the test-particle limit a P2 illumination a gives pump moments
    # (1 - a/5) for pi and (1 + a/10) for each sigma component.
    run = jax.jit(lambda a: b.solve(grid, 1., 0., collision=0., pump=1., anisotropy=a))
    for a in [-1., 0., 1.]:
        # A trace column avoids the solver's empty-cell convention.
        r = run(a)
        assert r.converged
        p = np.array([1-a/5, 1+a/10])
        expected = np.r_[1., p/(1+p)*[1., 2.]]
        x = r.fractions.ravel()
        np.testing.assert_allclose(x, expected/expected.sum(), rtol=2e-12)
        s = b.camera(x, 1e15)
        if a:
            assert np.sign(s[1]) == -a
        else:
            assert abs(s[1]/s[0]) < 1e-13


def test_trapping_and_rotation(example):
    b = example
    grid = b.slab(8)
    column = 1e19
    evaluate = jax.jit(lambda mix: b.solve(grid, column, mix))
    fractions = []
    for mix in [.1, 1., 10.]:
        solution = evaluate(mix)
        assert solution.converged
        x = solution.fractions.ravel()
        independent, q = b.reference(grid, column, mix)
        np.testing.assert_allclose(x, independent, rtol=2e-10)
        s = b.camera(x, column)
        fractions.append(float(s[1]/s[0]))
        np.testing.assert_allclose(fractions[-1], q, atol=1e-10)
    assert fractions[0] > fractions[1] > fractions[2] > 0
    np.testing.assert_allclose(b.camera(x, column, azimuth=.41), rotate_stokes(s, -.41), atol=1e-13)
    np.testing.assert_allclose(b.camera(x, column, mu=1.)[1:], 0., atol=1e-14)
    assert s[3] == 0


def test_detailed_balance_and_bad_moments(example):
    b = example
    grid = b.slab(6)
    thermal = np.exp(-h*b.NU/(k*b.TEMP))
    weights = np.array([1., thermal, 2*thermal])
    for bath, collision in [(b.TEMP, 1.), (0., 1e12)]:
        result = b.solve(dict(grid, background_temperature_k=bath), 1e18, 1., collision=collision)
        np.testing.assert_allclose(result.fractions.ravel(), weights/weights.sum(), rtol=2e-11)
    invalid = b.solve(dict(grid, angle_weights=np.ones(12)), 1e18, 1.)
    assert not invalid.converged and np.isnan(invalid.fractions).all()


def test_dipole_derivatives(example):
    b = example
    grid = b.slab(4, 41)

    def alignment(a):
        x = b.solve(grid, 1e18, .5, pump=.5, anisotropy=a).fractions.ravel()
        return x[1]-x[2]/2

    _, jvp = jax.jvp(alignment, (.3,), (1.,))
    assert jvp < 0
    np.testing.assert_allclose(jax.grad(alignment)(.3), jvp, rtol=2e-8)
    diff = (alignment(.3001)-alignment(.2999))/.0002
    np.testing.assert_allclose(diff, jvp, rtol=1e-7)
