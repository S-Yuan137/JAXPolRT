"""Coupled rate and intensity checks with a synthetic hyperfine pair."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import h, k


@pytest.fixture
def case(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.overlap_slab import slab
    from benchmarks.shared_spectrum import reference, solve
    return slab, solve, reference


@pytest.mark.parametrize("column", [1e12, 1e17])
def test_shared_slab(case, column):
    slab, solve, reference = case
    model = slab(column)
    energies, g, u, l, nu, a, down, *_ = model["args"]
    model["args"] = (*model["args"][:7], np.full((1, 1, 2), column/1e13), 400., 20.)
    model["velocity_m_s"] = np.array([[0., 0., -100.], [0., 0., 220.]])
    result = solve(model)
    assert result.converged
    x, photons = reference(model)
    np.testing.assert_allclose(result.fractions, x, rtol=2e-10)
    np.testing.assert_allclose(result.mean_photon_occupation, photons, rtol=2e-10)
    np.testing.assert_allclose(x.sum(axis=-1), 1., atol=1e-13, rtol=0)
    # Net radiated line power per molecule must equal kinetic cooling.
    ratio = g[u]/g[l]
    net = a*(x[..., u]*(1+photons)-ratio*x[..., l]*photons)
    cooling = down[u, l]*(x[..., l]*ratio*np.exp(-energies[u]/20)-x[..., u])
    np.testing.assert_allclose(net@(h*nu), cooling@(k*energies[u]), rtol=1e-9)
    if column > 1e16:
        assert np.max(abs(x-reference(model, independent=True)[0])) > 1e-4


def test_shared_limits(case):
    slab, solve, _ = case
    model = slab()
    energies, g, u, l, nu, a, down, *gas = model["args"]
    # Exactly degenerate lines avoid the O(delta nu/nu) Planck slope
    # across two distinct rest frequencies in the narrow-line closure.
    model["args"] = (energies[[0, 1, 1]], g, u, l, nu[[0, 0]], a, down, *gas)
    spectrum = model["shared_spectrum"]
    model.update(background_temperature_k=20., shared_spectrum=spectrum._replace(dust_temperature_k=20.))
    thermal = g*np.exp(-energies[[0, 1, 1]]/20)
    np.testing.assert_allclose(solve(model).fractions.ravel(), thermal/thermal.sum(), rtol=1e-10)
    model["shared_spectrum"] = spectrum._replace(weights_hz=spectrum.weights_hz*0.4)
    assert not solve(model).converged
    model["shared_spectrum"] = spectrum._replace(dust_absorption_m_inv=-1e-14)
    assert not solve(model).converged
    for scale, temperature in [(0., 2.725), (1e10, 20.)]:
        model = slab(1e10, 0.)
        model["args"] = (*model["args"][:6], down*scale, *model["args"][7:])
        thermal = g*np.exp(-energies/temperature)
        np.testing.assert_allclose(solve(model).fractions.ravel(), thermal/thermal.sum(), rtol=2e-9)


def test_shared_implicit_derivatives(case):
    slab, solve, _ = case
    model = slab()
    model["args"] = (*model["args"][:7], np.full((1, 1, 2), 1e3), 400., 20.)
    spectrum = model["shared_spectrum"]

    def populations(p):
        dust = spectrum._replace(dust_absorption_m_inv=p[0]*1e-13)
        velocity = jnp.zeros((2, 3)).at[1, 2].set(400*p[1])
        result = solve(dict(model, shared_spectrum=dust, velocity_m_s=velocity))
        return result.fractions[0, 0, 0]

    p, tangent = jnp.array([0.1, 0.4]), jnp.array([0.3, -0.8])
    cotangent = jnp.array([0.2, 1., -0.6])
    _, jv = jax.jvp(populations, (p,), (tangent,))
    _, pullback = jax.vjp(populations, p)
    np.testing.assert_allclose(cotangent@jv, pullback(cotangent)[0]@tangent, rtol=2e-8)
    for axis in jnp.eye(2):
        step = 1e-4*axis
        fd = (populations(p+step)-populations(p-step))/2e-4
        assert abs(cotangent@fd) > 1e-6
        np.testing.assert_allclose(pullback(cotangent)[0]@axis, cotangent@fd, rtol=2e-6, atol=1e-10)


def test_separated_windows_and_inversion(case):
    from scipy.constants import c
    slab, solve, reference = case
    model = slab(1e16, 0.)
    _, g, u, l, _, a, down, *gas = model["args"]
    nu = np.array([1e11, 1.2e11])
    velocity = np.linspace(-4000., 4000., 101)
    nodes = (nu[:, None]*(1+velocity/c)).ravel()
    weights = np.repeat(nu*80/c, len(velocity))
    model["args"] = (np.r_[0., h*nu/k], g, u, l, nu, a, down, *gas)
    model["shared_spectrum"] = model["shared_spectrum"]._replace(nodes_hz=nodes, weights_hz=weights)
    coupled = solve(model)
    x, _ = reference(model, independent=True)
    np.testing.assert_allclose(coupled.fractions, x, rtol=1e-10)
    independent = dict(model, channel_velocity_m_s=velocity)
    del independent["shared_spectrum"]
    np.testing.assert_allclose(coupled.fractions, solve(independent).fractions, rtol=1e-10)

    # Collisional 0 -> 2 pump and fast 2 -> 1 decay invert the slow 1 -> 0 line.
    down = np.zeros((3, 3))
    down[2, 0] = 1e-4
    model["args"] = (np.r_[0., h*nu.cumsum()/k], np.ones(3), u, np.array([0, 1]),
                     nu, np.array([1e-7, 1e-2]), down, np.full((1, 1, 1), 1e-6), 400., 20.)
    result = solve(model)
    assert not result.converged and result.inverted.ravel()[0]
    assert np.isnan(result.fractions).all()
