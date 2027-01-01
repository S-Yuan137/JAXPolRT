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


@pytest.mark.parametrize("pair", [(2509.935440, 2509.949010), (2514.298730, 2514.316705)])
def test_oh_shifted_pairs(case, pair):
    """LAMDA IDs 5/7 and 10/14 isolated as controlled three-level systems."""
    from scipy.constants import c
    from jaxpolrt import SharedSpectrum, cell_center_ray_paths, shared_frequency_grid
    from jaxpolrt._overlap import shared_transport

    _, solve, reference = case
    f = np.array(pair)*1e9
    resonance = c*(f[1]-f[0])/f[0]
    a = np.array([.01361, .1361]) if pair[0] < 2510 else np.array([.01368, .1368])
    g = np.array([5., 5., 7.])
    down = np.zeros((3, 3))
    down[1:, 0] = [.01, .001]
    shape = (1, 1, 2)
    density = np.full(shape, 1e3)
    length = 1e13
    angles = np.array([[0., 0., 1.], [0., 0., -1.]])
    paths = cell_center_ray_paths(shape, length, angles)
    nodes, df = shared_frequency_grid(f, 4200., 60.)
    np.testing.assert_allclose(df.sum(), f[1]-f[0]+4200*(f[1]+f[0])/c, rtol=1e-10)
    spectrum = SharedSpectrum(nodes, df)
    model = dict(args=(np.r_[0., h*f/k], g, np.array([1, 2]), np.array([0, 0]), f, a, down,
                       density, 200., 30.), size=length, shared_spectrum=spectrum,
                 directions=angles, angle_weights=np.ones(2), background_temperature_k=2.725)
    frozen = np.array([[.98, .02, 0.], [1., 0., 0.]])
    incoming, populations = [], []
    for speed in (0., resonance):
        v = np.array([[0., 0., speed], [0., 0., 0.]])
        model["velocity_m_s"] = v
        coeff = density.reshape(2, 1)*a*(c/f)**3/(8*np.pi)
        exchange, _, _, valid = shared_transport(
            SharedSpectrum(*map(jnp.asarray, spectrum)), shape, paths, jnp.array(angles), jnp.ones(2),
            jnp.full(2, 200.), jnp.array(v), None, jnp.array(f), jnp.array(coeff), 2.725,
            jnp.ones(2, bool), jnp.array(0.), None)
        assert valid
        x = jnp.array(frozen)
        p = exchange(x[:, 1:], x[:, :1]*g[1:]/g[0]-x[:, 1:], True)
        np.testing.assert_allclose(p, reference(model, frozen=frozen).reshape(2, 2), rtol=2e-8, atol=1e-19)
        incoming.append(p[1, 1])
        answer = solve(model)
        assert answer.converged
        expected, _ = reference(model)
        np.testing.assert_allclose(answer.fractions, expected, rtol=1e-9)
        populations.append(expected[0, 0, 1, 2])
    assert incoming[1] > 1e4*incoming[0]
    assert populations[1] > 1.05*populations[0]


def test_sparse_bands_and_external_pumping(case):
    from scipy.constants import c
    from jaxpolrt import SharedSpectrum, shared_frequency_grid
    slab, solve, reference = case
    model = slab()
    f = np.array([2e11, 1e11, 1e11+2e5])
    nodes, df = shared_frequency_grid(f, 3600., 100.)
    u = np.array([3, 1, 2])
    down = np.zeros((4, 4))
    down[u, 0] = 1e-5
    model["args"] = (np.r_[0., h*np.sort(f)/k], np.array([1., 3., 5., 3.]), u,
                     np.zeros(3, int), f, np.full(3, 1e-5), down, np.ones((1, 1, 2))*1e3, 400., 20.)
    illumination = 2*h*f.min()**3/c**2*(nodes/f.min())**2
    model.update(shared_spectrum=SharedSpectrum(nodes, df, 1e-14, 14.),
                 velocity_m_s=np.array([[0., 0., 350.], [0., 0., 0.]]), external_intensity=illumination)
    dense = solve(model)
    expected, photons = reference(model)
    assert dense.converged
    assert not solve(dict(model, lines_per_node=1)).converged
    assert not solve(dict(model, external_intensity=-illumination)).converged
    model["lines_per_node"] = 2
    sparse = solve(model)
    assert sparse.converged
    np.testing.assert_allclose(sparse.fractions, dense.fractions, rtol=1e-12)
    np.testing.assert_allclose(sparse.mean_photon_occupation, photons, rtol=2e-9)
    np.testing.assert_allclose(sparse.fractions, expected, rtol=2e-9)
    np.testing.assert_allclose(sparse.minimum_profile_coverage, dense.minimum_profile_coverage, rtol=1e-13)

    def response(scale):
        return solve(dict(model, external_intensity=illumination*scale)).fractions[0, 0, 1, 1]

    value, jv = jax.jvp(response, (1.,), (1.,))
    assert value > 0 and abs(jv) > 1e-4
    np.testing.assert_allclose(jax.grad(response)(1.), jv, rtol=2e-9)
    step = 1e-4
    fd = (response(1.+step)-response(1.-step))/(2*step)
    np.testing.assert_allclose(jv, fd, rtol=1e-6)
