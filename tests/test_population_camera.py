"""Population to receiver checks for two nonuniform layers."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k
from scipy.special import exprel

from jaxpolrt import (RayPaths, apply_spectral_channels, render_population_spectrum,
                      spectral_channel_weights, trace_cartesian_rays)


def test_blend_and_dust(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.overlap_slab import slab
    from benchmarks.shared_spectrum import reference, solve

    model = slab()
    size = model["size"]
    n = np.array([[[1.e3, 3.e3]]])
    model["args"] = (*model["args"][:7], n, 400., 20.)
    _, g, u, l, f, a, _, _, width, _ = model["args"]
    grid = model["shared_spectrum"]
    nodes = grid.nodes_hz
    model["external_intensity"] = np.linspace(1.e-18, 2.e-18, len(nodes))
    path = trace_cartesian_rays(n.shape, size, [size/2, size/2, 2*size], [0., 0., 1.])
    # Also exercise padding outside the grid.
    path = RayPaths(np.r_[path.cell_index, -1], np.r_[path.length, 0.])
    weights = spectral_channel_weights(np.arange(162.), np.arange(0, 162, 7.))

    def observe(t):
        velocity = jnp.array([[0., 0., -100.], [0., 0., 220.]])*t
        dust = grid._replace(dust_absorption_m_inv=t*grid.dust_absorption_m_inv)
        solution = solve(dict(model, velocity_m_s=velocity, shared_spectrum=dust))
        pair = render_population_spectrum(
            solution, path, np.eye(3), nodes, n, width, f, a, levels=(g, u, l),
            velocity_m_s=velocity, dust_absorption_m_inv=dust.dust_absorption_m_inv,
            dust_temperature_k=dust.dust_temperature_k, background_temperature_k=2.725,
            external_intensity=model["external_intensity"])
        return apply_spectral_channels(jnp.stack(pair, axis=1), weights)*1e18

    def independent(t):
        velocity = np.array([[0., 0., -100.], [0., 0., 220.]])*t
        dust = grid._replace(dust_absorption_m_inv=t*grid.dust_absorption_m_inv)
        x, _ = reference(dict(model, velocity_m_s=velocity, shared_spectrum=dust))
        planck = 2*h*nodes**3/c**2
        thermal = planck/np.expm1(h*nodes/(k*15.))
        sky = planck/np.expm1(h*nodes/(k*2.725))+model["external_intensity"]
        intensity = sky
        tau_d = t*.1
        for i, pop in enumerate(x.reshape(2, -1)):
            dv = c*(nodes[:, None]-f)/f-velocity[i, 2]
            phi = np.exp(-.5*(dv/width)**2)*c/(np.sqrt(2*np.pi)*width*f)
            scale = n.ravel()[i]*size*h*f*a/(4*np.pi)
            tau = tau_d+phi@(scale*(g[u]/g[l]*pop[l]-pop[u])*c**2/(2*h*f**3))
            source = tau_d*thermal+phi@(scale*pop[u])
            intensity = intensity*np.exp(-tau)+source*exprel(-tau)
        continuum = thermal+(sky-thermal)*np.exp(-2*tau_d)
        return np.stack([intensity, intensity-continuum], axis=1).reshape(-1, 7, 2).mean(1)*1e18

    value, tangent = jax.jvp(jax.jit(observe), (1.,), (1.,))
    np.testing.assert_allclose(value[..., 0], independent(1.), rtol=1e-8, atol=1e-10)
    assert np.all(value[..., 1:] == 0)
    finite = (independent(1.0001)-independent(.9999))/.0002
    np.testing.assert_allclose(tangent[..., 0], finite, rtol=1e-5, atol=1e-6)
    adjoint = jax.jit(jax.grad(lambda t: observe(t)[:, 1, 0].sum()))(1.)
    np.testing.assert_allclose(adjoint, finite[:, 1].sum(), rtol=1e-6)


def test_oblique_rotor_camera(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.rotor_field import scene, solver
    from test_rotor import A, F, RATES

    density, field, rays, weights, paths = scene((1, 1, 2))
    solve = solver((F, A, RATES), density, weights, paths)
    n = np.array([.1, 0., 1.])
    n /= np.linalg.norm(n)
    chord = trace_cartesian_rays(density.shape, [2e13, 4e13, 3e13], [1.5e13, 2e13, 6e13], n)
    y = np.array([0., 1., 0.])
    basis = np.stack([np.cross(y, n), y, n])
    solution = solve(field, rays)
    assert solution.converged

    @jax.jit
    def observe(result, frame):
        return render_population_spectrum(
            result, chord, frame, F, density*1e-4, 200., F, A, dipole_axis=field,
            background_temperature_k=0.)[0]

    s = observe(solution, basis)
    assert np.all(s[:, 0] > 0) and np.all(s[:, 3] == 0)
    assert np.all(abs(s[:, 1:3]/s[:, :1]) > 1e-7)
    rotation = np.array([[1., 1., 0.], [-1., 1., 0.], [0., 0., np.sqrt(2)]])/np.sqrt(2)
    rotated = observe(solution, rotation@basis)
    np.testing.assert_allclose(rotated, s[:, [0, 2, 1, 3]]*np.array([1., 1., -1., 1.]), rtol=1e-10)
    assert np.isnan(observe(solution, -basis)).all()
    assert np.isnan(observe(solution._replace(converged=False), basis)).all()

    def fraction(t):
        axis = jnp.array([jnp.cos(t), jnp.sin(t), 0.])
        axes = jnp.array(field).at[0, 0, 0].set(axis)
        result = solve(axes, rays)
        absolute, _ = render_population_spectrum(
            result, chord, basis, F, density*1e-4, 200., F, A, dipole_axis=axes,
            background_temperature_k=0.)
        return absolute[0, 2]/absolute[0, 0]

    t = .41
    _, tangent = jax.jvp(fraction, (t,), (1.,))
    reverse = jax.grad(fraction)(t)
    finite = (fraction(t+1e-4)-fraction(t-1e-4))/2e-4
    assert abs(tangent) > 1e-7
    np.testing.assert_allclose([tangent, reverse], finite, rtol=1e-5)
