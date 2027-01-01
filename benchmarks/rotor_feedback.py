"""Isolate CO polarized feedback at fixed geometry. No PORTAL executable."""

from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import numpy as np
from scipy.constants import c, h, k
from scipy.special import exprel

from benchmarks.rotor_cloud import unit
from benchmarks.rotor_co import TEMP, WIDTH, catalog, mixing, signed_reference, signed_states
from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, render_population_spectrum,
                      rotor_rate_table, shared_frequency_grid, solve_nonlocal_cartesian,
                      trace_cartesian_rays)


def scalar_field(data, solution, co, velocity, rays, paths, spectrum, bath):
    """Retrace scalar rays in I_nu/(2 h nu_rest^3/c^2) for each separated band."""
    f, a, _ = data
    x = np.asarray(solution.fractions).reshape(-1, 4)
    difference = x[:, :-1]*np.array([3., 5/3, 7/5])-x[:, 1:]
    assert np.all(difference > 0)
    coefficient = co.ravel()[:, None]*a*(c/f)**3/(8*np.pi)*difference
    source = x[:, 1:]/difference
    projection = rays@velocity.reshape(-1, 3).T
    result = np.empty((*projection.shape, 3))
    for band, nu in enumerate(f):
        # The three bands are separated by over 10^5 sigma.
        keep = abs(spectrum.nodes_hz-nu) < 20*WIDTH*nu/c
        nodes = spectrum.nodes_hz[keep]
        dv = spectrum.weights_hz[keep]*c/nu
        boundary = (nodes/nu)**3/np.expm1(h*nodes/(k*bath)) if bath else np.zeros_like(nodes)
        s = source[:, band, None]
        phi = np.exp(-.5*(((nodes-nu)*c/nu-projection[..., None])/WIDTH)**2)
        phi /= (phi@dv)[..., None]
        opacity = phi*coefficient[:, band, None]
        incoming = np.broadcast_to(boundary, opacity.shape)
        for m in reversed(range(1, paths.length.shape[-1])):
            ds = paths.length[..., m]
            idx = np.where(ds > 0, paths.cell_index[..., m], 0)
            depth = ds[..., None]*opacity[np.arange(len(rays))[:, None], idx]
            incoming = incoming+(s[idx]-incoming)*(-np.expm1(-depth))
        mean = s+(incoming-s)*exprel(-2*opacity*paths.length[..., :1])
        result[..., band] = (phi*mean)@dv
    return result


def one_pass(data, hydrogen, radiation, directions, weights, field):
    """Solve signed-state rates just once. No transport of the aligned solution."""
    _, groups, collision, u, l, band, a, _ = signed_states(data, 1., 1.)
    mu2 = (directions@field.reshape(-1, 3).T)**2
    pi = np.einsum('a,ac,acj->cj', weights, 1.5*(1-mu2), radiation)
    sigma = np.einsum('a,ac,acj->cj', weights, .75*(1+mu2), radiation)
    # Signed-state ordering is (J, m=-J..J).
    m = np.array([r for j in range(4) for r in range(-j, j+1)])
    pump = np.where(m[u] == m[l], pi[:, band], sigma[:, band])
    rates = hydrogen.ravel()[:, None, None]*collision
    rates[:, u, l] += a*(1+pump)
    rates[:, l, u] += a*pump
    generator = rates.swapaxes(1, 2).copy()
    generator[:, np.arange(16), np.arange(16)] = -rates.sum(-1)
    generator[:, 0] = 1.
    rhs = np.zeros((len(rates), 16, 1))
    rhs[:, 0] = 1.
    x = np.linalg.solve(generator, rhs)[..., 0]
    residual = np.einsum('ci,cij->cj', x, rates)-x*rates.sum(-1)
    balanced = np.all(abs(residual) < 1e-10*x*rates.sum(-1))
    assert balanced and np.all(x > 0) and np.all(x[:, l] > x[:, u])
    grouped = x@np.eye(10)[groups]
    return SimpleNamespace(fractions=grouped.reshape(*hydrogen.shape, 10),
                           converged=balanced, inverted=x[:, l] < x[:, u])


def compare(data, order, slab=False):
    f, a, rates = data
    mu, w = np.polynomial.legendre.leggauss(order)
    if slab:
        mu = (mu+1)/2
        rays = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
        field = np.array([0., 0., 1.])
        hydrogen = np.full((1, 1, 1), 2.1e9)
        velocity = np.zeros((1, 1, 1, 3))
        spacing = np.array([4/mu.min(), 4/mu.min(), 1.])*1e14
        co = np.full_like(hydrogen, 1e5)
        spectrum = SharedSpectrum(*shared_frequency_grid(f, 8*WIDTH, WIDTH/4))
        n = np.array([np.sqrt(.75), 0., .5])
        origin = spacing*[.5, .5, 1.]
        bath = 0.
    else:
        with np.load(Path(__file__).parents[1]/"examples/data/cats_cho_b1p.1_t900_16.npz") as cube:
            rho, velocity, field = [cube[name][7:9, 7:9, 7:9].astype(float)
                                    for name in ("density", "velocity", "magnetic_field")]
        hydrogen = 2.1e9*rho/rho.mean()
        velocity -= velocity.mean(axis=(0, 1, 2))
        velocity *= 300./np.linalg.norm(velocity, axis=-1).max()
        field /= np.linalg.norm(field, axis=-1, keepdims=True)
        spacing = np.full(3, 3e13)
        co = 1e-4*hydrogen
        phi = np.arange(2*order)*np.pi/order
        rays = np.array([[np.sqrt(1-t*t)*np.cos(p), np.sqrt(1-t*t)*np.sin(p), t]
                         for t in mu for p in phi])
        w = np.repeat(w, len(phi))
        spectrum = SharedSpectrum(*shared_frequency_grid(f, 10*WIDTH, .4*WIDTH))
        n = unit([.35, -.22, 1.])
        origin = spacing*[1.6, .7, 2.]
        bath = 2.73
    paths = cell_center_ray_paths(co.shape, spacing, rays)
    settings = dict(velocity_m_s=velocity, shared_spectrum=spectrum, directions=rays, angle_weights=w,
                    paths=paths, background_temperature_k=bath, tolerance=1e-10)
    down = hydrogen[..., None, None]*rates
    energy = np.r_[0., np.cumsum(f)*h/k]

    @jax.jit
    def scalar_solve(down):
        return solve_nonlocal_cartesian(energy, np.arange(1, 8, 2), np.arange(1, 4), np.arange(3),
                                        f, a, down, co, WIDTH, TEMP, **settings)

    @jax.jit
    def coupled_solve(down):
        return solve_nonlocal_cartesian(*rotor_rate_table(f, a, down, mixing(down, 1.)),
                                        co, WIDTH, TEMP, dipole_axis=field, lines_per_node=8, **settings)

    scalar = scalar_solve(down)
    assert scalar.converged
    radiation = scalar_field(data, scalar, co, velocity, rays, paths, spectrum, bath)
    mean = np.einsum('a,acj->cj', w/w.sum(), radiation)
    error = np.max(abs(mean/np.asarray(scalar.mean_photon_occupation).reshape(-1, 3)-1))
    assert error < 1e-10, error
    control = one_pass(data, hydrogen, radiation, rays, w/w.sum(), field)
    isotropic = one_pass(data, hydrogen, np.broadcast_to(mean, radiation.shape), rays, w/w.sum(), field)
    j, m = np.tril_indices(4)
    statistical = np.asarray(scalar.fractions)[..., j]*np.where(m, 2., 1.)/(2*j+1)
    np.testing.assert_allclose(isotropic.fractions, statistical, rtol=1e-9)
    full = coupled_solve(down)
    assert full.converged
    if slab:
        normal_depth = np.asarray(scalar.fractions).ravel()
        difference = normal_depth[:-1]*np.array([3., 5/3, 7/5])-normal_depth[1:]
        tau = 1e19*a*(c/f)**3*difference/(8*np.pi*np.sqrt(2*np.pi)*WIDTH)
        print("scalar normal line-centre depths", tau)
        expected = signed_reference(data, 2.1e9, 1e19, 1., order=order)[0]
        np.testing.assert_allclose(full.fractions.ravel(), expected, rtol=2e-9)
    ey = unit(np.cross(n, [1., 0., 0.]))
    basis = np.array([np.cross(ey, n), ey, n])
    chord = trace_cartesian_rays(co.shape, spacing, origin, n)
    nodes = (f[:, None]*(1+np.linspace(-4., 4., 33)*WIDTH/c)).ravel()
    spectra = []
    for result in (control, full):
        _, contrast = render_population_spectrum(
            result, chord, basis, nodes, co, WIDTH, f, a, dipole_axis=field,
            velocity_m_s=velocity, background_temperature_k=bath)
        spectra.append(np.asarray(contrast).reshape(3, 33, 4))
    stokes = np.stack(spectra)
    assert np.all(np.isfinite(stokes))
    line = stokes[..., 0]
    mask = np.all(abs(line) > .05*np.max(abs(line), axis=-1, keepdims=True), axis=0)
    linear = stokes[..., 1:3]
    fraction = np.divide(linear, line[..., None], out=np.full_like(linear, np.nan), where=mask[..., None])
    delta = fraction[1]-fraction[0]
    population = np.asarray(full.fractions)-control.fractions
    print("slab" if slab else "CATS", order, "mean error", error, "max population change",
          abs(population).max(), "relative", abs(population/control.fractions).max())
    print("centre I,Q,U SI (one pass then coupled)", stokes[:, :, 16, :3])
    print("centre linear ppm", fraction[:, :, 16]*1e6, "delta ppm", delta[:, 16]*1e6)
    print("masked max |delta| ppm", np.nanmax(abs(delta), axis=1)*1e6, "kept", mask.sum(-1))
    assert np.all(mask[:, 16])
    return delta, population, linear[1]-linear[0], fraction


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    data = catalog(Path(sys.argv[1]))
    for slab, orders in [(True, (8, 16, 32)), (False, (16, 24, 32, 48))]:
        previous = None
        for order in orders:
            result = compare(data, order, slab)
            if previous is not None:
                changes = [float(np.nanmax(abs(a-b))) for a, b in zip(result, previous, strict=True)]
                print("refinement (paired fraction, population, absolute, individual fraction)", changes)
                if order == orders[-1]:
                    # The centre 2->1 Q response should survive angular refinement.
                    assert abs(result[0][1, 16, 0]) > 10*changes[0]
            previous = result
            jax.clear_caches()
