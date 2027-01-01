"""CO polarization through an oblique chord of a moving rectangular cloud."""

from pathlib import Path
import sys

import jax
import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import expm

from benchmarks.rotor_co import TEMP, WIDTH, catalog, mixing
from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, render_population_spectrum, rotor_line_coefficients,
                      rotor_rate_table, shared_frequency_grid, solve_nonlocal_cartesian, trace_cartesian_rays)


def unit(x):
    return x/np.linalg.norm(x)


def cloud(data, order, snapshot=None, *, uniform=False):
    f, a, rates = data
    shape = (2, 2, 2)
    if snapshot is None:
        spacing = np.array([1., 1.5, 2.])*2e13
        x, y, z = np.indices(shape)-.5
        hydrogen = 2.1e9*(1+.5*x+.3*y-.4*z)
        velocity = np.stack([120*y, -120*x, 350*z], -1)
        field = unit([1., 2., -.5])
    else:
        # Scale the dimensionless 2^3 CATS crop independently of the parent box.
        spacing = np.full(3, 3e13)
        with np.load(snapshot) as cube:
            rho, velocity, field = [cube[name].astype(float) for name in
                                    ("density", "velocity", "magnetic_field")]
        assert rho.shape == shape
        hydrogen = 2.1e9*rho/rho.mean()
        velocity -= velocity.mean(axis=(0, 1, 2))
        velocity *= 300./np.linalg.norm(velocity, axis=-1).max()
        if uniform:
            field = unit(field.mean(axis=(0, 1, 2)))
        else:
            field /= np.linalg.norm(field, axis=-1, keepdims=True)
    co = 1e-4*hydrogen
    mu, w = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2*order)*np.pi/order
    rays = np.array([[np.sqrt(1-t*t)*np.cos(p), np.sqrt(1-t*t)*np.sin(p), t]
                     for t in mu for p in phi])
    paths = cell_center_ray_paths(shape, spacing, rays)
    spectrum = SharedSpectrum(*shared_frequency_grid(f, 10*WIDTH, .4*WIDTH))

    @jax.jit
    def solve(down):
        return solve_nonlocal_cartesian(
            *rotor_rate_table(f, a, down, mixing(down, 1.)), co, WIDTH, TEMP,
            velocity_m_s=velocity, dipole_axis=field, shared_spectrum=spectrum, lines_per_node=8,
            directions=rays, angle_weights=np.repeat(w, len(phi)), paths=paths,
            background_temperature_k=2.73, tolerance=1e-10)

    result = solve(hydrogen[..., None, None]*rates)
    assert result.converged
    # Build a right-handed sky basis, then traverse from the CMB to the observer.
    n = unit([.35, -.22, 1.])
    ey = unit(np.cross(n, [1., 0., 0.]))
    basis = np.array([np.cross(ey, n), ey, n])
    chord = trace_cartesian_rays(shape, spacing, spacing*[1.6, .7, 2.], n)
    nodes = (f[:, None]*(1+np.linspace(-4., 4., 33)*WIDTH/c)).ravel()
    stokes, contrast = render_population_spectrum(
        result, chord, basis, nodes, co, WIDTH, f, a, dipole_axis=field,
        velocity_m_s=velocity, background_temperature_k=2.73)

    # Independently assemble profiles and propagate the frozen solution.
    idx, ds = chord
    idx, ds = idx[ds > 0][::-1], ds[ds > 0][::-1]
    densities = (result.fractions*co[..., None]).reshape(-1, 10)[idx]
    axes = np.broadcast_to(field, (*shape, 3)).reshape(-1, 3)[idx]@basis.T
    matrix, emission = jax.vmap(rotor_line_coefficients, in_axes=(0, None, None, 0))(densities, f, a, axes)
    shift = velocity.reshape(-1, 3)[idx]@n
    dv = (nodes[:, None]-f)*c/f
    profile = np.exp(-.5*((dv[:, None, :]-shift[:, None])/WIDTH)**2)*c/(f*WIDTH*np.sqrt(2*np.pi))
    K = np.einsum('vdl,dlij->vdij', profile, matrix)
    j = np.einsum('vdl,dli->vdi', profile, emission)
    sky = np.zeros((len(nodes), 4))
    sky[:, 0] = 2*h*nodes**3/c**2/np.expm1(h*nodes/(k*2.73))
    np.testing.assert_allclose(stokes-contrast, sky, atol=1e-29, rtol=1e-12)
    # Independent affine matrix exponential on the frozen coefficients.
    expected = sky.copy()
    for i, length in enumerate(ds):
        op = np.zeros((len(nodes), 5, 5))
        op[:, :4, :4] = -K[:, i]
        op[:, :4, 4] = j[:, i]
        step = expm(length*op)
        expected = np.einsum('vij,vj->vi', step[:, :4, :4], expected)+step[:, :4, 4]
    error = np.max(abs(stokes-expected)/expected[:, :1])
    assert error < 1e-11
    linear = np.asarray(stokes[:, 1:3]/stokes[:, :1]).reshape(3, -1, 2)
    print(order, len(ds), error, linear[:, 16])
    return linear


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    data = catalog(Path(sys.argv[1]))
    snapshot = sys.argv[2] if len(sys.argv) > 2 else None
    coarse, medium, fine = [cloud(data, n, snapshot) for n in (16, 24, 32)]
    print("maximum angular changes", np.max(abs(coarse-medium)), np.max(abs(medium-fine)))

    if snapshot is not None:
        for order, result in [(24, medium), (32, fine)]:
            control = cloud(data, order, snapshot, uniform=True)
            print(order, "central Q/I,U/I changes from mean field", (result-control)[:, 16])
