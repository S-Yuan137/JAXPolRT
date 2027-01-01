"""Transverse polarization in the linear flow of Tritsis & Kylafis Fig. 8."""

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c

from benchmarks.rotor_co import TEMP, WIDTH, catalog, mixing, signed_reference
from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, rotor_line_coefficients,
                      rotor_rate_table, shared_frequency_grid, solve_nonlocal_cartesian)


def sobolev_curve(data):
    """Sample signed J=1 polarization on the mean-depth axis of Eq. 19."""
    f, a, _ = data
    for density in (2.1e8, 2.1e9, 2.1e10):
        points = []
        for scale in np.geomspace(.02, 200., 41):
            column = scale*4*np.pi/(a[0]*(c/f[0])**3)
            x, depth, emission = signed_reference(data, density, column, 1., sobolev=True, order=128)
            parallel, perp = emission[0]/depth[0]
            tau = 4.5*scale*(x[0]-x[1:3].sum()/3)
            points.append(((parallel-perp)/(parallel+perp), tau))
        print("density, peak (Q/I, tau), endpoints", density, max(points), points[0], points[-1])
        if density == 2.1e10:
            assert points[0][0] < 0 < max(points)[0]


def finite(data, cells, span, order):
    f, a, rates = data
    gradient = 1e-11
    dz = 2*span*WIDTH/(gradient*cells)
    mu, w = np.polynomial.legendre.leggauss(order)
    mu = (mu+1)/2
    rays = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    rays = np.concatenate([rays, -rays])
    paths = cell_center_ray_paths((1, 1, cells), [4*dz*cells/mu.min()]*2+[dz], rays)
    v = np.zeros((cells, 3))
    v[:, 2] = gradient*dz*(np.arange(cells)-cells//2)
    spectrum = SharedSpectrum(*shared_frequency_grid(f, (span+8)*WIDTH, .4*WIDTH))

    @jax.jit
    def solve(density, per_velocity):
        down = rates*density
        result = solve_nonlocal_cartesian(
            *rotor_rate_table(f, a, down, mixing(down, 1.)),
            jnp.full((1, 1, cells), per_velocity*gradient), WIDTH, TEMP,
            velocity_m_s=v, dipole_axis=np.array([0., 0., 1.]), lines_per_node=8,
            shared_spectrum=spectrum, directions=rays, angle_weights=np.tile(w, 2),
            paths=paths, background_temperature_k=0., tolerance=1e-10)
        matrix, source = rotor_line_coefficients(result.fractions[0, 0, cells//2], f, a, [1., 0., 0.])
        s = jnp.linalg.solve(matrix, source[..., None])[..., 0]
        return s[:, 1]/s[:, 0], result.converged

    errors = []
    scale = 2.
    per_velocity = scale*4*np.pi/(a[0]*(c/f[0])**3)
    for density in [2.1e9, 2.1e8, 2.1e10]:
        x, depth, emission = signed_reference(data, density, per_velocity, 1., sobolev=True, order=64)
        modes = emission/depth
        reference = (modes[:, 0]-modes[:, 1])/modes.sum(axis=1)
        tau = 4.5*scale*(x[0]-x[1:3].sum()/3)
        q, valid = solve(density, per_velocity)
        assert valid
        errors.append(float(np.max(abs(q-reference))))
        print(cells, density, tau, np.asarray(q), reference, errors[-1])
    return max(errors)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    data = catalog(Path(sys.argv[1]))
    sobolev_curve(data)
    coarse = finite(data, 25, 8., 6)
    medium = finite(data, 49, 12., 8)
    fine = finite(data, 73, 16., 10)
    assert fine < medium < coarse and fine < .0006
