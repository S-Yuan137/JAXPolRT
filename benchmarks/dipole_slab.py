"""Strong-field J=1 -> 0 alignment in a plane-parallel slab.

Independent reference resolves m=-1 and +1 separately and uses polarization
vectors projected onto spherical dipoles, without JAX ray paths.
"""

import jax
import numpy as np
from scipy.constants import c, h, k
from scipy.optimize import root
from scipy.special import exprel

from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, dipole_line_coefficients,
                      dipole_rate_table, formal_solve, solve_nonlocal_cartesian)

NU, A, TEMP, SIGMA = 115.271e9, 1.8e-7, 30., 200.
SIZE = 1.e14
UNIT = 2*h*NU**3/c**2


def slab(order=12, count=81):
    mu, weights = np.polynomial.legendre.leggauss(order)
    mu = (mu+1)/2
    rays = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    rays = np.concatenate([rays, -rays])
    paths = cell_center_ray_paths((1, 1, 1), [4*SIZE/min(mu)]*2+[SIZE], rays)
    width = SIGMA*NU/c
    edges = NU + np.linspace(-8., 8., count+1)*width
    f, df = (edges[1:]+edges[:-1])/2, np.diff(edges)
    return dict(directions=rays, angle_weights=np.tile(weights, 2), paths=paths,
                shared_spectrum=SharedSpectrum(f, df), dipole_axis=np.array([0., 0., 1.]),
                background_temperature_k=0., tolerance=1e-11)


def solve(scene, column, mix, collision=1., pump=0., anisotropy=0.):
    mu = scene["directions"][:, 2]
    incident = UNIT*pump*(1+anisotropy*(3*mu**2-1)/2)
    return solve_nonlocal_cartesian(
        *dipole_rate_table(NU, A, collision*A, mix*A), np.ones((1, 1, 1))*column/SIZE,
        SIGMA, TEMP, external_intensity=incident[:, None], **scene)


def camera(fractions, column, mu=0.5, azimuth=0.):
    """Line centre against a dark sky with projected field angle azimuth."""
    s = np.sqrt(1-mu**2)
    axis = np.array([s*np.cos(azimuth), s*np.sin(azimuth), mu])
    matrix, source = dipole_line_coefficients(fractions*column, NU, A, axis)
    phi = c/(np.sqrt(2*np.pi)*SIGMA*NU)
    return formal_solve(matrix[None]*phi, source[None]*phi, np.array([1./mu]), np.zeros(4))/UNIT


def reference(scene, column, mix, collision=1., pump=0., anisotropy=0., view=0.5):
    f, df, _, _ = scene["shared_spectrum"]
    profile = np.exp(-0.5*((f-NU)*c/(SIGMA*NU))**2)
    profile /= profile@df
    mu = abs(scene["directions"][:, 2])
    weights = scene["angle_weights"]/scene["angle_weights"].sum()
    incident = pump*(1+anisotropy*(3*mu**2-1)/2)

    def projections(cosine):
        # Dipoles z, (x+iy)/sqrt(2), (x-iy)/sqrt(2) in the field frame.
        d = np.array([[0, 0, 1], [1, 1j, 0], [1, -1j, 0]])
        d = d / np.linalg.norm(d, axis=1)[:, None]
        parallel = np.stack([-cosine, np.zeros_like(cosine), np.sqrt(1-cosine**2)], axis=-1)
        perpendicular = np.broadcast_to([0., 1., 0.], parallel.shape)
        return 1.5*abs(np.stack([parallel, perpendicular], axis=-2)@d.T)**2

    def transport(x, cosine, phi, sky, mean):
        p = projections(cosine)
        norm = column*A*(c/NU)**2/(4*np.pi)
        depth = norm*(p@(x[0]-x[1:]))[..., None]*phi/cosine[:, None, None]
        source = (p@x[1:])/(p@(x[0]-x[1:]))
        attenuation = exprel(-depth) if mean else np.exp(-depth)
        return sky[:, None, None]*attenuation + (1-attenuation)*source[..., None]

    def equations(x):
        modes = transport(x, mu, profile, incident, True)
        radiation = np.einsum('a,ami,am->i', weights, projections(mu), modes@(profile*df))
        net = x[0]*(radiation+collision*np.exp(-h*NU/(k*TEMP)))-x[1:]*(1+radiation+collision)
        net += mix*(x[1:].sum()-3*x[1:])
        return np.r_[x.sum()-1, net]

    result = root(equations, [.4, .2, .2, .2], tol=1e-11)
    assert result.success and abs(result.fun).max() < 1e-10
    x = result.x
    phi = c/(np.sqrt(2*np.pi)*SIGMA*NU)
    modes = transport(x, np.array([view]), phi, np.zeros(1), False)[0, :, 0]
    return np.array([x[0], x[1], x[2]+x[3]]), (modes[0]-modes[1])/modes.sum()


def benchmark():
    grid = slab()
    evaluate = jax.jit(lambda n, r: solve(grid, n, r))
    for column in [1e15, 1e17, 1e18, 1e19, 1e20]:
        for mixing in [0.1, 1., 10.]:
            solution = evaluate(column, mixing)
            assert solution.converged
            x = solution.fractions.ravel()
            stokes = camera(x, column)
            expected, fraction = reference(grid, column, mixing)
            np.testing.assert_allclose(x, expected, rtol=5e-10)
            np.testing.assert_allclose(stokes[1]/stokes[0], fraction, atol=1e-10)
            print(column, mixing, "Q/I", float(stokes[1]/stokes[0]), "error", float(stokes[1]/stokes[0]-fraction))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    benchmark()
