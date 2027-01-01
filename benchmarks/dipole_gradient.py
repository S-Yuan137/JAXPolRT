"""Compare the centre of a finite velocity gradient to an infinite Sobolev flow."""

import jax
import numpy as np
from scipy.constants import c, h, k
from scipy.optimize import root
from scipy.special import exprel

from benchmarks.dipole_slab import NU, A, SIGMA, TEMP
from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, dipole_line_coefficients,
                      dipole_rate_table, shared_frequency_grid, solve_nonlocal_cartesian)


def sobolev(scale, mix):
    """Continuous linear flow, depth proportional to 1/mu^2, C_down/A = 1."""
    t, weight = np.polynomial.legendre.leggauss(128)
    mu2 = ((t+1)/2)**2
    weight /= 2

    def residual(x):
        ground, pi, sigma = x  # sigma is the population of one m state
        d_pi, d_sigma = ground-pi, ground-sigma
        along = d_pi*(1-mu2)+d_sigma*mu2
        depth = 1.5*scale/mu2
        jp = (pi*(1-mu2)+sigma*mu2)/along*(1-exprel(-depth*along))
        js = sigma/d_sigma*(1-exprel(-depth*d_sigma))
        pumps = np.array([1.5*(weight@((1-mu2)*jp)), .75*(weight@(js+mu2*jp))])
        collision = ground*np.exp(-h*NU/(k*TEMP))-x[1:]
        radiative = pumps*(ground-x[1:])-x[1:]
        exchange = mix*(sigma-pi)*np.array([2., -1.])
        return np.r_[ground+pi+2*sigma-1, collision+radiative+exchange]

    result = root(residual, [.4, .2, .2], tol=1e-12)
    assert result.success and max(abs(result.fun)) < 1e-11
    g, p, s = result.x
    ip, isigma = p/(g-p), s/(g-s)
    return (ip-isigma)/(ip+isigma), 4.5*scale*(g-(p+2*s)/3)


def finite(scale, cells, half_span, order):
    gradient = 1e-11
    density = scale*4*np.pi*gradient/(A*(c/NU)**3)
    dz = 2*half_span*SIGMA/(gradient*cells)
    mu, w = np.polynomial.legendre.leggauss(order)
    mu = (mu+1)/2
    rays = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    rays = np.concatenate([rays, -rays])
    paths = cell_center_ray_paths((1, 1, cells), [4*dz*cells/mu.min()]*2+[dz], rays)
    v = np.zeros((cells, 3))
    v[:, 2] = gradient*dz*(np.arange(cells)-cells//2)
    nodes, df = shared_frequency_grid([NU], (half_span+8)*SIGMA, .4*SIGMA)

    @jax.jit
    def solve(mix):
        result = solve_nonlocal_cartesian(
            *dipole_rate_table(NU, A, A, mix*A), np.full((1, 1, cells), density),
            SIGMA, TEMP, velocity_m_s=v, dipole_axis=np.array([0., 0., 1.]),
            shared_spectrum=SharedSpectrum(nodes, df), directions=rays, angle_weights=np.tile(w, 2),
            paths=paths, background_temperature_k=0., tolerance=1e-10)
        # Infinite transverse chord, outgoing Stokes = K^{-1} j.
        matrix, source = dipole_line_coefficients(result.fractions[0, 0, cells//2], NU, A, [1., 0., 0.])
        s = jax.numpy.linalg.solve(matrix, source)
        return s[1]/s[0], result.converged

    errors = []
    for mix in (.1, 1., 10.):
        q, valid = solve(mix)
        assert valid
        reference, tau = sobolev(scale, mix)
        print(cells, half_span, order, mix, tau, float(q), reference, float(q/reference-1))
        errors.append(abs(float(q/reference-1)))
    return max(errors)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    coarse = finite(2., 25, 8., 8)
    medium = finite(2., 49, 12., 12)
    fine = finite(2., 97, 18., 16)
    assert fine < medium < coarse and fine < .003
