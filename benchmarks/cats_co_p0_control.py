"""Monochromatic boundary penetration and opacity response for the M23 unit cube."""

import numpy as np
from scipy.special import exprel, gammainc

from .cats_co_p0_grid import paths_for


def volume_reference(tau):
    """Exact spatial mean at the 4×4 angular rule and its derivative in s at unity.

    Each ray has two nonzero absolute components a and b. For a uniform
    point the upstream distance D satisfies P(D>t)=(1-at)(1-bt) until
    t=1/max(a,b). Integrate exp(-s*tau*t) and -tau*t times that function
    against the density a+b-2ab*t. Azimuthal symmetry removes the four
    identical azimuth contributions. This is not a continuum angle integral.
    """
    mu, w = np.polynomial.legendre.leggauss(4)
    a, b = np.abs(mu), np.sqrt(1 - mu**2)
    x = tau / np.maximum(a, b)
    # Integrals of y^j exp(-y) for y in [0,x], j=0,1,2.
    i0, i1, i2 = gammainc(1, x), gammainc(2, x), 2 * gammainc(3, x)
    mean = ((a + b) * i0 - 2 * a * b * i1 / tau) / tau
    slope = (-(a + b) * i1 + 2 * a * b * i2 / tau) / tau
    return np.array([w @ mean, w @ slope]) / 2


def ray_average(tau, lengths, weights, volumes):
    """Independent analytic chord averages. Keep geometry fixed as opacity changes."""
    upstream = tau * lengths[..., 1:].sum(axis=-1)
    chord = 2 * tau * lengths[..., 0]
    mean = np.exp(-upstream) * exprel(-chord)
    slope = np.exp(-upstream - chord) - (1 + upstream) * mean
    return np.array([weights @ value @ volumes for value in (mean, slope)])


def cube_edges(tau, surface):
    edges = np.linspace(0., 1., 5)
    # Cut at one optical depth if the parent thickness exceeds two.
    if surface and tau / 4 > 2:
        edges = np.sort(np.r_[edges, 1 / tau, 1 - 1 / tau])
    return edges


def control(order=4):
    """Return signed transmission and response plus absolute relative errors in percent."""
    rows = {}
    for depth in (1, 10, 40):
        exact = volume_reference(depth)
        entry = rows[str(depth)] = {"exact": exact.tolist()}
        for name, surface, nodes in (("central", False, 1), ("quadrature", False, order),
                                     ("surface", True, 1), ("combined", True, order)):
            edges = cube_edges(depth, surface)
            w = np.diff(edges)
            volumes = np.einsum("i,j,k->ijk", w, w, w).ravel()
            _, weights, paths = paths_for((edges,) * 3, nodes)
            result = ray_average(depth, np.asarray(paths.length), weights, volumes)
            entry[name] = {
                "values": result.tolist(),
                "error_percent": (100 * np.abs((result - exact) / exact)).tolist(),
            }
    return {"order": order, "values": ["transmission", "derivative_at_opacity_scale_one"], "side_depths": rows}
