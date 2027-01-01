"""Shared observer-frame quadrature for scalar complete redistribution."""

from typing import NamedTuple

import numpy as np
from jax import lax, vmap
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._constants import _LIGHT_SPEED, _PLANCK_CONSTANT
from ._velocity import projected_variance
from .dipole import _dipole_modes
from .nonlocal_excitation import _photon_background
from .rayleigh_slab import _exponential_integrals


class SharedSpectrum(NamedTuple):
    """Unique increasing observer frequencies and positive integration weights in Hz.

    Dust absorption broadcasts to XYZ followed by frequency. Dust temperature
    broadcasts to XYZ. Dust is prescribed, thermal, stationary and non-scattering.
    """

    nodes_hz: ArrayLike
    weights_hz: ArrayLike
    dust_absorption_m_inv: ArrayLike = 0.
    dust_temperature_k: ArrayLike = 0.


def shared_frequency_grid(frequency_hz, half_width_m_s, spacing_m_s):
    """Host midpoint quadrature on the union of Doppler windows in Hz.

    Returns nodes and integration weights. Choose half-width to include
    projected bulk motion plus the desired number of Gaussian widths.
    Freeze the resulting grid for differentiation.
    """
    rest = np.asarray(frequency_hz, dtype=np.float64)
    if rest.ndim != 1 or not rest.size or not np.all(np.isfinite(rest) & (rest > 0)):
        raise ValueError("expected a vector of positive finite rest frequencies")
    if not 0 < spacing_m_s <= half_width_m_s < _LIGHT_SPEED:
        raise ValueError("require 0 < spacing_m_s <= half_width_m_s < c")
    intervals = []
    for nu in np.sort(rest):
        delta = nu * half_width_m_s / _LIGHT_SPEED
        if intervals and intervals[-1][1] >= nu - delta:
            intervals[-1][1] = nu + delta
        else:
            intervals.append([nu - delta, nu + delta])
    nodes, weights = [], []
    for lo, hi in intervals:
        count = int(np.ceil((hi - lo) / lo * _LIGHT_SPEED / spacing_m_s))
        edges = np.linspace(lo, hi, max(count, 2) + 1)
        weights.append(np.diff(edges))
        nodes.append(edges[:-1] + weights[-1] / 2)
    nodes, weights = np.concatenate(nodes), np.concatenate(weights)
    if np.any(weights <= 0) or np.any(np.diff(nodes) <= 0):
        raise ValueError("frequency grid is unresolved in float64")
    return nodes, weights


def shared_transport(spectrum, shape, paths, angles, angular, width, velocity, variance,
                     frequency, line_density, bath, active, external, capacity, dipole_axis=None, polarization=None):
    nodes, weights, dust, temperature = spectrum
    dust = jnp.broadcast_to(dust, (*shape, nodes.size)).reshape(-1, nodes.size)
    temperature = jnp.broadcast_to(temperature, shape).reshape(-1, 1)
    valid = jnp.all(jnp.isfinite(nodes) & (nodes > 0)) & jnp.all(jnp.diff(nodes) > 0)
    valid &= jnp.all(jnp.isfinite(weights) & (weights > 0))
    valid &= jnp.all(jnp.isfinite(dust) & (dust >= 0))
    valid &= jnp.all(jnp.isfinite(temperature) & (temperature >= 0))

    external = jnp.broadcast_to(external, (angles.shape[0], nodes.size))
    valid &= jnp.all(jnp.isfinite(external) & (external >= 0))
    background = _photon_background(nodes, bath) + external * (_LIGHT_SPEED**2 / (2 * _PLANCK_CONSTANT)) / nodes**3
    thermal = dust * _photon_background(nodes, temperature)

    def dispersion(direction):
        if variance is None:
            return width
        return jnp.sqrt(width**2 + projected_variance(variance, direction, full=variance.ndim == 3))

    sigma = vmap(dispersion)(angles)
    shift = angles @ velocity.T
    if capacity is None or capacity >= frequency.size:
        rest = frequency[:, None]

        def gather(x):
            return x[..., None]

        def project_lines(x):
            return x.sum(axis=-1)
    else:
        # For positive frequency the detuning is monotone in rest frequency.
        # Beyond 40 sigma exp(-x²/2) underflows even with FP64 subnormals.
        # Take a contiguous block from the sorted list and reject overflow.
        span = jnp.max(jnp.abs(shift) + 40 * sigma) / _LIGHT_SPEED
        order = jnp.argsort(frequency)
        ordered = frequency[order]
        start = jnp.searchsorted(ordered, nodes / (1 + span), side="left")
        stop = jnp.searchsorted(ordered, nodes / (1 - span), side="right")
        valid &= (span < 1) & jnp.all(stop - start <= capacity)
        start = jnp.minimum(start, frequency.size - capacity)
        indices = order[start + jnp.arange(capacity)[:, None]]
        rest = frequency[indices]

        def gather(x):
            return x[..., indices]

        def project_lines(x):
            return jnp.zeros((*x.shape[:-2], frequency.size), x.dtype).at[..., indices].add(x)

    jacobian = _LIGHT_SPEED / rest
    offset = (nodes - rest) * jacobian
    # Transport I_nu / (2 h nu^3 / c^2), but Einstein coefficients refer to nu_i.
    factor = (nodes / rest)**3
    # Axes are direction, cell, candidate line, frequency.
    x = (offset - shift[..., None, None]) / sigma[..., None, None]
    phi = jnp.exp(-0.5 * x**2) / (jnp.sqrt(2 * jnp.pi) * sigma[..., None, None])
    measure = jacobian * weights
    coverage = project_lines(phi * measure)
    phi /= gather(jnp.where(coverage > 0, coverage, 1))
    coverage = jnp.where(active[:, None], coverage, 1.)
    coefficients = phi * gather(line_density)
    projection = phi * (measure * factor) * (angular / angular.sum())[:, None, None, None]

    varying = dipole_axis is not None and dipole_axis.ndim > 1
    if dipole_axis is not None:
        axis = dipole_axis.astype(nodes.dtype).reshape(-1, 3)
        valid &= jnp.all(jnp.abs((axis**2).sum(-1) - 1) <= 1e-10)
        mu2 = (angles @ axis.T)**2
        valid &= jnp.all(jnp.abs((angular / angular.sum()) @ mu2 - 1/3) <= 1e-10)
        if frequency.size > 2 or varying:
            valid &= jnp.all(jnp.abs((angular / angular.sum()) @ (mu2**2) - 1/5) <= 1e-10)
        modes = gather(_dipole_modes(mu2)[..., polarization].swapaxes(1, 2))
        if varying:
            spin = _sky_spin(angles, axis)
        else:
            modes = modes.reshape(-1, *modes.shape[2:])
            coefficients = jnp.repeat(coefficients, 2, axis=0) * modes
            projection = jnp.repeat(projection, 2, axis=0) * (modes / 2)
            paths = tuple(jnp.repeat(x, 2, axis=0) for x in paths)
            background = jnp.repeat(background, 2, axis=0)

    def exchange(upper, difference, total_occupation=False):
        def integrate(total, ray):
            coeff, project, sky, indices, lengths = ray
            alpha = dust + jnp.sum(coeff * gather(difference), axis=1)
            emissivity = thermal + jnp.sum(coeff * gather(upper) / factor, axis=1)

            def advance(incoming, segment):
                index, distance = segment
                index = jnp.where(distance > 0, index, 0)
                tau = alpha[index] * distance[:, None]
                mean, _ = _exponential_integrals(tau)
                outgoing = incoming * jnp.exp(-tau) + mean * distance[:, None] * emissivity[index]
                return outgoing, None

            boundary = jnp.broadcast_to(sky, alpha.shape)
            incoming, _ = lax.scan(advance, boundary, (indices[:, 1:].T, lengths[:, 1:].T), reverse=True)
            chord = 2 * lengths[:, :1]
            mean, response = _exponential_integrals(alpha * chord)
            intensity = mean * incoming + response * chord * emissivity
            return total + project_lines(project * intensity[:, None, :]), None

        def polarized(total, ray):
            coeff, project, sky, indices, lengths, angular_modes, rotation = ray
            links = coeff[None] * angular_modes
            alpha = dust + jnp.sum(links * gather(difference), axis=2)
            emission = thermal + jnp.sum(links * gather(upper) / factor, axis=2)
            intensity = _ordered_modes(alpha, emission, sky, indices, lengths, rotation)
            pump = (angular_modes * intensity[:, :, None, :]).mean(axis=0)
            return total + project_lines(project * pump), None

        rays = (coefficients, projection, background, *paths)
        if varying:
            rays += (modes, spin)
        occupation, _ = lax.scan(polarized if varying else integrate, jnp.zeros_like(upper), rays)
        # Ordinary Lambda iteration retains all local photons, including
        # those from other transitions. No independent-line escape factor.
        return occupation if total_occupation else (1., occupation)

    return exchange, coverage.min(), coverage.max(), valid


def _sky_spin(angles, axis):
    """Cosine and sine of twice the projected field angle per ray and cell."""
    ref = jnp.eye(3, dtype=angles.dtype)[jnp.argmin(jnp.abs(angles), axis=1)]
    y = jnp.cross(angles, ref)
    y /= jnp.linalg.norm(y, axis=1, keepdims=True)
    u = jnp.cross(y, angles) @ axis.T
    v = y @ axis.T
    norm = u*u + v*v
    pole = norm < 1e-28
    # At a pole the two modes are identical. Choose the first sky axis.
    return jnp.stack([jnp.where(pole, 1., u*u-v*v), jnp.where(pole, 0., 2*u*v)], -1) / jnp.where(
        pole, 1., norm)[..., None]


def _ordered_modes(alpha, emission, sky, indices, lengths, rotation):
    """Carry I,Q,U in one ray frame. Average local modes over the target chord."""
    def local(stokes, spin):
        i, q, u = stokes
        c, s = spin[:, 0:1], spin[:, 1:2]
        aligned = q*c + u*s
        return jnp.stack([i+aligned, i-aligned]), u*c-q*s

    def advance(stokes, segment):
        index, ds = segment
        index = jnp.where(ds > 0, index, 0)
        spin = rotation[index]
        incoming, across = local(stokes, spin)
        tau = alpha[:, index] * ds[:, None]
        mean, _ = _exponential_integrals(tau)
        pos, neg = incoming*jnp.exp(-tau) + mean*ds[:, None]*emission[:, index]
        # Local U has no source and damps with the arithmetic mean opacity.
        across *= jnp.exp(-tau.mean(axis=0))
        aligned = (pos-neg)/2
        c, s = spin[:, 0:1], spin[:, 1:2]
        return ((pos+neg)/2, aligned*c-across*s, aligned*s+across*c), None

    i = jnp.broadcast_to(sky, alpha.shape[1:])
    zero = jnp.zeros_like(i)
    stokes, _ = lax.scan(advance, (i, zero, zero), (indices[:, 1:].T, lengths[:, 1:].T), reverse=True)
    incoming, _ = local(stokes, rotation)
    chord = 2*lengths[:, :1]
    mean, response = _exponential_integrals(alpha*chord)
    return mean*incoming + response*chord*emission
