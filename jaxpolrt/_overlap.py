"""Shared observer-frame quadrature for scalar complete redistribution."""

from typing import NamedTuple

from jax import lax, vmap
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._constants import _LIGHT_SPEED
from ._velocity import projected_variance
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


def shared_transport(spectrum, shape, paths, angles, angular, width, velocity, variance,
                     frequency, line_density, bath, active):
    nodes, weights, dust, temperature = spectrum
    dust = jnp.broadcast_to(dust, (*shape, nodes.size)).reshape(-1, nodes.size)
    temperature = jnp.broadcast_to(temperature, shape).reshape(-1, 1)
    valid = jnp.all(jnp.isfinite(nodes) & (nodes > 0)) & jnp.all(jnp.diff(nodes) > 0)
    valid &= jnp.all(jnp.isfinite(weights) & (weights > 0))
    valid &= jnp.all(jnp.isfinite(dust) & (dust >= 0))
    valid &= jnp.all(jnp.isfinite(temperature) & (temperature >= 0))

    background = _photon_background(nodes, bath)
    thermal = dust * _photon_background(nodes, temperature)
    jacobian = _LIGHT_SPEED / frequency[:, None]
    offset = (nodes - frequency[:, None]) * jacobian
    # Transport I_nu / (2 h nu^3 / c^2), but Einstein coefficients refer to nu_i.
    factor = (nodes / frequency[:, None])**3

    def profiles(direction):
        sigma = width
        if variance is not None:
            sigma = jnp.sqrt(width**2 + projected_variance(variance, direction, full=variance.ndim == 3))
        x = (offset - (velocity @ direction)[:, None, None]) / sigma[:, None, None]
        return jnp.exp(-0.5 * x**2) / (jnp.sqrt(2 * jnp.pi) * sigma[:, None, None])

    # Axes are direction, cell, transition, frequency. Check raw integrals
    # before normalizing both the transport coefficients and the rate weights.
    phi = vmap(profiles)(angles)
    measure = jacobian * weights
    coverage = jnp.sum(phi * measure, axis=-1)
    phi /= jnp.where(coverage > 0, coverage, 1)[..., None]
    coverage = jnp.where(active[:, None], coverage, 1.)
    coefficients = phi * line_density[..., None]
    projection = phi * (measure * factor) * (angular / angular.sum())[:, None, None, None]

    def exchange(upper, difference, total_occupation=False):
        def integrate(total, ray):
            coeff, project, indices, lengths = ray
            alpha = dust + jnp.sum(coeff * difference[..., None], axis=1)
            emissivity = thermal + jnp.sum(coeff * upper[..., None] / factor, axis=1)

            def advance(incoming, segment):
                index, distance = segment
                index = jnp.where(distance > 0, index, 0)
                tau = alpha[index] * distance[:, None]
                mean, _ = _exponential_integrals(tau)
                outgoing = incoming * jnp.exp(-tau) + mean * distance[:, None] * emissivity[index]
                return outgoing, None

            boundary = jnp.broadcast_to(background, alpha.shape)
            incoming, _ = lax.scan(advance, boundary, (indices[:, 1:].T, lengths[:, 1:].T), reverse=True)
            chord = 2 * lengths[:, :1]
            mean, response = _exponential_integrals(alpha * chord)
            intensity = mean * incoming + response * chord * emissivity
            return total + jnp.sum(project * intensity[:, None, :], axis=-1), None

        occupation, _ = lax.scan(integrate, jnp.zeros_like(upper), (coefficients, projection, *paths))
        # Ordinary Lambda iteration retains all local photons, including
        # those from other transitions. No independent-line escape factor.
        return occupation if total_occupation else (1., occupation)

    return exchange, coverage.min(), coverage.max(), valid
