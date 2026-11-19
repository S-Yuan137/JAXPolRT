"""First-order emission from an optically thin Gaussian Zeeman line."""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike


def weak_zeeman_emissivity(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike,
    sigma_hz: ArrayLike,
    line_emissivity: ArrayLike,
    b_los: ArrayLike,
    zeeman_coefficient: ArrayLike,
) -> Array:
    """Return the local emissivity in (I, Q, U, V), per Hz and metre of path.

    Frequencies, including the supplied Doppler-shifted center and the
    positive Gaussian standard deviation sigma, are in Hz. The local
    frequency-integrated line emissivity is in W m^-3 sr^-1. The longitudinal
    field b_los is positive along light propagation (+z). The signed Zeeman
    coefficient is in Hz per unit of b_los and defines the Stokes V convention
    through V = zeeman_coefficient * b_los * dI/d(frequency_hz).

    All inputs broadcast over sample dimensions. The final axis contains
    the four Stokes components. Use double precision when subtracting line
    centers and channels whose spacing is small relative to their frequency.

    This model applies at small optical depth and to first order in the
    Zeeman shift relative to the line width. In far wings the linearized
    polarization fraction can still become large. Use frequencies where
    abs(zeeman_coefficient * b_los * d(log(profile))/d(frequency_hz)) is small.
    """
    arrays = tuple(
        jnp.asarray(value)
        for value in (
            frequency_hz, center_hz, sigma_hz, line_emissivity, b_los, zeeman_coefficient
        )
    )
    dtype = jnp.promote_types(jnp.result_type(*arrays, 0.0), jnp.float32)
    frequency, center, sigma, emission, field, coefficient = (
        value.astype(dtype) for value in arrays
    )
    offset = (frequency - center) / sigma
    normalized_profile = jnp.exp(-0.5 * offset**2) / jnp.sqrt(2.0 * jnp.pi)
    intensity = (emission / sigma) * normalized_profile
    circular = -(coefficient * field / sigma) * offset * intensity
    intensity, circular = jnp.broadcast_arrays(intensity, circular)
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, circular), axis=-1)
