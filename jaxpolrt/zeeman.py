"""Gaussian Zeeman line emissivity and finite-depth LTE transport."""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike

from .dust import planck_nu
from .stokes import _formal_solve_lte_dichroic, propagation_matrix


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


def _mean_exponential(x):
    """Evaluate (1 - exp(-x)) / x and its derivative near nonnegative zero."""
    small = x < 1e-3
    regular_x = jnp.where(small, 1, x)
    series_x = jnp.where(small, x, 0)
    series = 1 + series_x * (
        -0.5 + series_x * (1 / 6 + series_x * (-1 / 24 + series_x / 120))
    )
    return jnp.where(small, series, -jnp.expm1(-regular_x) / regular_x)


def zeeman_triplet_coefficients(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    zeeman_coefficient: ArrayLike,
    temperature_k: ArrayLike,
) -> tuple[Array, Array]:
    """Return K (m^-1) and j for a normal LTE Gaussian Zeeman triplet.

    Frequencies are in Hz, sigma is the positive Gaussian standard deviation,
    and center includes any Doppler shift. Integrated extinction in Hz/m is
    the integral of scalar extinction at zero magnetic field. Extinction is
    nonnegative. Emissivity is given by Kirchhoff's law as
    B_nu(T) * K[..., :, 0]. This model uses zero magneto-optical dispersion
    and zero scattering.

    Light propagates along +z. The magnetic field ends with (Bx, By, Bz).
    Positive Q is along +x and positive U is at +45 degrees towards +y. The
    signed Zeeman coefficient is in Hz per field unit. The two sigma
    profiles are evaluated at frequency - center +/- coefficient * |B|,
    with V proportional to the + profile minus the - profile times the
    signed line-of-sight field projection. This sign convention yields
    V = coefficient * Bz * dI/d(frequency_hz) in the optically thin weak limit
    for the local profile at fixed LTE source intensity.

    Sample dimensions broadcast. K and j end in (4, 4) and (4,), respectively.
    Use double precision for frequency and center when frequency differences
    are small relative to their absolute values.
    """
    eta, source = _triplet_lte_terms(
        frequency_hz, center_hz, sigma_hz, integrated_extinction,
        magnetic_field, zeeman_coefficient, temperature_k,
    )
    j = source[..., None] * eta
    eta = jnp.broadcast_to(eta, j.shape)
    return propagation_matrix(eta, jnp.zeros(3, dtype=eta.dtype)), j


def _triplet_lte_terms(
    frequency_hz, center_hz, sigma_hz, integrated_extinction,
    magnetic_field, zeeman_coefficient, temperature_k,
):
    arrays = tuple(
        jnp.asarray(value)
        for value in (
            frequency_hz,
            center_hz,
            sigma_hz,
            integrated_extinction,
            magnetic_field,
            zeeman_coefficient,
            temperature_k,
        )
    )
    dtype = jnp.promote_types(jnp.result_type(*arrays, 0.0), jnp.float32)
    frequency, center, sigma, extinction, field, coefficient, temperature = (
        value.astype(dtype) for value in arrays
    )
    if field.shape[-1:] != (3,):
        raise ValueError("magnetic_field must have a final axis of size 3")

    offset = (frequency - center) / sigma
    bx, by, bz = jnp.moveaxis(field * (coefficient / sigma)[..., None], -1, 0)
    transverse_sq = bx**2 + by**2
    split_sq = transverse_sq + bz**2
    nonzero = split_sq > 0
    split = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, split_sq, 1)), 0)

    # Factor out the sigma profile nearest the channel. Its companion is
    # smaller by exp(-2 |offset| split).
    absolute_offset = jnp.abs(offset)
    distance = absolute_offset * split
    near = jnp.exp(-0.5 * (absolute_offset - split) ** 2)
    sigma_average = near * (0.5 + 0.5 * jnp.exp(-2 * distance))
    # Dividing the odd profile difference by the field norm analytically
    # leaves a factor of Bz and gives its correct derivative at B = 0.
    circular = -near * offset * _mean_exponential(2 * distance) * bz

    pi_profile = jnp.exp(-0.5 * offset**2)
    small = (split_sq <= 0.25) & (distance <= 0.5)
    small_split_sq = jnp.where(small, split_sq, 0)
    small_distance = jnp.where(small, distance, 0)
    small_offset = jnp.where(small, offset, 0)
    # At small split, factor pi - sigma_average by split^2 before taking its
    # limit. cosh(t) - 1 = t^2 exp(t) mean_exponential(t)^2 / 2 for t >= 0.
    weighted_offset = small_offset * jnp.exp(-0.25 * small_offset**2)
    small_difference = 0.5 * (
        pi_profile * _mean_exponential(0.5 * small_split_sq)
        - jnp.exp(small_distance - 0.5 * small_split_sq)
        * (weighted_offset * _mean_exponential(small_distance)) ** 2
    )
    difference_per_split_sq = jnp.where(
        small, small_difference, (pi_profile - sigma_average) / jnp.where(small, 1, split_sq)
    )
    sigma_average = jnp.where(
        small, pi_profile - small_difference * small_split_sq, sigma_average
    )
    transverse_factor = 0.5 * difference_per_split_sq
    eta = jnp.stack(
        (
            sigma_average + transverse_factor * transverse_sq,
            transverse_factor * (bx**2 - by**2),
            transverse_factor * (2 * bx * by),
            circular,
        ),
        axis=-1,
    )
    eta *= (extinction / sigma / jnp.sqrt(2 * jnp.pi))[..., None]
    return eta, planck_nu(frequency, temperature)


def render_zeeman_triplet(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    zeeman_coefficient: ArrayLike,
    temperature_k: ArrayLike,
    ds: ArrayLike,
    *,
    stokes_in: ArrayLike | None = None,
) -> Array:
    """Render a finite-depth LTE Gaussian Zeeman triplet in (I, Q, U, V).

    The last broadcast sample axis is depth, ordered from the incident
    boundary to the observer along +z. Leading axes can batch frequency
    channels and rays. Path lengths in metres broadcast with sample axes.
    Scalar samples describe one cell. Incident Stokes vectors default to
    zero and broadcast over the leading axes.
    """
    eta, source = _triplet_lte_terms(
        frequency_hz,
        center_hz,
        sigma_hz,
        integrated_extinction,
        magnetic_field,
        zeeman_coefficient,
        temperature_k,
    )
    return _formal_solve_lte_dichroic(eta, source, ds, stokes_in)
