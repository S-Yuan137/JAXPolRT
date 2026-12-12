"""Gaussian Zeeman line emissivity and finite-depth LTE transport.

For the conversion from full circular-group separation to a signed one-sided
shift, see Lankhaar & Teague (2023), Eq. (2), doi:10.1051/0004-6361/202345840.
The public and camera coordinate conventions are mapped in docs/references/zeeman.md.
"""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike

from .dust import planck_nu
from .stokes import _formal_solve_lte_dichroic, _mean_transmission, propagation_matrix


def _line_frequency_input(center_hz, detuning_hz):
    if (center_hz is None) == (detuning_hz is None):
        raise ValueError("supply exactly one of center_hz and detuning_hz")
    return center_hz if detuning_hz is None else detuning_hz


def weak_zeeman_emissivity(
    frequency_hz: ArrayLike | None,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    line_emissivity: ArrayLike,
    b_los: ArrayLike,
    zeeman_coefficient: ArrayLike,
    *,
    detuning_hz: ArrayLike | None = None,
) -> Array:
    """Return the local emissivity in (I, Q, U, V), per Hz and metre of path.

    Frequencies, including the supplied Doppler-shifted center and the
    positive Gaussian standard deviation sigma, are in Hz. The local
    frequency-integrated line emissivity is in W m^-3 sr^-1. The longitudinal
    field b_los is positive away from the observer. The signed Zeeman
    coefficient is in Hz per unit of b_los and defines the Stokes V convention
    through V = zeeman_coefficient * b_los * dI/d(frequency_hz).

    All inputs broadcast over sample dimensions. The final axis contains
    the four Stokes components. To retain small offsets at a radio carrier,
    pass detuning_hz (channel minus Doppler-shifted center) directly with
    center_hz=None. The absolute frequency is unused in that mode and may
    be None.

    This model applies at small optical depth and to first order in the
    Zeeman shift relative to the line width. In far wings the linearized
    polarization fraction can still become large. Use frequencies where
    abs(zeeman_coefficient * b_los * d(log(profile))/d(frequency_hz)) is small.
    """
    line_frequency = _line_frequency_input(center_hz, detuning_hz)
    if detuning_hz is None and frequency_hz is None:
        raise ValueError("frequency_hz is required when supplying center_hz")
    frequency = frequency_hz if detuning_hz is None else 0.0
    arrays = tuple(
        jnp.asarray(value)
        for value in (
            frequency, line_frequency, sigma_hz, line_emissivity, b_los, zeeman_coefficient
        )
    )
    dtype = jnp.promote_types(jnp.result_type(*arrays, 0.0), jnp.float32)
    frequency, line_frequency, sigma, emission, field, coefficient = (
        value.astype(dtype) for value in arrays
    )
    detuning = frequency - line_frequency if detuning_hz is None else line_frequency
    offset = detuning / sigma
    normalized_profile = jnp.exp(-0.5 * offset**2) / jnp.sqrt(2.0 * jnp.pi)
    intensity = (emission / sigma) * normalized_profile
    circular = -(coefficient * field / sigma) * offset * intensity
    intensity, circular = jnp.broadcast_arrays(intensity, circular)
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, circular), axis=-1)


def zeeman_triplet_coefficients(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    zeeman_coefficient: ArrayLike,
    temperature_k: ArrayLike,
    *,
    detuning_hz: ArrayLike | None = None,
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
    for the local profile at fixed LTE source intensity. Cartesian Bz points
    toward the observer, so negate a coefficient defined with a positive
    receding B_los before using it here.

    Sample dimensions broadcast. K and j end in (4, 4) and (4,), respectively.
    To retain small offsets at a radio carrier, pass detuning_hz (channel
    minus Doppler-shifted center) directly with center_hz=None. The absolute
    channel frequency still determines the Planck source.
    """
    eta, source = _triplet_lte_terms(
        frequency_hz, center_hz, sigma_hz, integrated_extinction,
        magnetic_field, zeeman_coefficient, temperature_k, detuning_hz,
    )
    j = source[..., None] * eta
    eta = jnp.broadcast_to(eta, j.shape)
    return propagation_matrix(eta, jnp.zeros(3, dtype=eta.dtype)), j


def _triplet_lte_terms(
    frequency_hz, center_hz, sigma_hz, integrated_extinction,
    magnetic_field, zeeman_coefficient, temperature_k, detuning_hz,
    *, stable_modes=False,
):
    line_frequency = _line_frequency_input(center_hz, detuning_hz)
    arrays = tuple(
        jnp.asarray(value)
        for value in (
            frequency_hz,
            line_frequency,
            sigma_hz,
            integrated_extinction,
            magnetic_field,
            zeeman_coefficient,
            temperature_k,
        )
    )
    dtype = jnp.promote_types(jnp.result_type(*arrays, 0.0), jnp.float32)
    frequency, line_frequency, sigma, extinction, field, coefficient, temperature = (
        value.astype(dtype) for value in arrays
    )
    if field.shape[-1:] != (3,):
        raise ValueError("magnetic_field must have a final axis of size 3")

    detuning = frequency - line_frequency if detuning_hz is None else line_frequency
    offset = detuning / sigma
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
    companion = jnp.exp(-2 * distance)
    sigma_average = near * (0.5 + 0.5 * companion)
    # Dividing the odd profile difference by the field norm analytically
    # leaves a factor of Bz and gives its correct derivative at B = 0.
    circular = -near * offset * _mean_transmission(2 * distance) * bz

    pi_profile = jnp.exp(-0.5 * offset**2)
    small = (split_sq <= 0.25) & (distance <= 0.5)
    small_split_sq = jnp.where(small, split_sq, 0)
    small_distance = jnp.where(small, distance, 0)
    small_offset = jnp.where(small, offset, 0)
    # At small split, factor pi - sigma_average by split^2 before taking its
    # limit. cosh(t) - 1 = t^2 exp(t) mean_exponential(t)^2 / 2 for t >= 0.
    weighted_offset = small_offset * jnp.exp(-0.25 * small_offset**2)
    small_difference = 0.5 * (
        pi_profile * _mean_transmission(0.5 * small_split_sq)
        - jnp.exp(small_distance - 0.5 * small_split_sq)
        * (weighted_offset * _mean_transmission(small_distance)) ** 2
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
    gain = extinction / sigma / jnp.sqrt(2 * jnp.pi)
    terms = (eta * gain[..., None], planck_nu(frequency, temperature))
    if not stable_modes:
        return terms

    # For m = (sigma_near + sigma_far) / 2, the determinant of the
    # polarized attenuation eigenmodes is m*pi*sin²(theta) plus
    # sigma_near*sigma_far*cos²(theta). Divide by the larger mode before
    # multiplying these factors to preserve the small mode in separated
    # profiles and avoid squaring already tiny opacities.
    linear = transverse_factor * transverse_sq
    polarized = (linear != 0) | (circular != 0)
    norm = jnp.where(polarized, jnp.hypot(linear, jnp.where(polarized, circular, 1)), 0)
    stronger = eta[..., 0] + norm
    divisor = jnp.where(stronger > 0, stronger, 1)
    safe_split_sq = jnp.where(nonzero, split_sq, 1)
    sin_squared = transverse_sq / safe_split_sq
    cos_squared = bz**2 / safe_split_sq
    weaker = (sigma_average / divisor) * (pi_profile * sin_squared)
    weaker += (near / divisor) * (near * companion) * cos_squared
    weaker = jnp.where(nonzero, weaker, eta[..., 0])
    return (*terms, weaker * gain)


def render_zeeman_triplet(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    zeeman_coefficient: ArrayLike,
    temperature_k: ArrayLike,
    ds: ArrayLike,
    *,
    stokes_in: ArrayLike | None = None,
    detuning_hz: ArrayLike | None = None,
) -> Array:
    """Render a finite-depth LTE Gaussian Zeeman triplet in (I, Q, U, V).

    The last broadcast sample axis is depth, ordered from the incident
    boundary to the observer along +z. Leading axes can batch frequency
    channels and rays. Path lengths in metres broadcast with sample axes.
    Scalar samples describe one cell. Incident Stokes vectors default to
    zero and broadcast over the leading axes. Pass detuning_hz with
    center_hz=None to supply offsets directly, as in zeeman_triplet_coefficients.
    """
    eta, source, attenuation_minus = _triplet_lte_terms(
        frequency_hz,
        center_hz,
        sigma_hz,
        integrated_extinction,
        magnetic_field,
        zeeman_coefficient,
        temperature_k,
        detuning_hz,
        stable_modes=True,
    )
    return _formal_solve_lte_dichroic(eta, source, ds, stokes_in, attenuation_minus=attenuation_minus)
