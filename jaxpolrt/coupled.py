"""Ordered line and continuum transfer relative to an incident boundary."""

import jax.numpy as jnp

from .dispersive import _formal_solve_lte_dispersive
from .dust import _aligned_dust_vector, planck_nu, planck_nu_difference
from .stokes import _formal_solve_lte_dichroic, _formal_solve_rays, propagation_matrix


def _lte_intensity_difference(frequency, temperature, incident, background_temperature_k):
    if background_temperature_k is not None:
        return planck_nu_difference(frequency, temperature, background_temperature_k)
    return planck_nu(frequency, temperature) - incident[..., None, 0]


def lte_contrast_source(matrix, frequency, temperature, incident, *, background_temperature_k=None):
    """Return the LTE source per metre for S - incident in each cell.

    The final matrix dimensions hold Stokes (4, 4). The last sample axis
    holds the depth cells. Incident Stokes vectors broadcast over rays and
    have no depth axis. When the incident I is a Planck intensity, supplying
    its blackbody temperature preserves small thermal contrasts.
    """
    matrix, incident = jnp.asarray(matrix), jnp.asarray(incident)
    if matrix.shape[-2:] != (4, 4) or incident.shape[-1:] != (4,):
        raise ValueError("matrix and incident must end in (4, 4) and (4,), respectively")

    thermal = _lte_intensity_difference(frequency, temperature, incident, background_temperature_k)
    polarized_background = jnp.sum(matrix[..., :, 1:] * incident[..., None, None, 1:], axis=-1)
    return matrix[..., :, 0] * thermal[..., None] - polarized_background


def render_line_contrast(matrix, source, frequency, ds, incident, *, continuum=None, background_temperature_k=None):
    """Render Stokes contrast with an independently supplied local line source.

    Supply the line propagation matrix and the shifted source j - K S_bg.
    An optional continuum tuple supplies dust density, temperature, alignment,
    camera magnetic field, and scalar and polarizing mass opacities. Its
    LTE coefficients are added in each cell before solving the affine
    transport equation for S - S_bg. Cells run far to near along the final
    broadcast sample axis and path lengths are in metres.
    """
    matrix, source, incident = map(jnp.asarray, (matrix, source, incident))
    if matrix.shape[-2:] != (4, 4) or source.shape[-1:] != (4,) or incident.shape[-1:] != (4,):
        raise ValueError("matrix, source and incident must end in (4, 4), (4,) and (4,), respectively")
    if continuum is not None:
        density, temperature, alignment, field, kappa_i, kappa_p = continuum
        eta = _aligned_dust_vector(density, kappa_i, kappa_p, field, alignment)
        dust_matrix = propagation_matrix(eta, jnp.zeros(3, dtype=eta.dtype))
        source = source + lte_contrast_source(
            dust_matrix, frequency, temperature, incident, background_temperature_k=background_temperature_k,
        )
        matrix = matrix + dust_matrix

    sample_shape = jnp.broadcast_shapes(matrix.shape[:-2], source.shape[:-1])
    source = jnp.broadcast_to(source, (*sample_shape, 4))
    # Allow very thick cells without unnecessarily extending the batched
    # matrix exponential's squaring loop.
    return _formal_solve_rays(matrix, source, ds, jnp.zeros_like(incident), max_squarings=20)


def render_lte_contrast(
    matrix, frequency, temperature, ds, incident, *, continuum=None,
    background_temperature_k=None, unpolarized_background=False, dispersion=True,
    attenuation_minus=None,
):
    """Render LTE line contrast with optional co-spatial thermal dust.

    Set unpolarized_background for an unpolarized boundary. For line-only
    transfer that enables the structured LTE solver and dispersion selects
    whether to include magneto-optical terms. Use a Stokes propagation
    matrix in the convention of propagation_matrix.
    A line model may supply its cancellation-free smaller attenuation mode
    for structured line-only propagation. It does not describe a mixture
    or a matrix with dispersion.
    """
    matrix, incident = jnp.asarray(matrix), jnp.asarray(incident)
    if matrix.shape[-2:] != (4, 4) or incident.shape[-1:] != (4,):
        raise ValueError("matrix and incident must end in (4, 4) and (4,), respectively")
    if continuum is None and unpolarized_background:
        thermal = _lte_intensity_difference(frequency, temperature, incident, background_temperature_k)
        eta = matrix[..., :, 0]
        zero = jnp.zeros_like(incident)
        if not dispersion:
            return _formal_solve_lte_dichroic(
                eta, thermal, ds, zero, attenuation_minus=attenuation_minus,
            )
        rho = jnp.stack((matrix[..., 2, 3], matrix[..., 3, 1], matrix[..., 1, 2]), axis=-1)
        return _formal_solve_lte_dispersive(eta, rho, thermal, ds, zero)

    source = lte_contrast_source(
        matrix, frequency, temperature, incident, background_temperature_k=background_temperature_k,
    )
    return render_line_contrast(
        matrix, source, frequency, ds, incident, continuum=continuum, background_temperature_k=background_temperature_k,
    )
