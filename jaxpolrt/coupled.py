"""Ordered line and continuum transfer relative to an incident boundary."""

from jax import vmap
import jax.numpy as jnp

from .dispersive import _formal_solve_lte_dispersive
from .dust import _aligned_dust_vector, planck_nu, planck_nu_difference
from .stokes import _formal_solve_lte_dichroic, _formal_solve_rays, propagation_matrix
from .zeeman import _triplet_lte_terms, render_zeeman_triplet


def _planck_boundary(frequency, temperature):
    intensity = planck_nu(frequency, jnp.asarray(temperature, dtype=frequency.dtype))
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, zero), axis=-1)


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


def _continuum_column(continuum, lengths):
    """Convert dust density to column when solving with unit segment lengths."""
    if continuum is None:
        return None
    return (continuum[0] * lengths, *continuum[1:])


def render_line_pair(
    matrix, emissivity, contrast_source, frequency, ds, incident, *, continuum=None, background_temperature_k=None,
    initial_pair=None,
):
    """Render absolute Stokes and direct contrast with independently supplied sources.

    Supply the line propagation matrix K, emissivity j and shifted source j - K S_bg.
    An optional continuum tuple supplies dust density, temperature, alignment,
    camera magnetic field, and scalar and polarizing mass opacities. Its
    LTE coefficients are added in each cell before solving the affine
    transport equation for S - S_bg. Cells run far to near along the final
    broadcast sample axis and path lengths are in metres.
    For a later depth block, initial_pair carries absolute Stokes and
    contrast (leading axis of size two). Keep incident fixed when forming
    the shifted source, including the co-spatial continuum.
    """
    matrix, emissivity, contrast_source, incident = map(jnp.asarray, (matrix, emissivity, contrast_source, incident))
    if matrix.shape[-2:] != (4, 4) or any(value.shape[-1:] != (4,) for value in (emissivity, contrast_source, incident)):
        raise ValueError("matrix must end in (4,4) and sources and incident must end in (4,)")
    if continuum is not None:
        density, temperature, alignment, field, kappa_i, kappa_p = continuum
        eta = _aligned_dust_vector(density, kappa_i, kappa_p, field, alignment)
        dust_matrix = propagation_matrix(eta, jnp.zeros(3, dtype=eta.dtype))
        emissivity = emissivity + eta * planck_nu(frequency, temperature)[..., None]
        contrast_source = contrast_source + lte_contrast_source(
            dust_matrix, frequency, temperature, incident, background_temperature_k=background_temperature_k,
        )
        matrix = matrix + dust_matrix

    sample_shape = jnp.broadcast_shapes(matrix.shape[:-2], emissivity.shape[:-1], contrast_source.shape[:-1])
    emissivity = jnp.broadcast_to(emissivity, (*sample_shape, 4))
    # Allow very thick cells without unnecessarily extending the batched
    # matrix exponential's squaring loop.
    return _formal_solve_rays(matrix, emissivity, ds, incident, max_squarings=20,
                              contrast_source=contrast_source, initial_pair=initial_pair)


def render_lte_pair(
    matrix, frequency, temperature, ds, incident, *, continuum=None,
    background_temperature_k=None, unpolarized_background=False, dispersion=True,
    attenuation_minus=None, initial_pair=None,
):
    """Render absolute LTE Stokes and direct contrast with optional co-spatial dust.

    Set unpolarized_background for an unpolarized boundary. For line-only
    transfer that enables the structured LTE solver and dispersion selects
    whether to include magneto-optical terms. Use a Stokes propagation
    matrix in the convention of propagation_matrix.
    A line model may supply its cancellation-free smaller attenuation mode
    for structured line-only propagation. It does not describe a mixture
    or a matrix with dispersion. initial_pair has the same meaning as
    in render_line_pair and does not replace the original incident field.
    """
    matrix, incident = jnp.asarray(matrix), jnp.asarray(incident)
    if matrix.shape[-2:] != (4, 4) or incident.shape[-1:] != (4,):
        raise ValueError("matrix and incident must end in (4, 4) and (4,), respectively")
    thermal = planck_nu(frequency, temperature)
    eta = matrix[..., :, 0]
    if continuum is None and unpolarized_background:
        difference = _lte_intensity_difference(frequency, temperature, incident, background_temperature_k)
        if not dispersion:
            def render(source, boundary):
                return _formal_solve_lte_dichroic(eta, source, ds, boundary, attenuation_minus=attenuation_minus)
        else:
            rho = jnp.stack((matrix[..., 2, 3], matrix[..., 3, 1], matrix[..., 1, 2]), axis=-1)

            def render(source, boundary):
                return _formal_solve_lte_dispersive(eta, rho, source, ds, boundary)

        thermal, difference = jnp.broadcast_arrays(thermal, difference)
        if initial_pair is None:
            initial_pair = jnp.stack((incident, jnp.zeros_like(incident)))
        absolute, contrast = vmap(render)(jnp.stack((thermal, difference)), initial_pair)
        return absolute, contrast

    if matrix.dtype == jnp.float32:
        # In radio bands K * B_nu can underflow even when K ds * B_nu
        # is readily representable. Use the same length units for dust.
        lengths = jnp.asarray(ds, dtype=matrix.dtype)
        matrix = matrix * lengths[..., None, None]
        eta = matrix[..., :, 0]
        continuum = _continuum_column(continuum, lengths)
        ds = 1.
    source = lte_contrast_source(
        matrix, frequency, temperature, incident, background_temperature_k=background_temperature_k,
    )
    return render_line_pair(
        matrix, eta * thermal[..., None], source, frequency, ds, incident,
        continuum=continuum, background_temperature_k=background_temperature_k, initial_pair=initial_pair,
    )


def _render_triplet_channel(
    frequency, detuning, sigma, strength, field, coefficient, temperature, ds, incident, *, direct, continuum, background,
):
    """Solve a normal Zeeman channel, including direct contrast when requested."""
    arguments = (frequency, None, sigma, strength, field, coefficient, temperature)
    if not direct:
        return render_zeeman_triplet(*arguments, ds, stokes_in=incident, detuning_hz=detuning), None
    eta, _, attenuation_minus = _triplet_lte_terms(*arguments, detuning, stable_modes=True)
    matrix = propagation_matrix(eta, jnp.zeros(3, dtype=eta.dtype))
    return render_lte_pair(
        matrix, frequency, temperature, ds, incident, continuum=continuum, background_temperature_k=background,
        unpolarized_background=background is not None, dispersion=False, attenuation_minus=attenuation_minus,
    )
