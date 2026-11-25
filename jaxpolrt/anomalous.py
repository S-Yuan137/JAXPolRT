"""Finite-depth LTE Stokes transfer for overlapping anomalous Zeeman lines."""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike

from .dispersive import _formal_solve_lte_dispersive
from .dust import planck_nu
from .stokes import _formal_solve_lte_dichroic, propagation_matrix
from .voigt import complex_voigt, complex_voigt_derivatives
from .zeeman import _line_frequency_input


def _project_profile(z, field, shifts, weights, width):
    # Scale the magnetic vector so its norm bounds all dimensionless shifts.
    scale = jnp.max(jnp.abs(shifts), axis=(-2, -1))
    relative_shift = shifts / jnp.where(scale > 0, scale, 1)[:, None, None]
    b = field[..., None, :] * (scale / width)[..., None]
    bx, by, bz = jnp.moveaxis(b, -1, 0)
    transverse_sq = bx**2 + by**2
    split_sq = transverse_sq + bz**2
    small = split_sq < 1e-5

    # For mirrored transitions the π−σ difference is even in the field
    # amplitude and σ+−σ− is odd. Factoring these powers preserves both
    # weak polarization and its Cartesian derivatives as B approaches zero.
    squared_shift = relative_shift**2
    second = jnp.sum(weights * squared_shift, axis=-1)
    fourth = jnp.sum(weights * squared_shift**2, axis=-1)
    first_plus = jnp.sum(weights[:, 1] * relative_shift[:, 1], axis=-1)
    third_plus = jnp.sum(weights[:, 1] * relative_shift[:, 1]**3, axis=-1)
    small_sq = jnp.where(small, split_sq, 0)
    profile, first, second_derivative, third, fourth_derivative = complex_voigt_derivatives(z)
    average_series = profile + small_sq * (
        second[:, 1] * second_derivative / 2 + small_sq * fourth[:, 1] * fourth_derivative / 24
    )
    transverse_series = (
        (second[:, 0] - second[:, 1]) * second_derivative / 4
        + small_sq * (fourth[:, 0] - fourth[:, 1]) * fourth_derivative / 48
    )
    circular_series = -(first_plus * first + small_sq * third_plus * third / 6)

    regular_sq = jnp.where(small, 1, split_sq)
    split = jnp.where(small, 0, jnp.sqrt(regular_sq))
    offsets = z[..., None, None] - split[..., None, None] * relative_shift
    pi, plus, minus = jnp.moveaxis(jnp.sum(weights * complex_voigt(offsets), axis=-1), -1, 0)
    average = (plus + minus) / 2
    transverse = jnp.where(small, transverse_series, (pi - average) / (2 * regular_sq))
    circular = jnp.where(small, circular_series, (plus - minus) / (2 * jnp.sqrt(regular_sq)))
    average = jnp.where(small, average_series, average)
    return jnp.stack((
        average + transverse * transverse_sq,
        transverse * (bx**2 - by**2),
        transverse * (2 * bx * by),
        circular * bz,
    ), axis=-1)


def _lte_pattern_terms(
    frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field,
    component_shifts_hz_t, component_weights, temperature_k, damping_hz, detuning_hz,
):
    line_frequency = _line_frequency_input(center_hz, detuning_hz)
    values = tuple(jnp.asarray(value) for value in (
        frequency_hz, line_frequency, sigma_hz, integrated_extinction, magnetic_field,
        component_shifts_hz_t, component_weights, temperature_k, damping_hz,
    ))
    dtype = jnp.promote_types(jnp.result_type(*values, 0.0), jnp.float32)
    frequency, line_frequency, sigma, extinction, field, shifts, weights, temperature, damping = (
        value.astype(dtype) for value in values
    )
    if field.shape[-1:] != (3,):
        raise ValueError("magnetic_field must end in (Bx, By, Bz)")
    if shifts.ndim != 3 or shifts.shape[1] != 3 or min(shifts.shape) == 0 or shifts.shape != weights.shape:
        raise ValueError("component shifts and weights must have shape (n_lines, 3, n_components)")
    n_lines = shifts.shape[0]
    if any(value.ndim and value.shape[-1] not in (1, n_lines)
           for value in (line_frequency, sigma, extinction, damping)):
        raise ValueError("line-dependent inputs must be scalar or end in the line axis")

    width = jnp.sqrt(jnp.asarray(2, dtype=dtype)) * sigma
    detuning = frequency[..., None] - line_frequency if detuning_hz is None else line_frequency
    z = (detuning + 1j * damping) / width
    frequency_profile = _project_profile(z, field, shifts, weights, width)
    gain = extinction / (jnp.sqrt(jnp.asarray(2 * jnp.pi, dtype=dtype)) * sigma)
    coefficients = jnp.sum(frequency_profile * gain[..., None], axis=-2)
    eta = coefficients.real
    rho = coefficients[..., 1:].imag
    return eta, rho, planck_nu(frequency, temperature)


def zeeman_pattern_coefficients(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    component_shifts_hz_t: ArrayLike,
    component_weights: ArrayLike,
    temperature_k: ArrayLike,
    *,
    damping_hz: ArrayLike = 0.0,
    dispersion: bool = True,
    detuning_hz: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Return propagation matrices and LTE emissivities for overlapping lines.

    Centers include the Doppler shift. Centers, Gaussian standard deviations,
    integrated zero-field extinction in Hz/m, and Lorentz HWHM in Hz have
    a final line axis or are scalar. Other properties broadcast over sample
    axes. Light travels along +z, B is in tesla, and +Q is along +x.

    Component arrays are (n_lines, 3, n_components) in π, σ+, σ− order for
    q = m_upper - m_lower of 0, +1, -1. Shifts give signed displacement
    from the line center per tesla of field magnitude. Weights sum to one
    per group, allow zero padding, and the patterns must have an even π
    group and mirrored σ groups, as for isotropic sublevel populations.
    For equal positive Landé factors a +z field gives positive V in the blue
    σ group. The complex Voigt profile contributes absorption through its
    real part and magneto-optical dispersion through its imaginary part.

    Line coefficients are added at each frequency before transfer. The LTE
    source is Planck intensity in the same cell. Keep dispersion static
    under JIT. To retain small offsets at a radio carrier, pass detuning_hz
    (channel minus Doppler-shifted center) directly with center_hz=None.
    Detuning is scalar or has a final line axis, and the absolute channel
    frequency still determines the Planck source.
    """
    eta, rho, source = _lte_pattern_terms(
        frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field,
        component_shifts_hz_t, component_weights, temperature_k, damping_hz, detuning_hz,
    )
    if not dispersion:
        rho = jnp.zeros_like(rho)
    emissivity = source[..., None] * eta
    matrix = propagation_matrix(eta, rho)
    return jnp.broadcast_to(matrix, (*emissivity.shape[:-1], 4, 4)), emissivity


def render_zeeman_pattern(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    component_shifts_hz_t: ArrayLike,
    component_weights: ArrayLike,
    temperature_k: ArrayLike,
    ds: ArrayLike,
    *,
    damping_hz: ArrayLike = 0.0,
    stokes_in: ArrayLike | None = None,
    dispersion: bool = True,
    detuning_hz: ArrayLike | None = None,
) -> Array:
    """Propagate overlapping LTE Zeeman lines using the component pattern.

    Inputs and conventions match zeeman_pattern_coefficients. The last
    broadcast sample axis is depth, after removing the line axis. Its cells
    run from the incident boundary toward the observer. Lengths are in
    metres, and incident IQUV defaults to zero.
    """
    eta, rho, source = _lte_pattern_terms(
        frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field,
        component_shifts_hz_t, component_weights, temperature_k, damping_hz, detuning_hz,
    )
    if dispersion:
        return _formal_solve_lte_dispersive(eta, rho, source, ds, stokes_in)
    return _formal_solve_lte_dichroic(eta, source, ds, stokes_in)
