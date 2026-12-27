"""Thermal emission and dichroic absorption from aligned dust."""

import operator

from jax import Array, lax, vmap
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._constants import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT
from .stokes import _formal_solve_lte_dichroic, _mean_transmission, propagation_matrix


def _temperature_guard(temperature):
    # A failed equilibrium solve yields NaN, which compares false just like
    # zero in the vacuum branches. Keep its tangent and pullback invalid too.
    valid = jnp.isfinite(temperature) & (temperature >= 0)
    return temperature * jnp.where(valid, 0., jnp.nan)


def planck_nu(frequency_hz: ArrayLike, temperature_k: ArrayLike) -> Array:
    """Planck specific intensity in W m^-2 Hz^-1 sr^-1.

    The frequency and temperature must be nonnegative and broadcastable.
    The intensity is zero at zero frequency or zero temperature.
    """
    frequency = jnp.asarray(frequency_hz)
    temperature = jnp.asarray(temperature_k)
    dtype = jnp.promote_types(jnp.result_type(frequency, temperature, 0.0), jnp.float32)
    frequency, temperature = frequency.astype(dtype), temperature.astype(dtype)
    warm = temperature > 0
    safe_temperature = jnp.where(warm, temperature, 1.0)
    x = (_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * frequency / safe_temperature

    # Multiply the Rayleigh–Jeans intensity by x / (exp(x) - 1).
    # The negative exponent avoids overflow in the Wien tail.
    finite_positive_x = (x > 0) & jnp.isfinite(x)
    safe_x = jnp.where(finite_positive_x, x, 1.0)
    correction = safe_x * jnp.exp(-safe_x) / -jnp.expm1(-safe_x)
    correction = jnp.where(x == 0, 1.0, jnp.where(finite_positive_x, correction, 0.0))
    rayleigh_jeans = 2.0 * _BOLTZMANN_CONSTANT * (frequency / _LIGHT_SPEED) ** 2
    return jnp.where(warm, rayleigh_jeans * temperature * correction, 0.0) + _temperature_guard(temperature)


def planck_nu_difference(
    frequency_hz: ArrayLike,
    temperature_k: ArrayLike,
    reference_temperature_k: ArrayLike,
) -> Array:
    """Return B_nu(temperature) - B_nu(reference) without subtracting radiances.

    Inputs broadcast and must be nonnegative. A zero temperature describes
    vacuum. Equal temperatures give exactly zero, with the respective Planck
    slopes as derivatives with respect to the two temperatures.
    """
    frequency, temperature, reference = map(jnp.asarray, (frequency_hz, temperature_k, reference_temperature_k))
    dtype = jnp.promote_types(jnp.result_type(frequency, temperature, reference, 0.0), jnp.float32)
    frequency, temperature, reference = (value.astype(dtype) for value in (frequency, temperature, reference))
    warmer = temperature >= reference
    hot = jnp.where(warmer, temperature, reference)
    cold = jnp.where(warmer, reference, temperature)
    delta = temperature - reference
    photon_temperature = (_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * frequency

    # B_hot - B_cold = B_hot (1 - exp(-gap)) / (1 - exp(-x_cold)),
    # where gap = x_cold * (T_hot - T_cold) / T_hot. Saturate the cold
    # occupation beyond the floating-point exponential range or at vacuum.
    cold_emits = (cold > 0) & (photon_temperature < 1000 * cold)
    safe_cold = jnp.where(cold_emits, cold, 1)
    safe_hot = jnp.where(cold_emits, hot, 1)
    x_cold = jnp.where(cold_emits, photon_temperature, 1000) / safe_cold
    span = jnp.where(cold_emits, jnp.where(warmer, delta, -delta), 1)
    gap = x_cold * (span / safe_hot)
    hot_emits = (hot > 0) & (photon_temperature < 1000 * hot)
    emitting_temperature = jnp.where(hot_emits, hot, 1)
    x_hot = jnp.where(hot_emits, photon_temperature, 0) / emitting_temperature
    rayleigh_jeans = 2 * _BOLTZMANN_CONSTANT * (jnp.where(hot_emits, frequency, 0) / _LIGHT_SPEED) ** 2
    correction = jnp.exp(-x_hot) / _mean_transmission(x_hot)

    # Near the Rayleigh–Jeans limit, factor gap/x_cold before evaluating
    # the two small absorptances. This retains sensitivity at equal T.
    small_x = x_cold < 1
    regular_x = jnp.where(small_x, 1, x_cold)
    x_cold_rj = jnp.where(small_x, x_cold, 0)
    gap_rj = jnp.where(small_x, gap, 0)
    near = rayleigh_jeans * correction * jnp.where(small_x, delta, 0) * (
        _mean_transmission(gap_rj) / _mean_transmission(x_cold_rj)
    )
    intensity = rayleigh_jeans * correction * jnp.where(small_x, 0, emitting_temperature)
    far = intensity * (-jnp.expm1(-gap) / -jnp.expm1(-regular_x))
    difference = jnp.where(small_x, near, jnp.where(warmer, far, -far))
    return difference + _temperature_guard(temperature) + _temperature_guard(reference)


def _aligned_dust_vector(density_factor, kappa_i, kappa_p, magnetic_field, alignment):
    field = jnp.asarray(magnetic_field)
    if field.shape[-1:] != (3,):
        raise ValueError("magnetic_field must have a final axis of size 3")
    dtype = jnp.promote_types(jnp.result_type(field, 0.0), jnp.float32)
    field = field.astype(dtype)

    # The polarization ratios are homogeneous of degree zero. Rescaling
    # before squaring keeps them defined for small nonzero field amplitudes.
    scale = jnp.max(jnp.abs(field), axis=-1, keepdims=True)
    scale = lax.stop_gradient(jnp.where(scale > 0, scale, 1.0))
    bx, by, bz = jnp.moveaxis(field / scale, -1, 0)
    field_squared = bx**2 + by**2 + bz**2
    safe_field_squared = jnp.where(field_squared > 0, field_squared, 1.0)

    intensity = density_factor * jnp.asarray(kappa_i)
    polarized = density_factor * jnp.asarray(kappa_p) * jnp.asarray(alignment)
    q = -polarized * (bx**2 - by**2) / safe_field_squared
    u = -polarized * (2.0 * bx * by) / safe_field_squared
    intensity, q, u = jnp.broadcast_arrays(intensity, q, u)
    return jnp.stack((intensity, q, u, jnp.zeros_like(intensity)), axis=-1)


def thermal_dust_emissivity(
    frequency_hz: ArrayLike,
    temperature_k: ArrayLike,
    density: ArrayLike,
    kappa_i: ArrayLike,
    kappa_p: ArrayLike,
    magnetic_field: ArrayLike,
    alignment: ArrayLike = 1.0,
) -> Array:
    """Return local emissivity in (I, Q, U, V), per metre of path.

    Density is in kg m^-3 and both mass opacities are in m^2 kg^-1.
    The magnetic field has a final axis of Cartesian components (Bx, By, Bz)
    and may use any consistent field unit. Radiation propagates along +z.
    Positive Q is linear polarization along +x and positive U is linear
    polarization at +45 degrees from +x towards +y. Positive kappa_p gives
    polarization perpendicular to the projected field. Exactly zero field
    gives unpolarized emission, with a zero field gradient by convention.
    The nonzero-field orientation formula has no unique limit there.

    The Q and U angular factors follow Planck intermediate results XX,
    Appendix B, Eqs. (B.9) and (B.10), in this camera basis. Here kappa_i
    is prescribed independently of the field inclination.

    All inputs broadcast over the sample dimensions, excluding the magnetic
    field's component axis. The returned final dimension has size four.
    """
    emission = jnp.asarray(density) * planck_nu(frequency_hz, temperature_k)
    return _aligned_dust_vector(emission, kappa_i, kappa_p, magnetic_field, alignment)


def thermal_dust_coefficients(
    frequency_hz: ArrayLike,
    temperature_k: ArrayLike,
    density: ArrayLike,
    kappa_i: ArrayLike,
    kappa_p: ArrayLike,
    magnetic_field: ArrayLike,
    alignment: ArrayLike = 1.0,
) -> tuple[Array, Array]:
    """Return the LTE thermal dust propagation matrix K and emissivity j.

    The conventions, units and broadcasting are those of
    thermal_dust_emissivity. K ends in (4, 4) and is in inverse metres.
    j ends in (4,) and obeys j = K @ (B_nu(T), 0, 0, 0). This model assumes
    dichroic absorption and thermal emission with zero dispersion and
    scattering. Use kappa_i >= abs(kappa_p * alignment) for physical opacities
    at every field orientation. A zero-temperature cell still absorbs light.
    """
    emissivity = thermal_dust_emissivity(
        frequency_hz, temperature_k, density, kappa_i, kappa_p, magnetic_field, alignment
    )
    eta = _aligned_dust_vector(
        jnp.asarray(density, dtype=emissivity.dtype),
        kappa_i,
        kappa_p,
        magnetic_field,
        alignment,
    )
    eta = jnp.broadcast_to(eta, emissivity.shape)
    K = propagation_matrix(eta, jnp.zeros(3, dtype=eta.dtype))
    return K, emissivity


def render_thermal_dust(
    frequency_hz: ArrayLike,
    temperature_k: ArrayLike,
    density: ArrayLike,
    kappa_i: ArrayLike,
    kappa_p: ArrayLike,
    magnetic_field: ArrayLike,
    ds: ArrayLike,
    alignment: ArrayLike = 1.0,
    *,
    stokes_in: ArrayLike | None = None,
) -> Array:
    """Render LTE thermal dust at finite optical depth.

    The last sample axis is depth, ordered from the far side towards the
    observer along +z. Path lengths ds are in metres and broadcast with the
    coefficient sample axes. Scalar sample inputs describe one cell.
    Leading axes can hold separate rays or frequencies. The incident Stokes
    vector broadcasts over those axes, with a final axis of size four, and
    defaults to zero. The output has the same axes as the broadcast incident
    Stokes vectors.
    """
    source = planck_nu(frequency_hz, temperature_k)
    return _render_aligned_dust(source, density, kappa_i, kappa_p, magnetic_field, ds, alignment, stokes_in)


def render_thermal_dust_contrast(
    frequency_hz: ArrayLike,
    temperature_k: ArrayLike,
    density: ArrayLike,
    kappa_i: ArrayLike,
    kappa_p: ArrayLike,
    magnetic_field: ArrayLike,
    ds: ArrayLike,
    alignment: ArrayLike = 1.0,
    *,
    background_temperature_k: ArrayLike = 0.0,
) -> Array:
    """Render LTE dust relative to an unpolarized blackbody boundary.

    Propagate the contrast directly with zero incident contrast and source
    B_nu(T_dust) - B_nu(T_background). Cell order, units and broadcast axes
    are those of render_thermal_dust.
    """
    source = planck_nu_difference(frequency_hz, temperature_k, background_temperature_k)
    return _render_aligned_dust(source, density, kappa_i, kappa_p, magnetic_field, ds, alignment, None)


def _render_thermal_dust_pair(frequency, temperature, density, kappa_i, kappa_p, field, ds, alignment, incident,
                              background_temperature):
    """Transport both intensity origins with the same dichroic coefficients."""
    source = planck_nu(frequency, temperature)
    difference = planck_nu_difference(frequency, temperature, background_temperature)

    def render(thermal, boundary):
        return _render_aligned_dust(thermal, density, kappa_i, kappa_p, field, ds, alignment, boundary)

    absolute, contrast = vmap(render)(jnp.stack((source, difference)), jnp.stack((incident, jnp.zeros_like(incident))))
    return absolute, contrast


def _render_aligned_dust(source, density, kappa_i, kappa_p, magnetic_field, ds, alignment, stokes_in):
    opacity_inputs = tuple(jnp.asarray(value) for value in (
        density, kappa_i, kappa_p, magnetic_field, alignment,
    ))
    density, kappa_i, kappa_p, magnetic_field, alignment = opacity_inputs
    eta = _aligned_dust_vector(
        density.astype(jnp.result_type(source, *opacity_inputs)),
        kappa_i, kappa_p, magnetic_field, alignment,
    )
    return _formal_solve_lte_dichroic(eta, source, ds, stokes_in)


def integrate_optically_thin(
    emissivity: ArrayLike, ds: ArrayLike, *, axis: int = -2
) -> Array:
    """Integrate local Stokes emissivity over a sample axis.

    The final emissivity axis is (I, Q, U, V). Path lengths in metres must
    broadcast to the emissivity shape with that axis removed. The default
    sums over the last sample axis, immediately before the Stokes axis.
    Pass an explicit axis as a static argument when using jax.jit.
    """
    emissivity = jnp.asarray(emissivity)
    if emissivity.ndim < 2 or emissivity.shape[-1] != 4:
        raise ValueError(
            "emissivity must have a sample axis and a final Stokes axis of size 4"
        )
    axis = operator.index(axis)
    if axis in (-1, emissivity.ndim - 1):
        raise ValueError("cannot integrate along the Stokes axis")

    path_length = jnp.broadcast_to(jnp.asarray(ds), emissivity.shape[:-1])
    return jnp.sum(emissivity * path_length[..., None], axis=axis)
