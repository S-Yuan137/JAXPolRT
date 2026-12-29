"""Array diagnostics for polarized continuum and weak Zeeman spectra."""

from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.typing import ArrayLike


class LinearPolarization(NamedTuple):
    fraction: Array
    angle_rad: Array


class WeakZeemanFit(NamedTuple):
    b_los_t: Array
    leakage: Array
    residual_rms: Array
    valid: Array


def linear_polarization(stokes: ArrayLike) -> LinearPolarization:
    """Return sqrt(Q²+U²)/I and the polarization angle in radians.

    The trailing axis is IQUV. Half of atan2(U, Q) measures the electric
    vector angle from the positive Q sky axis, modulo π. Both
    results are NaN for nonpositive I or nonfinite IQU. An unpolarized
    sample with positive I has zero fraction and undefined (NaN) angle.
    At Q = U = 0 the norm has no unique gradient. The fraction uses a
    zero subgradient and the masked angle contributes zero to a pullback.
    """
    stokes = jnp.asarray(stokes)
    if stokes.shape[-1:] != (4,) or jnp.iscomplexobj(stokes):
        raise ValueError("stokes must have a trailing real IQUV axis")
    intensity, q, u = jnp.moveaxis(stokes[..., :3], -1, 0)
    valid = jnp.isfinite(intensity) & jnp.isfinite(q) & jnp.isfinite(u) & (intensity > 0)
    # Mask the inputs too: even a zero cotangent can propagate NaNs from
    # an undefined angle in an unused background pixel.
    has_pol = valid & ((q != 0) | (u != 0))
    safe_q, safe_u = jnp.where(has_pol, q, 1), jnp.where(has_pol, u, 0)
    polarized = jnp.where(has_pol, jnp.hypot(safe_q, safe_u), 0)
    fraction = polarized / jnp.where(has_pol, intensity, 1)
    angle = 0.5 * jnp.arctan2(safe_u, safe_q)
    return LinearPolarization(
        jnp.where(valid, fraction, jnp.nan),
        jnp.where(has_pol, angle, jnp.nan),
    )


def weak_zeeman_fit(
    frequency_hz: ArrayLike,
    stokes: ArrayLike,
    coefficient_hz_per_t: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    derivative_template: ArrayLike | None = None,
) -> WeakZeemanFit:
    """Fit V = C B_los dI/dν + a I along each line of sight.

    Supply Stokes line contrast after subtracting the incident spectrum,
    with frequency leading and IQUV trailing. The frequency vector must
    contain at least three finite, strictly monotonic values in Hz.
    Ascending and descending nonuniform spacing are both supported. For
    narrow lines use native offsets in Hz from a common origin, such as
    line_frequency_offset_hz from render_forward. They give the same dI/dν
    and preserve channel spacing when the carrier is rounded.

    By default I is point sampled and differentiated on this grid.
    For channel means, supply derivative_template with exactly the shape
    of I, in contrast units per Hz, after the same beam and response.
    For a top-hat from a to b use (I(b) - I(a)) / (b - a) from a resolved
    model. Channel means alone do not determine these edge values.
    Keep frequency_hz as the ordered channel coordinates in either case.

    The signed scalar C in Hz/T must use the convention of the input
    Stokes spectra. With JAXPolRT's observer-facing coefficient, positive
    fitted B_los points away from the observer. Weights are nonnegative
    and broadcast over the channel and image axes. A one-dimensional
    weights vector is interpreted as one weight per channel.

    The outputs are B_los in tesla, dimensionless leakage a, weighted
    residual RMS in the same intensity units as V, and a validity mask.
    Fits with fewer than three weighted samples, singular templates or
    nonfinite inputs return NaNs and false validity. Validity describes
    numerical identifiability; optical depth and a varying velocity or
    field can still bias this single-field approximation. At an exact
    fit the residual norm uses the zero subgradient.
    """
    frequency, stokes, coefficient = (
        jnp.asarray(value) for value in (frequency_hz, stokes, coefficient_hz_per_t)
    )
    weights = jnp.asarray(1.0 if weights is None else weights)
    if any(jnp.iscomplexobj(value) for value in (frequency, stokes, coefficient, weights)):
        raise ValueError("frequency, stokes, coefficient and weights must be real")
    if frequency.ndim != 1 or frequency.shape[0] < 3:
        raise ValueError("frequency_hz must contain at least three channels")
    if stokes.ndim < 2 or stokes.shape[0] != frequency.shape[0] or stokes.shape[-1] != 4:
        raise ValueError("stokes must have frequency leading and IQUV trailing")
    if coefficient.ndim:
        raise ValueError("coefficient_hz_per_t must be a scalar")
    if weights.ndim == 1:
        if weights.shape != frequency.shape:
            raise ValueError("one-dimensional weights must have one value per frequency")
        weights = weights.reshape((frequency.size,) + (1,) * (stokes.ndim - 2))
    if weights.ndim:
        weights = jnp.broadcast_to(weights, stokes.shape[:-1])
    dtype = jnp.promote_types(jnp.result_type(frequency, stokes, coefficient, weights), jnp.float32)
    if derivative_template is not None:
        derivative_template = jnp.asarray(derivative_template)
        if derivative_template.shape != stokes.shape[:-1] or jnp.iscomplexobj(derivative_template):
            raise ValueError("derivative_template must be real and match the intensity shape")
        dtype = jnp.result_type(dtype, derivative_template)
    frequency, stokes, coefficient, weights = (
        value.astype(dtype) for value in (frequency, stokes, coefficient, weights)
    )

    offset = frequency - frequency[frequency.size // 2]
    spacing = jnp.diff(offset)
    valid_frequency = jnp.all(jnp.isfinite(offset)) & (
        jnp.all(spacing > 0) | jnp.all(spacing < 0)
    )
    offset = jnp.where(valid_frequency, offset, jnp.arange(frequency.size, dtype=dtype))
    valid_coefficient = jnp.isfinite(coefficient) & (coefficient != 0)
    coefficient = jnp.where(valid_coefficient, coefficient, 1)

    valid_data = jnp.isfinite(stokes[..., 0]) & jnp.isfinite(stokes[..., 3])
    if derivative_template is not None:
        valid_data &= jnp.isfinite(derivative_template)
    intensity = jnp.where(valid_data, stokes[..., 0], 0)
    circular = jnp.where(valid_data, stokes[..., 3], 0)
    amplitude = jnp.max(jnp.abs(intensity), axis=0)
    # The common unit factor cancels analytically (including RMS rescaling).
    # Differentiating its reciprocal can overflow for FP32 SI inputs.
    scale = lax.stop_gradient(jnp.where(amplitude > 0, amplitude, 1))
    # Normalize before forming products so SI intensities can be used in FP32.
    intensity, circular = intensity / scale, circular / scale
    if derivative_template is None:
        derivative = jnp.gradient(intensity, offset, axis=0)
    else:
        derivative = jnp.where(valid_data, derivative_template.astype(dtype), 0) / scale
    slope_scale = jnp.max(jnp.abs(derivative), axis=0)
    derivative = derivative / jnp.where(slope_scale > 0, slope_scale, 1)

    valid_weights = jnp.isfinite(weights) & (weights >= 0)
    if weights.ndim:
        weights = jnp.where(valid_weights, weights, 0)
        weight_scale = jnp.max(weights, axis=0)
        weights = weights / jnp.where(weight_scale > 0, weight_scale, 1)
        weighted_channels = jnp.sum(weights > 0, axis=0)
        weight_sum = jnp.sum(weights, axis=0)
        valid_weights = jnp.all(valid_weights, axis=0)
    else:
        # A uniform weight should stay scalar throughout the fit.
        weights = (valid_weights & (weights > 0)).astype(dtype)
        weighted_channels = weight_sum = frequency.size * weights

    intensity_power = jnp.sum(weights * intensity**2, axis=0)
    intensity_norm = jnp.where(intensity_power > 0, intensity_power, 1)
    overlap = jnp.sum(weights * intensity * derivative, axis=0) / intensity_norm
    # Orthogonalize the derivative against the leakage template without
    # subtracting nearly equal entries of the normal-matrix determinant.
    orthogonal = derivative - overlap * intensity
    slope_power = jnp.sum(weights * orthogonal**2, axis=0)
    derivative_power = jnp.sum(weights * derivative**2, axis=0)
    independent = (intensity_power > 0) & (
        slope_power > 32 * jnp.finfo(dtype).eps * derivative_power
    )
    slope = jnp.sum(weights * orthogonal * circular, axis=0) / jnp.where(independent, slope_power, 1)
    leakage = jnp.sum(weights * intensity * circular, axis=0) / intensity_norm - slope * overlap
    residual = circular - (slope * derivative + leakage * intensity)
    mean_square = jnp.sum(weights * residual**2, axis=0) / jnp.where(weight_sum > 0, weight_sum, 1)
    exact = mean_square == 0
    rms = scale * jnp.where(exact, 0, jnp.sqrt(jnp.where(exact, 1, mean_square)))
    field = slope / jnp.where(slope_scale > 0, slope_scale, 1) / coefficient
    valid = (
        valid_frequency & valid_coefficient & independent & (weighted_channels >= 3)
        & jnp.all(valid_data, axis=0) & valid_weights
        & jnp.isfinite(field) & jnp.isfinite(leakage) & jnp.isfinite(rms)
    )
    return WeakZeemanFit(*(jnp.where(valid, result, jnp.nan) for result in (field, leakage, rms)), valid)
