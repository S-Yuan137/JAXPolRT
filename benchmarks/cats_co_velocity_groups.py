"""Ordered constant-source, positive Gaussian mixtures for the M23 camera."""

from operator import index

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt.molecular import _map_channels


def render_velocity_groups(velocity, centers, width, area, source, background, scale=1.,
                           *, channel_batch_size=16):
    """Return spectral contrast with axes (channel, ..., ray).

    Centers, widths and integrated optical-depth weights broadcast to
    (..., group, node). Source broadcasts to (..., group) and is constant
    per group and over the line. Groups run from the back toward the observer.
    Use relative velocities in m/s, positive widths, nonnegative weights and
    a nonnegative scalar abundance multiplier. The incident intensity is
    scalar or channel-first. Geometry and mixture selection stay fixed in AD.
    """
    velocity = jnp.asarray(velocity)
    if velocity.ndim != 1 or not velocity.size:
        raise ValueError("velocity must be a nonempty channel vector")
    batch = index(channel_batch_size)
    if batch < 1:
        raise ValueError("channel_batch_size must be positive")
    values = tuple(map(jnp.asarray, (centers, width, area, source, background, scale)))
    if any(jnp.issubdtype(x.dtype, jnp.complexfloating) for x in (velocity, *values)):
        raise ValueError("velocity groups require real inputs")
    dtype = jnp.promote_types(jnp.result_type(velocity, *values), jnp.float32)
    velocity = velocity.astype(dtype)
    centers, width, area, source, background, scale = (x.astype(dtype) for x in values)
    centers, width, area = jnp.broadcast_arrays(centers, width, area)
    if centers.ndim < 2 or not centers.shape[-2] or not centers.shape[-1] or scale.ndim:
        raise ValueError("nonempty group and node axes and scalar scale required")
    source = jnp.broadcast_to(source, centers.shape[:-1])
    if background.ndim == 0:
        background = jnp.broadcast_to(background, velocity.shape)
    if background.shape[0] != velocity.size:
        raise ValueError("expected scalar or channel-first background")
    valid = jnp.isfinite(scale) & (scale >= 0)
    valid &= jnp.all(jnp.isfinite(centers) & jnp.isfinite(area) & (area >= 0)
                     & jnp.isfinite(width) & (width > 0), axis=(-2, -1))
    valid &= jnp.all(jnp.isfinite(source), axis=-1)
    safe_width = jnp.where(width > 0, width, 1)
    normal = safe_width * jnp.sqrt(jnp.asarray(2 * jnp.pi, dtype=dtype))

    def channel(inputs):
        v, incident = inputs
        normalized = (v - centers) / safe_width
        tau = scale * (area * (jnp.exp(-0.5 * normalized**2) / normal)).sum(axis=-1)

        def through(contrast, segment):
            t, emission = segment
            return contrast * jnp.exp(-t) + emission * -jnp.expm1(-t), None

        delta = source - jnp.asarray(incident)[..., None]
        if centers.shape[-2] == 1:
            result = delta[..., 0] * -jnp.expm1(-tau[..., 0])
        else:
            result, _ = jax.lax.scan(through, jnp.zeros_like(tau[..., 0]),
                                     (jnp.moveaxis(tau, -1, 0), jnp.moveaxis(delta, -1, 0)))
        return jnp.where(valid & jnp.isfinite(v) & jnp.isfinite(incident), result, jnp.nan)

    return _map_channels(channel, (velocity, background), batch)


def attenuation_bounds(depth, trial, interval):
    """Maximum errors of exp(-s*t) and its s derivative on a positive interval.

    These are analytic maxima in exact arithmetic. Evaluate in FP64 within
    the range of the benchmark. The depth arguments already include all
    downstream optical depth to the observer.
    """
    lo, hi = interval
    if not 0 < lo <= hi < np.inf:
        raise ValueError("expected a finite positive abundance interval")
    if any(np.any(~np.isfinite(x) | (x < 0)) for x in (depth, trial)):
        raise ValueError("depth must be finite and nonnegative")
    thin, thick = np.minimum(depth, trial), np.maximum(depth, trial)
    difference = thick - thin
    nontrivial = (thin > 0) & (difference > 0)
    a = np.where(nontrivial, thin, 1.)
    b = np.where(nontrivial, difference, 1.)
    # For widely separated depths avoid an overflowing ratio. For nearly
    # equal depths log1p retains the small difference between the roots.
    close = b <= a
    logarithm = np.where(close, np.log1p(np.where(close, b, 0) / a),
                         np.log(np.where(nontrivial, thick, 1.)) - np.log(a))
    root = logarithm / b
    value_bound = 0.
    tangent_bound = 0.
    for s in (lo, hi, np.clip(root, lo, hi)):
        value_bound = np.maximum(value_bound, np.exp(-s * thin) * -np.expm1(-s * difference))
    for s in (lo, hi, np.clip(2 * root, lo, hi)):
        first = difference * np.exp(-s * thick)
        second = thin * np.exp(-s * thin) * -np.expm1(-s * difference)
        tangent_bound = np.maximum(tangent_bound, np.abs(first - second))
    return value_bound, tangent_bound


def spectrum_bounds(depth, trial, source, background, interval):
    """Bounds for the same ordered source groups with different optical depths.

    The last two depth axes are (group, channel). Source has the group axis.
    Telescope the transfer into source jumps multiplying transmissions from
    the corresponding group boundary to the observer.
    """
    full = np.flip(np.cumsum(np.flip(depth, axis=-2), axis=-2), axis=-2)
    reduced = np.flip(np.cumsum(np.flip(trial, axis=-2), axis=-2), axis=-2)
    value, tangent = attenuation_bounds(full, reduced, interval)
    jumps = np.concatenate([
        np.broadcast_to(np.abs(background[..., None, :] - source[..., :1, None]), value[..., :1, :].shape),
        np.broadcast_to(np.abs(np.diff(source, axis=-1))[..., None], value[..., 1:, :].shape),
    ], axis=-2)
    return (value * jumps).sum(axis=-2), (tangent * jumps).sum(axis=-2)
