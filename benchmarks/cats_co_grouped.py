"""Ordered depth groups for scalar Gaussian camera transport."""

from operator import index

from jax import Array, checkpoint, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from jaxpolrt.molecular import _map_channels
from jaxpolrt.stokes import _mean_transmission


def render_grouped_gaussian_spectrum(
    frequencies_hz: ArrayLike,
    center_hz: ArrayLike,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    integrated_emissivity: ArrayLike,
    ds: ArrayLike,
    *,
    intensity_in: ArrayLike = 0.0,
    channel_batch_size: int = 16,
    depth_group: int = 8,
) -> Array:
    """Compose exact scalar cell updates in contiguous far-to-near groups.

    Use frequencies and Gaussian centers in Hz relative to the same rest
    frequency. Cell inputs broadcast over ray axes and the final depth axis.
    Extinction is in Hz/m, emissivity in W m^-3 sr^-1, and lengths in metres.
    Incident intensity is scalar or has a leading channel axis followed by
    broadcastable ray axes. The result begins with the channel axis.

    Inputs must be finite and real, with positive widths and nonnegative
    path lengths. Invalid numerical values propagate NaNs through their
    rays. Extinction may be signed within the representable range of the
    optical depths and transmissions. Keep both positive batch caps static
    under JIT.
    """
    channels, incident, *cells = map(jnp.asarray, (
        frequencies_hz, intensity_in, center_hz, sigma_hz, integrated_extinction,
        integrated_emissivity, ds,
    ))
    if channels.ndim != 1 or channels.size == 0:
        raise ValueError("frequencies_hz must be a nonempty vector")
    if incident.ndim == 0:
        incident = jnp.broadcast_to(incident, channels.shape)
    elif incident.shape[0] != channels.size:
        raise ValueError("intensity_in must be scalar or have a leading frequency axis")
    channel_batch = index(channel_batch_size)
    group = index(depth_group)
    if channel_batch < 1 or group < 1:
        raise ValueError("channel_batch_size and depth_group must be positive")
    inputs = (channels, incident, *cells)
    if any(jnp.issubdtype(value.dtype, jnp.complexfloating) for value in inputs):
        raise ValueError("Gaussian transport requires real inputs")
    dtype = jnp.promote_types(jnp.result_type(*inputs, 0.0), jnp.float32)

    def finite(value):
        value = value.astype(dtype)
        return jnp.where(jnp.isfinite(value), value, jnp.nan)

    channels, incident, center, sigma, opacity, emission, lengths = map(finite, inputs)
    sigma = jnp.where(sigma > 0, sigma, jnp.nan)
    lengths = jnp.where(lengths >= 0, lengths, jnp.nan)
    cells = (center, sigma, opacity, emission, lengths)
    sample_shape = jnp.broadcast_shapes(*(value.shape for value in cells))
    depth = sample_shape[-1] if sample_shape else 1
    ray_shape = jnp.broadcast_shapes(sample_shape[:-1], incident.shape[1:])
    group = min(group, max(1, depth))
    groups = (depth + group - 1) // group
    pad = groups * group - depth

    def pack(value, fill):
        value = jnp.atleast_1d(value)
        # Preserve shared inputs, such as path lengths shared by every ray.
        leading = value.shape[:-1]
        value = jnp.broadcast_to(value, (*leading, depth))
        if pad:
            value = jnp.pad(value, ((0, 0),) * len(leading) + ((0, pad),),
                            constant_values=fill)
        return jnp.moveaxis(value.reshape(*leading, groups, group), -2, 0)

    blocks = tuple(pack(value, fill) for value, fill in zip(cells, (0, 1, 0, 0, 0), strict=True))

    def render_channel(inputs):
        frequency, boundary = inputs

        def step(incoming, block):
            center, sigma, opacity, emission, lengths = block
            profile_ds = jnp.exp(-0.5 * ((frequency - center) / sigma)**2) * (
                lengths / (jnp.sqrt(2 * jnp.pi) * sigma)
            )
            tau = opacity * profile_ds
            suffix = lax.cumsum(tau, axis=tau.ndim - 1, reverse=True)
            downstream = jnp.concatenate((suffix[..., 1:], jnp.zeros_like(suffix[..., :1])), axis=-1)
            # A cell emits through itself, then through every cell closer to the observer.
            source = (emission * profile_ds) * _mean_transmission(tau)
            outgoing = incoming * jnp.exp(-suffix[..., 0]) + jnp.sum(
                source * jnp.exp(-downstream), axis=-1
            )
            return outgoing, None

        outgoing, _ = lax.scan(checkpoint(step), jnp.broadcast_to(boundary, ray_shape), blocks)
        return outgoing

    return _map_channels(render_channel, (channels, incident), channel_batch)
