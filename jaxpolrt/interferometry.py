"""Direct interferometric sampling of polarized images."""

import operator

from jax import Array, checkpoint, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._constants import _LIGHT_SPEED


def baselines_in_wavelengths(baselines_m: ArrayLike, frequency_hz: ArrayLike) -> Array:
    """Convert metre baselines to wavelengths in each frequency channel.

    baselines_m has shape (n_baselines, 3) in (u, v, w) order, and
    frequency_hz has shape (n_channels,). The result has shape
    (n_channels, n_baselines, 3).
    """
    baselines, frequency = jnp.asarray(baselines_m), jnp.asarray(frequency_hz)
    if baselines.ndim != 2 or baselines.shape[-1] != 3 or frequency.ndim != 1:
        raise ValueError("expected baselines_m (n_baselines, 3) and frequency_hz (n_channels,)")
    dtype = jnp.promote_types(jnp.result_type(baselines, frequency, 0.0), jnp.float32)
    inverse_wavelength = frequency.astype(dtype) / _LIGHT_SPEED
    return inverse_wavelength[:, None, None] * baselines.astype(dtype)[None, :, :]


def sample_stokes_visibilities(
    stokes: ArrayLike,
    l: ArrayLike,
    m: ArrayLike,
    uvw_wavelengths: ArrayLike,
    solid_angle_sr: ArrayLike,
    *,
    primary_beam: ArrayLike | None = None,
    baseline_chunk_size: int = 64,
) -> Array:
    """Evaluate the scalar co-polar visibility equation for I, Q, U, and V.

    The real sky has shape (n_channels, nx, ny, 4). One-dimensional l and
    m denote the x and y axes, respectively. Scalars and two-dimensional
    coordinate maps may also broadcast to (nx, ny). The direction cosines
    lie on the hemisphere with n = sqrt(1 - l**2 - m**2); geometry
    derivatives are defined within l**2 + m**2 < 1.

    Baselines are in wavelengths with shape (n_channels, n_baselines, 3)
    or (n_baselines, 3) shared across channels. The scalar power beam
    broadcasts to (n_channels, nx, ny) and defaults to unity. Supply the
    actual pixel solid angles in steradians, as a scalar or (nx, ny) map.
    The phase convention is exp(-2*pi*i*(u*l + v*m + w*(n-1))).
    The output has shape (n_channels, n_baselines, 4), in W m^-2 Hz^-1 for
    input Stokes specific intensities in W m^-2 Hz^-1 sr^-1.

    baseline_chunk_size is a positive static integer. The implementation
    evaluates one channel and one baseline block at a time.
    """
    stokes, l, m, uvw, areas = (
        jnp.asarray(value) for value in (stokes, l, m, uvw_wavelengths, solid_angle_sr)
    )
    beam = jnp.asarray(1.0 if primary_beam is None else primary_beam)
    if stokes.ndim != 4 or stokes.shape[-1] != 4:
        raise ValueError("stokes must have shape (n_channels, nx, ny, 4)")
    channels, nx, ny, _ = stokes.shape
    if uvw.ndim not in (2, 3) or uvw.shape[-1] != 3:
        raise ValueError("uvw_wavelengths must end in (n_baselines, 3)")
    if uvw.ndim == 3 and uvw.shape[0] != channels:
        raise ValueError("uvw_wavelengths must have the same channel count as stokes")
    chunk_size = operator.index(baseline_chunk_size)
    if chunk_size <= 0:
        raise ValueError("baseline_chunk_size must be positive")

    dtype = jnp.promote_types(jnp.result_type(stokes, l, m, uvw, areas, beam, 0.0), jnp.float32)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("Stokes, geometry, solid angles and primary beam must be real")
    l_grid = jnp.broadcast_to(l[:, None] if l.ndim == 1 else l, (nx, ny)).astype(dtype)
    m_grid = jnp.broadcast_to(m[None, :] if m.ndim == 1 else m, (nx, ny)).astype(dtype)
    radius_squared = l_grid**2 + m_grid**2
    n_minus_one = -radius_squared / (1 + jnp.sqrt(1 - radius_squared))
    coordinates = jnp.stack((l_grid, m_grid, n_minus_one), axis=-1).reshape(nx * ny, 3)

    areas = jnp.broadcast_to(areas.astype(dtype), (nx, ny))
    beam = jnp.broadcast_to(beam.astype(dtype), (channels, nx, ny))
    image = (stokes.astype(dtype) * (beam * areas)[..., None]).reshape(channels, nx * ny, 4)
    baselines = uvw.shape[-2]
    if channels == 0 or baselines == 0:
        return jnp.zeros((channels, baselines, 4), dtype=jnp.result_type(dtype, 1j))
    chunk_size = min(chunk_size, baselines)
    block_count = (baselines + chunk_size - 1) // chunk_size
    padding = block_count * chunk_size - baselines
    uvw = jnp.broadcast_to(uvw.astype(dtype), (channels, baselines, 3))
    blocks = jnp.pad(uvw, ((0, 0), (0, padding), (0, 0)))
    blocks = blocks.reshape(channels, block_count, chunk_size, 3)

    def evaluate_channel(channel):
        brightness, channel_blocks = channel

        def evaluate_block(baseline_block):
            cycles = jnp.matmul(baseline_block, coordinates.T, precision=lax.Precision.HIGHEST)
            fringe = jnp.exp((-2j * jnp.pi) * cycles)
            return jnp.matmul(fringe, brightness, precision=lax.Precision.HIGHEST)

        # Recompute the fringe in the adjoint instead of retaining all
        # baseline-by-pixel phases from the forward pass.
        values = lax.map(checkpoint(evaluate_block), channel_blocks)
        return values.reshape(block_count * chunk_size, 4)[:baselines]

    return lax.map(evaluate_channel, (image, blocks))
