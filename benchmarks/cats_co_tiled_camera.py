"""Ray tiles for the M23 CO camera with the original velocity quadrature."""

from operator import index

import jax
import jax.numpy as jnp

from jaxpolrt import render_gaussian_spectrum


def tiled_integral(v, center, width, opacity, emission, lengths, bath, *, ray_batch_size=32):
    """Return integrated contrast (line, sky x, sky y) for a uniform incident sky.

    Each tile runs the full far-to-near depth scan and trapezoidal integral.
    The batch cap is static. Trim any repeated rays before averaging on the sky.
    """
    batch = index(ray_batch_size)
    if batch <= 0:
        raise ValueError("ray_batch_size must be positive")
    nx, ny, nz = center.shape
    count = nx * ny
    tiles = (count + batch - 1) // batch
    size = (count + tiles - 1) // tiles
    pad = tiles * size - count

    def pack(array):
        # Preserve any leading line axis, move the tile index to the front.
        leading = array.shape[:-3]
        rays = array.reshape(*leading, count, nz)
        if pad:
            rays = jnp.pad(rays, [(0, 0)] * len(leading) + [(0, pad), (0, 0)], mode="edge")
        return jnp.moveaxis(rays.reshape(*leading, tiles, size, nz), -3, 0)

    def integrate(inputs):
        intensity = render_gaussian_spectrum(-v, *inputs, lengths, intensity_in=bath[..., 0])
        return jnp.trapezoid(intensity - bath[..., 0], v, axis=0)

    blocks = tuple(map(pack, (center, width, opacity, emission)))
    output = jax.lax.map(jax.checkpoint(integrate), blocks)
    maps = output.swapaxes(0, 1).reshape(opacity.shape[0], -1)
    return maps[:, :count].reshape(opacity.shape[0], nx, ny)
