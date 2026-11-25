"""Differentiable spatial beam and spectral channel responses."""

from operator import index

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike


def gaussian_beam_kernel(
    pixel_size_rad: ArrayLike,
    sigma_major_rad: ArrayLike,
    sigma_minor_rad: ArrayLike,
    position_angle_rad: ArrayLike = 0.0,
    *,
    half_width: int | tuple[int, int],
) -> Array:
    """Sample a unit-sum elliptical Gaussian on an odd Cartesian stencil.

    Pixel spacings and standard deviations are positive and given in radians.
    pixel_size_rad is either a scalar or (dx, dy), and the two sigmas and
    position angle are scalars. A positive angle rotates the major axis from
    +x towards +y. The static half_width is a nonnegative integer or (hx, hy).
    The result has shape (2*hx+1, 2*hy+1). Under JIT, keep half_width static.
    """
    if isinstance(half_width, (tuple, list)):
        widths = tuple(index(width) for width in half_width)
    else:
        widths = (index(half_width),) * 2
    if len(widths) != 2 or any(width < 0 for width in widths):
        raise ValueError("half_width must be a nonnegative integer or pair of integers")
    hx, hy = widths

    spacing, major, minor, angle = (
        jnp.asarray(value)
        for value in (pixel_size_rad, sigma_major_rad, sigma_minor_rad, position_angle_rad)
    )
    if spacing.shape not in ((), (2,)):
        raise ValueError("pixel_size_rad must be a scalar or have shape (2,)")
    if major.ndim != 0 or minor.ndim != 0 or angle.ndim != 0:
        raise ValueError("the beam sigmas and position angle must be scalars")
    dtype = jnp.promote_types(jnp.result_type(spacing, major, minor, angle, 0.0), jnp.float32)
    dx, dy = jnp.broadcast_to(spacing.astype(dtype), (2,))
    major, minor, angle = major.astype(dtype), minor.astype(dtype), angle.astype(dtype)

    x = jnp.arange(-hx, hx + 1, dtype=dtype)[:, None] * dx
    y = jnp.arange(-hy, hy + 1, dtype=dtype)[None, :] * dy
    cosine, sine = jnp.cos(angle), jnp.sin(angle)
    along_major = (cosine * x + sine * y) / major
    along_minor = (cosine * y - sine * x) / minor
    kernel = jnp.exp(-0.5 * (along_major**2 + along_minor**2))
    return kernel / kernel.sum()


def convolve_stokes_beam(stokes: ArrayLike, kernel: ArrayLike) -> Array:
    """Apply one beam to each Stokes image of shape (..., nx, ny, 4).

    The 2D kernel uses axes (x, y) and its supplied gain. Linear convolution
    treats image values outside the aperture as zero and crops to the input
    shape. The output at an aperture edge therefore includes less of the beam
    support. For an even kernel axis, the centre is the lower middle index.
    """
    stokes, kernel = jnp.asarray(stokes), jnp.asarray(kernel)
    if stokes.ndim < 3 or stokes.shape[-1] != 4 or min(stokes.shape[-3:-1]) == 0:
        raise ValueError("stokes must have shape (..., nx, ny, 4) with positive nx and ny")
    if kernel.ndim != 2 or min(kernel.shape) == 0:
        raise ValueError("kernel must be a nonempty two-dimensional array")
    dtype = jnp.promote_types(jnp.result_type(stokes, kernel, 0.0), jnp.float32)
    images = jnp.moveaxis(stokes.astype(dtype), -1, -3)
    kernel = kernel.astype(dtype)
    nx, ny = images.shape[-2:]
    kx, ky = kernel.shape
    fft_shape = (nx + kx - 1, ny + ky - 1)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        fft, ifft = jnp.fft.fft2, jnp.fft.ifft2
    else:
        fft, ifft = jnp.fft.rfft2, jnp.fft.irfft2
    full = ifft(fft(images, s=fft_shape) * fft(kernel, s=fft_shape), s=fft_shape)
    x_start, y_start = (kx - 1) // 2, (ky - 1) // 2
    cropped = full[..., x_start : x_start + nx, y_start : y_start + ny]
    return jnp.moveaxis(cropped, -3, -1)


def spectral_channel_weights(
    model_edges_hz: ArrayLike, channel_edges_hz: ArrayLike
) -> Array:
    """Return output-channel averages for a piecewise-constant model spectrum.

    Both edge arrays are one-dimensional and strictly increasing in Hz.
    Each weight is the overlap of an output channel and model bin divided
    by the full output channel width. Model values outside the supplied
    range are zero, so partial coverage gives a row sum below one. Both
    arrays can be expressed as offsets in Hz from the same reference
    frequency to retain small bin widths at a large carrier frequency.
    """
    model = jnp.asarray(model_edges_hz)
    channel = jnp.asarray(channel_edges_hz)
    if model.ndim != 1 or channel.ndim != 1 or min(model.size, channel.size) < 2:
        raise ValueError("model and channel edges must be one-dimensional with at least two entries")
    dtype = jnp.promote_types(jnp.result_type(model, channel, 0.0), jnp.float32)
    model, channel = model.astype(dtype), channel.astype(dtype)
    left = jnp.maximum(channel[:-1, None], model[None, :-1])
    right = jnp.minimum(channel[1:, None], model[None, 1:])
    widths = channel[1:] - channel[:-1]
    return jnp.maximum(right - left, 0) / widths[:, None]


def apply_spectral_channels(spectra: ArrayLike, weights: ArrayLike) -> Array:
    """Rebin real or complex spectra along the leading frequency axis.

    spectra has shape (n_model, ...) and weights is (n_channels, n_model).
    The result has shape (n_channels, ...) and retains the trailing axes.
    """
    spectra, weights = jnp.asarray(spectra), jnp.asarray(weights)
    if spectra.ndim < 1 or weights.ndim != 2 or spectra.shape[0] != weights.shape[1]:
        raise ValueError("spectra must have a leading model frequency axis matching weights")
    return jnp.tensordot(weights, spectra, axes=1)
