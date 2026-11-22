"""Independent NumPy and SciPy references for CATS imaging and visibilities."""

import numpy as np
from scipy.signal import convolve2d

from cats import LIGHT_SPEED
from zeeman_depth import _integrate_scipy_ray, _numpy_opacity, _planck


def reference_line_cube(frequencies_hz, center_hz, strength, field, temperature_k, incident):
    """Integrate the finite-depth line and subtract the incident Stokes background.

    The center frequencies describe an (nx, ny, nz) cube. This uses the
    CATS benchmark's fixed cell length, line width and Zeeman coefficient.
    DOP853 integrates channels and rays independently within each x slice.
    The result is (nchan, nx, ny, 4) in SI specific intensity.
    """
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    center = np.asarray(center_hz, dtype=np.float64)
    strength = np.asarray(strength, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64)
    temperature = np.broadcast_to(temperature_k, center.shape)
    opacity = _numpy_opacity(frequencies, center, strength, field)
    blackbody = _planck(frequencies[:, None, None, None], temperature)

    nx, ny, nz = center.shape
    shape = (frequencies.size, nx, ny, 4)
    incident = np.asarray(incident, dtype=np.float64)
    if incident.shape == (frequencies.size, 4):
        incident = incident[:, None, None, :]
    background = np.broadcast_to(incident, shape)
    output = np.empty(shape)
    for x in range(nx):
        slab = _integrate_scipy_ray(
            opacity[:, x].reshape(-1, nz, 4), blackbody[:, x].reshape(-1, nz),
            background[:, x].reshape(-1, 4),
        )
        output[:, x] = slab.reshape(frequencies.size, ny, 4)
    return output - background


def _receiver_weights(model_edges_hz, receiver_edges_hz):
    model_edges = np.asarray(model_edges_hz, dtype=np.float64)
    receiver_edges = np.asarray(receiver_edges_hz, dtype=np.float64)
    weights = np.empty((receiver_edges.size - 1, model_edges.size - 1))
    for channel, (lower, upper) in enumerate(zip(receiver_edges[:-1], receiver_edges[1:])):
        intersection_low = np.maximum(model_edges[:-1], lower)
        intersection_high = np.minimum(model_edges[1:], upper)
        weights[channel] = np.clip(intersection_high - intersection_low, 0, None) / (upper - lower)
    return weights


def _convolved_images(
    cube, pixel_size_rad, sigma_major_rad, sigma_minor_rad, angle_rad, half_width,
):
    dx, dy = np.broadcast_to(pixel_size_rad, (2,))
    hx, hy = np.broadcast_to(half_width, (2,))
    offsets = np.stack(
        np.meshgrid(np.arange(-hx, hx + 1) * dx, np.arange(-hy, hy + 1) * dy, indexing="ij"),
        axis=-1,
    )
    cos_angle, sin_angle = np.cos(angle_rad), np.sin(angle_rad)
    basis = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]])
    covariance = basis @ np.diag([sigma_major_rad**2, sigma_minor_rad**2]) @ basis.T
    squared_radius = np.einsum("...i,ij,...j->...", offsets, np.linalg.inv(covariance), offsets)
    kernel = np.exp(-0.5 * squared_radius)
    kernel /= kernel.sum()

    result = np.empty_like(cube)
    for channel, image in enumerate(cube):
        for component in range(image.shape[-1]):
            result[channel, ..., component] = convolve2d(image[..., component], kernel, mode="same")
    return result


def reference_observation(
    native_cube,
    model_edges_hz,
    receiver_edges_hz,
    pixel_size_rad,
    sigma_major_rad,
    sigma_minor_rad,
    angle_rad,
    half_width,
    baselines_m,
    frequencies_hz,
    l,
    m,
    solid_angle_sr,
    primary_beam,
):
    """Return beam-smoothed receiver images and direct complex visibilities.

    The Gaussian is unit-sum and sampled on an odd stencil, with angle
    measured from +x toward +y. Spatial convolution uses zero extension.
    Receiver bins average by their full widths. The visibility branch
    applies the native-channel primary beam and actual pixel solid angle
    before the DFT, with baselines in metres and frequencies in Hz. A
    one-dimensional l is the x axis and a one-dimensional m is the y axis.
    Visibilities are in W m^-2 Hz^-1 and retain the input Stokes order.
    """
    cube = np.asarray(native_cube, dtype=np.float64)
    weights = _receiver_weights(model_edges_hz, receiver_edges_hz)
    images = _convolved_images(
        cube, pixel_size_rad, sigma_major_rad, sigma_minor_rad, angle_rad, half_width
    )
    receiver_images = np.tensordot(weights, images, axes=(1, 0))

    shape_xy = cube.shape[1:3]
    l, m = (np.asarray(value, dtype=np.float64) for value in (l, m))
    l_grid = np.broadcast_to(l[:, None] if l.ndim == 1 else l, shape_xy)
    m_grid = np.broadcast_to(m[None, :] if m.ndim == 1 else m, shape_xy)
    radius_squared = l_grid**2 + m_grid**2
    # This equivalent form retains n-1 for small angular offsets.
    n_minus_one = -radius_squared / (1 + np.sqrt(1 - radius_squared))
    directions = np.column_stack((l_grid.ravel(), m_grid.ravel(), n_minus_one.ravel()))
    delay_m = np.asarray(baselines_m, dtype=np.float64) @ directions.T
    flux = cube * (np.asarray(primary_beam) * np.asarray(solid_angle_sr))[..., None]
    flux = flux.reshape(cube.shape[0], -1, cube.shape[-1])
    native_visibility = np.stack([
        np.exp((-2j * np.pi / LIGHT_SPEED) * frequency * delay_m) @ channel_flux
        for frequency, channel_flux in zip(frequencies_hz, flux, strict=True)
    ])
    return receiver_images, np.tensordot(weights, native_visibility, axes=(1, 0))
