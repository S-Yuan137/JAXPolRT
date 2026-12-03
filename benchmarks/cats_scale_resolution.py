"""Conservative CATS block averaging and full-observable resolution metrics."""

from operator import index

import numpy as np


def coarsen_cloud(density, temperature, velocity_xyz, field_xyz, factor):
    """Return density, temperature, velocity, field and unresolved velocity variance.

    Blocks have equal fine-cell volumes. Density and magnetic field are
    volume averages, while temperature and velocity are mass weighted.
    The velocity variance is mass weighted and computed per component. Its
    sum with squared coarse velocity preserves each component's mass-weighted
    second moment. The variance is in m^2/s^2 for velocities in m/s.
    """
    density, temperature, velocity, field = map(np.asarray, (density, temperature, velocity_xyz, field_xyz))
    factor = index(factor)
    if density.ndim != 3 or temperature.shape != density.shape:
        raise ValueError("density and temperature must be matching three-dimensional arrays")
    if velocity.shape != (*density.shape, 3) or field.shape != velocity.shape:
        raise ValueError("velocity_xyz and field_xyz must share the cloud shape and have three components")
    if factor < 1 or any(size == 0 or size % factor for size in density.shape):
        raise ValueError("factor must be positive and divide all three nonempty spatial axes")
    if factor == 1:
        return density, temperature, velocity, field, np.zeros_like(velocity)

    nx, ny, nz = (size // factor for size in density.shape)
    block_shape = (nx, factor, ny, factor, nz, factor)
    averaging_axes = (1, 3, 5)
    density_blocks = density.astype(np.float64, copy=False).reshape(block_shape)
    velocity_blocks = velocity.astype(np.float64, copy=False).reshape(*block_shape, 3)
    mass = density_blocks.sum(axis=averaging_axes)
    if np.any(mass <= 0):
        raise ValueError("all coarse blocks must have positive mass")
    total_velocity = (density_blocks[..., None] * velocity_blocks).sum(axis=averaging_axes)
    coarse_velocity = total_velocity / mass[..., None]
    velocity_residual = velocity_blocks - coarse_velocity[:, None, :, None, :, None, :]
    variance = (density_blocks[..., None] * velocity_residual**2).sum(axis=averaging_axes) / mass[..., None]
    coarse_temperature = (
        (density_blocks * temperature.reshape(block_shape)).sum(axis=averaging_axes) / mass
    )
    coarse_field = field.reshape(*block_shape, 3).mean(axis=averaging_axes, dtype=np.float64)
    return mass / factor**3, coarse_temperature, coarse_velocity, coarse_field, variance


def _match_pixels(candidate, fine, spatial_axes):
    """Area-average the finest projected pixels onto a candidate image grid."""
    candidate = np.asarray(candidate, dtype=np.float64)
    fine = np.moveaxis(np.asarray(fine, dtype=np.float64), spatial_axes, (-2, -1))
    shape = np.moveaxis(candidate, spatial_axes, (-2, -1)).shape
    nx, ny = shape[-2:]
    fine_nx, fine_ny = fine.shape[-2:]
    if shape[:-2] != fine.shape[:-2] or min(nx, ny) < 1 or fine_nx % nx or fine_ny % ny:
        raise ValueError("the fine image must tile the comparison pixels and match all nonspatial axes")
    blocked = fine.reshape(*shape[:-2], nx, fine_nx // nx, ny, fine_ny // ny)
    return candidate, np.moveaxis(blocked.mean(axis=(-3, -1)), (-2, -1), spatial_axes)


def _l2(values, axes):
    return np.sqrt(np.sum(values**2, axis=axes))


def _relative_l2(candidate, reference, axes):
    return _l2(candidate - reference, axes) / np.maximum(_l2(reference, axes), np.finfo(float).tiny)


def resolution_metrics(co, dust, oh, co_fine, dust_fine, oh_fine):
    """Compare coarse outputs with area-averaged images from the finest grid.

    The leading axis is the view. CO uses (view, line, channel, x, y).
    Dust uses (view, band, x, y, IQUV). OH uses (view, channel, x, y, IQUV).
    Channel grids must match. The common velocity bin width cancels in the
    CO integrated-map norm. Q, U and V are averaged as signed brightnesses.
    """
    co, co_fine = _match_pixels(co, co_fine, (-2, -1))
    dust, dust_fine = _match_pixels(dust, dust_fine, (-3, -2))
    oh, oh_fine = _match_pixels(oh, oh_fine, (-3, -2))
    co_spectra = _relative_l2(co, co_fine, (2, 3, 4))
    co_integrated = _relative_l2(co.sum(axis=2), co_fine.sum(axis=2), (2, 3))
    dust_iqu = _relative_l2(dust[..., :3], dust_fine[..., :3], (2, 3))
    dust_qu_over_i = _l2(dust[..., 1:3] - dust_fine[..., 1:3], (2, 3)) / np.maximum(
        _l2(dust_fine[..., 0], (2, 3))[..., None], np.finfo(float).tiny,
    )
    oh_iv = _relative_l2(oh[..., [0, 3]], oh_fine[..., [0, 3]], (1, 2, 3))
    return {
        "co": {
            "spectral_relative_l2": co_spectra.tolist(),
            "integrated_map_relative_l2": co_integrated.tolist(),
        },
        "dust": {
            "iqu_relative_l2": dust_iqu.tolist(),
            "qu_l2_over_reference_i": dust_qu_over_i.tolist(),
        },
        "oh": {"iv_relative_l2": oh_iv.tolist()},
    }
