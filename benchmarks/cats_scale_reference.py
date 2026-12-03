"""Independent finite-depth CO cameras for the CATS scale benchmark."""

from pathlib import Path

import numpy as np
from scipy.constants import c, h, k, physical_constants

from co_reference import render_co_reference
from radmc_co import run_radmc_co


def reference_cameras(
    catalog, frequencies_hz, populations_m3, temperature_k, velocity_xyz_m_s, *,
    cell_length_m, micro_sigma_m_s, background_k, radmc3d=None, catalog_path=None, workdir=None,
):
    """Render supplied populations along +x, +y and +z, in that order.

    The views use image axes (y, z), (z, x) and (x, y), respectively.
    Frequencies have shape (n_lines, n_channels) in catalog transition
    order. Microturbulence broadcasts over cells and can have a final
    3-vector axis giving directional standard deviations. The returned
    three arrays are NumPy intensity contrasts, optical depths, and
    optional RADMC-3D intensity contrasts. All have leading axes
    (view, line, channel), followed by the two image axes. The external
    camera uses the same populations and matches the total Gaussian
    width accounting for its legacy molecular-mass convention.
    """
    populations = np.asarray(populations_m3)
    shape = populations.shape[:-1]
    if len(shape) != 3 or len(set(shape)) != 1 or min(shape) == 0:
        raise ValueError("expected a nonempty cubic grid of level populations")
    frequencies = np.asarray(frequencies_hz)
    if frequencies.ndim != 2 or min(frequencies.shape) == 0 or frequencies.shape[0] > len(catalog.upper):
        raise ValueError("expected a frequency grid in catalog transition order")
    if radmc3d is not None and (catalog_path is None or workdir is None):
        raise ValueError("the RADMC-3D comparison needs catalog_path and workdir")

    velocity = np.broadcast_to(velocity_xyz_m_s, (*shape, 3))
    temperature = np.broadcast_to(temperature_k, shape)
    micro = np.asarray(micro_sigma_m_s)
    if micro.shape not in ((3,), (*shape, 3)):
        micro = np.broadcast_to(micro, shape)[..., None]
    sigma = np.sqrt((k * temperature / catalog.mass_kg)[..., None] + micro**2)
    sigma = np.broadcast_to(sigma, (*shape, 3))
    boundary = (
        (2 * h / c**2) * frequencies**3 / np.expm1(h * frequencies / (k * background_k))
        if background_k > 0 else np.zeros_like(frequencies)
    )
    if radmc3d is not None:
        mass_number = catalog.mass_kg / physical_constants["atomic mass constant"][0]
        radmc_thermal_variance = (1.3807e-23 / (mass_number * 1.6726e-27)) * temperature

    cubes, depths, external = [], [], []
    for axis in range(3):
        order = ((axis + 1) % 3, (axis + 2) % 3, axis)
        view_populations = populations.transpose(*order, 3)
        projected_velocity = velocity[..., axis].transpose(order)
        projected_sigma = sigma[..., axis].transpose(order)
        view_cubes, view_depths = [], []
        for line, channels in enumerate(frequencies):
            upper, lower = catalog.upper[line], catalog.lower[line]
            contrast, depth = render_co_reference(
                channels, catalog.frequency_hz[line], catalog.einstein_a_s[line],
                catalog.weights[upper] / catalog.weights[lower],
                view_populations[..., lower], view_populations[..., upper],
                projected_velocity, projected_sigma, cell_length_m, background_k,
            )
            view_cubes.append(contrast)
            view_depths.append(depth)
        cubes.append(view_cubes)
        depths.append(view_depths)
        if radmc3d is not None:
            matched_micro = np.sqrt(projected_sigma**2 - radmc_thermal_variance.transpose(order))
            radmc = run_radmc_co(
                radmc3d, catalog_path, view_populations, temperature.transpose(order), projected_velocity,
                cell_length_m=cell_length_m, frequencies_hz=frequencies.ravel(),
                micro_sigma_m_s=matched_micro, background_k=background_k,
                workdir=Path(workdir) / ("x", "y", "z")[axis],
            )
            external.append(radmc.reshape(*frequencies.shape, *shape[:2]) - boundary[..., None, None])
    return np.asarray(cubes), np.asarray(depths), np.asarray(external) if external else None
