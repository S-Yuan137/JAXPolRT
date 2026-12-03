"""Independent finite-depth LTE reference for the two OH main lines."""

import numpy as np
from scipy.constants import c, h, k, physical_constants


def reference_oh_cube(
    frequencies_hz,
    rest_frequency_hz,
    einstein_a,
    lower_index,
    upper_index,
    energies_k,
    weights,
    species_mass_kg,
    lande,
    density_m3,
    temperature_k,
    velocity_toward_m_s,
    field_t,
    micro_sigma_m_s,
    cell_length_m,
    background_temperature_k,
):
    """Return continuum-subtracted IQUV, scalar optical depth and thin I.

    Density is the OH number density, level indices are zero based, and the
    spatial inputs broadcast to (nx, ny, nz). The last spatial axis orders
    layers from the incident face to the observer. A positive velocity points
    toward the observer. The OH main lines have equal upper and lower Landé
    factors, so their magnetic subcomponents collect into three profiles. A
    positive longitudinal field places positive Stokes V on the blue side.
    The reference uses Gaussian profiles with zero magnetic dispersion.
    """
    frequency = np.asarray(frequencies_hz, dtype=float)[:, None, None]
    bx, by, bz = np.moveaxis(np.asarray(field_t, dtype=float), -1, 0)
    density, temperature, velocity, bx, by, bz, micro, length = np.broadcast_arrays(
        density_m3, temperature_k, velocity_toward_m_s, bx, by, bz, micro_sigma_m_s, cell_length_m,
    )
    energies, weights = np.asarray(energies_k), np.asarray(weights)
    populations = weights * np.exp(-energies / temperature[..., None])
    lower_fraction = populations[..., lower_index] / populations.sum(axis=-1)
    photon_temperature = h * rest_frequency_hz / k
    strength = (
        c**2 * einstein_a / (8 * np.pi * rest_frequency_hz**2)
        * density * lower_fraction * (weights[upper_index] / weights[lower_index])
        * -np.expm1(-photon_temperature / temperature)
    )
    sigma = rest_frequency_hz / c * np.sqrt(k * temperature / species_mass_kg + micro**2)
    center = rest_frequency_hz * (1 + velocity / c)
    field_strength = np.sqrt(bx**2 + by**2 + bz**2)
    transverse = np.hypot(bx, by)
    cosine = np.divide(bz, field_strength, out=np.zeros_like(bz), where=field_strength > 0)
    sine_squared = np.divide(
        transverse**2, field_strength**2, out=np.zeros_like(transverse), where=field_strength > 0,
    )
    azimuth = np.arctan2(by, bx)
    split = physical_constants["Bohr magneton"][0] * lande * field_strength / h

    def planck(t):
        return 2 * h * frequency**3 / (c**2 * np.expm1(h * frequency / (k * t)))

    incident = planck(background_temperature_k) if background_temperature_k > 0 else np.zeros_like(frequency)
    output = np.zeros((frequency.size, *density.shape[:-1], 4))
    optical_depth = np.zeros(output.shape[:-1])
    thin_intensity = np.zeros_like(optical_depth)
    for z in range(density.shape[-1]):
        width = sigma[..., z]
        offset = (frequency - center[..., z]) / width
        shift = split[..., z] / width
        normalization = strength[..., z] * length[..., z] / (np.sqrt(2 * np.pi) * width)
        pi = normalization * np.exp(-0.5 * offset**2)
        blue = normalization * np.exp(-0.5 * (offset - shift)**2)
        red = normalization * np.exp(-0.5 * (offset + shift)**2)
        angular_linear = 0.5 * sine_squared[..., z]
        tau_i = pi * angular_linear + (blue + red) * (0.5 - 0.5 * angular_linear)
        tau_q = (pi - 0.5 * (blue + red)) * angular_linear * np.cos(2 * azimuth[..., z])
        tau_u = (pi - 0.5 * (blue + red)) * angular_linear * np.sin(2 * azimuth[..., z])
        tau_v = 0.5 * (blue - red) * cosine[..., z]
        tau = tau_i[..., None, None] * np.eye(4)
        tau[..., 0, 1] = tau[..., 1, 0] = tau_q
        tau[..., 0, 2] = tau[..., 2, 0] = tau_u
        tau[..., 0, 3] = tau[..., 3, 0] = tau_v
        optical_depth += tau_i

        # Evolve the contrast with the equilibrium source in each cell.
        # Acting with exp(-tau) - 1 retains the contribution of thin cells.
        eigenvalues, vectors = np.linalg.eigh(tau)
        line_excess = planck(temperature[..., z]) - incident
        contrast = output.copy()
        contrast[..., 0] -= line_excess
        eigenmodes = np.einsum("...ji,...j->...i", vectors, contrast)
        output += np.einsum("...ij,...j->...i", vectors, np.expm1(-eigenvalues) * eigenmodes)
        thin_intensity += tau_i * line_excess

    return output, optical_depth, thin_intensity
