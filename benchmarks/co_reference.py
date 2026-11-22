"""Independent SciPy excitation and NumPy finite-depth molecular line transfer."""

import numpy as np
from scipy.constants import c, h, k
from scipy.optimize import root


def _escape_probability(tau):
    # Treat an inverted line as optically thin for this local excitation
    # closure, matching the absence of maser amplification in RADMC-3D LVG.
    tau = np.maximum(tau, 0.0)
    return np.divide(
        -np.expm1(-tau), tau, out=np.ones_like(tau), where=tau != 0.0,
    )


def solve_escape_reference(
    energies_k,
    weights,
    upper,
    lower,
    frequency_hz,
    einstein_a,
    collision_down_s,
    molecule_density_m3,
    escape_length_m,
    sigma_velocity_m_s,
    temperature_k,
    background_temperature_k,
    *,
    velocity_gradient_s=None,
):
    """Solve local multilevel statistical equilibrium as a nonlinear root.

    The closure is beta = (1 - exp(-tau))/tau for line-center Gaussian
    optical depth through escape_length_m. Collisional rates include the
    collider number density and occupy [upper, lower] in the last two
    dimensions. The upward collision rates follow detailed balance at
    the kinetic temperature. The background is an isotropic blackbody.
    Physical quantities broadcast to the cell grid. Return fractions
    with the molecular level as the final axis. An optional positive
    velocity gradient caps the depth at the standard Sobolev value.
    """
    energies_k, weights, upper, lower, frequency_hz, einstein_a = map(
        np.asarray, (energies_k, weights, upper, lower, frequency_hz, einstein_a)
    )
    rate_down = np.asarray(collision_down_s, dtype=float)
    cells = np.broadcast_shapes(
        np.shape(molecule_density_m3), np.shape(escape_length_m),
        np.shape(sigma_velocity_m_s), np.shape(temperature_k),
        np.shape(background_temperature_k), np.shape(velocity_gradient_s), rate_down.shape[:-2],
    )
    density, length, sigma, temperature, background = [
        np.broadcast_to(value, cells).ravel()
        for value in (
            molecule_density_m3, escape_length_m, sigma_velocity_m_s,
            temperature_k, background_temperature_k,
        )
    ]
    levels = len(weights)
    rate_down = np.broadcast_to(rate_down, cells + (levels, levels)).reshape(-1, levels, levels)
    if velocity_gradient_s is not None:
        gradient = np.broadcast_to(velocity_gradient_s, cells).ravel()
        sobolev_length = np.divide(
            np.sqrt(2 * np.pi) * sigma, gradient,
            out=np.full_like(sigma, np.inf, dtype=float), where=gradient > 0,
        )
        length = np.minimum(length, sobolev_length)
    weight_ratio = weights[upper] / weights[lower]
    ratio_matrix = weights[:, None] / weights[None, :]
    energy_difference = energies_k[:, None] - energies_k[None, :]
    # The matrix is transposed below to construct upward rates.
    positive_gaps = np.maximum(energy_difference, 0.0)
    photon_energy_k = (h / k) * frequency_hz
    line_factor = einstein_a * (c / frequency_hz)**3 / (8 * np.pi * np.sqrt(2 * np.pi))
    results = np.empty((density.size, levels))

    for cell, down in enumerate(rate_down):
        collision = down + (down * ratio_matrix * np.exp(-positive_gaps / temperature[cell])).T
        photons = (
            1 / np.expm1(photon_energy_k / background[cell])
            if background[cell] > 0 else np.zeros_like(photon_energy_k)
        )
        stimulated_up = weight_ratio * einstein_a * photons
        total_down = einstein_a * (1 + photons)
        opacity_factor = line_factor * (density[cell] * length[cell] / sigma[cell])
        rate_scale = max(np.amax(total_down), np.amax(collision))

        # Find an initial physical state by solving with no radiative trapping.
        thin_rates = collision.copy()
        np.add.at(thin_rates, (upper, lower), total_down)
        np.add.at(thin_rates, (lower, upper), stimulated_up)
        generator = thin_rates.T - np.diag(thin_rates.sum(axis=1))
        generator[0] = 1.0
        rhs = np.zeros(levels)
        rhs[0] = 1.0
        initial = np.linalg.solve(generator, rhs)

        def residual(fractions):
            tau = opacity_factor * (
                weight_ratio * fractions[lower] - fractions[upper]
            )
            line_flux = _escape_probability(tau) * (
                total_down * fractions[upper] - stimulated_up * fractions[lower]
            )
            collisional_flux = collision * fractions[:, None]
            net = collisional_flux.sum(axis=0) - collisional_flux.sum(axis=1)
            np.add.at(net, lower, line_flux)
            np.add.at(net, upper, -line_flux)
            net /= rate_scale
            net[0] = fractions.sum() - 1.0
            return net

        solution = root(residual, initial, method="hybr", options={"xtol": 1e-11})
        residual_error = np.max(np.abs(residual(solution.x)))
        if residual_error > 2e-11 or np.min(solution.x) < -2e-13:
            raise RuntimeError(f"invalid fraction root in cell {cell}: {solution.message}")
        results[cell] = solution.x
    return results.reshape(cells + (levels,))


def render_co_reference(
    frequencies_hz,
    rest_hz,
    einstein_a,
    weight_ratio,
    lower_density_m3,
    upper_density_m3,
    velocity_m_s,
    sigma_velocity_m_s,
    path_length_m,
    background_temperature_k,
):
    """Integrate one line along the last spatial axis in far-to-near order.

    Return continuum-subtracted specific intensity in W m^-2 Hz^-1 sr^-1
    and total optical depth. Positive velocity is toward the observer.
    Use the rest frequency in the Einstein coefficients and observed
    frequency for the blackbody boundary. Populations are per cubic metre.
    """
    lower, upper, velocity, sigma, length = np.broadcast_arrays(*map(
        np.atleast_1d, (lower_density_m3, upper_density_m3, velocity_m_s,
                        sigma_velocity_m_s, path_length_m),
    ))
    frequency = np.asarray(frequencies_hz).reshape((-1,) + (1,) * (lower.ndim - 1))
    background = (
        2 * h * frequency**3 / (c**2 * np.expm1(h * frequency / (k * background_temperature_k)))
        if background_temperature_k > 0 else np.zeros_like(frequency)
    )
    center = rest_hz * (1 + velocity / c)
    width = rest_hz * sigma / c
    prefactor = einstein_a * c**2 / (8 * np.pi * rest_hz**2)
    absorption = prefactor * (weight_ratio * lower - upper)
    emission = einstein_a * h * rest_hz / (4 * np.pi) * upper
    contrast = np.zeros((frequency.size, *lower.shape[:-1]))
    total_depth = np.zeros_like(contrast)
    for cell in range(lower.shape[-1]):
        offset = (frequency - center[..., cell]) / width[..., cell]
        profile_length = (
            length[..., cell] * np.exp(-0.5 * offset**2)
            / (np.sqrt(2 * np.pi) * width[..., cell])
        )
        depth = absorption[..., cell] * profile_length
        transmission = np.exp(-depth)
        path_mean = np.divide(
            -np.expm1(-depth), depth, out=np.ones_like(depth), where=depth != 0.0,
        )
        contrast = (
            contrast * transmission
            + (emission[..., cell] - absorption[..., cell] * background) * profile_length * path_mean
        )
        total_depth += depth
    return contrast, total_depth
