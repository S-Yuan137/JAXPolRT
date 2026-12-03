"""Independent non-local CO transport and excitation check in a stratified slab."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k, parsec
from scipy.optimize import root

from jaxpolrt import downward_collision_rates, load_lamda_catalog, solve_escape_probability
from jaxpolrt.nonlocal_excitation import solve_nonlocal_slab


BACKGROUND_K = 2.725
PARTNER_FRACTIONS = {2: 0.95, 3: 0.05}
LEVELS = 5
ZONES = 9
TURNOVER_TOLERANCE = 2e-9


class Cloud(NamedTuple):
    hydrogen_m3: np.ndarray
    abundance: np.ndarray
    temperature_k: np.ndarray
    velocity_z_m_s: np.ndarray
    micro_sigma_m_s: np.ndarray
    thickness_m: np.ndarray


def _cloud():
    return Cloud(
        1e6 * np.array([270, 410, 730, 1150, 2050, 1690, 960, 500, 290]),
        1e-5 * np.array([1.2, 1.5, 1.8, 2.4, 2.8, 2.5, 2.0, 1.5, 1.2]),
        np.array([21.7, 18.4, 15.6, 13.2, 12.4, 10.8, 9.6, 8.4, 8.1]),
        np.array([-110.0, -80.0, -42.0, 29.0, 137.0, 185.0, 226.0, 250.0, 286.0]),
        np.full(ZONES, 98.0),
        np.full(ZONES, 0.025 * parsec),
    )


def _perturb(cloud, parameters, xp):
    density, abundance, heating, micro = xp.exp(parameters[:4])
    return cloud._replace(
        hydrogen_m3=density * cloud.hydrogen_m3,
        abundance=abundance * cloud.abundance,
        temperature_k=heating * cloud.temperature_k,
        micro_sigma_m_s=micro * cloud.micro_sigma_m_s,
        velocity_z_m_s=cloud.velocity_z_m_s * xp.exp(parameters[4]) + 45.0 * parameters[5],
    )


def _angles(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1) / 2, weights / 2


def _weights(grid):
    spacing = np.diff(grid)
    return np.concatenate((spacing[:1], spacing[:-1] + spacing[1:], spacing[-1:])) / 2


def _np_collisions(catalog, cloud):
    levels = catalog.energies_k.size
    down = np.zeros((cloud.hydrogen_m3.size, levels, levels))
    for partner in catalog.partners:
        collider_density = cloud.hydrogen_m3 * PARTNER_FRACTIONS[partner.lamda_id]
        for upper, lower, coefficient in zip(
            partner.upper, partner.lower, partner.downward_m3_s, strict=True,
        ):
            down[:, upper, lower] += collider_density * np.interp(
                cloud.temperature_k, partner.temperature_k, coefficient,
            )
    return down


def _jax_collisions(catalog, cloud):
    return sum(
        downward_collision_rates(
            cloud.temperature_k, cloud.hydrogen_m3 * PARTNER_FRACTIONS[partner.lamda_id],
            partner.temperature_k, partner.upper, partner.lower, partner.downward_m3_s,
            n_levels=catalog.energies_k.size,
        )
        for partner in catalog.partners
    )


def _background(catalog):
    return 1 / np.expm1(h * catalog.frequency_hz / (k * BACKGROUND_K))


def _intensity_unit(catalog):
    return (2 * h / c**2) * catalog.frequency_hz**3


def _characteristic_kernels(tau):
    """Average of exp(-s tau) and average of its integrated source kernel."""
    small = np.abs(tau) < 1e-4
    x = np.where(small, tau, 0)
    regular = np.where(small, 1, tau)
    average = -np.expm1(-regular) / regular
    return (
        np.where(small, 1 - x * (1 / 2 - x * (1 / 6 - x / 24)), average),
        np.where(small, 1 / 2 - x * (1 / 6 - x * (1 / 24 - x / 120)), (1 - average) / regular),
    )


def _direction_data(catalog, cloud, velocity_grid, direction):
    width = np.sqrt(k * cloud.temperature_k / catalog.mass_kg + cloud.micro_sigma_m_s**2)
    offset = velocity_grid[:, None] - direction * cloud.velocity_z_m_s
    profile = np.exp(-0.5 * (offset / width)**2) / (np.sqrt(2 * np.pi) * width)
    factor = catalog.einstein_a_s * (c / catalog.frequency_hz)**3 / (8 * np.pi)
    column = cloud.thickness_m / abs(direction) * cloud.hydrogen_m3 * cloud.abundance
    delta = factor[:, None, None] * profile * column
    return profile, delta


def _ordered_intensity(fractions, catalog, delta, background):
    """Formal ray by an explicit coupling matrix between upstream cells."""
    lower = fractions[:, catalog.lower].T
    upper = fractions[:, catalog.upper].T
    ratio = catalog.weights[catalog.upper] / catalog.weights[catalog.lower]
    opacity = delta * (ratio[:, None] * lower - upper)[:, None, :]
    emitted = delta * upper[:, None, :]
    mean, source_mean = _characteristic_kernels(opacity)
    # Work in contrast in photon occupation units. Each path includes only
    # material between the source cell's outgoing face and the target face.
    net_source = emitted - background[:, None, None] * opacity
    cell_signal = net_source * mean
    total = np.cumsum(opacity, axis=-1)
    left = np.concatenate((np.zeros_like(total[..., :1]), total[..., :-1]), axis=-1)
    zones = np.arange(fractions.shape[0])
    upstream = zones[None, :] < zones[:, None]
    between = np.where(upstream, left[..., :, None] - total[..., None, :], 0)
    face_signal = np.sum(np.where(upstream, np.exp(-between), 0) * cell_signal[..., None, :], axis=-1)
    averages = (background[:, None, None] + mean * face_signal + source_mean * net_source)
    emergent = np.sum(np.exp(total - total[..., -1:]) * cell_signal, axis=-1)
    return averages, emergent, total[..., -1]


def _np_reference(catalog, cloud, velocity_grid, mu, angle_weights):
    """Solve coupled balance equations with a dense SciPy nonlinear root."""
    spectral_weights = _weights(velocity_grid)
    background = _background(catalog)
    gas = ((catalog.energies_k[None, :] - catalog.energies_k[:, None]).clip(min=0))
    ratio = catalog.weights[None, :] / catalog.weights[:, None]
    down = _np_collisions(catalog, cloud)
    collisions = down + np.swapaxes(down, -1, -2) * ratio * np.exp(-gas / cloud.temperature_k[:, None, None])
    directions = []
    for cosine, angular_weight in zip(mu, angle_weights, strict=True):
        for signed_cosine in (cosine, -cosine):
            order = slice(None, None, 1 if signed_cosine > 0 else -1)
            profile, delta = _direction_data(catalog, cloud, velocity_grid, signed_cosine)
            average_weights = profile * spectral_weights[:, None]
            average_weights /= average_weights.sum(axis=0)
            directions.append((0.5 * angular_weight, order, delta[..., order], average_weights))

    def mean_occupation(fractions):
        occupation = np.zeros((fractions.shape[0], catalog.upper.size))
        for weight, order, delta, spectral in directions:
            average, _, _ = _ordered_intensity(fractions[order], catalog, delta, background)
            occupation += weight * np.einsum("cz,lcz->zl", spectral, average[..., order])
        return occupation

    radiative_ratio = catalog.weights[catalog.upper] / catalog.weights[catalog.lower]

    def residual(flat_fractions):
        fractions = flat_fractions.reshape(cloud.hydrogen_m3.size, catalog.energies_k.size)
        photon = mean_occupation(fractions)
        matrix = collisions.copy()
        matrix[:, catalog.upper, catalog.lower] += catalog.einstein_a_s * (photon + 1)
        matrix[:, catalog.lower, catalog.upper] += catalog.einstein_a_s * photon * radiative_ratio
        incoming = np.einsum("zlk,zl->zk", matrix, fractions)
        outgoing = matrix.sum(axis=-1) * fractions
        # Preserve an independently imposed normalization equation and
        # scale physical balance equations by a fixed radiative rate.
        imbalance = (incoming - outgoing) / catalog.einstein_a_s.max()
        imbalance[:, 0] = fractions.sum(axis=-1) - 1
        return imbalance.ravel()

    initial = catalog.weights * np.exp(-catalog.energies_k / cloud.temperature_k[:, None])
    initial = initial / initial.sum(axis=-1, keepdims=True)
    result = root(residual, initial.ravel(), tol=2e-11)
    balance = float(np.max(np.abs(residual(result.x))))
    if not np.isfinite(balance) or balance > 2e-10 or np.any(result.x < 0):
        raise ValueError(f"independent population root did not converge: {result.message}, residual {balance:.3e}")
    fractions = result.x.reshape(initial.shape)
    spectrum, tau = _reference_spectrum(catalog, cloud, velocity_grid, fractions)
    return fractions, mean_occupation(fractions), spectrum, tau, balance


def _reference_spectrum(catalog, cloud, velocity_grid, fractions):
    _, delta = _direction_data(catalog, cloud, velocity_grid, 1.0)
    _, contrast, tau = _ordered_intensity(fractions, catalog, delta, _background(catalog))
    return contrast * _intensity_unit(catalog)[:, None], tau


def _observable(spectrum, catalog, velocity_grid, xp):
    window = 0.25 + xp.exp(-0.5 * ((velocity_grid - 115.0) / 180.0)**2)
    signal = xp.mean(spectrum[:2] / _intensity_unit(catalog)[:2, None] * window, axis=-1)
    return signal[1] / signal[0] + 0.1 * signal[0]


def _line_integrals(spectra, catalog, velocity_grid):
    kelvins = spectra * (c / catalog.frequency_hz[:, None])**2 / (2 * k)
    return (kelvins @ _weights(velocity_grid)) / 1000


def _peak_error(candidate, reference, axis):
    return np.max(np.abs(candidate - reference), axis=axis) / np.max(np.abs(reference), axis=axis)


def _local_comparison(catalog, cloud, velocity_grid, fractions, spectrum):
    lengths = cloud.thickness_m.sum() * np.array([1 / ZONES, 0.5, 1])
    collisions = _jax_collisions(catalog, cloud)
    width = np.sqrt(k * cloud.temperature_k / catalog.mass_kg + cloud.micro_sigma_m_s**2)
    reference_integrals = _line_integrals(spectrum, catalog, velocity_grid)[:2]
    differences = []

    @jax.jit
    def predict(length):
        return solve_escape_probability(
            catalog.energies_k, catalog.weights, catalog.upper, catalog.lower,
            catalog.frequency_hz, catalog.einstein_a_s, collisions,
            cloud.hydrogen_m3 * cloud.abundance, length, width,
            cloud.temperature_k, BACKGROUND_K, tolerance=2e-11,
        )

    for length in lengths:
        local = predict(length)
        local_fractions = np.asarray(local.fractions)
        local_spectrum, _ = _reference_spectrum(catalog, cloud, velocity_grid, local_fractions)
        integrated = _line_integrals(local_spectrum, catalog, velocity_grid)[:2]
        differences.append({
            "escape_length_pc": float(length / parsec),
            "converged": bool(np.all(local.converged)),
            "maximum_absolute_population_difference": float(np.max(np.abs(local_fractions - fractions))),
            "spectrum_peak_normalized_error": _peak_error(local_spectrum[:2], spectrum[:2], axis=1).tolist(),
            "integrated_brightness_k_km_s": integrated.tolist(),
            "fractional_integrated_brightness_change": (integrated / reference_integrals - 1).tolist(),
            "integrated_2_1_over_1_0": float(integrated[1] / integrated[0]),
        })
    return differences


def _refinement(catalog, cloud, velocity_grid, nominal_integrals, mu, angular):
    spectral_grid = np.linspace(velocity_grid[0], velocity_grid[-1], 2 * velocity_grid.size - 1)
    _, _, fine_spectrum, _, _ = _np_reference(catalog, cloud, spectral_grid, *_angles(2 * mu.size))
    fine = _line_integrals(fine_spectrum, catalog, spectral_grid)[:2]
    half_layers = Cloud(*(np.repeat(field, 2) for field in cloud))
    half_layers = half_layers._replace(thickness_m=half_layers.thickness_m / 2)
    _, _, depth_spectrum, _, _ = _np_reference(catalog, half_layers, velocity_grid, mu, angular)
    refined_depth = _line_integrals(depth_spectrum, catalog, velocity_grid)[:2]
    return {
        "double_angle_and_channel_resolution_fractional_brightness_change": (fine / nominal_integrals - 1).tolist(),
        "half_cell_thickness_fractional_brightness_change": (refined_depth / nominal_integrals - 1).tolist(),
    }


def benchmark(catalog_path):
    catalog = load_lamda_catalog(catalog_path, levels=LEVELS)
    if catalog.species != "CO" or {partner.lamda_id for partner in catalog.partners} != PARTNER_FRACTIONS.keys():
        raise ValueError("the benchmark requires the CO catalog with para-H2 and ortho-H2 rates")
    cloud = _cloud()
    velocity_grid = np.linspace(-1050.0, 1180.0, 151)
    mu, angular = _angles(4)

    @jax.jit
    def predict(parameters):
        model = _perturb(cloud, parameters, jnp)
        width = jnp.sqrt(k * model.temperature_k / catalog.mass_kg + model.micro_sigma_m_s**2)
        return solve_nonlocal_slab(
            catalog.energies_k, catalog.weights, catalog.upper, catalog.lower,
            catalog.frequency_hz, catalog.einstein_a_s, _jax_collisions(catalog, model),
            model.hydrogen_m3 * model.abundance, model.thickness_m, width, model.temperature_k,
            velocity_m_s=model.velocity_z_m_s, channel_velocity_m_s=velocity_grid,
            mu=mu, angle_weights=angular, background_temperature_k=BACKGROUND_K,
        )

    def objective(parameters):
        return _observable(predict(parameters).emergent_contrast, catalog, velocity_grid, jnp)

    def reference_objective(parameters):
        model = _perturb(cloud, parameters, np)
        _, _, spectrum, _, _ = _np_reference(catalog, model, velocity_grid, mu, angular)
        return _observable(spectrum, catalog, velocity_grid, np)

    reference_fractions, reference_occupation, reference_spectrum, reference_tau, reference_residual = (
        _np_reference(catalog, cloud, velocity_grid, mu, angular)
    )
    initial = np.zeros(6)
    result = predict(initial)
    direction = np.array([0.15, -0.16, 0.12, 0.13, -0.11, 0.18])
    _, directional = jax.jvp(objective, (initial,), (direction,))
    reverse_directional = np.asarray(jax.grad(objective)(initial)) @ direction
    step = 2e-4
    centered = (reference_objective(initial + step * direction) - reference_objective(initial - step * direction)) / (
        2 * step
    )
    fraction_error = np.max(np.abs(np.asarray(result.fractions) - reference_fractions))
    occupation_error = _peak_error(np.asarray(result.mean_photon_occupation), reference_occupation, axis=0)
    spectrum_error = _peak_error(np.asarray(result.emergent_contrast), reference_spectrum, axis=1)
    depth_error = _peak_error(np.asarray(result.optical_depth), reference_tau, axis=1)
    balance_error = float(np.max(np.asarray(result.relative_balance_error)))
    gradient_error = abs(float(directional) - centered) / abs(centered)
    adjoint_error = abs(float(directional) - reverse_directional) / abs(float(directional))
    integrated = _line_integrals(reference_spectrum, catalog, velocity_grid)[:2]
    local = _local_comparison(catalog, cloud, velocity_grid, reference_fractions, reference_spectrum)
    refinement = _refinement(catalog, cloud, velocity_grid, integrated, mu, angular)
    with Path(catalog_path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()

    return {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "geometry": "plane_parallel",
        "catalog_sha256": digest,
        "levels": LEVELS,
        "depth_cells": ZONES,
        "positive_angles": int(mu.size),
        "velocity_channels": int(velocity_grid.size),
        "slab_thickness_pc": float(cloud.thickness_m.sum() / parsec),
        "hydrogen_density_m3_range": [float(cloud.hydrogen_m3.min()), float(cloud.hydrogen_m3.max())],
        "temperature_k_range": [float(cloud.temperature_k.min()), float(cloud.temperature_k.max())],
        "center_zone_fractions": reference_fractions[ZONES // 2].tolist(),
        "peak_optical_depth_1_0_and_2_1": reference_tau[:2].max(axis=-1).tolist(),
        "iterations": int(result.iterations),
        "relative_statistical_balance_error": balance_error,
        "scipy_scaled_balance_residual": reference_residual,
        "minimum_profile_coverage": float(result.minimum_profile_coverage),
        "max_absolute_population_error": float(fraction_error),
        "peak_normalized_occupation_error": occupation_error.tolist(),
        "peak_normalized_spectral_error": spectrum_error.tolist(),
        "peak_normalized_optical_depth_error": depth_error.tolist(),
        "integrated_brightness_k_km_s": integrated.tolist(),
        "integrated_2_1_over_1_0": float(integrated[1] / integrated[0]),
        "directional_derivative_relative_error": float(gradient_error),
        "adjoint_projected_relative_error": float(adjoint_error),
        "refinement": refinement,
        "local_escape_comparison": local,
        "checks": {
            "finite_optical_depth_both_observed_lines": bool(reference_tau[:2].max(axis=-1).min() > 1),
            "converged_and_two_sided_profiles_resolved": (
                bool(np.all(np.asarray(result.converged))) and balance_error < TURNOVER_TOLERANCE
                and float(result.minimum_profile_coverage) > 0.99999
            ),
            "populations_and_radiation_match_independent_solution": bool(
                fraction_error < 2e-8 and occupation_error.max() < 2e-7
            ),
            "full_spectra_and_depth_match_independent_solution": bool(
                spectrum_error.max() < 2e-7 and depth_error.max() < 2e-7
            ),
            "implicit_directional_derivative_matches_independent_reference": bool(
                gradient_error < 2e-5 and adjoint_error < 2e-6
            ),
            "local_escape_comparison_converged": all(case["converged"] for case in local),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, required=True, help="LAMDA CO table with H2 collision partners")
    parser.add_argument("--report", type=Path, help="optional output path for the JSON report")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.co_catalog)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    if not all(report["checks"].values()):
        raise SystemExit("non-local CO validation failed")


if __name__ == "__main__":
    main()
