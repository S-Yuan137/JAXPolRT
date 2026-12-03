"""Cross-check finite-depth non-LTE CO cubes and gradients on CATS."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cats import BOLTZMANN_CONSTANT, CATS_CROP, CELL_LENGTH, HYDROGEN_MASS, LIGHT_SPEED, PLANCK_CONSTANT, load_crop
from co_catalog import load_co_catalog
from co_reference import render_co_reference, solve_escape_reference
from jaxpolrt import (
    downward_collision_rates,
    gaussian_doppler_offsets,
    planck_nu,
    population_line_coefficients,
    render_gaussian_line,
    render_gaussian_spectrum,
    solve_escape_probability,
)


LEVELS = 8
REFINED_LEVELS = 12
OH2_FRACTION = 0.05
CO_ABUNDANCE = 1e-4
MICRO_SIGMA_M_S = 85.0
ESCAPE_LENGTH_M = 4 * CELL_LENGTH
BACKGROUND_K = 2.725
VELOCITY_M_S = np.linspace(-1000, 2100, 141)
CHANNEL_BATCH_SIZE = 16
REST_LINES = ("CO(1–0)", "CO(2–1)")


def _peak_errors(candidate, expected):
    return np.max(np.abs(candidate - expected), axis=(1, 2, 3)) / np.max(np.abs(expected), axis=(1, 2, 3))


def _measure(function, *args):
    start = perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, perf_counter() - start


def _temporary_bytes(function, *args):
    memory = function.lower(*args).compile().memory_analysis()
    return None if memory is None else memory.temp_size_in_bytes


def _conditions(parameters, hydrogen, gas_temperature, velocity):
    density, abundance, temperature, length, micro = jnp.exp(parameters[:5])
    n_h2 = density * hydrogen
    return (
        n_h2, CO_ABUNDANCE * abundance * n_h2, temperature * gas_temperature,
        ESCAPE_LENGTH_M * length, MICRO_SIGMA_M_S * micro, velocity + 100 * parameters[5],
    )


def _excitation(catalog, hydrogen, co_density, temperature, escape_length, micro):
    collisions = 0
    for partner in catalog.partners:
        fraction = OH2_FRACTION if partner.lamda_id == 3 else 1 - OH2_FRACTION
        collisions = collisions + downward_collision_rates(
            temperature, fraction * hydrogen, partner.temperature_k, partner.upper,
            partner.lower, partner.downward_m3_s, n_levels=catalog.energies_k.size,
        )
    sigma = jnp.sqrt(BOLTZMANN_CONSTANT * temperature / catalog.mass_kg + micro**2)
    return solve_escape_probability(
        catalog.energies_k, catalog.weights, catalog.upper, catalog.lower, catalog.frequency_hz,
        catalog.einstein_a_s, collisions, co_density, escape_length, sigma, temperature,
        BACKGROUND_K, tolerance=2e-11,
    )


def _camera(
    catalog, frequencies, populations, temperature, velocity, micro, batch_size=CHANNEL_BATCH_SIZE,
    *, cell_length_m=CELL_LENGTH, frequency_offsets_hz=None,
):
    """Use per-transition offsets for the profile and absolute frequencies for the boundary."""
    cubes = []
    for index, channels in enumerate(frequencies):
        rest, einstein_a = catalog.frequency_hz[index], catalog.einstein_a_s[index]
        upper, lower = catalog.upper[index], catalog.lower[index]
        ratio = catalog.weights[upper] / catalog.weights[lower]
        strength, emissivity = population_line_coefficients(
            populations[..., lower], populations[..., upper], ratio, rest, einstein_a,
        )
        center_offset, sigma = gaussian_doppler_offsets(rest, velocity, temperature, catalog.mass_kg, micro)
        # With NumPy channels the fallback subtracts before JAX conversion.
        channel_offsets = channels - rest if frequency_offsets_hz is None else frequency_offsets_hz[index]
        background = planck_nu(channels, BACKGROUND_K)[:, None, None]
        if batch_size is None:
            intensity = render_gaussian_line(
                channel_offsets[:, None, None, None], center_offset, sigma, strength, emissivity,
                cell_length_m, intensity_in=background,
            )
        else:
            intensity = render_gaussian_spectrum(
                channel_offsets, center_offset, sigma, strength, emissivity,
                cell_length_m, intensity_in=background, channel_batch_size=batch_size,
            )
        cubes.append(intensity - background)
    return jnp.stack(cubes)


def _reference(catalog, frequencies, gas_fields, parameters):
    density, abundance, heating, length, micro = np.exp(parameters[:5])
    hydrogen, temperature, velocity = gas_fields
    n_h2 = density * hydrogen
    temperature = heating * temperature
    n_co = CO_ABUNDANCE * abundance * n_h2
    micro *= MICRO_SIGMA_M_S
    sigma = np.sqrt(BOLTZMANN_CONSTANT * temperature / catalog.mass_kg + micro**2)
    collisions = np.zeros((*temperature.shape, catalog.energies_k.size, catalog.energies_k.size))
    for partner in catalog.partners:
        n_partner = n_h2 * (OH2_FRACTION if partner.lamda_id == 3 else 1 - OH2_FRACTION)
        for u, l, table in zip(partner.upper, partner.lower, partner.downward_m3_s, strict=True):
            collisions[..., u, l] += n_partner * np.interp(temperature, partner.temperature_k, table)
    fractions = solve_escape_reference(
        catalog.energies_k, catalog.weights, catalog.upper, catalog.lower, catalog.frequency_hz,
        catalog.einstein_a_s, collisions, n_co, length * ESCAPE_LENGTH_M, sigma, temperature, BACKGROUND_K,
    )
    spectra, depth = [], []
    for index, channels in enumerate(frequencies):
        upper, lower = catalog.upper[index], catalog.lower[index]
        intensity, tau = render_co_reference(
            channels, catalog.frequency_hz[index], catalog.einstein_a_s[index],
            catalog.weights[upper] / catalog.weights[lower], fractions[..., lower] * n_co,
            fractions[..., upper] * n_co, velocity + 100 * parameters[5], sigma, CELL_LENGTH, BACKGROUND_K,
        )
        spectra.append(intensity)
        depth.append(tau)
    return np.stack(spectra), fractions, np.stack(depth)


def _to_brightness(frequencies):
    return LIGHT_SPEED**2 / (2 * BOLTZMANN_CONSTANT * frequencies[..., None, None]**2)


def _line_ratios(spectra, frequencies):
    brightness = spectra * _to_brightness(frequencies)
    integrated = np.sum(brightness, axis=1) * (VELOCITY_M_S[1] - VELOCITY_M_S[0]) / 1000
    return integrated, integrated[1] / integrated[0]


def _external_checks(executable, catalog_path, catalog, workdir, frequencies, fields, absolute_populations, spectra):
    from radmc_co import run_radmc_co, run_radmc_co_lvg

    hydrogen, temperature, velocity = fields
    n_co = hydrogen * CO_ABUNDANCE
    # Match the width while keeping the physical molecular mass and microturbulence
    # of the independent/JAX calculations. RADMC uses legacy constants and 28 m_p.
    radmc_thermal_per_k = 1.3807e-23 / (28 * 1.6726e-27)
    matched_micro = np.sqrt(
        MICRO_SIGMA_M_S**2 + temperature * (BOLTZMANN_CONSTANT / catalog.mass_kg - radmc_thermal_per_k)
    )
    errors = {}
    for label, micro in (("native", MICRO_SIGMA_M_S), ("matched_width", matched_micro)):
        external = np.stack([
            run_radmc_co(
                executable, catalog_path, absolute_populations, temperature, velocity,
                cell_length_m=CELL_LENGTH, frequencies_hz=channels, background_k=BACKGROUND_K,
                micro_sigma_m_s=micro, workdir=workdir / f"transfer_{label}_{index}",
            )
            for index, channels in enumerate(frequencies)
        ])
        boundary = np.asarray(planck_nu(frequencies, BACKGROUND_K))[..., None, None]
        errors[f"{label}_radmc_pinned_population_transfer_peak_error"] = _peak_errors(
            external - boundary, spectra,
        ).tolist()
    lvg = run_radmc_co_lvg(
        executable, catalog_path, n_co, temperature, (1 - OH2_FRACTION) * hydrogen, OH2_FRACTION * hydrogen,
        escape_length_m=ESCAPE_LENGTH_M, n_levels=catalog.energies_k.size,
        background_k=BACKGROUND_K, micro_sigma_m_s=matched_micro, workdir=workdir / "excitation",
    )
    lvg_difference = np.abs((lvg - absolute_populations) / n_co[..., None])
    fraction_error = np.max(lvg_difference, axis=(0, 1, 2))
    errors["radmc_static_escape_probability_absolute_fraction_error_by_level"] = fraction_error.tolist()
    errors["radmc_revision"] = "669afb6063f8052c9d0f8a95e590a96afc3563a5"
    return errors, {
        "native_radmc_transfer_matches_with_catalog_width": (
            max(errors["native_radmc_pinned_population_transfer_peak_error"]) < 6e-3),
        "radmc_transfer_after_width_matching": (
            max(errors["matched_width_radmc_pinned_population_transfer_peak_error"]) < 2e-4),
        "radmc_static_finite_column_excitation_matches": bool(np.max(fraction_error) < 3e-4),
    }


def benchmark(crop, catalog_path, output_dir, executable, plot):
    catalog = load_co_catalog(catalog_path, levels=LEVELS)
    refined = load_co_catalog(catalog_path, levels=REFINED_LEVELS)
    for table in (catalog, refined):
        if tuple(partner.lamda_id for partner in table.partners) != (2, 3):
            raise ValueError("the validation needs LAMDA para-H2 and ortho-H2 collision histories")
    gas_density, _, velocity_xyz = load_crop(crop)
    hydrogen = gas_density / (2.8 * HYDROGEN_MASS)
    depth_fraction = (np.arange(hydrogen.shape[-1]) + 0.5) / hydrogen.shape[-1]
    temperature = np.broadcast_to(20.0 - 11.0 * depth_fraction, hydrogen.shape)
    velocity = velocity_xyz[..., 2]
    gas_fields = (hydrogen, temperature, velocity)
    rest = catalog.frequency_hz[:len(REST_LINES)]
    frequency_offsets = rest[:, None] * (VELOCITY_M_S[None, :] / LIGHT_SPEED)
    frequencies = rest[:, None] + frequency_offsets
    zero = np.zeros(6)

    def camera_observable(spectra):
        brightness = spectra * _to_brightness(frequencies)
        window = 0.2 + np.exp(-0.5 * ((VELOCITY_M_S - 450.0) / 225.0)**2)
        line_flux = (brightness * window[:, None, None]).mean(axis=(1, 2, 3))
        return line_flux[1] / line_flux[0] + 0.08 * line_flux[0]

    def predict(parameters, batch_size):
        n_h2, n_co, kinetic, escape_length, micro, speed = _conditions(parameters, *gas_fields)
        solution = _excitation(catalog, n_h2, n_co, kinetic, escape_length, micro)
        intensity = _camera(
            catalog, frequencies, n_co[..., None] * solution.fractions, kinetic, speed, micro, batch_size,
            frequency_offsets_hz=frequency_offsets,
        )
        return intensity, solution

    forward = jax.jit(lambda p: predict(p, CHANNEL_BATCH_SIZE))
    dense_forward = jax.jit(lambda p: predict(p, None))

    @jax.jit
    def lte_and_refined():
        n_co = CO_ABUNDANCE * hydrogen
        weights = catalog.weights * jnp.exp(-catalog.energies_k / temperature[..., None])
        lte = n_co[..., None] * weights / weights.sum(axis=-1, keepdims=True)
        refined_solution = _excitation(refined, hydrogen, n_co, temperature, ESCAPE_LENGTH_M, MICRO_SIGMA_M_S)
        more_levels = n_co[..., None] * refined_solution.fractions
        return (
            _camera(
                catalog, frequencies, lte, temperature, velocity, MICRO_SIGMA_M_S,
                frequency_offsets_hz=frequency_offsets,
            ),
            _camera(
                refined, frequencies, more_levels, temperature, velocity, MICRO_SIGMA_M_S,
                frequency_offsets_hz=frequency_offsets,
            ),
            refined_solution.converged,
        )

    (spectra, solution), first_forward = _measure(forward, zero)
    warmed_forward = median(_measure(forward, zero)[1] for _ in range(3))
    differentiate = jax.jit(jax.value_and_grad(lambda p: camera_observable(forward(p)[0])))
    (_, gradient), first_reverse = _measure(differentiate, zero)
    warmed_reverse = median(_measure(differentiate, zero)[1] for _ in range(3))
    (dense_spectra, _), _ = _measure(dense_forward, zero)
    dense_warmed_forward = median(_measure(dense_forward, zero)[1] for _ in range(3))
    dense_differentiate = jax.jit(jax.value_and_grad(lambda p: camera_observable(dense_forward(p)[0])))
    (_, dense_gradient), _ = _measure(dense_differentiate, zero)
    dense_warmed_reverse = median(_measure(dense_differentiate, zero)[1] for _ in range(3))
    spectra, gradient = np.asarray(spectra), np.asarray(gradient)
    block_forward_error = _peak_errors(spectra, np.asarray(dense_spectra))
    block_gradient_error = float(np.linalg.norm(gradient - dense_gradient) / np.linalg.norm(dense_gradient))
    timing_start = perf_counter()
    reference, reference_fractions, tau = _reference(catalog, frequencies, gas_fields, zero)
    scipy_time = perf_counter() - timing_start
    error = _peak_errors(spectra, reference)
    fraction_error = np.max(np.abs(solution.fractions - reference_fractions))
    lte, more_levels, refined_converged = map(np.asarray, lte_and_refined())
    refinement_error = _peak_errors(more_levels, reference)
    lte_error = _peak_errors(lte, reference)
    _, ratio = _line_ratios(spectra, frequencies)
    _, lte_ratio = _line_ratios(lte, frequencies)
    escape_lengths = [0.5, 2.0]
    sensitivity = []
    for multiplier in escape_lengths:
        parameters = zero.copy()
        parameters[3] = np.log(multiplier)
        changed, changed_solution = forward(parameters)
        _, changed_ratio = _line_ratios(np.asarray(changed), frequencies)
        sensitivity.append({
            "escape_length_in_cells": multiplier * 4,
            "median_integrated_line_ratio": float(np.median(changed_ratio)),
            "peak_normalized_spectral_change": _peak_errors(np.asarray(changed), spectra).tolist(),
            "all_cells_converged": bool(np.all(changed_solution.converged)),
        })
    direction = np.array([0.21, -0.16, 0.19, -0.23, 0.14, 0.17])
    step = 2e-4
    plus = camera_observable(_reference(catalog, frequencies, gas_fields, step * direction)[0])
    minus = camera_observable(_reference(catalog, frequencies, gas_fields, -step * direction)[0])
    derivative_reference = (plus - minus) / (2 * step)
    derivative_ad = gradient @ direction
    derivative_error = abs(derivative_ad - derivative_reference) / abs(derivative_reference)
    upper, lower = catalog.upper[:len(rest)], catalog.lower[:len(rest)]
    ratio_weights = catalog.weights[upper] / catalog.weights[lower]
    fractions = np.asarray(solution.fractions)
    tex = (PLANCK_CONSTANT / BOLTZMANN_CONSTANT) * rest / np.log(
        ratio_weights * fractions[..., lower] / fractions[..., upper]
    )
    report = {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "grid_shape_xyz": list(hydrogen.shape),
        "lines": list(REST_LINES),
        "rest_frequencies_hz": rest.tolist(),
        "channels_per_line": VELOCITY_M_S.size,
        "retained_levels": LEVELS,
        "refined_levels": REFINED_LEVELS,
        "background_temperature_k": BACKGROUND_K,
        "n_h2_per_cm3_min_median_max": (np.array([hydrogen.min(), np.median(hydrogen), hydrogen.max()]) / 1e6).tolist(),
        "gas_temperature_range_k": [float(temperature.min()), float(temperature.max())],
        "co_abundance_per_h2": CO_ABUNDANCE,
        "ortho_h2_fraction": OH2_FRACTION,
        "microturbulent_sigma_m_s": MICRO_SIGMA_M_S,
        "escape_length_m": ESCAPE_LENGTH_M,
        "independent_reference": {
            "max_absolute_population_fraction_error": float(fraction_error),
            "peak_normalized_spectral_error": error.tolist(),
        },
        "maximum_statistical_balance_error": float(np.max(solution.relative_balance_error)),
        "maximum_iterations": int(np.max(solution.iterations)),
        "science": {
            "peak_camera_optical_depth": tau.max(axis=(1, 2, 3)).tolist(),
            "median_local_excitation_temperature_k": np.median(tex, axis=(0, 1, 2)).tolist(),
            "median_integrated_2_1_over_1_0": float(np.median(ratio)),
            "lte_median_integrated_2_1_over_1_0": float(np.median(lte_ratio)),
            "lte_peak_normalized_spectral_difference": lte_error.tolist(),
            "refined_level_peak_normalized_spectral_error": refinement_error.tolist(),
            "escape_length_sensitivity": sensitivity,
        },
        "gradient": {
            "parameters": ["log_h2_density", "log_CO_abundance", "log_gas_temperature", "log_escape_length",
                           "log_microturbulent_sigma", "bulk_velocity_in_100_m_s"],
            "values": gradient.tolist(),
            "directional_ad": float(derivative_ad),
            "directional_fd_independent": float(derivative_reference),
            "relative_error": float(derivative_error),
        },
        "runtime": {
            "channel_batch_size": CHANNEL_BATCH_SIZE,
            "forward_first_seconds": first_forward,
            "forward_warm_median_seconds": warmed_forward,
            "value_and_gradient_first_seconds": first_reverse,
            "value_and_gradient_warm_median_seconds": warmed_reverse,
            "independent_scipy_forward_seconds": scipy_time,
            "forward_compiler_temporary_bytes": _temporary_bytes(forward, zero),
            "value_and_gradient_compiler_temporary_bytes": _temporary_bytes(differentiate, zero),
            "all_channel_forward_warm_median_seconds": dense_warmed_forward,
            "all_channel_value_and_gradient_warm_median_seconds": dense_warmed_reverse,
            "all_channel_forward_compiler_temporary_bytes": _temporary_bytes(dense_forward, zero),
            "all_channel_value_and_gradient_compiler_temporary_bytes": _temporary_bytes(dense_differentiate, zero),
            "blocked_vs_all_channel_spectral_peak_error": block_forward_error.tolist(),
            "blocked_vs_all_channel_gradient_relative_l2_error": block_gradient_error,
        },
        "checks": {
            "all_cells_converged_and_in_population_balance": bool(
                np.all(solution.converged) and np.max(solution.relative_balance_error) < 1e-8
                and all(entry["all_cells_converged"] for entry in sensitivity)),
            "full_co_cube_and_populations_match_independent_reference": bool(
                max(error) < 2e-8 and fraction_error < 2e-9),
            "co_lines_are_opaque_and_lte_changes_both": bool(np.min(tau.max(axis=(1, 2, 3))) > 3 and min(lte_error) > 0.1),
            "levels_are_converged_for_both_co_observables": bool(np.all(refined_converged) and max(refinement_error) < 2e-5),
            "joint_implicit_directional_derivative_matches_independent_reference": bool(derivative_error < 2e-6),
            "channel_blocking_preserves_spectra_and_gradient": bool(
                max(block_forward_error) < 2e-8 and block_gradient_error < 2e-8),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if executable is not None:
        external, checks = _external_checks(
            executable, catalog_path, catalog, output_dir / "radmc3d", frequencies,
            (hydrogen, temperature, velocity_xyz), hydrogen[..., None] * CO_ABUNDANCE * fractions, spectra,
        )
        report["radmc3d"] = external
        report["checks"].update(checks)
    np.savez_compressed(
        output_dir / "co_nonlte_data.npz", velocity_toward_observer_m_s=VELOCITY_M_S, frequency_hz=frequencies,
        intensity_si=spectra, reference_intensity_si=reference, lte_intensity_si=lte, camera_optical_depth=tau,
        ratio_21_to_10=ratio, lte_ratio_21_to_10=lte_ratio, level_fractions=fractions,
    )
    if plot:
        from plot_co_nonlte import save_co_nonlte_figure

        save_co_nonlte_figure(
            output_dir / "co_nonlte_diagnostics.png", VELOCITY_M_S, rest, spectra, reference, lte, ratio, lte_ratio, tau,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="LAMDA CO catalog with para-H2 and ortho-H2")
    parser.add_argument("--crop", type=Path, default=CATS_CROP)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--radmc3d", help="Official RADMC-3D executable for additional cross-code checks")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.crop, args.catalog, args.output_dir, args.radmc3d, not args.no_plot)
    text = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "co_nonlte_report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("CO non-LTE checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
