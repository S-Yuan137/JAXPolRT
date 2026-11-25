"""Validate catalog-driven OH main-line IQUV on a CATS molecular cloud."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import physical_constants

from cats import (
    BOLTZMANN_CONSTANT, CATS_CROP, CELL_LENGTH, HYDROGEN_MASS, LIGHT_SPEED,
    PLANCK_CONSTANT, load_crop, relative_errors,
)
from jaxpolrt import (
    gaussian_doppler_offsets, lte_line_integrated_extinction, planck_nu,
    render_zeeman_triplet,
)
from oh_reference import reference_oh_cube


BOHR_MAGNETON = physical_constants["Bohr magneton"][0]
ATOMIC_MASS_UNIT = physical_constants["atomic mass constant"][0]
COLUMN_DENSITY_SCALE = 4.0
OH_ABUNDANCE = 3e-7
MICRO_SIGMA_M_S = 70.0
BACKGROUNDS_K = np.array([2.725, 18.0])
VELOCITY_M_S = np.linspace(-1500.0, 2200.0, 177)
COMPONENTS = tuple(zip("IQUV", range(4)))


@dataclass(frozen=True)
class OHTransition:
    catalog_index: int
    frequency_hz: float
    einstein_a_s: float
    upper: int
    lower: int
    lande: float


def _data_rows(path):
    return [row for line in path.read_text().splitlines() if (row := line.split("!")[0].strip())]


def load_oh_catalog(gas, zeeman):
    """Read public OH LAMDA levels and the two equal-Landé main-line entries."""
    gas_rows, zeeman_rows = _data_rows(gas), _data_rows(zeeman)
    if gas_rows[0] != "OH" or zeeman_rows[0] != "OH":
        raise ValueError("expected the POLARIS OH hyperfine and OH Zeeman catalogs")
    mass = float(gas_rows[1]) * ATOMIC_MASS_UNIT
    level_count = int(gas_rows[2])
    levels = np.array([list(map(float, row.split()[:3])) for row in gas_rows[3:3 + level_count]])
    np.testing.assert_array_equal(levels[:, 0], np.arange(1, level_count + 1))
    energies = levels[:, 1] * (100 * PLANCK_CONSTANT * LIGHT_SPEED / BOLTZMANN_CONSTANT)
    weights = levels[:, 2]
    transition_start = 4 + level_count
    offset = 3
    transitions = []
    for _ in range(int(zeeman_rows[2])):
        catalog_index = int(zeeman_rows[offset])
        g_upper, g_lower = map(float, zeeman_rows[offset + 1:offset + 3])
        n_upper, n_lower = map(int, zeeman_rows[offset + 3:offset + 5])
        if g_upper != g_lower or n_upper != n_lower:
            raise ValueError("the OH main lines require equal Landé factors and paired sublevels")
        strength_end = offset + 5 + 3 * n_upper - 2
        pi = np.array(zeeman_rows[offset + 5:offset + 5 + n_upper], dtype=float)
        sigma_plus, sigma_minus = np.split(
            np.array(zeeman_rows[offset + 5 + n_upper:strength_end], dtype=float), 2,
        )
        np.testing.assert_allclose(
            [pi.sum(), sigma_plus.sum(), sigma_minus.sum()], [1.0, 0.5, 0.5],
            rtol=0.0, atol=1e-12,
        )
        index, upper, lower, einstein_a, frequency_ghz = map(
            float, gas_rows[transition_start + catalog_index - 1].split()[:5]
        )
        if index != catalog_index:
            raise ValueError("gas and Zeeman transition indices do not align")
        transitions.append(OHTransition(
            catalog_index, frequency_ghz * 1e9, einstein_a,
            int(upper) - 1, int(lower) - 1, g_upper,
        ))
        offset = strength_end
    if [line.frequency_hz for line in transitions] != [1_665_402_000.0, 1_667_359_000.0]:
        raise ValueError("expected OH 1665.402 MHz and 1667.359 MHz")
    return transitions, energies, weights, mass


def _cloud(crop):
    density, field, velocity = load_crop(crop)
    n_h2 = density * COLUMN_DENSITY_SCALE / (2.8 * HYDROGEN_MASS)
    # Hold the Alfvén speed fixed when selecting a new CATS density unit.
    field *= np.sqrt(COLUMN_DENSITY_SCALE)
    depth = (np.arange(density.shape[-1]) + 0.5) / density.shape[-1]
    temperature = np.broadcast_to(6.0 + 12.0 / (1 + np.exp((depth - 0.48) / 0.09)), density.shape)
    return n_h2, temperature, field, velocity


def _time(function, *args):
    start = perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, perf_counter() - start


def _render_line(
    frequencies, frequency_offsets, line, energies, weights, mass,
    abundance_density, temperature, velocity, field, micro_sigma, background_temperatures,
):
    strength = lte_line_integrated_extinction(
        abundance_density, temperature, energies, weights, line.upper, line.lower,
        line.frequency_hz, line.einstein_a_s,
    )
    center_offset, sigma = gaussian_doppler_offsets(
        line.frequency_hz, velocity, temperature, mass, micro_sigma,
    )
    detuning = frequency_offsets[:, None, None, None] - center_offset
    boundary_i = planck_nu(frequencies[None, :], background_temperatures[:, None])
    zero = jnp.zeros_like(boundary_i)
    boundary = jnp.stack((boundary_i, zero, zero, zero), axis=-1)
    boundary = boundary[:, :, None, None, :]
    zeeman = -(BOHR_MAGNETON / PLANCK_CONSTANT) * line.lande
    return render_zeeman_triplet(
        frequencies[:, None, None, None], None, sigma, strength, field, zeeman,
        temperature, CELL_LENGTH, stokes_in=boundary, detuning_hz=detuning,
    ) - boundary


def _observable(spectra):
    i, v = spectra[..., 0] / 1e-20, spectra[..., 3] / 1e-23
    # A fixed spectral window makes the observable sensitive to bulk velocity.
    window = 0.25 + np.exp(-0.5 * ((VELOCITY_M_S - 450.0) / 230.0)**2)
    return ((i**2 + v**2) * window[:, None, None]).mean()


def _contrast_errors(candidate, reference):
    return [
        [relative_errors(candidate[line, bg], reference[line, bg], COMPONENTS)
         for bg in range(reference.shape[1])]
        for line in range(reference.shape[0])
    ]


def _science_summary(cube, reference, tau, thin_intensity, frequencies):
    to_brightness = (
        LIGHT_SPEED**2 / (2 * BOLTZMANN_CONSTANT * frequencies[:, None, :, None, None]**2)
    )
    dv_km_s = (VELOCITY_M_S[1] - VELOCITY_M_S[0]) / 1000
    integrated = np.sum(cube[..., 0] * to_brightness, axis=2) * dv_km_s
    reference_integrated = np.sum(reference[..., 0] * to_brightness, axis=2) * dv_km_s
    thin_integrated = np.sum(thin_intensity * to_brightness, axis=2) * dv_km_s
    ratio = integrated[1] / integrated[0]
    reference_ratio = reference_integrated[1] / reference_integrated[0]
    thin_ratio = thin_integrated[1] / thin_integrated[0]
    report = {
        "peak_scalar_depth": tau.max(axis=(1, 2, 3)).tolist(),
        "median_ray_peak_scalar_depth": np.median(tau.max(axis=1), axis=(1, 2)).tolist(),
        "integrated_1667_over_1665_median_by_background": np.median(ratio, axis=(1, 2)).tolist(),
        "integrated_1667_over_1665_max_abs_ratio_error": float(np.max(np.abs(ratio - reference_ratio))),
        "thin_integrated_1667_over_1665_median_by_background": np.median(thin_ratio, axis=(1, 2)).tolist(),
        "thin_peak_normalized_i_error_by_line_background": (
            np.max(np.abs(thin_intensity - cube[..., 0]), axis=(2, 3, 4))
            / np.max(np.abs(cube[..., 0]), axis=(2, 3, 4))
        ).tolist(),
        "integrated_intensity_k_kms_range_by_line_background": np.stack(
            (integrated.min(axis=(2, 3)), integrated.max(axis=(2, 3))), axis=-1,
        ).tolist(),
        "peak_abs_stokes_v_over_peak_abs_i_by_line_background": (
            np.max(np.abs(cube[..., 3]), axis=(2, 3, 4))
            / np.max(np.abs(cube[..., 0]), axis=(2, 3, 4))
        ).tolist(),
    }
    return report


def benchmark(crop, gas, zeeman, output_dir, plot):
    transitions, energies, weights, mass = load_oh_catalog(gas, zeeman)
    n_h2, temperature, field, velocity = _cloud(crop)
    density_oh = OH_ABUNDANCE * n_h2
    toward = velocity[..., 2]
    rest_frequencies = np.array([line.frequency_hz for line in transitions])
    frequency_offsets = rest_frequencies[:, None] * (VELOCITY_M_S[None, :] / LIGHT_SPEED)
    frequencies = rest_frequencies[:, None] + frequency_offsets

    @jax.jit
    def render(parameters):
        factors = jnp.exp(parameters)
        return jnp.stack([
            _render_line(
                channels, offsets, line, energies, weights, mass, density_oh * factors[0],
                temperature * factors[1], toward + 100.0 * parameters[3],
                field * factors[2], MICRO_SIGMA_M_S * factors[4], BACKGROUNDS_K * factors[5],
            )
            for channels, offsets, line in zip(frequencies, frequency_offsets, transitions, strict=True)
        ])

    def independent(parameters):
        factors = np.exp(parameters)
        cubes, depths, thin_intensities = [], [], []
        for channels, line in zip(frequencies, transitions, strict=True):
            contrast, thin = [], []
            for background in BACKGROUNDS_K * factors[5]:
                cube, depth, thin_intensity = reference_oh_cube(
                    channels, line.frequency_hz, line.einstein_a_s, line.lower, line.upper,
                    energies, weights, mass, line.lande, density_oh * factors[0],
                    temperature * factors[1], toward + 100.0 * parameters[3],
                    field * factors[2], MICRO_SIGMA_M_S * factors[4], CELL_LENGTH, background,
                )
                contrast.append(cube)
                thin.append(thin_intensity)
            cubes.append(contrast)
            depths.append(depth)
            thin_intensities.append(thin)
        return np.asarray(cubes), np.asarray(depths), np.asarray(thin_intensities)

    zero = np.zeros(6)
    actual, first_forward = _time(render, zero)
    forward = median(_time(render, zero)[1] for _ in range(3))
    gradient_fn = jax.jit(jax.value_and_grad(lambda p: _observable(render(p))))
    (_, gradient), first_reverse = _time(gradient_fn, zero)
    reverse = median(_time(gradient_fn, zero)[1] for _ in range(3))
    actual = np.asarray(actual)
    expected, tau, thin = independent(zero)
    error = _contrast_errors(actual, expected)
    max_error = max(value for line in error for view in line for value in view.values())

    direction = np.array([0.21, -0.17, 0.29, 0.13, -0.22, 0.11])
    step = 3e-5
    direction_ad = float(np.asarray(gradient) @ direction)
    direction_reference = float(
        (_observable(independent(step * direction)[0]) - _observable(independent(-step * direction)[0]))
        / (2 * step)
    )
    derivative_error = abs(direction_ad - direction_reference) / abs(direction_reference)
    summary = _science_summary(actual, expected, tau, thin, frequencies)
    report = {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "CATS_shape_xyz": list(n_h2.shape),
        "n_h2_per_cm3_min_median_max": (np.array([n_h2.min(), np.median(n_h2), n_h2.max()]) / 1e6).tolist(),
        "frequency_channels_per_line": VELOCITY_M_S.size,
        "gas_catalog_sha256": hashlib.sha256(gas.read_bytes()).hexdigest(),
        "zeeman_catalog_sha256": hashlib.sha256(zeeman.read_bytes()).hexdigest(),
        "transition_frequencies_hz": rest_frequencies.tolist(),
        "einstein_a_s": [line.einstein_a_s for line in transitions],
        "zeeman_coefficient_hz_per_microgauss": [
            -BOHR_MAGNETON / PLANCK_CONSTANT * line.lande * 1e-10 for line in transitions
        ],
        "OH_abundance_per_H2": OH_ABUNDANCE,
        "background_temperatures_k": BACKGROUNDS_K.tolist(),
        "gas_temperature_range_k": [float(temperature.min()), float(temperature.max())],
        "microturbulent_sigma_m_s": MICRO_SIGMA_M_S,
        "los_field_microgauss_range": [float(field[..., 2].min() * 1e10), float(field[..., 2].max() * 1e10)],
        "science": summary,
        "per_line_background_peak_normalized_error": error,
        "gradient": {
            "parameters": ["log_OH_abundance", "log_temperature", "log_magnetic_field_strength",
                           "bulk_velocity_in_100_m_s", "log_microturbulent_sigma", "log_background_temperature"],
            "values": np.asarray(gradient).tolist(),
            "directional_ad": direction_ad,
            "directional_fd_independent": direction_reference,
            "relative_error": derivative_error,
        },
        "timing_seconds": {
            "forward_first_including_compile": first_forward, "forward_warm_median": forward,
            "value_and_gradient_first_including_compile": first_reverse, "value_and_gradient_warm_median": reverse,
        },
        "checks": {
            "both_transitions_full_iquv_emission_and_absorption_match": max_error < 2e-8,
            "both_backgrounds_integrated_doublet_ratios_match": (
                summary["integrated_1667_over_1665_max_abs_ratio_error"] < 2e-8),
            "the_cloud_reaches_finite_optical_depth": bool(tau[1].max() > 0.9),
            "faint_background_emission_and_bright_background_absorption": bool(
                np.all(actual[:, 0, ..., 0].max(axis=(1, 2, 3)) > 0)
                and np.all(actual[:, 1, ..., 0].min(axis=(1, 2, 3)) < 0)),
            "optically_thin_approximation_materially_changes_the_spectra": bool(
                np.min(summary["thin_peak_normalized_i_error_by_line_background"]) > 0.1),
            "joint_directional_ad_matches_independent_reference": derivative_error < 2e-6,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "oh_observation_data.npz", velocity_m_s=VELOCITY_M_S,
        frequencies_hz=frequencies, contrast_iquv=actual, reference_contrast_iquv=expected,
        optical_depth=tau, thin_intensity=thin, background_temperatures_k=BACKGROUNDS_K,
    )
    if plot:
        from plot_oh import save_oh_figure

        save_oh_figure(
            output_dir / "oh_diagnostics.png", VELOCITY_M_S, actual, expected, tau,
            BACKGROUNDS_K, rest_frequencies,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gas", type=Path, required=True, help="POLARIS OH hyperfine gas catalog")
    parser.add_argument("--zeeman", type=Path, required=True, help="POLARIS OH hyperfine Zeeman catalog")
    parser.add_argument("--crop", type=Path, default=CATS_CROP)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.crop, args.gas, args.zeeman, args.output_dir, not args.no_plot)
    text = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "oh_observation_report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("OH checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
