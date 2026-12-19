"""Check overlapping CN Zeeman lines and magneto-optical transfer."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from anomalous_catalog import POLARIS_REVISION, load_anomalous_catalog
from anomalous_reference import reference_anomalous_spectrum
from cats import (
    BOLTZMANN_CONSTANT, CATS_CROP, CELL_LENGTH, HYDROGEN_MASS, LIGHT_SPEED, PARSEC,
    PLANCK_CONSTANT, load_crop,
)
from jaxpolrt import (
    lte_line_integrated_extinction, planck_nu, render_zeeman_pattern, zeeman_pattern_coefficients,
)
from jaxpolrt.molecular import gaussian_doppler_offsets
from jaxpolrt.stokes import _formal_solve_rays


CN_ABUNDANCE = 1e-8
CATS_DENSITY_SCALE = 100.0
# The dense CN scene preserves the base crop's Alfvén speed before
# applying any additional --cats-field-scale perturbation.
CATS_FIELD_SCALE = np.sqrt(CATS_DENSITY_SCALE)
RAY_STRIDE = 4
POLARIZED_FRACTION = 0.08
CONTINUUM_T_K = 12.0
CONTINUUM_DILUTION = 0.65
FIELD_UNIT_T = 1e-8
ZERO = np.zeros(8)


class Scene(NamedTuple):
    hydrogen_m3: np.ndarray
    temperature_k: np.ndarray
    velocity_m_s: np.ndarray
    field_t: np.ndarray
    micro_sigma_m_s: np.ndarray | float
    length_m: np.ndarray | float


def _scene_inputs(scene, parameters, xp):
    scales = xp.exp(parameters)
    bx, by, bz = xp.moveaxis(scene.field_t * scales[2], -1, 0)
    cosine, sine = xp.cos(parameters[3]), xp.sin(parameters[3])
    field = xp.stack((bx * cosine - by * sine, bx * sine + by * cosine, bz), axis=-1)
    field = field + FIELD_UNIT_T * parameters[7] * xp.array([0.35, -0.21, 0.81])
    return (
        CN_ABUNDANCE * scene.hydrogen_m3 * scales[0], scene.temperature_k * scales[1],
        scene.velocity_m_s + 100 * parameters[5], field, scene.micro_sigma_m_s * scales[4],
    )


def _planck_numpy(frequency, temperature):
    numerator = 2 * PLANCK_CONSTANT * frequency**3 / LIGHT_SPEED**2
    return numerator / np.expm1(PLANCK_CONSTANT * frequency / (BOLTZMANN_CONSTANT * temperature))


def _boundary(frequency, angle, xp):
    planck = _planck_numpy if xp is np else planck_nu
    compact = CONTINUUM_DILUTION * planck(frequency, CONTINUUM_T_K)
    polarized = POLARIZED_FRACTION * compact
    return xp.stack((
        compact + planck(frequency, 2.725), polarized * xp.cos(2 * angle),
        polarized * xp.sin(2 * angle), xp.zeros_like(compact),
    ), axis=-1)


def _observations(catalog, scene, frequency, frequency_offset):
    lines = catalog.transitions
    rest = np.array([line.frequency_hz for line in lines])
    shifts = np.stack([line.component_shifts_hz_t for line in lines])
    weights = np.stack([line.component_weights for line in lines])
    damping = np.array([line.radiative_hwhm_hz for line in lines])
    frequency_grid = frequency.reshape((-1,) + (1,) * scene.hydrogen_m3.ndim)
    # Subtract the catalog line separation on the host before transferring the grid to JAX.
    rest_offset = rest - rest.mean()
    channel_from_rest = (frequency_offset[:, None] - rest_offset).reshape(frequency_grid.shape + (rest.size,))
    incident_shape = (frequency.size,) + (1,) * (scene.hydrogen_m3.ndim - 1) + (4,)

    def predict(parameters, *, dispersion=True, select=(1, 1), dense=False):
        density, temperature, toward, field, micro = _scene_inputs(scene, parameters, jnp)
        strength = jnp.stack([
            lte_line_integrated_extinction(
                density, temperature, catalog.energies_k, catalog.weights, line.upper,
                line.lower, line.frequency_hz, line.einstein_a_s,
            )
            for line in lines
        ], axis=-1) * jnp.asarray(select)
        doppler_offset, sigma = gaussian_doppler_offsets(
            rest, toward[..., None], temperature[..., None], catalog.mass_kg, jnp.asarray(micro)[..., None],
        )
        detuning = channel_from_rest - doppler_offset
        incident = _boundary(frequency, 0.36 + parameters[6], jnp).reshape(incident_shape)
        arguments = (frequency_grid, None, sigma, strength, field, shifts, weights, temperature)
        if dense:
            matrix, emissivity = zeeman_pattern_coefficients(
                *arguments, damping_hz=damping, dispersion=dispersion, detuning_hz=detuning,
            )
            return _formal_solve_rays(matrix, emissivity, scene.length_m, incident)
        return render_zeeman_pattern(
            *arguments, scene.length_m, damping_hz=damping, stokes_in=incident, dispersion=dispersion,
            detuning_hz=detuning,
        )

    def reference(parameters, *, dispersion=True, select=(1, 1)):
        density, temperature, toward, field, micro = _scene_inputs(scene, parameters, np)
        energies, statistical_weights = catalog.energies_k, catalog.weights
        populations = statistical_weights * np.exp(-energies / temperature[..., None])
        populations /= populations.sum(axis=-1, keepdims=True)
        strengths = []
        for line in lines:
            nu = line.frequency_hz
            net = (
                populations[..., line.lower] * statistical_weights[line.upper] / statistical_weights[line.lower]
                * -np.expm1(-PLANCK_CONSTANT * nu / (BOLTZMANN_CONSTANT * temperature))
            )
            strengths.append(line.einstein_a_s * LIGHT_SPEED**2 * density * net / (8 * np.pi * nu**2))
        strength = np.stack(strengths, axis=-1) * np.asarray(select)
        center = (1 + toward[..., None] / LIGHT_SPEED) * rest
        sigma = np.sqrt(BOLTZMANN_CONSTANT * temperature / catalog.mass_kg + micro**2)[..., None] * rest / LIGHT_SPEED
        incident = _boundary(frequency, 0.36 + parameters[6], np)
        return reference_anomalous_spectrum(
            frequency, center, sigma, damping, strength, field, shifts, weights,
            temperature, scene.length_m, stokes_in=incident, dispersion=dispersion,
        )

    return predict, reference


def _physical_scenes(rest, crop, *, cats_field_scale=1.0):
    rest_offset = rest - rest.mean()
    # A receding warm rear layer in transition 15 overlaps an approaching
    # cool foreground in transition 14. The extra 55 m/s offsets their peaks.
    speed = -LIGHT_SPEED * rest_offset[::-1] / rest[::-1]
    speed[1] += 55.0
    overlap = Scene(
        np.array([2e10, 6e10]), np.array([22.0, 12.0]), speed,
        1e-10 * np.array([[130.0, 85.0, 150.0], [-105.0, 155.0, -120.0]]),
        np.array([90.0, 100.0]), np.array([0.12, 0.07]) * PARSEC,
    )
    center_offsets = np.sort(np.append(rest_offset + rest * (speed / LIGHT_SPEED), 0.0))
    windows = np.linspace(-0.64e6, 0.64e6, 129)
    blended_offset = (center_offsets[:, None] + windows).ravel()

    mass_density, magnetic, velocity = load_crop(crop)
    indices = (slice(None, None, RAY_STRIDE),) * 2
    density = mass_density[indices] * CATS_DENSITY_SCALE
    depth = (np.arange(density.shape[-1]) + 0.5) / density.shape[-1]
    cats = Scene(
        density / (2.8 * HYDROGEN_MASS), np.broadcast_to(18 - 7 * depth, density.shape),
        velocity[indices][..., 2], magnetic[indices] * CATS_FIELD_SCALE * cats_field_scale, 85.0, CELL_LENGTH,
    )
    cats_offset = (rest_offset[:, None] + windows).ravel()
    return overlap, blended_offset, cats, cats_offset


def _error(actual, reference, contrast):
    axes = tuple(range(reference.ndim - 1))
    peak = np.max(np.abs(contrast), axis=axes)
    return np.max(np.abs(actual - reference), axis=axes) / np.maximum(peak, np.finfo(float).tiny)


def _measure(function, *args):
    start = perf_counter()
    value = jax.block_until_ready(function(*args))
    return value, perf_counter() - start


def _catalog_splittings(catalog):
    separation = []
    for line in catalog.transitions:
        centroids = np.sum(line.component_weights * line.component_shifts_hz_t, axis=-1)
        separation.append(float((centroids[1] - centroids[2]) * 1e-10))
    # The strongest line's dimensionless anomaly coefficients in the
    # convention of Lankhaar & Teague (2023), Table 1 and Appendix A.
    line = catalog.transitions[-1]
    centroid_plus = np.sum(line.component_weights[1] * line.component_shifts_hz_t[1])
    second_moments = np.sum(line.component_weights * line.component_shifts_hz_t**2, axis=-1)
    pi, sigma = second_moments[:2] / centroid_plus**2
    return separation, [float(pi + sigma), float(pi - sigma)]


def _performance(predict, objective):
    fast = jax.jit(predict)
    dense = jax.jit(lambda p: predict(p, dense=True))
    fast_gradient = jax.jit(jax.value_and_grad(lambda p: objective(fast(p))))
    dense_gradient = jax.jit(jax.value_and_grad(lambda p: objective(dense(p))))
    results, outputs = {}, []
    for label, forward, reverse in (("structured", fast, fast_gradient), ("augmented", dense, dense_gradient)):
        (spectrum, first), ((_, derivative), first_reverse) = _measure(forward, ZERO), _measure(reverse, ZERO)
        forward_time = median(_measure(forward, ZERO)[1] for _ in range(3))
        reverse_time = median(_measure(reverse, ZERO)[1] for _ in range(3))
        forward_memory = forward.lower(ZERO).compile().memory_analysis()
        reverse_memory = reverse.lower(ZERO).compile().memory_analysis()
        results[label] = {
            "forward_first_seconds": first, "value_and_gradient_first_seconds": first_reverse,
            "forward_warm_median_seconds": forward_time, "value_and_gradient_warm_median_seconds": reverse_time,
            "forward_compiler_temporary_bytes": None if forward_memory is None else forward_memory.temp_size_in_bytes,
            "reverse_compiler_temporary_bytes": None if reverse_memory is None else reverse_memory.temp_size_in_bytes,
        }
        outputs.append((np.asarray(spectrum), np.asarray(derivative)))
    return results, outputs[0], outputs[1]


def _cn_scenes(crop, gas, zeeman, cats_field_scale):
    catalog = load_anomalous_catalog(gas, zeeman, transition_ids=(14, 15))
    rest = np.array([line.frequency_hz for line in catalog.transitions])
    overlap, offsets, cats, cats_offsets = _physical_scenes(rest, crop, cats_field_scale=cats_field_scale)
    return catalog, rest, overlap, offsets, cats, cats_offsets


def _cats_inputs(crop, cats, channel_count, cats_field_scale):
    return {
        "crop_sha256": hashlib.sha256(Path(crop).read_bytes()).hexdigest(),
        "ray_grid_shape": list(cats.hydrogen_m3.shape),
        "channel_count": channel_count,
        "ray_stride": RAY_STRIDE,
        "density_scale_relative_to_original_fixture": CATS_DENSITY_SCALE,
        "magnetic_field_scale_relative_to_dense_scene": cats_field_scale,
        "magnetic_field_scale_relative_to_original_fixture": CATS_FIELD_SCALE * cats_field_scale,
    }


def benchmark(crop, gas, zeeman, output_dir, plot, *, cats_field_scale=1.0):
    catalog, rest, overlap, frequency_offsets, cats, cats_frequency_offsets = _cn_scenes(
        crop, gas, zeeman, cats_field_scale,
    )
    frequencies = rest.mean() + frequency_offsets
    cats_frequencies = rest.mean() + cats_frequency_offsets
    predict, reference = _observations(catalog, overlap, frequencies, frequency_offsets)
    cats_predict, cats_reference = _observations(catalog, cats, cats_frequencies, cats_frequency_offsets)
    incident = _boundary(frequencies, 0.36, np)
    cats_incident = _boundary(cats_frequencies, 0.36, np)[:, None, None, :]
    physical_scale = _planck_numpy(rest.mean(), 12.0) * np.array([1.0, 0.12, 0.12, 0.001])

    def objective(spectrum):
        scaled = spectrum / physical_scale
        coordinate = np.linspace(-1, 1, spectrum.shape[0])
        window = 0.55 + np.exp(-0.5 * ((coordinate - 0.11) / 0.23)**2)
        weight = window.reshape((-1,) + (1,) * (spectrum.ndim - 2))
        power = (scaled**2 * np.array([1.0, 1.2, 0.65, 0.9])).sum(axis=-1)
        return ((power + 0.08 * scaled[..., 3]) * weight).mean() / 4

    nominal = np.asarray(jax.jit(predict)(ZERO))
    expected, tau = reference(ZERO)
    no_dispersion = np.asarray(jax.jit(lambda p: predict(p, dispersion=False))(ZERO))
    no_dispersion_reference, _ = reference(ZERO, dispersion=False)
    line1 = np.asarray(jax.jit(lambda p: predict(p, select=(1, 0)))(ZERO))
    line2 = np.asarray(jax.jit(lambda p: predict(p, select=(0, 1)))(ZERO))
    overlap_mask = np.abs(frequency_offsets) < 0.35e6
    contrast = nominal - incident
    overlap_error = _error(nominal, expected, expected - incident)
    no_dispersion_error = _error(no_dispersion, no_dispersion_reference, no_dispersion_reference - incident)
    omitted = _error(no_dispersion[overlap_mask], nominal[overlap_mask], contrast[overlap_mask])
    reference_difference = (expected - no_dispersion_reference)[overlap_mask, 1:]
    dispersion_delta_error = _error(
        (nominal - no_dispersion)[overlap_mask, 1:], reference_difference, reference_difference,
    )
    independent_sum = line1 + line2 - incident
    blend_error = _error(independent_sum[overlap_mask], nominal[overlap_mask], contrast[overlap_mask])
    rj_k = LIGHT_SPEED**2 / (2 * BOLTZMANN_CONSTANT * frequencies**2)
    delta_brightness = np.max(np.abs((nominal - no_dispersion) * rj_k[:, None])[overlap_mask], axis=0)

    derivative = np.asarray(jax.jit(jax.grad(lambda p: objective(predict(p))))(ZERO))
    direction = np.array([0.14, -0.11, 0.23, 0.19, -0.17, 0.08, 0.21, -0.16])
    step = 2e-4

    def directional_check(gradient, independent_spectrum):
        forward = objective(independent_spectrum(step * direction)[0])
        backward = objective(independent_spectrum(-step * direction)[0])
        finite_difference = (forward - backward) / (2 * step)
        ad = gradient @ direction
        return float(ad), float(finite_difference), float(abs(ad - finite_difference) / abs(finite_difference))

    ad, finite_difference, ad_error = directional_check(derivative, reference)

    magnetic_predict, magnetic_reference = _observations(
        catalog, overlap._replace(field_t=np.zeros_like(overlap.field_t)), frequencies, frequency_offsets,
    )
    axis = np.zeros_like(ZERO)
    axis[-1] = 1
    _, zero_tangent = jax.jvp(jax.jit(magnetic_predict), (ZERO,), (axis,))
    weak_step = 0.003
    zero_fd = (
        magnetic_reference(weak_step * axis)[0] - magnetic_reference(-weak_step * axis)[0]
    ) / (2 * weak_step)
    zero_tangent = np.asarray(zero_tangent)
    zero_error = _error(zero_tangent[:, 1:], zero_fd[:, 1:], zero_fd[:, 1:])

    runtime, (cats_actual, cats_gradient), (cats_dense, cats_dense_gradient) = _performance(cats_predict, objective)
    cats_expected, cats_tau = cats_reference(ZERO)
    cats_ad, cats_difference, cats_ad_error = directional_check(cats_gradient, cats_reference)
    cats_error = _error(cats_actual, cats_expected, cats_expected - cats_incident)
    structured_error = _error(cats_actual, cats_dense, cats_dense - cats_incident)
    structured_derivative_error = np.linalg.norm(cats_gradient - cats_dense_gradient) / np.linalg.norm(cats_dense_gradient)
    centroid_separation, anomaly_moments = _catalog_splittings(catalog)
    report = {
        "jax": jax.__version__, "backend": jax.default_backend(),
        "polaris_catalog_revision": POLARIS_REVISION,
        "gas_catalog_sha256": hashlib.sha256(gas.read_bytes()).hexdigest(),
        "zeeman_catalog_sha256": hashlib.sha256(zeeman.read_bytes()).hexdigest(),
        "reference_method": "SciPy wofz, projected dipole coherencies and layer-by-layer DOP853 integration",
        "references": {
            "cn_centroid_separations": "https://doi.org/10.1051/0004-6361/201935459",
            "cn_anomalous_moments": "https://doi.org/10.1051/0004-6361/202345840",
            "voigt_rational_approximation": "https://doi.org/10.1137/0731077",
        },
        "rest_frequencies_hz": rest.tolist(),
        "natural_hwhm_hz": [line.radiative_hwhm_hz for line in catalog.transitions],
        "sigma_centroid_separation_hz_per_microgauss": centroid_separation,
        "cn_113490985_ghz_anomalous_moments_qbar_delta_q": anomaly_moments,
        "cn_abundance_per_h2": CN_ABUNDANCE,
        "compact_continuum_fractional_polarization": POLARIZED_FRACTION,
        "overlap": {
            "layer_velocities_toward_observer_m_s": overlap.velocity_m_s.tolist(),
            "layer_temperature_k": overlap.temperature_k.tolist(),
            "layer_h2_density_per_cm3": (overlap.hydrogen_m3 / 1e6).tolist(),
            "layer_field_xyz_microgauss": (overlap.field_t * 1e10).tolist(),
            "layer_lengths_pc": (overlap.length_m / PARSEC).tolist(),
            "peak_scalar_tau_in_overlap": float(tau[overlap_mask].max()),
            "full_iquv_peak_normalized_error": overlap_error.tolist(),
            "no_dispersion_iquv_peak_normalized_error": no_dispersion_error.tolist(),
            "omit_dispersion_peak_normalized_change_in_overlap": omitted.tolist(),
            "omit_dispersion_absolute_brightness_change_in_overlap_k_rj": delta_brightness.tolist(),
            "dispersion_quv_difference_matches_reference_peak_normalized_error": dispersion_delta_error.tolist(),
            "sum_independent_lines_peak_normalized_error_in_overlap": blend_error.tolist(),
        },
        "cats": {
            **_cats_inputs(crop, cats, cats_frequencies.size, cats_field_scale),
            "peak_scalar_tau": float(cats_tau.max()),
            "full_iquv_peak_normalized_error": cats_error.tolist(),
            "structured_vs_augmented_iquv_peak_normalized_error": structured_error.tolist(),
            "structured_vs_augmented_gradient_relative_l2_error": float(structured_derivative_error),
            "directional_ad": cats_ad,
            "directional_independent_fd": cats_difference,
            "directional_relative_error": cats_ad_error,
        },
        "gradient": {
            "parameters": ["log_cn_abundance", "log_temperature", "log_field_strength", "field_azimuth_rad",
                           "log_micro_sigma", "bulk_velocity_in_100_m_s", "continuum_angle_rad", "field_offset_scale"],
            "values": derivative.tolist(),
            "direction": direction.tolist(),
            "step": step,
            "directional_ad": float(ad),
            "directional_independent_fd": float(finite_difference),
            "directional_relative_error": float(ad_error),
            "zero_field_quv_derivative_peak_normalized_error": zero_error.tolist(),
        },
        "runtime": runtime,
        "checks": {
            "catalog_splittings_match_published_cn_centroids_and_moments": bool(
                np.max(np.abs(np.subtract(centroid_separation, [2.17, 0.56]))) < 0.015
                and np.max(np.abs(np.subtract(anomaly_moments, [4.27, -0.53]))) < 0.01),
            "real_blend_is_opaque_and_nonlinear": bool(tau[overlap_mask].max() > 1 and blend_error[0] > 0.05),
            "signed_dispersion_effect_matches_independently_resolved_quv": bool(
                np.max(np.abs(reference_difference)) > 1e-6 * physical_scale[0]
                and dispersion_delta_error.max() < 2e-5),
            "both_overlap_variants_match_independent_iquv": bool(max(overlap_error.max(), no_dispersion_error.max()) < 2e-7),
            "cats_ray_grid_matches_independent_iquv": bool(cats_error.max() < 2e-7),
            "full_directional_ad_matches_independent_reference": bool(ad_error < 3e-6),
            "cats_directional_ad_matches_independent_reference": bool(cats_ad_error < 3e-6),
            "weak_field_derivative_is_finite_and_correct_at_zero": bool(
                np.all(np.isfinite(zero_tangent)) and zero_error.max() < 1e-5),
            "structured_transfer_preserves_spectra_and_gradient": bool(
                structured_error.max() < 2e-7 and structured_derivative_error < 2e-8),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    velocity = (frequency_offsets / rest.mean()) * (LIGHT_SPEED / 1000)
    np.savez_compressed(
        output_dir / "anomalous_cn_data.npz", frequency_hz=frequencies, velocity_toward_observer_kms=velocity,
        stokes_si=nominal, reference_stokes_si=expected, no_dispersion_stokes_si=no_dispersion,
        line1_stokes_si=line1, line2_stokes_si=line2, boundary_stokes_si=incident, scalar_tau=tau,
        cats_frequency_hz=cats_frequencies, cats_stokes_si=cats_actual, cats_reference_stokes_si=cats_expected,
    )
    if plot:
        from plot_anomalous import save_anomalous_figure

        save_anomalous_figure(
            output_dir / "anomalous_cn_diagnostics.png", velocity, nominal, expected,
            no_dispersion, line1, line2, incident, 0.0,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gas", type=Path, required=True, help="POLARIS CN gas catalog")
    parser.add_argument("--zeeman", type=Path, required=True, help="POLARIS CN Zeeman catalog")
    parser.add_argument("--crop", type=Path, default=CATS_CROP)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cats-field-scale", type=float, default=1.0,
        help="field multiplier on the dense CN scene (default 1 gives 10 times the base CATS field)",
    )
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.cats_field_scale):
        parser.error("--cats-field-scale must be finite")
    jax.config.update("jax_enable_x64", True)
    report = benchmark(
        args.crop, args.gas, args.zeeman, args.output_dir, not args.no_plot, cats_field_scale=args.cats_field_scale,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "anomalous_cn_report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("CN checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
