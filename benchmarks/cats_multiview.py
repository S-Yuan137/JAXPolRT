"""Validate three molecular-cloud views on the same native 64^3 CATS volume."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from cats import BOLTZMANN_CONSTANT, CELL_LENGTH, HYDROGEN_MASS, LIGHT_SPEED, PARSEC, load_crop
from cats_scale_polarized import (
    reference_polarized_view,
    render_polarized_view,
)
from cats_scale_reference import reference_cameras
from cats_scale_resolution import coarsen_cloud, resolution_metrics
from co_catalog import load_co_catalog
from co_nonlte import BACKGROUND_K, CO_ABUNDANCE, ESCAPE_LENGTH_M, LEVELS, MICRO_SIGMA_M_S, _camera, _excitation
from jaxpolrt import planck_nu
from oh_zeeman import MICRO_SIGMA_M_S as OH_MICRO_SIGMA_M_S, load_oh_catalog


NATIVE_SIZE = 64
CHANNELS = 113
CAMERA_BATCH_SIZE = 8
SAMPLED_RAY_STRIDE = 8
CAMERA_AXES = ((1, 2, 0), (2, 0, 1), (0, 1, 2))
VIEW_NAMES = ("+x", "+y", "+z")
VELOCITY_M_S = np.linspace(-1450, 2150, CHANNELS)
ACTIVE = np.zeros(10)


def _orient(field, axes, vector=False):
    if vector:
        return field.transpose((*axes, 3))[..., list(axes)]
    return field.transpose((*axes, *range(3, field.ndim)))


def _field_rotation(field, angle):
    bx, by, bz = jnp.moveaxis(field, -1, 0)
    cosine, sine = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack((cosine * bx + sine * bz, by, -sine * bx + cosine * bz), axis=-1)


def _make_forward(catalog, oh_line, energies, weights, mass, co_channels, oh_channels):
    co_frequencies, co_offsets = co_channels
    oh_frequencies, oh_offsets = oh_channels

    @jax.jit
    def predict(parameters, density, temperature, velocity, field, unresolved_variance, cell_length):
        density_scale, abundance, heating, escape, co_micro_scale = jnp.exp(parameters[:5])
        hydrogen = density * density_scale / (2.8 * HYDROGEN_MASS)
        n_co = hydrogen * CO_ABUNDANCE * abundance
        kinetic = temperature * heating
        co_micro = MICRO_SIGMA_M_S * co_micro_scale
        co_escape_micro = jnp.sqrt(co_micro**2 + unresolved_variance.mean(axis=-1))
        shifted_velocity = velocity + 100 * parameters[5]
        field = _field_rotation(field, parameters[9])

        def solve_plane(inputs):
            h2, molecules, gas_temp, micro = inputs
            return _excitation(catalog, h2, molecules, gas_temp, ESCAPE_LENGTH_M * escape, micro)

        # The common excitation is solved once. Mapping planes also bounds
        # the population Jacobian workspace for the implicit derivative.
        excitation = lax.map(jax.checkpoint(solve_plane), (hydrogen, n_co, kinetic, co_escape_micro))
        populations = n_co[..., None] * excitation.fractions

        def view_inputs(axes):
            return (
                _orient(density, axes), _orient(temperature, axes), _orient(kinetic, axes),
                _orient(velocity, axes, vector=True), _orient(shifted_velocity, axes, vector=True),
                _orient(field, axes, vector=True), _orient(unresolved_variance, axes, vector=True)[..., 2],
                _orient(populations, axes),
            )

        selections = tuple(lambda axes=axes: view_inputs(axes) for axes in CAMERA_AXES)

        def camera(view):
            rho, gas_temp, gas_kinetic, speed, shifted, magnetic, variance, level_populations = lax.switch(view, selections)
            co = _camera(
                catalog, co_frequencies, level_populations, gas_kinetic, shifted[..., 2],
                jnp.sqrt(co_micro**2 + variance), CAMERA_BATCH_SIZE, cell_length_m=cell_length,
                frequency_offsets_hz=co_offsets,
            )
            # The polarized renderer applies the same fractional change to
            # the microturbulent component only, leaving subgrid variance fixed.
            oh_micro = jnp.sqrt(OH_MICRO_SIGMA_M_S**2 + variance / co_micro_scale**2)
            dust, oh = render_polarized_view(
                rho, gas_temp, speed, magnetic, cell_length, oh_line, energies, weights,
                mass, oh_frequencies, parameters[:9], micro_sigma_m_s=oh_micro,
                oh_frequency_offsets_hz=oh_offsets,
            )
            return co, dust, oh

        cubes = lax.map(jax.checkpoint(camera), jnp.arange(len(CAMERA_AXES)))
        return cubes, populations, excitation.converged, excitation.iterations, excitation.relative_balance_error

    return predict


def _brightness_factor(frequencies):
    return LIGHT_SPEED**2 / (2 * BOLTZMANN_CONSTANT * frequencies**2)


def _make_observable(co_frequencies, oh_frequencies):
    co_to_k = _brightness_factor(co_frequencies)
    oh_to_k = _brightness_factor(oh_frequencies)
    dust_unit = np.asarray(planck_nu(LIGHT_SPEED / np.array([450e-6, 850e-6]), 20.0))
    window = 0.3 + np.exp(-0.5 * ((VELOCITY_M_S - 475) / 700)**2)

    def observable(cubes):
        co, dust, oh = cubes
        co_brightness = co * (co_to_k * window)[..., None, None] / 10
        oh_brightness = oh * (oh_to_k * window)[..., None, None, None]
        continuum = dust / dust_unit[None, :, None, None, None]
        return (
            (co_brightness**2).mean() + ((oh_brightness[..., 0] / 2)**2).mean()
            + ((oh_brightness[..., 3] / 0.04)**2).mean()
            + (continuum[..., 0]**2).mean() + 20 * (continuum[..., 1:3]**2).mean()
        )

    return observable


def _timed(function, *args):
    start = perf_counter()
    output = jax.block_until_ready(function(*args))
    return output, perf_counter() - start


def _prepare_executable(function, *args):
    start = perf_counter()
    executable = function.lower(*args).compile()
    return executable, perf_counter() - start


def _temporary_memory(executable):
    stats = executable.memory_analysis()
    return None if stats is None else stats.temp_size_in_bytes


def _peak_errors(candidate, reference, axes):
    delta = np.max(np.abs(candidate - reference), axis=axes)
    peak = np.max(np.abs(reference), axis=axes)
    return delta / np.maximum(peak, np.finfo(np.float64).tiny)


def _polarized_reference(cube, cell_length, line, energies, weights, mass, frequencies):
    density, temperature, velocity, field, _ = cube
    dust, oh, tau = [], [], []
    for axis in CAMERA_AXES:
        continuum, spectra, depth = reference_polarized_view(
            _orient(density, axis), _orient(temperature, axis), _orient(velocity, axis, vector=True),
            _orient(field, axis, vector=True), cell_length, line, energies, weights, mass, frequencies,
            sample_step=SAMPLED_RAY_STRIDE,
        )
        dust.append(continuum)
        oh.append(spectra)
        tau.append(depth)
    return np.stack(dust), np.stack(oh), np.stack(tau)


def _summarize_science(cubes, co_frequencies, oh_frequencies, co_tau, oh_tau):
    co, dust, oh = cubes
    co_brightness = co * _brightness_factor(co_frequencies)[..., None, None]
    integrated = np.trapezoid(co_brightness, VELOCITY_M_S / 1000, axis=2)
    dust_fraction = np.hypot(dust[..., 1], dust[..., 2]) / dust[..., 0]
    oh_brightness = oh * _brightness_factor(oh_frequencies)[:, None, None, None]
    return {
        "co_peak_camera_tau": co_tau.max(axis=(2, 3, 4)).tolist(),
        "co_median_integrated_2_1_over_1_0": np.median(integrated[:, 1] / integrated[:, 0], axis=(1, 2)).tolist(),
        "dust_median_linear_polarization_fraction": np.median(dust_fraction, axis=(2, 3)).tolist(),
        "oh_sampled_rays_peak_scalar_tau": oh_tau.max(axis=(1, 2, 3)).tolist(),
        "oh_peak_absolute_v_brightness_k": np.abs(oh_brightness[..., 3]).max(axis=(1, 2, 3)).tolist(),
    }


def _spectral_integration_error(coarser, finer):
    # Form integrated maps from the same native cloud and population field.
    # Only the sampling of the emergent spectrum changes.
    fine_velocity = np.linspace(VELOCITY_M_S[0], VELOCITY_M_S[-1], 2 * CHANNELS - 1)
    base_integral = np.trapezoid(coarser, VELOCITY_M_S, axis=2)
    fine_integral = np.trapezoid(finer, fine_velocity, axis=2)
    return _peak_errors(base_integral, fine_integral, axes=(2, 3))


def benchmark(args):
    catalog = load_co_catalog(args.co_catalog, levels=LEVELS)
    oh_lines, energies, weights, mass = load_oh_catalog(args.oh_gas, args.oh_zeeman)
    oh_line = oh_lines[1]
    density, field, velocity = load_crop(args.crop)
    if density.shape != (NATIVE_SIZE,) * 3:
        raise ValueError("M12 needs the native centered 64^3 CATS crop")
    temp = 20.0 - 11.0 * (np.arange(NATIVE_SIZE) + 0.5) / NATIVE_SIZE
    temp = np.broadcast_to(temp, density.shape)
    native = coarsen_cloud(density, temp, velocity, field, 1)
    velocity_fraction = VELOCITY_M_S / LIGHT_SPEED
    co_rest = catalog.frequency_hz[:2, None]
    co_offsets = co_rest * velocity_fraction
    oh_offsets = oh_line.frequency_hz * velocity_fraction
    co_frequencies = co_rest + co_offsets
    oh_frequencies = oh_line.frequency_hz + oh_offsets
    run = _make_forward(
        catalog, oh_line, energies, weights, mass,
        (co_frequencies, co_offsets), (oh_frequencies, oh_offsets),
    )
    observable = _make_observable(co_frequencies, oh_frequencies)
    adjoint = jax.jit(jax.value_and_grad(lambda params, *state: observable(run(params, *state)[0])))
    native_args = tuple(jax.device_put(value) for value in (*native, CELL_LENGTH))
    forward, forward_compile = _prepare_executable(run, ACTIVE, *native_args)
    (cubes_device, pops, converged, iterations, balance), first_forward = _timed(forward, ACTIVE, *native_args)
    warmed_forward = median(_timed(forward, ACTIVE, *native_args)[1] for _ in range(args.repeats))
    differentiate, reverse_compile = _prepare_executable(adjoint, ACTIVE, *native_args)
    (value, derivative), first_reverse = _timed(differentiate, ACTIVE, *native_args)
    warmed_reverse = median(_timed(differentiate, ACTIVE, *native_args)[1] for _ in range(args.repeats))

    direction = np.array([0.13, -0.11, 0.09, 0.22, -0.16, 0.17, -0.21, 0.23, -0.18, 0.28])
    step = 2e-4
    plus = observable(forward(step * direction, *native_args)[0])
    minus = observable(forward(-step * direction, *native_args)[0])
    finite_difference = float((plus - minus) / (2 * step))
    ad_direction = float(np.asarray(derivative) @ direction)
    adjoint_error = abs(ad_direction - finite_difference) / abs(finite_difference)
    native_cubes = tuple(map(np.asarray, cubes_device))
    resolutions = {}
    for factor in (4, 2):
        state = coarsen_cloud(density, temp, velocity, field, factor)
        coarse_cubes, _, coarse_converged, _, _ = run(ACTIVE, *state, CELL_LENGTH * factor)
        coarse_cubes = tuple(map(np.asarray, coarse_cubes))
        size = NATIVE_SIZE // factor
        resolutions[str(size)] = resolution_metrics(*coarse_cubes, *native_cubes)
        resolutions[str(size)]["all_cells_converged"] = bool(np.all(coarse_converged))

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    reference_co, co_tau, external = reference_cameras(
        catalog, co_frequencies, np.asarray(pops), temp, velocity, cell_length_m=CELL_LENGTH,
        micro_sigma_m_s=MICRO_SIGMA_M_S, background_k=BACKGROUND_K,
        radmc3d=args.radmc3d, catalog_path=args.co_catalog, workdir=output / "radmc3d",
    )
    reference_dust, reference_oh, oh_tau = _polarized_reference(native, CELL_LENGTH, oh_line, energies, weights, mass, oh_frequencies)
    co, dust, oh = native_cubes
    co_error = _peak_errors(co, reference_co, axes=(2, 3, 4))
    dust_error = _peak_errors(dust[..., :3], reference_dust[..., :3], axes=(2, 3))
    oh_error = _peak_errors(oh[:, :, ::SAMPLED_RAY_STRIDE, ::SAMPLED_RAY_STRIDE], reference_oh, axes=(1, 2, 3))
    refined_velocity = np.linspace(VELOCITY_M_S[0], VELOCITY_M_S[-1], 2 * CHANNELS - 1)
    refined_frequencies = catalog.frequency_hz[:2, None] * (1 + refined_velocity / LIGHT_SPEED)
    co_refined, _, _ = reference_cameras(
        catalog, refined_frequencies, np.asarray(pops), temp, velocity, cell_length_m=CELL_LENGTH,
        micro_sigma_m_s=MICRO_SIGMA_M_S, background_k=BACKGROUND_K,
    )
    spectral_error = _spectral_integration_error(
        reference_co * _brightness_factor(co_frequencies)[..., None, None],
        co_refined * _brightness_factor(refined_frequencies)[..., None, None],
    )
    del co_refined

    with args.crop.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "native_shape_xyz": list(density.shape),
        "crop_sha256": digest,
        "camera_views": list(VIEW_NAMES),
        "camera_xyz_axes_in_world_indices": [list(axes) for axes in CAMERA_AXES],
        "native_cell_size_pc": CELL_LENGTH / PARSEC,
        "side_pc": NATIVE_SIZE * CELL_LENGTH / PARSEC,
        "channels_per_line": CHANNELS,
        "refined_quadrature_channels": 2 * CHANNELS - 1,
        "oh_rest_frequency_hz": oh_line.frequency_hz,
        "co_rest_frequencies_hz": catalog.frequency_hz[:2].tolist(),
        "dust_bands_um": [450, 850],
        "oh_reference_spatial_stride": SAMPLED_RAY_STRIDE,
        "co_peak_normalized_error": co_error.tolist(),
        "dust_iqu_peak_normalized_error": dust_error.tolist(),
        "oh_sampled_iquv_peak_normalized_error": oh_error.tolist(),
        "co_integrated_brightness_frequency_refinement_peak_normalized_error": spectral_error.tolist(),
        "spatial_resolution_against_area_averaged_native": resolutions,
        "science": _summarize_science(native_cubes, co_frequencies, oh_frequencies, co_tau, oh_tau),
        "gradient": {
            "parameters": ["log_density", "log_co_abundance", "log_temperature", "log_escape_length",
                           "log_micro_sigma", "bulk_velocity_in_100_m_s", "log_field_strength",
                           "log_oh_abundance", "log_dust_opacity", "field_rotation_around_world_y_rad"],
            "value": float(value),
            "values": np.asarray(derivative).tolist(),
            "directional_ad": ad_direction,
            "directional_fd": finite_difference,
            "directional_relative_error": adjoint_error,
        },
        "co_excitation_maximum_iterations": int(np.max(iterations)),
        "co_excitation_maximum_relative_balance_error": float(np.max(balance)),
        "runtime": {
            "synchronized_warm_repeats": args.repeats,
            "forward_compile_seconds": forward_compile,
            "forward_first_execution_seconds": first_forward,
            "forward_warm_median_seconds": warmed_forward,
            "value_and_gradient_compile_seconds": reverse_compile,
            "value_and_gradient_first_execution_seconds": first_reverse,
            "value_and_gradient_warm_median_seconds": warmed_reverse,
            "forward_compiler_temporary_bytes": _temporary_memory(forward),
            "value_and_gradient_compiler_temporary_bytes": _temporary_memory(differentiate),
        },
        "checks": {
            "all_views_and_all_native_co_populations_converged": bool(
                np.all(converged) and np.max(balance) < 1e-8
                and all(entry["all_cells_converged"] for entry in resolutions.values())),
            "both_co_lines_every_pixel_matches_independent_transport": bool(np.max(co_error) < 2e-8),
            "dust_iqu_every_pixel_matches_independent_transport": bool(np.max(dust_error) < 2e-8),
            "signed_oh_iquv_sampled_rays_match_independent_transport": bool(np.max(oh_error) < 2e-8),
            "resolved_co_spectrum_quadrature": bool(np.max(spectral_error) < 0.003),
            "multiview_observable_gradient_passes_centered_difference": adjoint_error < 2e-6,
        },
    }
    if external is not None:
        external_error = _peak_errors(co, external, axes=(2, 3, 4))
        report["radmc3d_width_matched_peak_normalized_error"] = external_error.tolist()
        report["checks"]["radmc3d_matches_all_six_co_cubes_with_fixed_populations"] = bool(np.max(external_error) < 2e-4)
    if not args.no_data:
        np.savez_compressed(
            output / "cats_multiview_data.npz", velocity_toward_observer_m_s=VELOCITY_M_S,
            co_frequencies_hz=co_frequencies, oh_frequencies_hz=oh_frequencies,
            co_intensity_si=co, co_reference_si=reference_co, dust_iquv_si=dust, dust_reference_si=reference_dust,
            oh_iquv_si=oh, oh_reference_si=reference_oh, oh_reference_stride=SAMPLED_RAY_STRIDE,
        )
    if not args.no_plot:
        from plot_cats_scale import save_cats_scale_figure

        save_cats_scale_figure(
            output / "cats_multiview_diagnostics.png", VELOCITY_M_S, co_frequencies, oh_frequencies, co, dust, oh,
            co_reference=reference_co, oh_reference=reference_oh, polarized_sample_step=SAMPLED_RAY_STRIDE,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, required=True)
    parser.add_argument("--co-catalog", type=Path, required=True)
    parser.add_argument("--oh-gas", type=Path, required=True)
    parser.add_argument("--oh-zeeman", type=Path, required=True)
    parser.add_argument("--radmc3d", help="Optional RADMC-3D executable for all six CO cubes")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, help="Number of synchronized warmed repeats")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-data", action="store_true", help="Skip writing the cube archive")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args)
    text = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "cats_multiview_report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("M12 checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
