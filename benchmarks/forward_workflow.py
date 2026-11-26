"""Run the packaged forward workflow and the matched CATS 64³ reference."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import fftconvolve

from cats import CELL_LENGTH, LIGHT_SPEED, PARSEC, load_crop
from cats_multiview import (
    ACTIVE, CHANNELS, NATIVE_SIZE, VELOCITY_M_S, _field_rotation, _make_forward, _make_observable,
)
from cats_scale_polarized import _dust_alignment, _dust_temperature
from cats_scale_resolution import coarsen_cloud
from co_catalog import load_co_catalog
from co_nonlte import BACKGROUND_K, CO_ABUNDANCE, ESCAPE_LENGTH_M, LEVELS, MICRO_SIGMA_M_S, OH2_FRACTION
from jaxpolrt import load_config, prepare_line_catalogs, render_forward
from oh_zeeman import MICRO_SIGMA_M_S as OH_MICRO_SIGMA_M_S, OH_ABUNDANCE, load_oh_catalog
from prototype import DICHROISM, FREQUENCY, OPACITY


LOS_AXES = ("-x", "-y", "-z")
BEAM_FWHM_ARCSEC = (24.0, 17.0)
BEAM_ANGLE_DEG = 18.0
BEAM_HALF_WIDTH = 5
DISTANCE_M = 140.0 * PARSEC
RECEIVER_EDGES = np.linspace(-1870.0, 1210.0, 18)


def _prefix(axis):
    return f"view_m{axis[1]}__"


def _model_fields(parameters, state):
    density, temperature, velocity, field, variance = state
    heating = jnp.exp(parameters[2])
    width_scale = jnp.exp(parameters[4])
    return {
        "density": density * jnp.exp(parameters[0]),
        "velocity": velocity + 100 * parameters[5],
        "magnetic_field": jnp.exp(parameters[6]) * _field_rotation(field, parameters[9]),
        "velocity_variance_m2_s2": variance,
        "temperature_k": temperature * heating,
        "dust_temperature_k": _dust_temperature(temperature) * heating,
        "dust_alignment": _dust_alignment(density / jnp.mean(density)),
        "co_abundance_per_h2": CO_ABUNDANCE * jnp.exp(parameters[1]),
        "co_micro_sigma_m_s": MICRO_SIGMA_M_S * width_scale,
        "co_escape_length_m": ESCAPE_LENGTH_M * jnp.exp(parameters[3]),
        "oh_abundance_per_h2": OH_ABUNDANCE * jnp.exp(parameters[7]),
        "oh_micro_sigma_m_s": OH_MICRO_SIGMA_M_S * width_scale,
    }


def _write_scene(args, fields):
    scene = args.output_dir / "cats_forward.toml"
    arrays = args.output_dir / "cats_fields_si.npz"
    products = args.output_dir / "cats_forward_products.npz"
    np.savez(arrays, **fields)
    toml = json.dumps
    scene.write_text(dedent(f"""\
        [input]
        format = "npz"
        path = {toml(arrays.name)}
        cell_size_m = {CELL_LENGTH}

        [dust]
        kappa_i_m2_kg = {toml(OPACITY.tolist())}
        kappa_p_m2_kg = {toml(DICHROISM.tolist())}

        [lines.co]
        mode = "escape_probability"
        catalog = {toml(str(args.co_catalog.resolve()))}
        levels = {LEVELS}
        transitions = [1, 2]
        escape_length_m = {ESCAPE_LENGTH_M}
        collider_fractions = {{ "2" = {1 - OH2_FRACTION}, "3" = {OH2_FRACTION} }}
        background_temperature_k = {BACKGROUND_K}

        [lines.oh]
        mode = "triplet"
        catalog = {toml(str(args.oh_gas.resolve()))}
        zeeman_catalog = {toml(str(args.oh_zeeman.resolve()))}
        transitions = [3]

        [observation]
        los_axes = {toml(LOS_AXES)}
        dust_frequencies_hz = {toml(FREQUENCY.ravel().tolist())}
        line_velocity_min_m_s = {-VELOCITY_M_S[-1]}
        line_velocity_max_m_s = {-VELOCITY_M_S[0]}
        line_channels = {CHANNELS}
        beam_fwhm_arcsec = {toml(BEAM_FWHM_ARCSEC)}
        beam_position_angle_deg = {BEAM_ANGLE_DEG}
        beam_half_width = {BEAM_HALF_WIDTH}
        distance_m = {DISTANCE_M}
        receiver_velocity_edges_m_s = {toml(RECEIVER_EDGES.tolist())}

        [run]
        output = {toml(products.name)}
        overwrite = true
        """), encoding="utf-8")
    return scene, products


def _contrast(products, prefix):
    return products[prefix + "_iquv"] - products[prefix + "_boundary_iquv"][..., None, None, :]


def _m12_cubes(products, stack):
    co, dust, oh = [], [], []
    for axis in LOS_AXES:
        prefix = _prefix(axis)
        dust.append(products[prefix + "dust_iquv"])
        # M12 orders channels by increasing velocity toward the observer.
        co.append(_contrast(products, prefix + "line_co")[:, ::-1, ..., 0])
        oh.append(_contrast(products, prefix + "line_oh")[0, ::-1])
    return stack(co), stack(dust), stack(oh)


def _normalized_peak_error(candidate, reference, reduce_axes=None):
    error = np.max(np.abs(candidate - reference), axis=reduce_axes)
    peak = np.max(np.abs(reference), axis=reduce_axes)
    return error / np.maximum(peak, np.finfo(np.float64).tiny)


def _beam_for_pixel_size(pixel_size):
    angle_rad = np.deg2rad(BEAM_ANGLE_DEG)
    pixel_angle_rad = pixel_size / DISTANCE_M
    sigma = np.deg2rad(np.asarray(BEAM_FWHM_ARCSEC) / 3600) / np.sqrt(8 * np.log(2))
    offsets = np.arange(-BEAM_HALF_WIDTH, BEAM_HALF_WIDTH + 1)
    x = offsets[:, None] * pixel_angle_rad[0]
    y = offsets[None, :] * pixel_angle_rad[1]
    major = np.cos(angle_rad) * x + np.sin(angle_rad) * y
    minor = -np.sin(angle_rad) * x + np.cos(angle_rad) * y
    weights = np.exp(-0.5 * ((major / sigma[0])**2 + (minor / sigma[1])**2))
    return weights / weights.sum()


def _convolve(spatial_cube, beam):
    kernel = beam.reshape((1,) * (spatial_cube.ndim - 3) + beam.shape + (1,))
    return fftconvolve(spatial_cube, kernel, mode="same", axes=(-3, -2))


def _receiver_weights(velocity):
    model_edges = np.concatenate((
        [1.5 * velocity[0] - 0.5 * velocity[1]],
        0.5 * (velocity[1:] + velocity[:-1]),
        [1.5 * velocity[-1] - 0.5 * velocity[-2]],
    ))
    right = np.minimum(RECEIVER_EDGES[1:, None], model_edges[1:])
    left = np.maximum(RECEIVER_EDGES[:-1, None], model_edges[:-1])
    return np.maximum(0, right - left) / np.diff(RECEIVER_EDGES)[:, None]


def _instrument_checks(products):
    errors = {"thermal_dust_beam": [], "co_beam": [], "oh_beam": [], "co_receiver": [], "oh_receiver": []}
    for axis in LOS_AXES:
        prefix = _prefix(axis)
        beam = _beam_for_pixel_size(products[prefix + "pixel_size_m"])
        np.testing.assert_array_equal(products[prefix + "receiver_velocity_edges_receding_m_s"], RECEIVER_EDGES)
        expected_dust = _convolve(_contrast(products, prefix + "dust"), beam)
        errors["thermal_dust_beam"].append(float(_normalized_peak_error(
            products[prefix + "dust_beam_iquv"], expected_dust,
        )))
        for molecule in ("co", "oh"):
            line_prefix = prefix + "line_" + molecule
            contrast = _contrast(products, line_prefix)
            channels = [0, CHANNELS // 2, CHANNELS - 1]
            expected_beam = _convolve(contrast[:, channels], beam)
            actual_beam = products[line_prefix + "_beam_iquv"][:, channels]
            beam_axes = tuple(range(actual_beam.ndim - 1))
            if molecule == "co":
                expected_beam, actual_beam = expected_beam[..., :1], actual_beam[..., :1]
            errors[molecule + "_beam"].append(float(np.max(
                _normalized_peak_error(actual_beam, expected_beam, reduce_axes=beam_axes),
            )))
            weights = _receiver_weights(products[line_prefix + "_velocity_receding_m_s"])
            expected_receiver = _convolve(np.einsum("rc,tcxyk->trxyk", weights, contrast), beam)
            actual_receiver = products[line_prefix + "_receiver_iquv"]
            if molecule == "co":
                expected_receiver, actual_receiver = expected_receiver[..., :1], actual_receiver[..., :1]
            errors[molecule + "_receiver"].append(float(np.max(
                _normalized_peak_error(actual_receiver, expected_receiver, reduce_axes=beam_axes),
            )))
    return errors


def benchmark(args):
    density, field, velocity = load_crop(args.crop)
    if density.shape != (NATIVE_SIZE,) * 3:
        raise ValueError("the workflow comparison uses the native centered 64³ CATS crop")
    depth = (np.arange(NATIVE_SIZE) + 0.5) / NATIVE_SIZE
    temperature = np.broadcast_to(20.0 - 11.0 * depth, density.shape)
    state = coarsen_cloud(density, temperature, velocity, field, 1)
    scene, product_path = _write_scene(args, _model_fields(ACTIVE, state))
    start = perf_counter()
    subprocess.run([
        sys.executable, "-c", "from jaxpolrt.workflow import main; main()",
        "forward", "--config", str(scene),
    ], check=True)
    cli_seconds = perf_counter() - start

    co_catalog = load_co_catalog(args.co_catalog, levels=LEVELS)
    oh_lines, energies, weights, mass = load_oh_catalog(args.oh_gas, args.oh_zeeman)
    oh_line = oh_lines[1]
    co_rest = co_catalog.frequency_hz[:2, None]
    co_offsets = co_rest * (VELOCITY_M_S / LIGHT_SPEED)
    oh_offsets = oh_line.frequency_hz * (VELOCITY_M_S / LIGHT_SPEED)
    co_frequency = co_rest + co_offsets
    oh_frequency = oh_line.frequency_hz + oh_offsets
    reference = _make_forward(
        co_catalog, oh_line, energies, weights, mass, (co_frequency, co_offsets), (oh_frequency, oh_offsets),
    )
    observable = _make_observable(co_frequency, oh_frequency)
    parameters = jnp.asarray(ACTIVE)
    direction = jnp.asarray([0.13, -0.11, 0.09, 0.22, -0.16, 0.17, -0.21, 0.23, 0.0, 0.28])

    @jax.jit
    def reference_directional(p, *native):
        _, result = jax.jvp(lambda q: observable(reference(q, *native, CELL_LENGTH)[0]), (p,), (direction,))
        return result

    reference_cubes, _, converged, _, balance = reference(parameters, *state, CELL_LENGTH)
    reference_cubes = tuple(np.asarray(cube) for cube in reference_cubes)
    reference_derivative = float(reference_directional(parameters, *state))
    jax.clear_caches()

    with np.load(product_path, allow_pickle=False) as products:
        metadata = json.loads(products["metadata_json"].item())
        cli_cubes = _m12_cubes(products, np.stack)
        co_error = _normalized_peak_error(cli_cubes[0], reference_cubes[0], reduce_axes=(2, 3, 4))
        dust_error = _normalized_peak_error(cli_cubes[1][..., :3], reference_cubes[1][..., :3], reduce_axes=(2, 3))
        oh_error = _normalized_peak_error(cli_cubes[2], reference_cubes[2], reduce_axes=(1, 2, 3))
        instrument_errors = _instrument_checks(products)
    del reference_cubes

    config = load_config(scene)
    observation = replace(config.observation, beam_fwhm_arcsec=None, receiver_velocity_edges_m_s=None)
    config = replace(config, observation=observation)
    catalogs = prepare_line_catalogs(config)

    @jax.jit
    def common_directional(p, *native):
        def weighted_observable(q):
            products = render_forward(config, _model_fields(q, native), line_catalogs=catalogs)
            return observable(_m12_cubes(products, jnp.stack))

        return jax.jvp(weighted_observable, (p,), (direction,))

    value, derivative = map(float, common_directional(parameters, *state))
    cli_value = float(observable(cli_cubes))
    derivative_error = abs(derivative - reference_derivative) / abs(reference_derivative)
    value_error = abs(value - cli_value) / abs(cli_value)
    return {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "grid_shape_xyz": list(density.shape),
        "los_axes": list(LOS_AXES),
        "channels_per_line": CHANNELS,
        "co_peak_normalized_error": co_error.tolist(),
        "dust_iqu_peak_normalized_error": dust_error.tolist(),
        "oh_iquv_peak_normalized_error": oh_error.tolist(),
        "instrument_peak_normalized_error_by_view": instrument_errors,
        "directional_ad": derivative,
        "reference_directional_ad": reference_derivative,
        "directional_relative_error": derivative_error,
        "python_cli_observable_relative_error": value_error,
        "cli_including_io_seconds": cli_seconds,
        "maximum_reference_co_balance_error": float(np.max(balance)),
        "checks": {
            "cli_multiview_metadata": metadata["positive_los"] == "away_from_observer",
            "all_reference_co_cells_converged": bool(np.all(converged)),
            "cli_co_matches_six_m12_cubes": bool(np.max(co_error) < 2e-8),
            "cli_dust_iqu_matches_m12": bool(np.max(dust_error) < 2e-8),
            "cli_oh_iquv_matches_m12": bool(np.max(oh_error) < 2e-8),
            "cli_beam_and_receiver_match_independent_operations": max(map(max, instrument_errors.values())) < 2e-8,
            "python_and_cli_observables_agree": value_error < 2e-8,
            "python_directional_derivative_matches_m12": derivative_error < 2e-6,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, required=True)
    parser.add_argument("--co-catalog", type=Path, required=True)
    parser.add_argument("--oh-gas", type=Path, required=True)
    parser.add_argument("--oh-zeeman", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args)
    text = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "forward_workflow_report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Forward workflow checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
