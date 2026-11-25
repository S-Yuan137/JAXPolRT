"""Benchmark public LTE transport against the dense Stokes solver on CATS."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cats import (
    CATS_CROP, CELL_LENGTH, LINE_REST_FREQUENCY, LINE_WIDTH, ZEEMAN_COEFFICIENT,
    line_offset_grid, load_crop, relative_errors,
)
from jaxpolrt import (
    render_thermal_dust,
    render_zeeman_triplet,
    thermal_dust_coefficients,
    zeeman_triplet_coefficients,
)
from jaxpolrt.stokes import _formal_solve_rays
from prototype import DICHROISM, FREQUENCY, OPACITY, WAVELENGTHS_UM, dust_fields, rotate_field
from zeeman_depth import TARGET_DEPTHS, _incident, _numpy_opacity


DENSE = "dense_5x5"
LTE = "public_lte"
ERROR_TOLERANCE = 2e-8


def _render_dust_dense(frequency, temperature, density, kappa_i, kappa_p, field, ds, alignment):
    matrix, source = thermal_dust_coefficients(
        frequency, temperature, density, kappa_i, kappa_p, field, alignment,
    )
    return _formal_solve_rays(matrix, source, ds, None)


def _render_line_dense(
    frequency, center, sigma, strength, field, coefficient, temperature, ds, *, stokes_in, detuning_hz,
):
    matrix, source = zeeman_triplet_coefficients(
        frequency, center, sigma, strength, field, coefficient, temperature, detuning_hz=detuning_hz,
    )
    return _formal_solve_rays(matrix, source, ds, stokes_in)


def _dust_model(render, params, log_voxel, fields):
    density, field, temperature, alignment = fields
    density = density * jnp.exp(params[0] + log_voxel)
    field = rotate_field(field, params[1])
    return render(
        FREQUENCY, temperature, density, OPACITY[:, None, None, None],
        DICHROISM[:, None, None, None], field, CELL_LENGTH, alignment,
    )


def _line_model(render, params, log_voxel, fields):
    channels, channel_offsets, center_offsets, strength, field, temperature, incident = fields
    strength = strength * jnp.exp(params[0] + log_voxel)
    field = field * jnp.exp(params[1])
    return render(
        channels[:, None, None, None], None, LINE_WIDTH, strength, field,
        ZEEMAN_COEFFICIENT, temperature, CELL_LENGTH, stokes_in=incident,
        detuning_hz=channel_offsets[:, None, None, None] - center_offsets,
    ) - incident


def _memory_stats(executable):
    """Return compiler-reported executable buffer sizes, where available."""
    try:
        stats = executable.memory_analysis()
    except NotImplementedError:
        return None
    if stats is None:
        return None
    sizes = {
        "argument_bytes": stats.argument_size_in_bytes,
        "output_bytes": stats.output_size_in_bytes,
        "temporary_bytes": stats.temp_size_in_bytes,
        "aliased_bytes": stats.alias_size_in_bytes,
    }
    if min(sizes.values()) < 0 or sizes["output_bytes"] == 0:
        return None
    return {key: int(size) for key, size in sizes.items()}


def _call(executable, arguments):
    start = perf_counter()
    output = jax.block_until_ready(executable(*arguments))
    return output, perf_counter() - start


def _measure_pair(functions, arguments, repeats):
    executables, measurements, outputs = {}, {}, {}
    for name, function in functions.items():
        start = perf_counter()
        lowered = jax.jit(function).lower(*arguments)
        lower_seconds = perf_counter() - start
        start = perf_counter()
        executable = lowered.compile()
        compile_seconds = perf_counter() - start
        output, first_call_seconds = _call(executable, arguments)
        executables[name] = executable
        outputs[name] = output
        measurements[name] = {
            "trace_and_lower_seconds": lower_seconds,
            "compile_seconds": compile_seconds,
            "first_call_seconds": first_call_seconds,
            "steady_state_runs_seconds": [],
            "compiler_memory_estimate": _memory_stats(executable),
        }

    names = list(functions)
    for iteration in range(repeats):
        # Alternate execution order to reduce systematic warm-run order effects.
        for name in names[::1 if iteration % 2 == 0 else -1]:
            outputs[name], elapsed = _call(executables[name], arguments)
            measurements[name]["steady_state_runs_seconds"].append(elapsed)
    for result in measurements.values():
        result["steady_state_median_seconds"] = median(result["steady_state_runs_seconds"])
    measurements["dense_over_lte_median_latency_ratio"] = (
        measurements[DENSE]["steady_state_median_seconds"]
        / measurements[LTE]["steady_state_median_seconds"]
    )
    return outputs, measurements, executables


def _loss(model, components):
    def loss(params, log_voxel, fields, target, scale):
        residual = (model(params, log_voxel, fields)[..., :components] - target) / scale
        return 0.5 * jnp.mean(residual**2)

    return loss


def _relative_l2(candidate, reference):
    difference = np.linalg.norm(np.asarray(candidate) - np.asarray(reference))
    peak = np.linalg.norm(np.asarray(reference))
    return float(difference / max(peak, np.finfo(np.float64).tiny))


def _benchmark(models, fields, shape, components, target_params, repeats):
    params, log_voxel = jnp.zeros(2), jnp.zeros(shape)
    arguments = jax.block_until_ready((params, log_voxel, jax.device_put(fields)))
    forwards, forward_timing, executables = _measure_pair(models, arguments, repeats)

    # Use the same mock observations for both paths at a distinct parameter point.
    target = executables[DENSE](jnp.asarray(target_params), *arguments[1:])[..., :len(components)]
    peak = jnp.max(jnp.abs(target), axis=tuple(range(target.ndim - 1)))
    scale = jnp.maximum(peak, 1e-12 * peak.max())
    grad_arguments = jax.block_until_ready((*arguments, target, scale))
    del executables
    objectives = {
        name: jax.value_and_grad(_loss(model, len(components)), argnums=(0, 1))
        for name, model in models.items()
    }
    results, gradient_timing, _ = _measure_pair(objectives, grad_arguments, repeats)
    dense_loss, (dense_global, dense_voxel) = results[DENSE]
    lte_loss, (lte_global, lte_voxel) = results[LTE]

    stokes_error = relative_errors(
        np.asarray(forwards[LTE]), np.asarray(forwards[DENSE]), tuple(zip(components, range(len(components)))),
    )
    reverse_error = {
        "loss_relative_error": _relative_l2(lte_loss, dense_loss),
        "global_parameters_relative_l2_error": _relative_l2(lte_global, dense_global),
        "log_voxel_map_relative_l2_error": _relative_l2(lte_voxel, dense_voxel),
    }
    return {
        "output_shape": list(forwards[DENSE].shape),
        "voxel_gradient_shape": list(dense_voxel.shape),
        "forward": forward_timing,
        "value_and_grad": gradient_timing,
        "stokes_peak_normalized_error": stokes_error,
        "reverse_error": reverse_error,
        "dense_global_gradient": np.asarray(dense_global).tolist(),
        "lte_global_gradient": np.asarray(lte_global).tolist(),
        "valid": all(error <= ERROR_TOLERANCE for error in (*stokes_error.values(), *reverse_error.values())),
    }


def _run(crop, repeats, device):
    density, field, velocity = load_crop(crop)
    dust_temperature, alignment = dust_fields(density)
    dust = _benchmark(
        {DENSE: partial(_dust_model, _render_dust_dense), LTE: partial(_dust_model, render_thermal_dust)},
        (density, field, dust_temperature, alignment), density.shape, "IQU", (0.17, -0.19), repeats,
    )
    dust.update({
        "wavelengths_um": WAVELENGTHS_UM.tolist(),
        "peak_scalar_optical_depth": (OPACITY * CELL_LENGTH * density.sum(axis=-1).max()).tolist(),
        "global_parameters": ["log_density_scale", "field_plane_rotation_rad"],
    })

    channel_offsets, center_offsets = line_offset_grid(velocity[..., 2])
    channels = LINE_REST_FREQUENCY + channel_offsets
    center = LINE_REST_FREQUENCY + center_offsets
    depth = (np.arange(density.shape[-1]) + 0.5) / density.shape[-1]
    line_temperature = np.broadcast_to(7.0 + 25.0 / (1.0 + np.exp((depth - 0.48) / 0.075)), density.shape)
    strength = (np.sqrt(2 * np.pi) * LINE_WIDTH / CELL_LENGTH) * density / density.mean()
    opacity = _numpy_opacity(channels, center, strength, field)
    peak_tau = CELL_LENGTH * opacity[..., 0].sum(axis=-1).max()
    strength *= TARGET_DEPTHS[-1] / peak_tau
    line = _benchmark(
        {DENSE: partial(_line_model, _render_line_dense), LTE: partial(_line_model, render_zeeman_triplet)},
        (channels, channel_offsets, center_offsets, strength, field, line_temperature,
         _incident(channels)[:, None, None, :]),
        density.shape, "IQUV", (-0.13, 0.21), repeats,
    )
    line.update({
        "channel_count": len(channels),
        "peak_scalar_optical_depth": TARGET_DEPTHS[-1],
        "global_parameters": ["log_line_strength_scale", "log_field_strength_scale"],
    })

    return {
        "jax_version": jax.__version__,
        "device": {"platform": device.platform, "kind": device.device_kind},
        "dtype": "float64",
        "repeats": repeats,
        "crop": crop.name,
        "grid_shape_xyz": list(density.shape),
        "compiler_memory_note": "Executable buffer estimates, excluding allocator and process overhead.",
        "objective": "Half mean squared Stokes residual, normalized by fixed mock peaks per component.",
        "error_tolerance": ERROR_TOLERANCE,
        "dust": dust,
        "zeeman": line,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP, help="CATS cube in NPZ format")
    parser.add_argument("--repeats", type=int, default=3, help="Synchronized steady-state calls per executable")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least three")

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    device = jax.devices()[0]
    with jax.default_device(device):
        report = _run(args.crop, args.repeats, device)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if not (report["dust"]["valid"] and report["zeeman"]["valid"]):
        raise SystemExit("LTE transport failed to match the dense solver within tolerance")


if __name__ == "__main__":
    main()
