"""Run a non-isothermal CATS dust/Zeeman prototype and recover three parameters."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from cats import (
    CATS_CROP,
    CELL_LENGTH,
    LIGHT_SPEED,
    LINE_REST_FREQUENCY,
    LINE_WIDTH,
    ZEEMAN_COEFFICIENT,
    finite_split_zeeman_cube,
    line_offset_grid,
    load_crop,
    relative_errors,
    weak_zeeman_cube,
)
from jaxpolrt import integrate_optically_thin, render_thermal_dust, thermal_dust_emissivity
from radmc3d import run_radmc3d


WAVELENGTHS_UM = np.array([450.0, 850.0])
FREQUENCY = LIGHT_SPEED / (1e-6 * WAVELENGTHS_UM[:, None, None, None])
# The effective continuum opacity places this scale-free cube near unit tau at 450 um.
OPACITY = 10.0 * (850.0 / WAVELENGTHS_UM) ** 1.7  # m²/kg on the model mass basis
DICHROISM = 0.15 * OPACITY
TRUTH = np.array([np.log(1.25), np.deg2rad(16.0), np.log(0.8)])
START = np.array([np.log(0.75), np.deg2rad(-10.0), np.log(1.5)])
DUST_STOKES = (("I", 0), ("Q", 1), ("U", 2))
LINE_STOKES = (("I", 0), ("V", 3))


def rotate_field(field, angle):
    """Rotate the magnetic field from +x toward +y about the line of sight."""
    bx, by, bz = jnp.moveaxis(field, -1, 0)
    cosine, sine = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack((cosine * bx - sine * by, sine * bx + cosine * by, bz), axis=-1)


def dust_fields(density):
    """Prescribe a warmer far side and weaker alignment in denser cells."""
    contrast = density / density.mean()
    depth = (np.arange(density.shape[-1]) + 0.5) / density.shape[-1]
    temperature = 25.0 - 11.0 * depth + 1.5 * np.tanh(contrast - 1.0)
    alignment = 0.78 - 0.30 * contrast / (1.0 + contrast)
    return temperature, alignment


def predict_dust(density, field, temperature, alignment):
    return render_thermal_dust(
        FREQUENCY, temperature, density, OPACITY[:, None, None, None],
        DICHROISM[:, None, None, None], field, CELL_LENGTH, alignment,
    )


def describe_parameters(params):
    return {
        "density_scale": float(np.exp(params[0])),
        "sky_angle_deg": float(np.rad2deg(params[1])),
        "field_scale": float(np.exp(params[2])),
    }


def invert(dust_model, line_model, dust_observed, line_observed):
    """Fit external mock data with a Jacobian from forward-mode JAX AD."""
    dust = jnp.asarray(dust_observed[..., :3])
    line_indices = jnp.array([0, 3])
    line = jnp.asarray(line_observed)[..., line_indices]
    dust_scale = jnp.max(jnp.abs(dust), axis=(1, 2), keepdims=True) * np.sqrt(dust.size)
    line_scale = jnp.max(jnp.abs(line), axis=(0, 1, 2), keepdims=True) * np.sqrt(line.size)
    if np.any(np.asarray(dust_scale) == 0) or np.any(np.asarray(line_scale) == 0):
        raise ValueError("the joint benchmark requires nonzero dust IQU and line IV signals")

    def residual(params):
        dust_residual = (dust_model(params)[..., :3] - dust) / dust_scale
        line_residual = (line_model(params)[..., line_indices] - line) / line_scale
        return jnp.concatenate((dust_residual.ravel(), line_residual.ravel()))

    evaluate = jax.jit(residual)
    jacobian = jax.jit(jax.jacfwd(residual))
    solution = least_squares(
        lambda params: np.asarray(evaluate(params)), START,
        jac=lambda params: np.asarray(jacobian(params)),
        bounds=([np.log(0.3), -np.pi / 2, np.log(0.3)], [np.log(3), np.pi / 2, np.log(3)]),
        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=30,
    )

    initial_jacobian = np.asarray(jacobian(START))
    direction = np.array([0.4, -0.3, 0.2])
    step = 2e-5
    centered = np.asarray((evaluate(START + step * direction) - evaluate(START - step * direction)) / (2 * step))
    derivative_error = np.linalg.norm(initial_jacobian @ direction - centered) / np.linalg.norm(centered)

    singular_dust = np.linalg.svd(solution.jac[:dust.size], compute_uv=False)
    singular_joint = np.linalg.svd(solution.jac, compute_uv=False)
    cutoff = 1e-8 * singular_joint[0]
    return solution.x, {
        "converged": bool(solution.success),
        "evaluations": int(solution.nfev),
        "initial_residual_l2": float(np.linalg.norm(evaluate(START))),
        "final_residual_l2": float(np.linalg.norm(solution.fun)),
        "directional_derivative_relative_error": float(derivative_error),
        "truth": describe_parameters(TRUTH),
        "recovered": describe_parameters(solution.x),
        "dust_only_singular_values": singular_dust.tolist(),
        "joint_singular_values": singular_joint.tolist(),
        "dust_only_rank": int(np.count_nonzero(singular_dust > cutoff)),
        "joint_rank": int(np.count_nonzero(singular_joint > cutoff)),
    }


def run(crop, radmc3d, output_dir, plot):
    density, field, velocity = load_crop(crop)
    temperature, alignment = dust_fields(density)
    channel_offsets, center_offsets = line_offset_grid(velocity[..., 2])
    channels = LINE_REST_FREQUENCY + channel_offsets
    center = LINE_REST_FREQUENCY + center_offsets
    b_los = field[..., 2]
    density_true = density * np.exp(TRUTH[0])
    field_true = np.exp(TRUTH[2]) * np.asarray(rotate_field(field, TRUTH[1]))

    def dust_model(params):
        oriented = jnp.exp(params[2]) * rotate_field(field, params[1])
        return predict_dust(jnp.exp(params[0]) * density, oriented, temperature, alignment)

    def line_model(params):
        return weak_zeeman_cube(
            channel_offsets, center_offsets, jnp.exp(params[0]) * density, jnp.exp(params[2]) * b_los,
        )

    evaluate_dust = jax.jit(dust_model)
    evaluate_line = jax.jit(line_model)
    dust_jax = np.asarray(evaluate_dust(TRUTH))
    line_jax = np.asarray(evaluate_line(TRUTH))
    dust_external = np.stack([
        run_radmc3d(
            radmc3d, density_true, field_true, cell_length_m=CELL_LENGTH,
            temperature_k=temperature, wavelength_um=wavelength, kappa_i=opacity,
            kappa_p=dichroism, alignment=alignment, workdir=output_dir / "radmc3d",
        )
        for wavelength, opacity, dichroism in zip(WAVELENGTHS_UM, OPACITY, DICHROISM)
    ])
    line_external = finite_split_zeeman_cube(channels, center, density_true, field_true[..., 2])
    recovered, inference = invert(dust_model, line_model, dust_external, line_external)

    dust_errors = {
        str(int(wavelength)): relative_errors(model, reference, DUST_STOKES)
        for wavelength, model, reference in zip(WAVELENGTHS_UM, dust_jax, dust_external)
    }
    line_errors = relative_errors(line_jax, line_external, LINE_STOKES)
    short_dust_thin = integrate_optically_thin(thermal_dust_emissivity(
        FREQUENCY[0, 0, 0, 0], temperature, density_true, OPACITY[0], DICHROISM[0], field_true, alignment,
    ), CELL_LENGTH)
    reverse_dust = np.asarray(jax.jit(predict_dust)(
        density_true[..., ::-1], field_true[..., ::-1, :], temperature[..., ::-1], alignment[..., ::-1],
    ))
    thin_error = relative_errors(short_dust_thin, dust_external[0], (("I", 0),))["I"]
    reverse_error = relative_errors(reverse_dust[0], dust_external[0], (("I", 0),))["I"]
    max_tau = OPACITY * CELL_LENGTH * density_true.sum(axis=-1).max()
    shift_over_width = float(ZEEMAN_COEFFICIENT * np.abs(field_true[..., 2]).max() / LINE_WIDTH)
    parameter_error = np.abs(recovered - TRUTH)
    checks = {
        "dust_radmc3d_i_q_u_within_0.03_percent": max(max(x.values()) for x in dust_errors.values()) < 3e-4,
        "short_band_max_tau_between_0.7_and_1.3": bool(0.7 < max_tau[0] < 1.3),
        "short_band_intensity_sensitive_to_layer_order": reverse_error > 0.05,
        "short_band_intensity_beyond_thin_limit": thin_error > 0.1,
        "weak_zeeman_iv_matches_finite_split_within_0.1_percent": max(line_errors.values()) < 1e-3,
        "zeeman_shift_below_0.1_line_width": shift_over_width < 0.1,
        "joint_jacobian_passes_central_difference": inference["directional_derivative_relative_error"] < 3e-8,
        "rank_increases_from_2_to_3": inference["dust_only_rank"] == 2 and inference["joint_rank"] == 3,
        "optimizer_converges_and_recovers_truth": inference["converged"]
        and bool(np.all(parameter_error < [0.005, np.deg2rad(0.2), 0.005])),
    }
    report = {
        "jax": jax.__version__,
        "crop": crop.name,
        "grid_shape_xyz": list(density.shape),
        "dust_temperature_range_k": [float(temperature.min()), float(temperature.max())],
        "alignment_range": [float(alignment.min()), float(alignment.max())],
        "dust": {
            "wavelengths_um": WAVELENGTHS_UM.tolist(),
            "max_scalar_optical_depth": max_tau.tolist(),
            "peak_normalized_radmc3d_error": dust_errors,
            "intensity_error_from_thin_450_um": thin_error,
            "intensity_error_from_reversed_layers_450_um": reverse_error,
        },
        "zeeman": {"max_shift_over_line_width": shift_over_width, "peak_normalized_finite_split_error": line_errors},
        "inference": inference,
        "checks": checks,
    }
    velocity_kms = (LINE_REST_FREQUENCY - channels) * (LIGHT_SPEED / LINE_REST_FREQUENCY) / 1e3
    np.savez_compressed(
        output_dir / "observables.npz", wavelengths_um=WAVELENGTHS_UM, velocity_kms=velocity_kms,
        dust_jax=dust_jax, dust_radmc=dust_external, zeeman_jax=line_jax, zeeman_reference=line_external,
        dust_recovered=np.asarray(evaluate_dust(recovered)), zeeman_recovered=np.asarray(evaluate_line(recovered)),
    )
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if plot:
        from plot_prototype import save_diagnostics

        save_diagnostics(
            output_dir / "diagnostics.png", WAVELENGTHS_UM, dust_jax, dust_external,
            velocity_kms, line_jax, line_external, report,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP, help="CATS cube in NPZ format")
    parser.add_argument("--radmc3d", default="radmc3d", help="RADMC-3D executable")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for maps, summary and backend inputs")
    parser.add_argument("--no-plot", action="store_true", help="Write the numerical products only")
    args = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = run(args.crop, args.radmc3d, args.output_dir, not args.no_plot)
    print(json.dumps(report, indent=2))
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Prototype checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
