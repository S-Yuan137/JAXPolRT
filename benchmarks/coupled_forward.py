"""Validate coupled line and dust transport and weak Stokes contrast."""

import argparse
from dataclasses import replace
from decimal import Decimal, localcontext
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from cats import BOLTZMANN_CONSTANT, CATS_CROP, CELL_LENGTH, LIGHT_SPEED, PLANCK_CONSTANT
from jaxpolrt import config_from_mapping, prepare_forward_camera, render_forward
from oblique_forward import (
    BACKGROUND_K, IMAGE_SHAPE, LINE_REST_HZ, LINE_SIGMA_M_S, LOS, SUBPIXELS, ZEEMAN_HZ_T,
    _independent_segments, _perturb, _physical_scene, _planck, _sky_basis,
)


APERTURE = (6, 7)
VELOCITY = np.linspace(-1250, 1250, 33)
PHOTON_FREQUENCY = LINE_REST_HZ + (-LINE_REST_HZ / LIGHT_SPEED) * VELOCITY


def _scene(crop):
    fields, settings = _physical_scene(crop)
    nx, ny, _ = fields["density"].shape
    depth, across, _ = np.indices(fields["density"].shape) + 0.5
    fields["dust_temperature_k"] = 9 + 16 * depth / nx
    fields["gas_temperature_k"] = 21 - 13 * depth / nx + 3 * across / ny
    fields["velocity"] = fields["velocity"] + (200 * (depth / nx - 0.5))[..., None] * _sky_basis()[2]
    settings["zeeman"]["dust_kappa_i_m2_kg"] = settings["dust"]["kappa_i_m2_kg"]
    settings["zeeman"]["dust_kappa_p_m2_kg"] = settings["dust"]["kappa_p_m2_kg"]
    settings["observation"].update(
        output_contrast=True, line_velocity_min_m_s=VELOCITY[0], line_velocity_max_m_s=VELOCITY[-1],
        line_channels=VELOCITY.size,
    )
    settings["observation"]["oblique"].update(image_shape=APERTURE, ray_batch_size=6, column_density=False)
    return fields, config_from_mapping(settings)


def _crop_rays(array):
    axes = (IMAGE_SHAPE[0], SUBPIXELS, IMAGE_SHAPE[1], SUBPIXELS)
    margins = [(whole - crop) // 2 for whole, crop in zip(IMAGE_SHAPE, APERTURE)]
    sx, sy = (slice(offset, offset + size) for offset, size in zip(margins, APERTURE))
    return array.reshape(*axes, -1)[sx, :, sy, :].reshape(-1, array.shape[-1])


def _opacities(fields, config, basis):
    line, dust = config.zeeman, config.dust
    density = fields["density"].ravel()
    field = fields["magnetic_field"].reshape(-1, 3) @ basis.T
    speed = fields["velocity"].reshape(-1, 3) @ -basis[2]
    norm = np.linalg.norm(field, axis=-1)
    bx, by, bz = (field / np.where(norm > 0, norm, 1)[:, None]).T
    angular = np.stack((bx**2 - by**2, 2 * bx * by), axis=-1)
    dust_p = -line.dust_kappa_p_m2_kg * dust.alignment
    dust_eta = density[:, None] * np.column_stack((
        np.full_like(density, line.dust_kappa_i_m2_kg), dust_p * angular, np.zeros_like(density),
    ))

    width = LINE_REST_HZ * LINE_SIGMA_M_S / LIGHT_SPEED

    def gaussian(offset):
        return np.exp(-0.5 * (offset / width)**2) / (np.sqrt(2 * np.pi) * width)

    detuning = (speed - VELOCITY[:, None]) * (LINE_REST_HZ / LIGHT_SPEED)
    splitting = -ZEEMAN_HZ_T * norm
    pi = gaussian(detuning)
    plus = gaussian(detuning + splitting)
    minus = gaussian(detuning - splitting)
    mean = (plus + minus) * 0.5
    linear = (pi - mean) * 0.5
    line_eta = np.concatenate((
        (mean + linear * (1 - bz**2))[..., None],
        linear[..., None] * angular,
        ((plus - minus) * (bz * 0.5))[..., None],
    ), axis=-1) * (density * line.integrated_extinction_hz_m2_kg)[None, :, None]
    return dust_eta, line_eta


def _reference(fields, config, basis, order, lengths, *, check_exponential=False):
    """Combine independent local extinction and emission before applying each cell map."""
    dust_eta, line_eta = _opacities(fields, config, basis)
    eta = line_eta + dust_eta
    matrix = eta[..., 0, None, None] * np.eye(4)
    matrix[..., 0, 1:] = eta[..., 1:]
    matrix[..., 1:, 0] = eta[..., 1:]
    # Diagonalize a dimensionless matrix so the eigensolver never needs an SI opacity scale.
    matrix *= CELL_LENGTH
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    freq = PHOTON_FREQUENCY[:, None]
    incident = _planck(freq, BACKGROUND_K)
    dt_dust = _planck(freq, fields["dust_temperature_k"].ravel()) - incident
    dt_line = _planck(freq, fields["gas_temperature_k"].ravel()) - incident
    source = (dust_eta * dt_dust[..., None] + line_eta * dt_line[..., None]) * CELL_LENGTH
    state = np.zeros((VELOCITY.size, order.shape[0], 4))
    for cells, distance in zip(order.T, lengths.T):
        rotation = eigenvectors[:, cells]
        fraction = distance[:, None] / CELL_LENGTH
        depth = eigenvalues[:, cells] * fraction
        integral = -np.expm1(-depth) / np.where(depth == 0, 1, depth)
        integral = np.where(depth == 0, 1, integral) * fraction
        total = np.einsum("...ji,...j->...i", rotation, state)
        total *= np.exp(-depth)
        total += np.einsum("...ji,...j->...i", rotation, source[:, cells]) * integral
        state = np.einsum("...ij,...j->...i", rotation, total)

    diagnostics = {}
    if check_exponential:
        # Separately check the eigenmode oracle against an augmented SciPy exponential
        # along the ray with the largest total scalar depth.
        depths = np.sum(eta[:, order, 0] * lengths, axis=-1)
        channel, ray = np.unravel_index(depths.argmax(), depths.shape)
        route, span = order[ray], lengths[ray] / CELL_LENGTH
        kernels = matrix[channel, route[span > 0]]
        commutators = kernels[:-1] @ kernels[1:] - kernels[1:] @ kernels[:-1]
        norms = np.linalg.norm(kernels, axis=(1, 2))
        noncommuting = np.linalg.norm(commutators, axis=(1, 2)) / (norms[:-1] * norms[1:])
        state_exp = np.r_[np.zeros(4), 1.0]
        for cell, distance in zip(route, span):
            generator = np.zeros((5, 5))
            generator[:4, :4] = -matrix[channel, cell]
            generator[:4, 4] = source[channel, cell] / incident[channel, 0]
            state_exp = expm(distance * generator) @ state_exp
        diagnostics = {
            "peak_depth": float(depths.max()),
            "selected_ray_relative_commutator": float(noncommuting.max(initial=0)),
            "reference_exponential_relative_error": float(
                np.linalg.norm(state[channel, ray] / incident[channel, 0] - state_exp[:4])
                / np.linalg.norm(state_exp[:4])
            ),
        }
    averaged = state.reshape(VELOCITY.size, APERTURE[0], SUBPIXELS, APERTURE[1], SUBPIXELS, 4).mean(axis=(2, 4))
    return averaged, diagnostics


def _peak_errors(actual, expected, peak):
    return np.max(np.abs(actual - expected), axis=(0, 1, 2)) / peak


def _weak_signal():
    """One cell at tiny optical depth and a one-ulp thermal contrast."""
    background, density, length = 40.0, 2e-18, 1e13
    temperature = float(np.nextafter(background, np.inf))
    tau_dust, tau_line = 1.0e-18, 0.7e-18
    width = LINE_REST_HZ * LINE_SIGMA_M_S / LIGHT_SPEED
    config = config_from_mapping({
        "input": {"cell_size_m": length},
        "dust": {"kappa_i_m2_kg": tau_dust / (density * length), "background_temperature_k": background},
        "zeeman": {
            "rest_frequency_hz": LINE_REST_HZ, "coefficient_hz_per_t": ZEEMAN_HZ_T, "sigma_velocity_m_s": LINE_SIGMA_M_S,
            "integrated_extinction_hz_m2_kg": tau_line * np.sqrt(2 * np.pi) * width / (density * length),
            "dust_kappa_i_m2_kg": tau_dust / (density * length), "background_temperature_k": background,
        },
        "observation": {
            "los_axis": "+z", "dust_frequencies_hz": [LINE_REST_HZ], "line_velocity_min_m_s": -100.0,
            "line_velocity_max_m_s": 100.0, "line_channels": 3, "output_contrast": True,
            "receiver_velocity_edges_m_s": [-50.0, 50.0],
        },
    })

    def predict(dust_temperature):
        fields = {
            "density": jnp.full((1, 1, 1), density), "velocity": jnp.zeros((1, 1, 1, 3)),
            "magnetic_field": jnp.zeros((1, 1, 1, 3)), "dust_temperature_k": dust_temperature,
            "gas_temperature_k": background,
        }
        result = render_forward(config, fields)
        return jnp.stack((
            result["zeeman_contrast_iquv"][1, 0, 0, 0], result["dust_contrast_iquv"][0, 0, 0, 0],
            result["zeeman_iquv"][1, 0, 0, 0], result["zeeman_boundary_iquv"][1, 0],
            result["zeeman_receiver_iquv"][0, 0, 0, 0],
        ))

    with localcontext() as ctx:
        ctx.prec = 90
        D = Decimal.from_float
        rate = D(PLANCK_CONSTANT) * D(LINE_REST_HZ) / D(BOLTZMANN_CONSTANT)
        scale = 2 * D(PLANCK_CONSTANT) * D(LINE_REST_HZ)**3 / D(LIGHT_SPEED)**2

        def blackbody(T):
            return scale / ((rate / T).exp() - 1)

        delta = blackbody(D(temperature)) - blackbody(D(background))
        response = 1 - (-D(tau_dust)).exp()
        attenuation = (1 - (-(D(tau_dust) + D(tau_line))).exp()) * D(tau_dust) / (D(tau_dust) + D(tau_line))
        derivative_step = Decimal("1e-25")
        derivative = (blackbody(D(background) + derivative_step) - blackbody(D(background) - derivative_step))
        derivative /= 2 * derivative_step
        exact = np.asarray([float(delta * attenuation), float(delta * response)])
        exact_jvp = np.asarray([float(derivative * attenuation), float(derivative * response)])

    actual = np.asarray(jax.jit(predict)(temperature))
    identical, jvp = jax.jvp(jax.jit(predict), (jnp.asarray(background),), (jnp.asarray(1.0),))
    return {
        "exact_coupled_contrast_si": float(exact[0]),
        # Evaluate whether subtraction of the exported FP64 radiances can
        # recover the contrast. Fusion before the radiances are written can
        # retain intermediate bits or introduce a compiler-dependent offset.
        "absolute_output_subtraction_si": float(actual[2] - actual[3]),
        "maximum_relative_contrast_error": float(np.max(np.abs(actual[:2] / exact - 1))),
        "maximum_relative_equal_temperature_gradient_error": float(np.max(np.abs(jvp[:2] / exact_jvp - 1))),
        "equal_temperature_zero_contrast": bool(np.all(np.asarray(identical[:2]) == 0)),
        "receiver_relative_error": float(abs(actual[4] / exact[0] - 1)),
    }


def benchmark(crop):
    fields, config = _scene(crop)
    geometry = prepare_forward_camera(config, fields)
    basis = _sky_basis()
    order, lengths = map(_crop_rays, _independent_segments(basis, SUBPIXELS))
    expected, diag = _reference(fields, config, basis, order, lengths, check_exponential=True)
    peaks = np.max(np.abs(expected), axis=(0, 1, 2))
    assert np.all(peaks > 0)

    @jax.jit
    def coupled(delta):
        return render_forward(config, _perturb(fields, delta, jnp), camera=geometry)

    actual, tangent = jax.jvp(coupled, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    contrast = actual["zeeman_contrast_iquv"]
    error = _peak_errors(contrast, expected, peaks)
    incident = actual["zeeman_boundary_iquv"][:, None, None, :]
    total_error = _peak_errors(actual["zeeman_iquv"], expected + incident, peaks)
    step = 1e-4
    delta_plus = _reference(_perturb(fields, step, np), config, basis, order, lengths)[0]
    delta_minus = _reference(_perturb(fields, -step, np), config, basis, order, lengths)[0]
    finite = (delta_plus - delta_minus) / (2 * step * peaks)
    derivative_error = float(np.linalg.norm(tangent["zeeman_contrast_iquv"] / peaks - finite) / np.linalg.norm(finite))

    line_only = replace(config, zeeman=replace(config.zeeman, dust_kappa_i_m2_kg=0.0, dust_kappa_p_m2_kg=0.0))
    old_line = replace(
        config, zeeman=replace(config.zeeman, dust_kappa_i_m2_kg=None, dust_kappa_p_m2_kg=0.0),
        observation=replace(config.observation, output_contrast=False),
    )
    dust_only = replace(config, zeeman=replace(config.zeeman, integrated_extinction_hz_m2_kg=0.0))
    reference_dust = replace(
        config, zeeman=None,
        observation=replace(
            config.observation, dust_frequencies_hz=tuple(PHOTON_FREQUENCY),
            line_channels=None, line_velocity_min_m_s=None, line_velocity_max_m_s=None,
        ),
    )
    pure_line = render_forward(line_only, fields, camera=geometry)["zeeman_contrast_iquv"]
    pure_dust = render_forward(dust_only, fields, camera=geometry)["zeeman_contrast_iquv"]
    line_limit = float(np.max(_peak_errors(
        pure_line, render_forward(old_line, fields, camera=geometry)["zeeman_iquv"] - incident, peaks,
    )))
    dust_limit = float(np.max(_peak_errors(
        pure_dust, render_forward(reference_dust, fields, camera=geometry)["dust_contrast_iquv"], peaks,
    )))
    independent_added_error = float(np.max(np.abs(pure_line[..., 0] + pure_dust[..., 0] - contrast[..., 0])) / peaks[0])

    weak = _weak_signal()
    checks = {
        "finite_depth_noncommuting_transfer": diag["peak_depth"] > 1 and diag["selected_ray_relative_commutator"] > 1e-5,
        "independent_ordered_transfer": max(np.max(error), np.max(total_error)) < 5e-8
        and diag["reference_exponential_relative_error"] < 1e-12,
        "analytic_single_process_limits": max(line_limit, dust_limit) < 5e-8,
        "coupling_changes_observable": independent_added_error > 0.01,
        "matches_independent_directional_derivative": derivative_error < 2e-6,
        "retains_weak_contrast_and_equal_temperature_gradient": (
            weak["maximum_relative_contrast_error"] < 1e-12
            and weak["maximum_relative_equal_temperature_gradient_error"] < 1e-12
            and weak["receiver_relative_error"] < 1e-12
            and weak["equal_temperature_zero_contrast"] and weak["absolute_output_subtraction_si"] == 0
        ),
    }
    return {
        "jax": jax.__version__, "backend": jax.default_backend(), "crop": crop.name, "los_direction": LOS,
        "grid_shape": fields["density"].shape, "image_shape": APERTURE, "line_channels": VELOCITY.size,
        "scaled_opacities_for_finite_depth": True, **diag,
        "contrast_peak_normalized_error_iquv": error.tolist(),
        "absolute_peak_normalized_error_iquv": total_error.tolist(), "directional_derivative_relative_error": derivative_error,
        "zero_dust_peak_normalized_error": line_limit, "zero_line_peak_normalized_error": dust_limit,
        "adding_independent_contrasts_peak_normalized_i_error": independent_added_error,
        "weak_signal": weak, "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.crop)
    output = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    if not all(report["checks"].values()):
        raise SystemExit("Coupled transfer validation failed")


if __name__ == "__main__":
    main()
