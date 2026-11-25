"""Run finite-optical-depth Zeeman transfer on the CATS cube and a cold slab."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from cats import (
    BOLTZMANN_CONSTANT,
    CATS_CROP,
    CELL_LENGTH,
    LIGHT_SPEED,
    LINE_REST_FREQUENCY,
    LINE_WIDTH,
    PLANCK_CONSTANT,
    ZEEMAN_COEFFICIENT,
    line_offset_grid,
    load_crop,
    relative_errors,
)
from jaxpolrt import render_zeeman_triplet


TARGET_DEPTHS = (0.001, 1.0, 5.0)
BACKGROUND_K = 2.725
COMPONENTS = tuple(zip("IQUV", range(4)))


def _planck(frequency, temperature):
    return 2 * PLANCK_CONSTANT * frequency**3 / LIGHT_SPEED**2 / np.expm1(
        PLANCK_CONSTANT * frequency / (BOLTZMANN_CONSTANT * temperature)
    )


def _incident(channels):
    intensity = _planck(channels, BACKGROUND_K)
    return np.column_stack((intensity, np.zeros((channels.size, 3))))


def _numpy_opacity(channels, center, strength, field):
    """Independently combine the three shifted Gaussian profiles in the sky basis."""
    x = (channels.reshape((-1,) + (1,) * center.ndim) - center) / LINE_WIDTH
    bx, by, bz = np.moveaxis(field, -1, 0)
    norm = np.linalg.norm(field, axis=-1)
    bx, by, bz = (component / np.where(norm > 0, norm, 1.0) for component in (bx, by, bz))
    delta = ZEEMAN_COEFFICIENT * norm / LINE_WIDTH

    def gaussian(offset):
        return np.exp(-0.5 * offset**2) / (np.sqrt(2 * np.pi) * LINE_WIDTH)

    pi = gaussian(x)
    right, left = gaussian(x + delta), gaussian(x - delta)
    sigma_mean = (right + left) / 2
    linear = (pi - sigma_mean) / 2
    return strength[..., None] * np.stack((
        sigma_mean + linear * (1 - bz**2),
        linear * (bx**2 - by**2),
        linear * 2 * bx * by,
        (right - left) * bz / 2,
    ), axis=-1)


def _integrate_scipy_ray(opacity, blackbody, incident):
    """Independent I/P ODE, with every channel solved together per cell."""
    scale = blackbody.max()
    state = incident / scale
    for layer in range(opacity.shape[-2]):
        tau_i = CELL_LENGTH * opacity[:, layer, 0]
        tau_p = CELL_LENGTH * opacity[:, layer, 1:]
        source = blackbody[:, layer] / scale

        def derivative(_, flat):
            stokes = flat.reshape(-1, 4)
            contrast = source - stokes[:, 0]
            polarization = stokes[:, 1:]
            rate_i = tau_i * contrast - np.sum(tau_p * polarization, axis=-1)
            rate_p = tau_p * contrast[:, None] - tau_i[:, None] * polarization
            return np.column_stack((rate_i, rate_p)).ravel()

        step = solve_ivp(derivative, (0.0, 1.0), state.ravel(), method="DOP853", rtol=3e-12, atol=1e-14)
        if not step.success:
            raise RuntimeError(step.message)
        state = step.y[:, -1].reshape(-1, 4)
    return state * scale


def _first_order(opacity, blackbody, incident):
    # Integrate dS/ds evaluated at the same incoming Stokes field in every cell.
    contrast = blackbody - incident[:, 0, None, None, None]
    return CELL_LENGTH * np.sum(opacity * contrast[..., None], axis=-2)


def _ray_for_peak(values):
    _, x, y = np.unravel_index(np.argmax(np.abs(values)), values.shape)
    return int(x), int(y)


def _gradient_error(render_spectrum, strength, field, temperature, incident, spectrum):
    scale = np.maximum(np.max(np.abs(spectrum), axis=0), np.max(np.abs(spectrum)) * 1e-6)

    @jax.jit
    def normalized(params):
        outgoing = render_spectrum(
            jnp.exp(params[0]) * strength, jnp.exp(params[1]) * field,
            temperature, incident,
        )
        return (outgoing - incident) / scale

    at = jnp.zeros(2)
    direction = jnp.array([0.6, -0.8])
    _, derivative = jax.jvp(normalized, (at,), (direction,))
    step = 2e-5
    difference = (normalized(at + step * direction) - normalized(at - step * direction)) / (2 * step)
    return float(jnp.linalg.norm(derivative - difference) / jnp.linalg.norm(difference))


def _cold_foreground():
    """Exact circular eigenmodes of two equal-velocity slabs with different temperatures."""
    channel_offsets = np.linspace(-4.0, 4.0, 161) * LINE_WIDTH
    channels = LINE_REST_FREQUENCY + channel_offsets
    centers = np.full(2, LINE_REST_FREQUENCY)
    temperature = np.array([32.0, 7.0])
    strength = np.full(2, 4.0 * LINE_WIDTH * np.sqrt(2 * np.pi) / CELL_LENGTH)
    field = np.tile([0.0, 0.0, 0.04 * LINE_WIDTH / ZEEMAN_COEFFICIENT], (2, 1))
    incident = _incident(channels)
    opacity = _numpy_opacity(channels, centers, strength, field)

    def exact(order):
        modes = np.tile(incident[:, 0, None], (1, 2))
        for layer in order:
            tau = CELL_LENGTH * np.column_stack((
                opacity[:, layer, 0] + opacity[:, layer, 3],
                opacity[:, layer, 0] - opacity[:, layer, 3],
            ))
            source = _planck(channels, temperature[layer])
            modes += -np.expm1(-tau) * (source[:, None] - modes)
        zeros = np.zeros(channels.size)
        return np.column_stack((modes.mean(axis=-1), zeros, zeros, (modes[:, 0] - modes[:, 1]) / 2)) - incident

    def render(order):
        return np.asarray(render_zeeman_triplet(
            channels[:, None], None, LINE_WIDTH, strength[order], field[order],
            ZEEMAN_COEFFICIENT, temperature[order], CELL_LENGTH, stokes_in=incident,
            detuning_hz=channel_offsets[:, None],
        )) - incident

    forward = render(np.array([0, 1]))
    reverse = render(np.array([1, 0]))
    forward_reference = exact((0, 1))
    reversed_reference = exact((1, 0))
    model_error = max(
        max(relative_errors(forward, forward_reference, (("I", 0), ("V", 3))).values()),
        max(relative_errors(reverse, reversed_reference, (("I", 0), ("V", 3))).values()),
    )
    middle = channels.size // 2
    forward_dip = 1 - forward[middle, 0] / forward[:, 0].max()
    reverse_dip = 1 - reverse[middle, 0] / reverse[:, 0].max()
    return channels, (forward, reverse), (forward_reference, reversed_reference), {
        "exact_circular_mode_peak_normalized_error": model_error,
        "cold_foreground_line_center_dip_fraction": float(forward_dip),
        "hot_foreground_line_center_dip_fraction": float(reverse_dip),
    }


def run(crop, output_dir, plot):
    density, field, velocity = load_crop(crop)
    channel_offsets, center_offsets = line_offset_grid(velocity[..., 2])
    channels = LINE_REST_FREQUENCY + channel_offsets
    center = LINE_REST_FREQUENCY + center_offsets
    depth = (np.arange(density.shape[-1]) + 0.5) / density.shape[-1]
    temperature = np.broadcast_to(7.0 + 25.0 / (1.0 + np.exp((depth - 0.48) / 0.075)), density.shape)
    strength = (np.sqrt(2 * np.pi) * LINE_WIDTH / CELL_LENGTH) * density / density.mean()
    opacity = _numpy_opacity(channels, center, strength, field)
    tau_base = CELL_LENGTH * opacity[..., 0].sum(axis=-1).max()
    strength, opacity = strength / tau_base, opacity / tau_base
    blackbody = _planck(channels[:, None, None, None], temperature)
    incident = _incident(channels)
    background = incident[:, None, None, :]
    thin = _first_order(opacity, blackbody, incident)

    @jax.jit
    def render(freq, offsets, centers, integrated_extinction, magnetic_field, temp, boundary):
        spectral_axes = (-1,) + (1,) * centers.ndim
        return render_zeeman_triplet(
            freq.reshape(spectral_axes), None, LINE_WIDTH, integrated_extinction, magnetic_field,
            ZEEMAN_COEFFICIENT, temp, CELL_LENGTH, stokes_in=boundary,
            detuning_hz=offsets.reshape(spectral_axes) - centers,
        )

    predictions = [
        np.asarray(render(channels, channel_offsets, center_offsets, tau * strength, field, temperature, background))
        - background
        for tau in TARGET_DEPTHS
    ]
    reverse = np.asarray(render(
        channels, channel_offsets, center_offsets[..., ::-1], TARGET_DEPTHS[-1] * strength[..., ::-1],
        field[..., ::-1, :], temperature[..., ::-1], background,
    )) - background
    thick = predictions[-1]
    display_ray = _ray_for_peak(thick[..., 0] - reverse[..., 0])
    rays = list(dict.fromkeys((
        display_ray, _ray_for_peak(thick[..., 3]), _ray_for_peak(np.hypot(thick[..., 1], thick[..., 2])),
        (density.shape[0] // 2, density.shape[1] // 2),
    )))
    display_index = rays.index(display_ray)
    case_results = []
    references = []
    for tau, model in zip(TARGET_DEPTHS, predictions):
        cases = np.stack([model[:, x, y, :] for x, y in rays], axis=1)
        reference = np.stack([
            _integrate_scipy_ray(tau * opacity[:, x, y], blackbody[:, x, y], incident) - incident
            for x, y in rays
        ], axis=1)
        references.append(reference)
        total = model + background
        cone_margin = total[..., 0] - np.linalg.norm(total[..., 1:], axis=-1)
        case_results.append({
            "peak_scalar_optical_depth": tau,
            "scipy_iquv_peak_normalized_error": relative_errors(cases, reference, COMPONENTS),
            "plotted_ray_scipy_iv_peak_normalized_error": relative_errors(
                cases[:, display_index], reference[:, display_index], (("I", 0), ("V", 3)),
            ),
            "thin_approx_peak_normalized_error": relative_errors(tau * thin, model, COMPONENTS),
            "max_continuum_subtracted_i_si": float(model[..., 0].max()),
            "min_stokes_cone_margin_over_peak_i": float(cone_margin.min() / total[..., 0].max()),
        })

    reversal_error = relative_errors(reverse, thick, COMPONENTS)
    x, y = display_ray

    def render_selected_ray(strength, field, temperature, boundary):
        return render(channels, channel_offsets, center_offsets[x, y], strength, field, temperature, boundary)

    derivative_error = _gradient_error(
        render_selected_ray, TARGET_DEPTHS[-1] * strength[x, y], field[x, y],
        temperature[x, y], incident, thick[:, x, y],
    )
    slab_channels, (slab_forward, slab_reversed), (slab_reference, slab_reversed_reference), slab = (
        _cold_foreground()
    )
    references = np.stack(references)
    report = {
        "jax": jax.__version__,
        "crop": crop.name,
        "temperature_range_k": [float(temperature.min()), float(temperature.max())],
        "grid_shape_xyz": list(density.shape),
        "reference_rays_xy": [list(ray) for ray in rays],
        "plotted_ray_xy": list(display_ray),
        "cases": case_results,
        "thick_case_reversing_layers_peak_normalized_error": reversal_error,
        "thick_case_directional_jvp_relative_error": derivative_error,
        "self_absorption_slab": slab,
        "checks": {
            "independent_scipy_iquv_below_2e-7": max(
                max(case["scipy_iquv_peak_normalized_error"].values()) for case in case_results
            ) < 2e-7,
            "small_optical_depth_approaches_first_order": case_results[0]["thin_approx_peak_normalized_error"]["I"] < 0.001,
            "thick_intensity_departs_from_first_order": case_results[-1]["thin_approx_peak_normalized_error"]["I"] > 0.3,
            "thick_intensity_sensitive_to_layer_order": reversal_error["I"] > 0.1,
            "total_stokes_preserves_physical_cone": min(
                case["min_stokes_cone_margin_over_peak_i"] for case in case_results
            ) >= -1e-12,
            "finite_depth_jvp_matches_finite_difference": derivative_error < 3e-7,
            "longitudinal_circular_modes_match": slab["exact_circular_mode_peak_normalized_error"] < 2e-11,
            "central_dip_tracks_cold_foreground": slab["cold_foreground_line_center_dip_fraction"] > 0.25
            and slab["hot_foreground_line_center_dip_fraction"] < 0.01,
        },
    }

    def radio_velocity(frequencies):
        return (LINE_REST_FREQUENCY - frequencies) * (LIGHT_SPEED / LINE_REST_FREQUENCY) / 1e3

    np.savez_compressed(
        output_dir / "zeeman_depth_observables.npz", velocity_kms=radio_velocity(channels),
        peak_optical_depths=np.array(TARGET_DEPTHS), continuum_subtracted_stokes=np.stack(predictions),
        first_order_thick=TARGET_DEPTHS[-1] * thin, reversed_thick=reverse,
        reference_rays_xy=np.asarray(rays), scipy_reference_stokes=references,
        slab_velocity_kms=radio_velocity(slab_channels), slab_forward=slab_forward, slab_reversed=slab_reversed,
        slab_reference=slab_reference, slab_reversed_reference=slab_reversed_reference,
    )
    (output_dir / "zeeman_depth_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if plot:
        from plot_zeeman_depth import save_zeeman_depth_figure

        save_zeeman_depth_figure(
            output_dir / "zeeman_depth_diagnostics.png", radio_velocity(channels), TARGET_DEPTHS,
            np.stack([cube[:, x, y] for cube in predictions]), TARGET_DEPTHS[-1] * thin[:, x, y],
            reverse[:, x, y], display_ray, radio_velocity(slab_channels), slab_forward, slab_reversed,
            reference_spectra=references[:, :, display_index], slab_reference=slab_reference,
            slab_reversed_reference=slab_reversed_reference,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = run(args.crop, args.output_dir, not args.no_plot)
    print(json.dumps(report, indent=2))
    failures = [name for name, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Finite-depth Zeeman checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
