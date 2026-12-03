"""Benchmark finite-depth CATS Stokes images and interferometric visibilities."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cats import (
    CATS_CROP,
    CELL_LENGTH,
    LIGHT_SPEED,
    LINE_REST_FREQUENCY,
    LINE_WIDTH,
    PARSEC,
    ZEEMAN_COEFFICIENT,
    line_offset_grid,
    load_crop,
    relative_errors,
)
from observation_reference import reference_line_cube, reference_observation
from zeeman_depth import TARGET_DEPTHS, _incident, _numpy_opacity
from jaxpolrt import (
    apply_spectral_channels,
    baselines_in_wavelengths,
    convolve_stokes_beam,
    gaussian_beam_kernel,
    planck_nu,
    render_zeeman_triplet,
    sample_stokes_visibilities,
    spectral_channel_weights,
)


DISTANCE_M = 140.0 * PARSEC
PIXEL_RAD = CELL_LENGTH / DISTANCE_M
BEAM_SIGMA_RAD = (1.5 * PIXEL_RAD, 0.95 * PIXEL_RAD)
BEAM_ANGLE_RAD = 0.57
BEAM_HALF_WIDTH = (7, 7)
PRIMARY_SIGMA_RAD = 7.0 * PIXEL_RAD
RECEIVER_CHANNELS = 25
BASELINES = 129
COMPONENTS = tuple(zip("IQUV", range(4)))


def measured(function, *args):
    start = perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, perf_counter() - start


def _instrument_geometry(shape, frequencies):
    x, y = ((np.arange(n) - (n - 1) / 2) * PIXEL_RAD for n in shape[:2])
    radius_squared = x[:, None] ** 2 + y[None, :] ** 2
    area = PIXEL_RAD**2 / np.sqrt(1 - radius_squared)
    primary_radius = radius_squared[None, :, :] / (
        PRIMARY_SIGMA_RAD * LINE_REST_FREQUENCY / frequencies[:, None, None]
    ) ** 2
    index = np.arange(BASELINES)
    length = 900.0 * index / (BASELINES - 1)
    angle = np.pi * (3 - np.sqrt(5)) * index
    baselines = np.column_stack((length * np.cos(angle), length * np.sin(angle), 0.6 * length * np.sin(0.31 * index)))
    return x, y, area, primary_radius, baselines


def _frequency_bins(channel_offsets):
    # Keep both sets of edges relative to the rest frequency so fitting
    # retains small shifts when the carrier frequency is many GHz.
    spacing = channel_offsets[1] - channel_offsets[0]
    edges = np.concatenate((
        [channel_offsets[0] - spacing / 2],
        (channel_offsets[:-1] + channel_offsets[1:]) / 2,
        [channel_offsets[-1] + spacing / 2],
    ))
    receiver_edges = np.linspace(edges[0] + 0.22 * spacing, edges[-1] - 0.38 * spacing, RECEIVER_CHANNELS + 1)
    return edges, receiver_edges, spacing


def benchmark(crop, output_dir, plot):
    density, field, velocity = load_crop(crop)
    channel_offsets, center_offsets = line_offset_grid(velocity[..., 2])
    frequencies = LINE_REST_FREQUENCY + channel_offsets
    center = LINE_REST_FREQUENCY + center_offsets
    detuning = channel_offsets[:, None, None, None] - center_offsets
    depth = (np.arange(density.shape[-1]) + 0.5) / density.shape[-1]
    temperature = np.broadcast_to(7.0 + 25.0 / (1.0 + np.exp((depth - 0.48) / 0.075)), density.shape)
    strength = (np.sqrt(2 * np.pi) * LINE_WIDTH / CELL_LENGTH) * density / density.mean()
    opacity = _numpy_opacity(frequencies, center, strength, field)
    strength *= TARGET_DEPTHS[-1] / (CELL_LENGTH * opacity[..., 0].sum(axis=-1).max())
    incident = _incident(frequencies)

    l, m, area, primary_radius, baselines = _instrument_geometry(density.shape, frequencies)
    native_edges, receiver_edges, spacing = _frequency_bins(channel_offsets)
    background = incident[:, None, None, :]

    @jax.jit
    def observe(parameters):
        factors = jnp.exp(parameters)
        native = render_zeeman_triplet(
            frequencies[:, None, None, None], None, LINE_WIDTH,
            factors[0] * strength, factors[1] * field, ZEEMAN_COEFFICIENT,
            factors[2] * temperature, CELL_LENGTH, stokes_in=background, detuning_hz=detuning,
        ) - background
        spectral = spectral_channel_weights(native_edges, receiver_edges + parameters[4] * spacing)
        kernel = gaussian_beam_kernel(
            PIXEL_RAD, BEAM_SIGMA_RAD[0] * factors[3], BEAM_SIGMA_RAD[1] * factors[3],
            BEAM_ANGLE_RAD, half_width=BEAM_HALF_WIDTH,
        )
        images = convolve_stokes_beam(apply_spectral_channels(native, spectral), kernel)
        antenna = jnp.exp(-0.5 * primary_radius / factors[6]**2)
        uvw = baselines_in_wavelengths(factors[5] * baselines, frequencies)
        fine_vis = sample_stokes_visibilities(native, l, m, uvw, area, primary_beam=antenna)
        # Average complex fringes over each receiver channel after evaluating
        # the primary beam and spatial frequency at the native frequencies.
        return native, images, apply_spectral_channels(fine_vis, spectral)

    zero = jnp.zeros(7)
    (native, images, vis), first_forward = measured(observe, zero)
    warm_forward = median(measured(observe, zero)[1] for _ in range(3))
    brightness_unit = planck_nu(LINE_REST_FREQUENCY, 30.0)
    flux_unit = brightness_unit * area.sum()

    def objective(parameters):
        _, image, visibility = observe(parameters)
        # Energy in I and V gives real scalar observables in both domains.
        bright = (image[..., 0] / brightness_unit) ** 2 + (20 * image[..., 3] / brightness_unit) ** 2
        fringes = jnp.abs(visibility[..., 0] / flux_unit) ** 2 + jnp.abs(20 * visibility[..., 3] / flux_unit) ** 2
        return jnp.mean(bright) + jnp.mean(fringes)

    differentiate = jax.jit(jax.value_and_grad(objective))
    (_, derivative), first_reverse = measured(differentiate, zero)
    warm_reverse = median(measured(differentiate, zero)[1] for _ in range(3))
    direction = jnp.array([0.27, -0.14, 0.21, 0.12, -0.19, 0.17, -0.18])
    step = 3e-5
    fd = float((objective(step * direction) - objective(-step * direction)) / (2 * step))
    adjoint_error = abs(float(jnp.vdot(derivative, direction)) - fd) / abs(fd)

    reference_native = reference_line_cube(frequencies, center, strength, field, temperature, incident)
    primary_beam = np.exp(-0.5 * primary_radius)
    reference_image, reference_vis = reference_observation(
        reference_native, native_edges, receiver_edges, PIXEL_RAD, *BEAM_SIGMA_RAD,
        BEAM_ANGLE_RAD, BEAM_HALF_WIDTH, baselines, frequencies, l, m, area, primary_beam,
    )
    native, images, vis = map(np.asarray, (native, images, vis))
    native_error = relative_errors(native, reference_native, COMPONENTS)
    image_error = relative_errors(images, reference_image, COMPONENTS)
    vis_error = relative_errors(vis, reference_vis, COMPONENTS)

    # At zero spacing the wide-field Fourier phase is zero, so the result
    # must equal the channel-averaged sky flux through the primary beam.
    zero_native = np.einsum("cxyk,cxy,xy->ck", native, primary_beam, area)
    zero_reference = np.asarray(apply_spectral_channels(zero_native, spectral_channel_weights(native_edges, receiver_edges)))
    zero_error = max(relative_errors(vis[:, 0], zero_reference, COMPONENTS).values())
    report = {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "grid_shape_xyz": list(density.shape),
        "native_channels": len(frequencies),
        "receiver_channels": RECEIVER_CHANNELS,
        "baselines": BASELINES,
        "peak_scalar_optical_depth": TARGET_DEPTHS[-1],
        "pixel_size_arcseconds": float(PIXEL_RAD * 180 / np.pi * 3600),
        "synthesized_beam_sigma_pixels": [sigma / PIXEL_RAD for sigma in BEAM_SIGMA_RAD],
        "native_peak_normalized_error": native_error,
        "m8_image_peak_normalized_error": image_error,
        "m9_complex_visibility_peak_normalized_error": vis_error,
        "zero_spacing_flux_error": zero_error,
        "gradient": {
            "parameters": ["log_opacity", "log_field", "log_temperature", "log_imaging_beam_width",
                           "channel_offset_in_native_bins", "log_baseline_scale", "log_primary_beam_width"],
            "values": np.asarray(derivative).tolist(),
            "directional_relative_error_against_finite_difference": adjoint_error,
        },
        "timing_seconds": {
            "forward_first_including_compile": first_forward, "forward_warm_median": warm_forward,
            "value_and_gradient_first_including_compile": first_reverse, "value_and_gradient_warm_median": warm_reverse,
        },
        "checks": {
            "native_iquv_matches_scipy": max(native_error.values()) < 2e-8,
            "m8_beam_and_channel_images_match_independent_reference": max(image_error.values()) < 2e-8,
            "m9_complex_visibilities_match_independent_reference": max(vis_error.values()) < 2e-8,
            "zero_spacing_equals_primary_beam_weighted_flux": zero_error < 2e-12,
            "combined_physical_and_instrument_ad_matches_fd": adjoint_error < 2e-6,
        },
    }
    receiver_centers = (receiver_edges[:-1] + receiver_edges[1:]) / 2
    velocity_kms = -receiver_centers * LIGHT_SPEED / LINE_REST_FREQUENCY / 1e3
    uv_distance = np.linalg.norm(baselines[:, :2], axis=1) * LINE_REST_FREQUENCY / LIGHT_SPEED / 1000
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "observation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        output_dir / "observation_data.npz", receiver_edges_hz=receiver_edges + LINE_REST_FREQUENCY,
        native_frequency_hz=frequencies, velocity_kms=velocity_kms, native_iquv=native,
        image_iquv=images, reference_image_iquv=reference_image, baselines_m=baselines,
        visibility_jy=vis * 1e26, reference_visibility_jy=reference_vis * 1e26,
    )
    if plot:
        from plot_observation import save_observation_figure

        native_middle = np.argmin(np.abs(channel_offsets - receiver_centers[len(receiver_centers) // 2]))
        save_observation_figure(
            output_dir / "observation_diagnostics.png", velocity_kms, native[native_middle, ..., 0],
            images, reference_image, uv_distance, vis * 1e26, reference_vis * 1e26,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP, help="CATS snapshot crop")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for data and diagnostics")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.crop, args.output_dir, not args.no_plot)
    print(json.dumps(report, indent=2))
    failures = [label for label, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Observation checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
