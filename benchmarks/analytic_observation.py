"""Check full image and interferometric observation operators against analytic scenes."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.scipy.special import erf as jax_erf
import numpy as np
from scipy.special import erf

from jaxpolrt.instrument import (
    apply_spectral_channels,
    convolve_stokes_beam,
    gaussian_beam_kernel,
    spectral_channel_weights,
)
from jaxpolrt.interferometry import baselines_in_wavelengths, sample_stokes_visibilities


LIGHT_SPEED = 299_792_458.0
JANSKY = 1e-26


def component_errors(actual, expected):
    axes = tuple(range(expected.ndim - 1))
    return np.max(np.abs(actual - expected), axis=axes) / np.max(np.abs(expected), axis=axes)


def covariance(major, minor, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return (rotation * np.square([major, minor])) @ rotation.T


def gaussian_image(coordinates, matrix):
    squared_radius = np.einsum("...i,ij,...j->...", coordinates, np.linalg.inv(matrix), coordinates)
    return np.exp(-0.5 * squared_radius)


def image_benchmark():
    # Angular scales resolve both the source and rotated instrument beam.
    arc = 3e-6
    nx, ny = 71, 61
    pixel = arc * np.array([0.23, 0.28])
    x, y = (size * (np.arange(n) - n // 2) for n, size in zip((nx, ny), pixel))
    coordinates = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1) - arc * np.array([0.36, -0.41])
    source_matrix = covariance(1.04 * arc, 0.72 * arc, 0.38)
    beam_major, beam_minor, beam_angle = 0.82 * arc, 0.51 * arc, -0.71
    stokes_amplitudes = 1e-18 * np.array([2.1, 0.29, -0.17, 0.032])
    sky = gaussian_image(coordinates, source_matrix)[..., None] * stokes_amplitudes

    frequency = 345e9
    width = 1.2e6
    offsets = width * np.array([-5.9, -4.5, -3, -2.4, -1.7, -1.16, -0.52, -0.17,
                                0.26, 0.55, 1.02, 1.5, 2.02, 2.9, 3.7, 5.3])
    receiver_offsets = offsets[[1, 4, 6, 9, 12, 15]]
    weights = spectral_channel_weights(frequency + offsets, frequency + receiver_offsets)
    spectral_normalization = width * np.sqrt(np.pi / 2)

    @jax.jit
    def observe(parameters):
        log_size, angle_shift, center_shift = parameters
        kernel = gaussian_beam_kernel(
            pixel, beam_major * jnp.exp(log_size), beam_minor, beam_angle + angle_shift,
            half_width=(24, 23),
        )
        standardized = (offsets / width - center_shift) / np.sqrt(2)
        native = spectral_normalization * jnp.diff(jax_erf(standardized)) / np.diff(offsets)
        blurred = convolve_stokes_beam(sky, kernel)
        return apply_spectral_channels(native[:, None, None, None] * blurred, weights)

    def independent(parameters):
        log_size, angle_shift, center_shift = parameters
        matrix = source_matrix + covariance(beam_major * np.exp(log_size), beam_minor, beam_angle + angle_shift)
        peak = np.sqrt(np.linalg.det(source_matrix) / np.linalg.det(matrix))
        profile = peak * gaussian_image(coordinates, matrix)
        standardized = (receiver_offsets / width - center_shift) / np.sqrt(2)
        channels = spectral_normalization * np.diff(erf(standardized)) / np.diff(receiver_offsets)
        return channels[:, None, None, None] * profile[None, ..., None] * stokes_amplitudes

    truth = np.zeros(3)
    direction = np.array([0.29, -0.41, 0.21])
    observed, tangent = jax.jvp(observe, (truth,), (direction,))
    step = 2e-5
    reference = independent(truth)
    reference_tangent = (independent(truth + step * direction) - independent(truth - step * direction)) / (2 * step)
    errors = component_errors(observed, reference)
    tangent_errors = component_errors(tangent, reference_tangent)
    # The analytic beam has infinite support. The 6.7-sigma sampled support
    # and large image make both truncation and omitted edge flux negligible.
    checks = {
        "full_iquv_matches_spatial_and_spectral_gaussians": bool(np.all(errors < 2e-8)),
        "beam_and_line_center_directional_ad_matches_analytic_difference": bool(np.all(tangent_errors < 2e-7)),
    }
    return {
        "image_shape": [nx, ny],
        "native_frequency_bins": offsets.size - 1,
        "receiver_frequency_bins": receiver_offsets.size - 1,
        "peak_normalized_errors": errors.tolist(),
        "peak_normalized_directional_derivative_errors": tangent_errors.tolist(),
        "checks": checks,
    }


def visibility_benchmark():
    center = 1.665e9
    native_edges = center + 1e6 * np.array([-108, -92, -71, -43, -22, -3, 15, 41, 68, 93, 121])
    frequencies = 0.5 * (native_edges[:-1] + native_edges[1:])
    widths = np.diff(native_edges)
    channels = np.array([0, 3, 7, 10])
    receiver_edges = native_edges[channels]
    response = spectral_channel_weights(native_edges, receiver_edges)

    l = np.linspace(-0.12, 0.12, 7)
    m = np.linspace(-0.086, 0.086, 6)
    ll, mm = np.meshgrid(l, m, indexing="ij")
    radius_squared = ll**2 + mm**2
    n = np.sqrt(1 - radius_squared)
    solid_angle = (l[1] - l[0]) * (m[1] - m[0]) / n
    source_x, source_y = np.array([0, 5]), np.array([4, 1])
    ray_vectors = np.stack((ll, mm, n - 1), axis=-1)[source_x, source_y]
    source_radius_squared = radius_squared[source_x, source_y]
    flux = JANSKY * np.array([[1.4, 0.23, -0.18, 0.09], [0.73, -0.15, 0.11, -0.047]])
    indices = np.array([-0.67, 0.32])
    native_flux = flux[None, :, :] * (frequencies[:, None, None] / center) ** indices[None, :, None]

    baselines = np.array([[0, 0, 0], [2.3, -0.7, 5.4], [-4.4, 3.4, 7.2], [18, -9.7, 30],
                          [-18, 9.7, -30], [-27, 33, 42], [49, 18, -54]])
    beam_width = 0.105 * center / frequencies

    def visibilities(parameters, chunk_size):
        log_baseline_scale, log_beam_width_scale, log_first_flux_scale = parameters
        source_scaling = jnp.stack((jnp.exp(log_first_flux_scale), jnp.array(1.0)))
        scaled_flux = native_flux * source_scaling[None, :, None]
        source_intensity = scaled_flux / solid_angle[source_x, source_y][None, :, None]
        sky = jnp.zeros((frequencies.size, l.size, m.size, 4)).at[:, source_x, source_y, :].set(source_intensity)
        width = beam_width * jnp.exp(log_beam_width_scale)
        primary_beam = jnp.exp(-0.5 * radius_squared[None, :, :] / width[:, None, None] ** 2)
        uvw = baselines_in_wavelengths(baselines * jnp.exp(log_baseline_scale), frequencies)
        native = sample_stokes_visibilities(
            sky, l, m, uvw, solid_angle, primary_beam=primary_beam, baseline_chunk_size=chunk_size,
        )
        return apply_spectral_channels(native, response)

    def independent(parameters, *, include_w=True, native_phases=True):
        baseline_scale, beam_scale, source_scale = np.exp(parameters)
        source_flux = native_flux * np.array([source_scale, 1.0])[None, :, None]
        attenuation = np.exp(-0.5 * source_radius_squared[None, :] / (beam_width[:, None] * beam_scale) ** 2)
        displacement = ray_vectors if include_w else ray_vectors * np.array([1, 1, 0])
        delay_seconds = baseline_scale * baselines @ displacement.T / LIGHT_SPEED
        band_centers = 0.5 * (receiver_edges[:-1] + receiver_edges[1:])
        phase_frequencies = frequencies if native_phases else np.repeat(band_centers, np.diff(channels))
        phasor = np.exp(-2j * np.pi * phase_frequencies[:, None, None] * delay_seconds[None, :, :])
        monochromatic = np.einsum("fbs,fs,fsq->fbq", phasor, attenuation, source_flux)
        # The receiver averages the complex monochromatic samples with the
        # widths of their native bins, rather than evaluating a center phase.
        return np.stack([
            np.average(monochromatic[start:stop], axis=0, weights=widths[start:stop])
            for start, stop in zip(channels[:-1], channels[1:])
        ])

    truth = np.zeros(3)
    direction = np.array([0.37, -0.22, 0.29])
    observe = jax.jit(lambda parameters: visibilities(parameters, 3))
    result, tangent = jax.jvp(observe, (truth,), (direction,))
    alternate = jax.jit(lambda parameters: visibilities(parameters, 5))(truth)
    reference = independent(truth)
    step = 5e-7
    tangent_reference = (independent(truth + step * direction) - independent(truth - step * direction)) / (2 * step)
    errors = component_errors(result, reference)
    tangent_errors = component_errors(tangent, tangent_reference)
    chunk_errors = component_errors(result, alternate)
    no_w = component_errors(independent(truth, include_w=False), reference)
    center_only_phase = component_errors(independent(truth, native_phases=False), reference)
    backward = np.asarray(result[:, 4])
    forward = np.asarray(result[:, 3])
    reversal = component_errors(backward, forward.conj())
    checks = {
        "complex_receiver_iquv_matches_two_source_formula": bool(np.all(errors < 2e-12)),
        "baseline_beam_and_flux_directional_ad_matches_analytic_difference": bool(np.all(tangent_errors < 2e-7)),
        "baseline_chunking_and_conjugate_baseline_preserve_visibilities": bool(
            max(np.max(chunk_errors), np.max(reversal)) < 2e-13
        ),
        "w_term_and_native_phase_sampling_are_resolved": bool(min(no_w[0], center_only_phase[0]) > 0.03),
    }
    return {
        "baselines": baselines.shape[0],
        "native_frequency_nodes": frequencies.size,
        "receiver_frequency_bins": receiver_edges.size - 1,
        "units": "W m^-2 Hz^-1",
        "peak_normalized_errors": errors.tolist(),
        "peak_normalized_directional_derivative_errors": tangent_errors.tolist(),
        "peak_normalized_chunk_size_errors": chunk_errors.tolist(),
        "peak_normalized_baseline_reversal_errors": reversal.tolist(),
        "peak_normalized_error_without_w": no_w.tolist(),
        "peak_normalized_error_with_receiver_center_phases": center_only_phase.tolist(),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path to a JSON report")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = {
        "jax": jax.__version__,
        "device": jax.default_backend(),
        "stokes_order": ["I", "Q", "U", "V"],
        "image": image_benchmark(),
        "visibility": visibility_benchmark(),
    }
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    failures = [name for result in (report["image"], report["visibility"])
                for name, passed in result["checks"].items() if not passed]
    if failures:
        raise SystemExit("Analytic observation checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
