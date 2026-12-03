"""Validate 3D Cartesian Rayleigh transfer in the plane-parallel limit."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

from jaxpolrt.cartesian_rays import cell_center_ray_paths, trace_cartesian_rays
from jaxpolrt.rayleigh_cartesian import render_rayleigh_cartesian, solve_rayleigh_cartesian
from rayleigh_slab import exact_emergent, scattering_matrix


def angular_quadrature(mu, weights, azimuth):
    transverse = np.sqrt(1 - mu**2)[:, None]
    cos_phi, sin_phi = np.cos(azimuth), np.sin(azimuth)
    polar = np.broadcast_to(mu[:, None], (mu.size, azimuth.size))
    directions = np.stack((transverse * cos_phi, transverse * sin_phi, polar), axis=-1)
    meridians = np.stack((polar * cos_phi, polar * sin_phi, -np.broadcast_to(transverse, polar.shape)), axis=-1)
    solid_angles = np.repeat(weights * (2 * np.pi / azimuth.size), azimuth.size)
    return directions.reshape(-1, 3), solid_angles, meridians.reshape(-1, 3)


def meridian_rotation(directions, meridians):
    """Calculate the passive rotation from the renderer's projected +x basis."""
    first = np.array([1.0, 0.0, 0.0]) - directions[:, :1] * directions
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    second = np.cross(directions, first)
    cosine = np.sum(meridians * first, axis=-1)
    sine = np.sum(meridians * second, axis=-1)
    return cosine**2 - sine**2, 2 * cosine * sine


def build_renderer(cells_per_layer, layer_thickness, directions, weights, meridians):
    """Trace all center and surface rays on a periodically repeated tile."""
    nx = ny = 2
    shape = (nx, ny, 2 * cells_per_layer)
    dx, dy = 0.63, 0.77
    dz = layer_thickness / cells_per_layer
    spacing = (dx, dy, dz)
    periodic = (True, True, False)
    center_paths = cell_center_ray_paths(shape, spacing, directions, periodic_axes=periodic)

    x = dx * (np.arange(nx) + 0.5)[None, :, None]
    y = dy * (np.arange(ny) + 0.5)[None, None, :]
    signed_mu = directions[:, 2, None, None]
    height = dz * shape[-1]
    exit_face = np.where(signed_mu > 0, height, 0)
    origins = np.stack(np.broadcast_arrays(x, y, exit_face), axis=-1)
    camera_paths = trace_cartesian_rays(
        shape, spacing, origins, directions[:, None, None, :], periodic_axes=periodic,
    )
    true_length = height / np.abs(signed_mu)
    camera_length_error = np.max(np.abs(np.asarray(camera_paths.length).sum(axis=-1) / true_length - 1))
    cosine2, sine2 = (value[:, None, None] for value in meridian_rotation(directions, meridians))

    @jax.jit
    def render(material):
        layers = jnp.repeat(material, cells_per_layer, axis=-1)
        absorption, scattering, blackbody = jnp.broadcast_to(layers[:, None, None, :], (3, *shape))
        solution = solve_rayleigh_cartesian(
            absorption, scattering, blackbody, directions, weights, center_paths, tol=1e-11,
        )

        def view(direction, paths):
            return render_rayleigh_cartesian(
                absorption, scattering, blackbody, solution.moments, direction, paths,
            )

        images = jax.vmap(view)(directions, camera_paths)
        intensity, q, u, circular = jnp.moveaxis(images, -1, 0)
        rotated = jnp.stack((intensity, cosine2 * q + sine2 * u, -sine2 * q + cosine2 * u, circular), axis=-1)
        return rotated, solution.relative_residual

    return render, float(camera_length_error)


def peak_errors(candidate, reference):
    return np.max(np.abs(candidate - reference[:, None, None, :]), axis=(0, 1, 2)) / np.max(
        np.abs(reference), axis=0,
    )


def benchmark():
    mu, polar_weights = leggauss(8)
    azimuth = 0.23 + (2 * np.pi / 4) * np.arange(4)
    directions, weights, meridians = angular_quadrature(mu, polar_weights, azimuth)
    thickness = np.array([0.72, 0.72])
    base = np.array([[0.33, 0.28], [0.87, 0.54], [1.35, 0.48]])
    phase = scattering_matrix(mu, polar_weights)
    vacuum = np.zeros((mu.size, 2))

    def independent(log_scales):
        return exact_emergent(mu, phase, thickness, *(base * np.exp(log_scales)), vacuum, vacuum)

    reference = independent(np.zeros_like(base))
    direction_reference = np.repeat(reference, azimuth.size, axis=0)
    levels = np.array([4, 8, 16, 32])
    errors = []
    ray_length_errors = []
    source_residuals = []
    transverse_spreads = []
    peak = float(np.max(reference[:, 0]))
    for level in levels:
        render, length_error = build_renderer(int(level), thickness[0], directions, weights, meridians)
        images, residual = render(base)
        model = np.asarray(images)
        errors.append(peak_errors(model[..., :2], direction_reference))
        ray_length_errors.append(length_error)
        source_residuals.append(float(residual))
        transverse_spreads.append(float(np.max(np.abs(model - model[:, :1, :1, :])) / peak))
    errors = np.asarray(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    cross_polarization = float(np.max(np.abs(model[..., 2:])) / peak)

    def finest(log_scales):
        return render(base * jnp.exp(log_scales))[0][..., :2]

    point = np.zeros_like(base)
    perturbation = np.array([[0.23, -0.16], [-0.13, 0.24], [0.30, -0.25]])
    _, tangent = jax.jvp(finest, (point,), (perturbation,))
    step = 1e-4
    above, below = point + step * perturbation, point - step * perturbation
    exact_derivative = (independent(above) - independent(below)) / (2 * step)
    reference_tangent = np.repeat(exact_derivative, azimuth.size, axis=0)
    tangent_error = peak_errors(tangent, reference_tangent)
    finite_difference = np.asarray((finest(above) - finest(below)) / (2 * step))
    discrete_tangent_error = np.max(np.abs(tangent - finite_difference), axis=(0, 1, 2)) / np.max(
        np.abs(finite_difference), axis=(0, 1, 2),
    )
    checks = {
        "periodic_camera_ray_lengths_match_slab": bool(max(ray_length_errors) < 1e-12),
        "source_residuals_below_1e-10": bool(max(source_residuals) < 1e-10),
        "transverse_translation_symmetry": bool(max(transverse_spreads) < 1e-10),
        "meridian_u_and_v_below_1e-10": cross_polarization < 1e-10,
        "near_second_order_depth_convergence": bool(np.all(orders > 1.8)),
        "finest_iq_agrees_with_continuous_slab": bool(np.all(errors[-1] < 2e-3)),
        "directional_ad_agrees_with_exact_slab_derivative": bool(np.all(tangent_error < 3e-3)),
        "directional_ad_matches_discrete_finite_difference": bool(np.all(discrete_tangent_error < 1e-7)),
    }
    report = {
        "jax": jax.__version__,
        "polar_nodes": mu.size,
        "azimuth_nodes": azimuth.size,
        "transverse_shape": [2, 2],
        "material_layer_thicknesses_m": thickness.tolist(),
        "optical_depth": float(thickness @ (base[0] + base[1])),
        "layer_albedos": (base[1] / (base[0] + base[1])).tolist(),
        "stokes_order": ["I", "Q"],
        "depth_cells": (2 * levels).tolist(),
        "peak_normalized_errors": errors.tolist(),
        "observed_depth_refinement_orders": orders.tolist(),
        "relative_source_residuals": source_residuals,
        "max_relative_camera_path_length_error": max(ray_length_errors),
        "max_transverse_stokes_spread_over_peak_i": max(transverse_spreads),
        "max_meridian_u_v_over_peak_i": cross_polarization,
        "log_parameter_direction_absorption_scattering_blackbody": perturbation.tolist(),
        "peak_normalized_tangent_errors": tangent_error.tolist(),
        "peak_normalized_discrete_tangent_errors": discrete_tangent_error.tolist(),
        "checks": checks,
    }
    arrays = {
        "mu": mu, "azimuth": azimuth, "reference": reference, "depth_cells": 2 * levels,
        "model": model.reshape(mu.size, azimuth.size, 2, 2, 4), "errors": errors,
        "tangent": np.asarray(tangent).reshape(mu.size, azimuth.size, 2, 2, 2),
        "tangent_reference": exact_derivative,
    }
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Directory for numerical arrays and metrics")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report, arrays = benchmark()
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "cartesian_rayleigh_slab.json").write_text(encoded + "\n", encoding="utf-8")
        np.savez_compressed(args.output_dir / "cartesian_rayleigh_slab.npz", **arrays)
    failures = [label for label, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Cartesian Rayleigh slab checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
