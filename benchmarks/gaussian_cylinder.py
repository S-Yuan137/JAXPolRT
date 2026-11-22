"""Compare a finite, thermally emitting Rayleigh cylinder with RADMC-3D."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.radmc_gaussian_cylinder import run_radmc_gaussian_cylinder
from jaxpolrt import (
    cell_center_ray_paths,
    planck_nu,
    render_rayleigh_cartesian,
    solve_rayleigh_cartesian,
    trace_cartesian_rays,
)


RADIUS_M = 1.495978707e13  # 100 au
WAVELENGTH_UM = 870.0
TEMPERATURE_K = 30.0
FREQUENCY_HZ = 299_792_458.0 / (WAVELENGTH_UM * 1e-6)
KAPPA_ABSORPTION = 0.05  # m²/kg
KAPPA_SCATTERING = 0.05  # m²/kg
NORMAL_OPTICAL_DEPTH = 1.0
CAMERA_DIRECTION = np.array([0.0, 0.0, 1.0])
SEEDS = (5415, 17285, 315731)


def gaussian_density(cells_per_radius):
    """Return a finite y-aligned Gaussian cylinder and its uniform cell size."""
    shape = (4 * cells_per_radius, 6 * cells_per_radius, 4 * cells_per_radius)
    step = RADIUS_M / cells_per_radius
    x = ((np.arange(shape[0]) + 0.5) * step - shape[0] * step / 2) / RADIUS_M
    z = ((np.arange(shape[2]) + 0.5) * step - shape[2] * step / 2) / RADIUS_M
    profile = np.exp(-x[:, None, None]**2 - z[None, None, :]**2)
    density_scale = NORMAL_OPTICAL_DEPTH / (
        (KAPPA_ABSORPTION + KAPPA_SCATTERING) * step * np.max(profile.sum(axis=-1))
    )
    density = np.broadcast_to(density_scale * profile, shape)
    return density, step


def angular_rule(polar_order, azimuth_order):
    mu, polar_weights = np.polynomial.legendre.leggauss(polar_order)
    azimuth = 2 * np.pi * (np.arange(azimuth_order) + 0.5) / azimuth_order
    transverse = np.sqrt(1 - mu**2)[:, None]
    directions = np.stack(np.broadcast_arrays(
        transverse * np.cos(azimuth), transverse * np.sin(azimuth), mu[:, None],
    ), axis=-1).reshape(-1, 3)
    weights = np.repeat(polar_weights, azimuth_order) * (2 * np.pi / azimuth_order)
    return directions, weights


def camera_paths(shape, step):
    x = (np.arange(shape[0]) + 0.5) * step
    y = (np.arange(shape[1]) + 0.5) * step
    origins = np.stack(np.broadcast_arrays(x[:, None], y[None, :], shape[2] * step), axis=-1)
    return trace_cartesian_rays(shape, step, origins, CAMERA_DIRECTION)


@jax.jit
def render(log_factors, density, directions, weights, interior_paths, image_paths):
    factors = jnp.exp(log_factors)
    absorption = KAPPA_ABSORPTION * density * factors[0]
    scattering = KAPPA_SCATTERING * density * factors[1]
    blackbody = planck_nu(FREQUENCY_HZ, TEMPERATURE_K * factors[2])
    solution = solve_rayleigh_cartesian(absorption, scattering, blackbody, directions, weights, interior_paths)
    image = render_rayleigh_cartesian(absorption, scattering, blackbody, solution.moments, CAMERA_DIRECTION, image_paths)
    return image, solution.relative_residual


def timed_call(function, *args):
    start = perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, perf_counter() - start


def peak_normalized_difference(model, reference):
    return float(np.max(np.abs(model - reference)) / np.max(np.abs(reference)))


def polarization_difference(model, reference, mask):
    model_fraction = model[mask, 1:3] / model[mask, 0, None]
    reference_fraction = reference[mask, 1:3] / reference[mask, 0, None]
    return np.max(np.abs(model_fraction - reference_fraction), axis=0)


def benchmark(cells_per_radius, photons, radmc3d, output_dir, plot):
    density, cell_length = gaussian_density(cells_per_radius)
    images = {}
    runtimes = {}
    zero = jnp.zeros(3)
    image_paths = camera_paths(density.shape, cell_length)
    for name, orders in (("coarse", (4, 8)), ("medium", (6, 12)), ("fine", (8, 16))):
        directions, weights = angular_rule(*orders)
        setup_start = perf_counter()
        interior = cell_center_ray_paths(density.shape, cell_length, directions)
        setup_seconds = perf_counter() - setup_start
        arguments = jax.block_until_ready(jax.device_put((density, directions, weights, interior, image_paths)))
        (image, residual), first = timed_call(render, zero, *arguments)
        images[name] = np.asarray(image)
        runtimes[name] = {
            "angular_nodes": len(directions),
            "padded_segments_per_ray": interior.length.shape[-1],
            "path_buffer_bytes": interior.cell_index.nbytes + interior.length.nbytes,
            "host_geometry_seconds": setup_seconds,
            "first_render_seconds_including_compile": first,
            "scattering_relative_residual": float(residual),
        }

    # Keep the full fine-angle ray geometry and grid on the chosen JAX device.
    runtimes["fine"]["warm_render_median_seconds"] = median(
        timed_call(render, zero, *arguments)[1] for _ in range(3)
    )
    blackbody = planck_nu(FREQUENCY_HZ, TEMPERATURE_K)

    def observable(log_factors, *geometry):
        image, _ = render(log_factors, *geometry)
        return jnp.mean(image[..., 0] + 0.3 * image[..., 1]) / blackbody

    differentiated = jax.jit(jax.value_and_grad(observable, argnums=(0, 1)))
    (_, (gradient, density_gradient)), first_gradient = timed_call(differentiated, zero, *arguments)
    warm_gradient = median(timed_call(differentiated, zero, *arguments)[1] for _ in range(3))
    direction = np.array([0.2, 0.37, -0.21])
    ix, iy, iz = np.indices(density.shape)
    log_density_direction = jnp.asarray(0.12 * (np.cos(0.4 * ix + 0.3 * iz) + 0.3 * np.sin(0.6 * iy)))
    step = 3e-4
    plus, minus = (
        float(observable(
            sign * step * direction, arguments[0] * jnp.exp(sign * step * log_density_direction), *arguments[1:],
        ))
        for sign in (1, -1)
    )
    finite_difference = (plus - minus) / (2 * step)
    log_density_gradient = arguments[0] * density_gradient
    adjoint = float(gradient @ direction + jnp.vdot(log_density_gradient, log_density_direction))
    derivative_error = abs(adjoint - finite_difference) / abs(finite_difference)

    samples = np.stack([
        run_radmc_gaussian_cylinder(
            radmc3d, density, cell_length, TEMPERATURE_K, WAVELENGTH_UM,
            KAPPA_ABSORPTION, KAPPA_SCATTERING, output_dir / "radmc3d",
            photons=photons, seed=seed,
        )
        for seed in SEEDS
    ])
    reference = samples.mean(axis=0)
    fine = images["fine"]
    # Fractions in dim wings are ill-conditioned; report Stokes I everywhere.
    bright = reference[..., 0] >= 0.1 * reference[..., 0].max()
    ref_fractions = samples[:, bright, 1:3] / samples[:, bright, 0, None]
    errors = {
        "i_peak_normalized": peak_normalized_difference(fine[..., 0], reference[..., 0]),
        "qu_fraction_max_absolute_bright": polarization_difference(fine, reference, bright).tolist(),
        "angular_refinement": {
            transition: {
                "i_peak_normalized": peak_normalized_difference(images[left][..., 0], images[right][..., 0]),
                "qu_fraction_max_absolute_bright": polarization_difference(
                    images[left], images[right], bright,
                ).tolist(),
            }
            for left, right, transition in (("coarse", "medium", "32_to_72"), ("medium", "fine", "72_to_128"))
        },
        "radmc_seed_i_peak_normalized_max_std": float(samples[..., 0].std(axis=0, ddof=1).max() / reference[..., 0].max()),
        "radmc_seed_qu_fraction_max_std_bright": ref_fractions.std(axis=0, ddof=1).max(axis=0).tolist(),
        "max_abs_v_over_i_peak": float(max(np.abs(fine[..., 3]).max(), np.abs(reference[..., 3]).max()) / reference[..., 0].max()),
    }
    report = {
        "jax": jax.__version__,
        "jax_backend": jax.default_backend(),
        "grid_shape_xyz": list(density.shape),
        "cell_size_over_radius": cell_length / RADIUS_M,
        "temperature_k": TEMPERATURE_K,
        "wavelength_um": WAVELENGTH_UM,
        "peak_camera_optical_depth": NORMAL_OPTICAL_DEPTH,
        "single_scattering_albedo": KAPPA_SCATTERING / (KAPPA_ABSORPTION + KAPPA_SCATTERING),
        "radmc_photons_per_seed": photons,
        "radmc_seeds": list(SEEDS),
        "bright_pixel_threshold_of_peak": 0.1,
        "bright_pixels": int(bright.sum()),
        "errors": errors,
        "forward": runtimes,
        "gradient": {
            "log_parameters": ["absorption", "scattering", "temperature"],
            "values": np.asarray(gradient).tolist(),
            "log_density_gradient_shape": list(log_density_gradient.shape),
            "log_density_gradient_l2_norm": float(jnp.linalg.norm(log_density_gradient)),
            "directional_relative_error_against_finite_difference": derivative_error,
            "first_value_and_grad_seconds_including_compile": first_gradient,
            "warm_value_and_grad_median_seconds": warm_gradient,
        },
        "checks": {
            "self_consistent_residuals_below_1e-8": all(
                item["scattering_relative_residual"] < 1e-8 for item in runtimes.values()
            ),
            "radmc_intensity_agreement_below_3_percent_of_peak": errors["i_peak_normalized"] < 0.03,
            "radmc_qu_fractions_agree_within_1_percentage_point": max(errors["qu_fraction_max_absolute_bright"]) < 0.01,
            "zero_circular_polarization": errors["max_abs_v_over_i_peak"] < 1e-12,
            "physical_adjoint_agrees_with_finite_difference": derivative_error < 2e-6,
        },
    }
    (output_dir / "gaussian_cylinder.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        output_dir / "gaussian_cylinder.npz", jax=fine, jax_coarse=images["coarse"], jax_medium=images["medium"],
        radmc=reference, radmc_samples=samples, cell_size_over_radius=cell_length / RADIUS_M,
        log_density_gradient=np.asarray(log_density_gradient),
    )
    if plot:
        from benchmarks.plot_gaussian_cylinder import save_gaussian_cylinder_figure

        save_gaussian_cylinder_figure(output_dir / "gaussian_cylinder.png", fine, reference, cell_length / RADIUS_M)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radmc3d", default="radmc3d", help="RADMC-3D executable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cells-per-radius", type=int, default=3)
    parser.add_argument("--photons", type=int, default=1_000_000, help="Photon packets in each independent RADMC run")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.cells_per_radius < 1 or args.photons < 1:
        parser.error("cell resolution and photon count must be positive")

    jax.config.update("jax_enable_x64", True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = benchmark(args.cells_per_radius, args.photons, args.radmc3d, args.output_dir, not args.no_plot)
    print(json.dumps(report, indent=2))
    failures = [label for label, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Cylinder checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
