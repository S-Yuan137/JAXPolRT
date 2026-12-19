"""Measure finite-depth aligned-cloud transport, geometry and angular resolution."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    aligned_cartesian_sources,
    aligned_point_sources,
    cell_center_ray_paths,
    planck_nu,
    prepare_aligned_material,
    prepare_oblique_camera,
    render_aligned_rays,
    solve_aligned_cartesian,
)
from jaxpolrt.streamed_cartesian import volume_ray_block


def product_quadrature(polar_nodes, azimuth_nodes):
    """A positive solid-angle rule exact for dipole projector integrals."""
    cosine, weight = np.polynomial.legendre.leggauss(polar_nodes)
    azimuth = np.arange(azimuth_nodes) * (2 * np.pi / azimuth_nodes)
    sine = np.sqrt(1 - cosine[:, None] ** 2)
    x = sine * np.cos(azimuth)
    y = sine * np.sin(azimuth)
    z = np.broadcast_to(cosine[:, None], x.shape)
    directions = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    weights = np.repeat(weight, azimuth_nodes) * (2 * np.pi / azimuth_nodes)
    return directions, weights


def _cloud(size):
    shape = (size,) * 3
    centres = (np.arange(size) + 0.5) * (2 / size) - 1
    x, y, z = np.meshgrid(centres, centres, centres, indexing="ij")
    core = np.exp(-2 * ((x - 0.2) ** 2 + (y + 0.15) ** 2 + (z - 0.05) ** 2))
    density = 8e-14 * (1 + 1.25 * core)
    temperature = 12.0 + 3.0 * core + 0.8 * z
    azimuth = 0.7 * z + 0.3 * x
    tilt = 0.3 + 0.2 * y
    c, s = np.cos(azimuth), np.sin(azimuth)
    ct, st = np.cos(tilt), np.sin(tilt)
    frames = np.stack((
        np.stack((c * ct, -s, c * st), axis=-1),
        np.stack((s * ct, c, s * st), axis=-1),
        np.stack((-st, np.zeros_like(st), ct), axis=-1),
    ), axis=-2)
    return shape, density, temperature, frames


def _peak_rss():
    if sys.platform.startswith("linux"):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return None


def benchmark(size, polar_nodes, azimuth_nodes, batch, *, gradient=False, cartesian_axes=False):
    shape, density, temperature, frames = _cloud(size)
    extent = 1e14
    spacing = extent / size
    camera = prepare_oblique_camera(
        shape, spacing, (0.24, -0.19, 1), image_shape=(10, 10), pixel_size_m=1.4e13, subpixels=1,
    )
    if cartesian_axes:
        directions = np.concatenate((np.eye(3), -np.eye(3)))
        weights = np.full(6, 4 * np.pi / 6)
    else:
        directions, weights = product_quadrature(polar_nodes, azimuth_nodes)
    absorption = np.diag([0.073, 0.039, 0.052])
    retardance = np.diag([0.107, -0.064, 0.014])
    jones = np.diag(np.array([0.252 + 0.03j, 0.173 - 0.027j, 0.214 + 0.05j]))[None]
    positions = extent * np.array([[0.28, 0.64, 1.21]])
    luminosity = np.array([1.45e14])
    thermal = planck_nu(230e9, temperature)

    def observable(scale):
        material = prepare_aligned_material(density, scale * absorption, retardance, jones, frames)
        direct, _ = aligned_point_sources(material, luminosity, positions, spacing, ray_batch_size=batch)
        solution = solve_aligned_cartesian(
            material, thermal, directions, weights, spacing, direct_moments=direct, ray_batch_size=batch,
        )
        coefficients = aligned_cartesian_sources(material, thermal, solution.moments, camera.basis[2], sky_x=camera.basis[0])
        image = render_aligned_rays(*coefficients, camera.paths)[..., 0, :]
        return image, (solution.relative_residual, solution.angular_conservation_error, solution.converged)

    def loss(scale):
        image, diagnostics = observable(scale)
        mean = jnp.mean(image[..., 0])
        return mean, (image, diagnostics)

    compute = jax.jit(jax.value_and_grad(loss, has_aux=True) if gradient else observable)
    rss = {"before_lowering": _peak_rss()}
    start = perf_counter()
    lowered = compute.lower(1.0)
    lower_seconds = perf_counter() - start
    start = perf_counter()
    compiled = lowered.compile()
    compile_seconds = perf_counter() - start
    rss["after_compile"] = _peak_rss()
    start = perf_counter()
    result = jax.block_until_ready(compiled(1.0))
    first_seconds = perf_counter() - start
    warm = []
    for _ in range(3):
        start = perf_counter()
        jax.block_until_ready(compiled(1.0))
        warm.append(perf_counter() - start)
    rss["after_execution"] = _peak_rss()
    derivative = None
    if gradient:
        (_, (image, diagnostics)), derivative = result
        derivative = float(derivative)
    else:
        image, diagnostics = result
    residual, angular_defect, converged = diagnostics
    memory = compiled.memory_analysis()

    # Measure only path arrays here, after recording complete solver RSS.
    padded = cell_center_ray_paths(shape, spacing, directions)
    streamed = volume_ray_block(shape, spacing, directions[0], 0, min(batch, density.size), jnp.float64)
    peak = np.max(np.abs(image), axis=(0, 1))
    loss_tensor = absorption + (jones.swapaxes(-1, -2).conj() @ jones).sum(axis=0).real
    photon_body = np.einsum("...ji,j->...i", frames, camera.basis[2])
    longitudinal = np.einsum("...i,ij,...j->...", photon_body, loss_tensor, photon_body)
    rates = (0.5 * density * (np.trace(loss_tensor) - longitudinal)).ravel()
    peak_tau = np.max(np.sum(rates[camera.paths.cell_index] * camera.paths.length, axis=-1))
    return {
        "jax_version": jax.__version__, "backend": jax.default_backend(), "grid_shape": list(shape),
        "angle_rule": "cartesian_axes" if cartesian_axes else [polar_nodes, azimuth_nodes],
        "ray_batch_size": batch, "gradient": gradient,
        "relative_residual": float(residual), "angular_conservation_error": float(angular_defect),
        "converged": bool(converged), "peak_mean_extinction_tau": float(peak_tau),
        "peak_iquv": peak.tolist(), "mean_i_absorption_scale_vjp": derivative,
        "diffuse_iquv": np.asarray(image).tolist(),
        "resources": {
            "tracing_and_lowering_seconds": lower_seconds,
            "compilation_seconds": compile_seconds,
            "first_execution_seconds": first_seconds,
            "warm_execution_median_seconds": float(np.median(warm)),
            "compiler_estimated_temporary_bytes": int(memory.temp_size_in_bytes) if memory else None,
            "linux_process_peak_rss_bytes": rss,
            "rss_scope": "cumulative high-water mark of a process including JAX, camera geometry, compiler and solver",
            "padded_reference_path_bytes": padded.length.nbytes + padded.cell_index.nbytes,
            "one_streamed_path_block_bytes": streamed.length.nbytes + streamed.cell_index.nbytes,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--polar", type=int, default=4)
    parser.add_argument("--azimuth", type=int, default=8)
    parser.add_argument("--ray-batch-size", type=int, default=32)
    parser.add_argument("--cartesian-axes", action="store_true", help="use the six signed Cartesian directions")
    parser.add_argument("--gradient", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if min(args.size, args.ray_batch_size) < 1 or args.polar < 2 or args.azimuth < 3:
        parser.error("use a positive grid and batch size, at least two polar nodes and three azimuths")
    jax.config.update("jax_enable_x64", True)
    report = benchmark(
        args.size, args.polar, args.azimuth, args.ray_batch_size, gradient=args.gradient, cartesian_axes=args.cartesian_axes,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not report["converged"] or not np.isfinite(report["diffuse_iquv"]).all():
        raise SystemExit("aligned cloud scattering failed to produce a finite converged image")


if __name__ == "__main__":
    main()
