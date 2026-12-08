"""Measure compilation, execution and process memory for a forward model and its gradient."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
from statistics import median
from subprocess import run
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import k

from jaxpolrt import (
    cell_center_ray_paths,
    load_lamda_catalog,
    prepare_oblique_camera,
    render_mueller_cartesian,
    render_rayleigh_cartesian,
    solve_mueller_cartesian,
    solve_nonlocal_slab,
    solve_rayleigh_cartesian,
    solve_rayleigh_slab,
)
from aligned_cloud_scaling import product_quadrature
from mueller_cartesian import _table_from_jones
from nonlocal_co import BACKGROUND_K, LEVELS, _angles, _cloud, _jax_collisions, _observable, _perturb
from scattering_decimal_audit import extreme_slab_inputs


_CARTESIAN = ("rayleigh-cartesian", "mueller-cartesian")
_PHASES = ("forward", "gradient")


def _co_objective(catalog):
    cloud = _cloud()
    velocities = np.linspace(-1050.0, 1180.0, 151)
    mu, angular = _angles(4)

    def objective(parameters):
        model = _perturb(cloud, parameters, jnp)
        width = jnp.sqrt(k * model.temperature_k / catalog.mass_kg + model.micro_sigma_m_s**2)
        solution = solve_nonlocal_slab(
            catalog.energies_k, catalog.weights, catalog.upper, catalog.lower,
            catalog.frequency_hz, catalog.einstein_a_s, _jax_collisions(catalog, model),
            model.hydrogen_m3 * model.abundance, model.thickness_m, width, model.temperature_k,
            velocity_m_s=model.velocity_z_m_s, channel_velocity_m_s=velocities,
            mu=mu, angle_weights=angular, background_temperature_k=BACKGROUND_K,
        )
        signal = _observable(solution.emergent_contrast, catalog, velocities, jnp)
        return signal, (solution.converged, jnp.max(solution.relative_balance_error))

    return objective


def _rayleigh_objective():
    mu, weights, length, absorption, scattering, thermal, low, high, direction = extreme_slab_inputs()
    flux_weights = (weights * np.abs(mu))[:, None] * np.array([1.0, 0.4])

    def objective(parameters):
        solution = solve_rayleigh_slab(
            mu, weights, length, absorption, scattering + parameters[0] * direction, thermal,
            incident_low=low, incident_high=high,
        )
        return jnp.vdot(solution.emergent, flux_weights), (solution.converged, solution.relative_residual)

    return objective


def _cartesian_objective(args):
    shape = (args.size,) * 3
    spacing = 1e14 * np.array([0.8, 1.0, 1.2]) / args.size
    if args.cartesian_axes:
        directions = np.concatenate((np.eye(3), -np.eye(3)))
        weights = np.full(6, 4 * np.pi / 6)
    else:
        directions, weights = product_quadrature(args.polar, args.azimuth)
    start = perf_counter()
    camera = prepare_oblique_camera(shape, spacing, (0.24, -0.19, 1), image_shape=(10, 10), subpixels=1)
    camera_direction = camera.basis[2]
    paths = None
    if args.geometry == "explicit":
        paths = cell_center_ray_paths(shape, spacing, directions)
    geometry_seconds = perf_counter() - start
    geometry = (
        {"paths": paths} if paths is not None else
        {"cell_size_m": spacing, "ray_batch_size": args.ray_batch_size}
    )

    x, y, z = (np.indices(shape) + 0.5) / args.size
    alpha = (0.5 + 0.3 * x + 0.2 * z) * 1e-14
    sigma = (0.9 + 0.3 * y + 0.6 * z) * 1e-14
    unit_intensity = 1e-16
    thermal = (0.8 + 0.4 * x + 0.7 * z) * unit_intensity
    incident = (0.3 + 0.11 * directions[:, 0]) * unit_intensity
    camera_incident = 0.2 * unit_intensity
    unpolarized = np.array([1., 0., 0., 0.])
    table_is_mueller = args.fixture == "mueller-cartesian"
    if table_is_mueller:
        cosine = np.linspace(-1., 1., 41)
        jones = np.zeros((cosine.size, 2, 2))
        jones[:, 0, 0], jones[:, 1, 1] = 1, cosine
        matrix = _table_from_jones(jones)
        matrix /= 0.5 * np.trapezoid(matrix[:, 0, 0], x=cosine)

    def objective(parameters):
        absorption, scattering, source = (
            field * jnp.exp(scale) for field, scale in zip((alpha, sigma, thermal), parameters, strict=True)
        )
        if table_is_mueller:
            solution = solve_mueller_cartesian(
                absorption, scattering, source, directions, weights, scattering_cosine=cosine,
                mueller_matrix=matrix, incident_stokes=incident[:, None] * unpolarized,
                krylov_restart=args.krylov_restart, linear_solver=args.linear_solver, **geometry,
            )
            image = render_mueller_cartesian(
                absorption, scattering, source, solution.intensity, directions, weights,
                camera_direction, camera.paths, cosine, matrix,
                incident_stokes=camera_incident * unpolarized, sky_x=camera.basis[0],
            )
        else:
            solution = solve_rayleigh_cartesian(
                absorption, scattering, source, directions, weights, incident_intensity=incident,
                krylov_restart=args.krylov_restart, linear_solver=args.linear_solver, **geometry,
            )
            image = render_rayleigh_cartesian(
                absorption, scattering, source, solution.moments, camera_direction, camera.paths,
                incident_intensity=camera_incident, sky_x=camera.basis[0],
            )
        signal = jnp.mean(image @ jnp.array([1., 0.26, -0.17, 0.12])) / unit_intensity
        return signal, (solution.converged, solution.relative_residual, image)

    fixture = {
        "fixture": f"{args.fixture} in a nonuniform finite-depth cloud with an oblique Stokes camera",
        "grid_shape": shape, "cell_size_m": spacing.tolist(), "angle_count": len(weights), "geometry": args.geometry,
        "quadrature": "six signed axes" if args.cartesian_axes else [args.polar, args.azimuth],
        "ray_batch_size": args.ray_batch_size if paths is None else None,
        "krylov_restart": args.krylov_restart,
        "linear_solver": args.linear_solver,
        "nominal_camera_peak_optical_depth": float(np.max(
            np.sum((alpha + sigma).ravel()[camera.paths.cell_index] * camera.paths.length, axis=-1),
        )),
        "explicit_volume_path_bytes": 0 if paths is None else paths.cell_index.nbytes + paths.length.nbytes,
        "camera_path_bytes": camera.paths.cell_index.nbytes + camera.paths.length.nbytes,
        "host_geometry_seconds": geometry_seconds,
    }
    return objective, fixture


def _timed(function, *args):
    start = perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, perf_counter() - start


def _process_peak():
    return 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _compiler_memory(executable):
    try:
        memory = executable.memory_analysis()
    except NotImplementedError:
        return None
    if memory is None:
        return None
    values = {
        "argument_bytes": memory.argument_size_in_bytes,
        "output_bytes": memory.output_size_in_bytes,
        "alias_bytes": memory.alias_size_in_bytes,
        "temporary_bytes": memory.temp_size_in_bytes,
    }
    for label, attribute in (
        ("host_argument_bytes", "host_argument_size_in_bytes"),
        ("host_output_bytes", "host_output_size_in_bytes"),
        ("host_alias_bytes", "host_alias_size_in_bytes"),
        ("host_temporary_bytes", "host_temp_size_in_bytes"),
    ):
        values[label] = getattr(memory, attribute, None)
    return values


def _allocator_memory(device):
    try:
        stats = device.memory_stats()
    except NotImplementedError:
        return None
    if stats is None:
        return None
    return {
        key: int(stats[key]) for key in (
            "bytes_in_use", "peak_bytes_in_use", "bytes_reserved", "peak_bytes_reserved",
            "pool_bytes", "peak_pool_bytes", "bytes_limit",
        ) if stats.get(key) is not None
    } or None


def _measure(args):
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    if args.platform == "cuda":
        jax.config.update("jax_platforms", "cuda")
    try:
        devices = jax.devices(args.platform)
    except (AssertionError, RuntimeError) as error:
        detail = f" ({error})" if str(error) else ""
        raise SystemExit(f"No JAX device is available for {args.platform!r}{detail}") from None
    if args.device_index >= len(devices):
        raise SystemExit(f"{args.platform!r} has {len(devices)} devices, requested index {args.device_index}")
    device = devices[args.device_index]
    process_peak, allocator = {}, {}

    def snapshot(phase):
        process_peak[phase] = _process_peak()
        allocator[phase] = _allocator_memory(device)

    snapshot("before_fixture_setup")
    if args.fixture == "co":
        catalog = load_lamda_catalog(args.co_catalog, levels=LEVELS)
        with args.co_catalog.open("rb") as stream:
            catalog_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        fixture = {
            "fixture": "M17 stratified non-local CO slab, 9 layers, 5 levels, 151 channels, 4 angles per side",
            "catalog_sha256": catalog_sha256,
        }
        function, size, residual_name = _co_objective(catalog), 6, "relative_statistical_balance_error"
    elif args.fixture == "rayleigh":
        fixture = {"fixture": "Rayleigh slab, 9 cells, 8 angles, tau=1e5, albedo=1-1e-10"}
        function, size, residual_name = _rayleigh_objective(), 1, "relative_scattering_balance_error"
    else:
        function, fixture = _cartesian_objective(args)
        size, residual_name = 3, "relative_scattering_balance_error"
    snapshot("after_fixture_setup")
    if args.operation == "gradient":
        function = jax.value_and_grad(function, has_aux=True)

    with jax.default_device(device):
        parameters = jax.device_put(np.zeros(size, dtype=np.float64), device)
        snapshot("before_tracing")
        start = perf_counter()
        lowered = jax.jit(function).lower(parameters)
        lowering = perf_counter() - start
        snapshot("after_tracing_and_lowering")

        start = perf_counter()
        executable = lowered.compile()
        compilation = perf_counter() - start
        snapshot("after_compilation")

        result, first = _timed(executable, parameters)
        snapshot("after_first_execution")
        warm = []
        for _ in range(args.repeats):
            # Hold one asynchronous execution result per measured call.
            del result
            result, duration = _timed(executable, parameters)
            warm.append(duration)
        snapshot("after_warm_executions")

    if any(array.devices() != {device} for array in jax.tree.leaves(result)):
        raise SystemExit("A measured result did not execute on the requested device")
    gradient = None
    if args.operation == "gradient":
        result, gradient = result
        gradient = np.asarray(gradient)
    signal, (converged, balance, *image) = result
    converged, balance, signal = bool(converged), float(balance), float(signal)
    camera = np.asarray(image[0]) if image else None
    report = {
        **fixture,
        "jax": jax.__version__,
        "precision": str(parameters.dtype),
        "platform": device.platform,
        "requested_platform": args.platform,
        "device_kind": device.device_kind,
        "device_index": args.device_index,
        "operation": args.operation,
        "tracing_and_lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_execution_seconds": first,
        "warm_execution_seconds": warm,
        "warm_execution_median_seconds": median(warm),
        "process_peak_rss_bytes": process_peak,
        "process_peak_rss_scope": "Linux process-wide cumulative high-water resident set, including imports and JAX runtime",
        "allocator_peak_in_use_bytes": (allocator["after_warm_executions"] or {}).get("peak_bytes_in_use"),
        "allocator_bytes_by_phase": allocator,
        "allocator_scope": "JAX backend statistics and cumulative process peak. Null means unavailable.",
        "allocator_environment": {key: os.environ.get(key) for key in (
            "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_ALLOCATOR",
        )},
        "compiler_executable_buffer_estimates": _compiler_memory(executable),
        "converged": converged,
        residual_name: balance,
        "observable": signal,
        "gradient": None if gradient is None else gradient.tolist(),
    }
    if camera is not None:
        report["camera_stokes_iquv"] = camera.tolist()
    del result, image
    del parameters
    snapshot("after_result_transfer")
    if not converged or not np.isfinite(signal) or any(
        values is not None and not np.isfinite(values).all() for values in (gradient, camera)
    ):
        raise SystemExit(f"{args.operation} did not produce a converged, finite result")
    return report


def _worker(args, geometry, operation):
    worker = run(
        [
            sys.executable, str(Path(__file__).resolve()), "--fixture", args.fixture,
            "--platform", args.platform, "--device-index", str(args.device_index), "--repeats", str(args.repeats),
            "--operation", operation, "--geometry", geometry, "--size", str(args.size),
            "--ray-batch-size", str(args.ray_batch_size), "--polar", str(args.polar), "--azimuth", str(args.azimuth),
            "--krylov-restart", str(args.krylov_restart),
            "--linear-solver", args.linear_solver,
            *(["--co-catalog", str(args.co_catalog)] if args.co_catalog is not None else []),
            *(["--cartesian-axes"] if args.cartesian_axes else []),
        ],
        capture_output=True, text=True,
    )
    if worker.returncode:
        raise SystemExit(worker.stderr.strip() or worker.stdout.strip() or f"{geometry} {operation} worker failed")
    return json.loads(worker.stdout)


def _compare_cartesian(explicit, streamed):
    stokes = np.array(explicit["camera_stokes_iquv"])
    axes = tuple(range(stokes.ndim - 1))
    peaks = np.max(np.abs(stokes), axis=axes)
    difference = np.max(np.abs(stokes - streamed["camera_stokes_iquv"]), axis=axes)
    peak = peaks.max()
    camera_rtol, weak_component_floor, gradient_tolerance = 5e-9, 5e-12, 5e-8
    derivative_rtol = None
    if explicit["gradient"] is not None:
        gradient = np.array(explicit["gradient"])
        derivative_rtol = float(np.max(np.abs(gradient - streamed["gradient"])) / np.max(np.abs(gradient)))
    return {
        "camera_iquv_differences_over_peak_i": (difference / peaks[0]).tolist(),
        "max_gradient_difference_over_peak": derivative_rtol,
        "camera_relative_tolerance_per_component": camera_rtol,
        "camera_absolute_tolerance_over_stokes_peak": weak_component_floor,
        "gradient_tolerance": gradient_tolerance,
        "pass": bool(np.all(difference <= camera_rtol * peaks + weak_component_floor * peak)) and (
            derivative_rtol is None or derivative_rtol <= gradient_tolerance
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=("co", "rayleigh", *_CARTESIAN), default="co")
    parser.add_argument("--co-catalog", type=Path)
    parser.add_argument("--platform", choices=("cpu", "gpu", "cuda"), default="cpu")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--operation", choices=("both", "forward", "gradient"), default="both")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--geometry", choices=("explicit", "streamed", "compare"), default="explicit")
    parser.add_argument("--size", type=int, default=8, help="Cartesian cube side length in cells")
    parser.add_argument("--ray-batch-size", type=int, default=64)
    parser.add_argument("--krylov-restart", type=int, default=24)
    parser.add_argument("--linear-solver", choices=("gmres", "bicgstab"), default="gmres")
    parser.add_argument("--polar", type=int, default=2, help="Gauss-Legendre polar nodes")
    parser.add_argument("--azimuth", type=int, default=4, help="Uniform azimuthal nodes")
    parser.add_argument("--cartesian-axes", action="store_true", help="Use the six signed Cartesian axes")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.fixture == "co" and args.co_catalog is None:
        parser.error("--co-catalog is required for the CO fixture")
    if args.device_index < 0 or args.repeats < 1:
        parser.error("device index must be nonnegative and repeats must be positive")
    if args.geometry != "explicit" and args.fixture not in _CARTESIAN:
        parser.error("--geometry streamed or compare requires a Cartesian fixture")
    if args.linear_solver != "gmres" and args.fixture not in _CARTESIAN:
        parser.error("--linear-solver bicgstab requires a Cartesian fixture")
    if min(args.size, args.ray_batch_size, args.krylov_restart) <= 0 or args.polar < 2 or args.azimuth < 3:
        parser.error("use positive Cartesian size, ray batch and Krylov restart, with at least two polar and three azimuth nodes")
    if not sys.platform.startswith("linux"):
        parser.error("process high-water RSS uses Linux ru_maxrss units")
    success = True
    if args.geometry == "compare":
        operations = _PHASES if args.operation == "both" else (args.operation,)
        report = {mode: {operation: _worker(args, mode, operation) for operation in operations}
                  for mode in ("explicit", "streamed")}
        report["parity"] = {operation: _compare_cartesian(report["explicit"][operation], report["streamed"][operation])
                            for operation in operations}
        success = all(result["pass"] for result in report["parity"].values())
    elif args.operation == "both":
        report = {operation: _worker(args, args.geometry, operation) for operation in _PHASES}
    else:
        report = _measure(args)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    if not success:
        raise SystemExit("Cartesian streamed/explicit Stokes or gradient parity failed")


if __name__ == "__main__":
    main()
