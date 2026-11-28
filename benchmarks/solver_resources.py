"""Measure compilation, execution and process memory for a forward model and its gradient."""

import argparse
import hashlib
import json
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

from jaxpolrt import load_lamda_catalog, solve_nonlocal_slab, solve_rayleigh_slab
from nonlocal_co import BACKGROUND_K, LEVELS, _angles, _cloud, _jax_collisions, _observable, _perturb
from scattering_decimal_audit import extreme_slab_inputs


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
    return {
        "argument_bytes": memory.argument_size_in_bytes,
        "output_bytes": memory.output_size_in_bytes,
        "alias_bytes": memory.alias_size_in_bytes,
        "temporary_bytes": memory.temp_size_in_bytes,
    }


def _measure(args):
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        devices = jax.devices(args.platform)
    except RuntimeError as error:
        raise SystemExit(f"No JAX device is available for {args.platform!r}: {error}") from None
    if args.device_index >= len(devices):
        raise SystemExit(f"{args.platform!r} has {len(devices)} devices, requested index {args.device_index}")
    device = devices[args.device_index]
    if args.fixture == "co":
        catalog = load_lamda_catalog(args.co_catalog, levels=LEVELS)
        with args.co_catalog.open("rb") as stream:
            catalog_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        fixture = {
            "fixture": "M17 stratified non-local CO slab, 9 layers, 5 levels, 151 channels, 4 angles per side",
            "catalog_sha256": catalog_sha256,
        }
        function, size, residual_name = _co_objective(catalog), 6, "relative_statistical_balance_error"
    else:
        fixture = {"fixture": "Rayleigh slab, 9 cells, 8 angles, tau=1e5, albedo=1-1e-10"}
        function, size, residual_name = _rayleigh_objective(), 1, "relative_scattering_balance_error"
    if args.operation == "gradient":
        function = jax.value_and_grad(function, has_aux=True)

    with jax.default_device(device):
        parameters = jax.device_put(np.zeros(size, dtype=np.float64), device)
        process_peak = {"before_tracing": _process_peak()}
        start = perf_counter()
        lowered = jax.jit(function).lower(parameters)
        lowering = perf_counter() - start
        process_peak["after_tracing_and_lowering"] = _process_peak()

        start = perf_counter()
        executable = lowered.compile()
        compilation = perf_counter() - start
        process_peak["after_compilation"] = _process_peak()

        result, first = _timed(executable, parameters)
        process_peak["after_first_execution"] = _process_peak()
        warm = [_timed(executable, parameters)[1] for _ in range(args.repeats)]
        process_peak["after_warm_executions"] = _process_peak()

    gradient = None
    if args.operation == "gradient":
        result, gradient = result
        gradient = np.asarray(gradient)
    signal, (converged, balance) = result
    stats = device.memory_stats() or {}
    report = {
        **fixture,
        "jax": jax.__version__,
        "precision": str(parameters.dtype),
        "platform": device.platform,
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
        "allocator_peak_in_use_bytes": stats.get("peak_bytes_in_use"),
        "compiler_executable_buffer_estimates": _compiler_memory(executable),
        "converged": bool(converged),
        residual_name: float(balance),
        "observable": float(signal),
        "gradient": None if gradient is None else gradient.tolist(),
    }
    if not report["converged"] or not np.isfinite(signal) or (
        gradient is not None and not np.all(np.isfinite(gradient))
    ):
        raise SystemExit(f"{args.operation} did not produce a converged, finite result")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=("co", "rayleigh"), default="co")
    parser.add_argument("--co-catalog", type=Path)
    parser.add_argument("--platform", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--operation", choices=("both", "forward", "gradient"), default="both")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.fixture == "co" and args.co_catalog is None:
        parser.error("--co-catalog is required for the CO fixture")
    if args.device_index < 0 or args.repeats < 1:
        parser.error("device index must be nonnegative and repeats must be positive")
    if not sys.platform.startswith("linux"):
        parser.error("process high-water RSS uses Linux ru_maxrss units")
    if args.operation == "both":
        report = {}
        for operation in ("forward", "gradient"):
            worker = run(
                [
                    sys.executable, str(Path(__file__).resolve()),
                    "--fixture", args.fixture, "--platform", args.platform,
                    "--device-index", str(args.device_index), "--repeats", str(args.repeats),
                    "--operation", operation,
                    *(["--co-catalog", str(args.co_catalog)] if args.co_catalog is not None else []),
                ],
                capture_output=True, text=True,
            )
            if worker.returncode:
                raise SystemExit(worker.stderr.strip() or worker.stdout.strip() or f"{operation} worker failed")
            report[operation] = json.loads(worker.stdout)
    else:
        report = _measure(args)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
