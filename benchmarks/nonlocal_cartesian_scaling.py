"""Measure a complete streamed CO solve and camera, optionally with the six-control gradient.

The independent NumPy camera here shares the computed populations. Run
`python -m benchmarks.nonlocal_cartesian --streamed` for independent excitation and AD checks.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import parsec

from . import nonlocal_cartesian as case
from .aligned_cloud_scaling import _peak_rss


def benchmark(args):
    catalog, provenance = case.co_catalog(args.co_catalog, levels=args.levels)
    scene = case.cloud(args.size)
    channels = np.linspace(case.CHANNELS[0], case.CHANNELS[-1], args.channels)
    directions, weights = case.angular_rule(polar_nodes=args.polar, cartesian_axes=args.cartesian_axes)

    def compute(parameters):
        return case.predict(
            catalog, case.perturb(scene, parameters, jnp), None, directions, weights,
            channels=channels, ray_batch_size=args.ray_batch_size, spectral_batch_size=args.spectral_batch_size,
            linear_tolerance=args.linear_tolerance,
        )

    def objective(parameters):
        result, spectrum = compute(parameters)
        return 1e17 * jnp.mean(spectrum), (result, spectrum)

    parameters = np.zeros(6, dtype=np.float64)
    function = jax.value_and_grad(objective, has_aux=True) if args.gradient else compute
    rss = {"before_lowering": _peak_rss()}
    start = perf_counter()
    lowered = jax.jit(function).lower(parameters)
    lowering = perf_counter() - start
    start = perf_counter()
    executable = lowered.compile()
    compilation = perf_counter() - start
    rss["after_compile"] = _peak_rss()
    durations = []
    for _ in range(args.repeats + 1):
        start = perf_counter()
        output = jax.block_until_ready(executable(parameters))
        durations.append(perf_counter() - start)
    rss["after_execution"] = _peak_rss()
    memory = executable.memory_analysis()

    arrays = {}
    if args.gradient:
        (_, (solution, spectrum)), gradient = output
        arrays["gradient"] = np.asarray(gradient)
    else:
        solution, spectrum = output
    fractions = np.asarray(solution.fractions)
    arrays.update(fractions=fractions, occupations=np.asarray(solution.mean_photon_occupation),
                  spectrum=np.asarray(spectrum))
    if not solution.converged or not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("CO solve failed or produced nonfinite observables or gradients")
    reference, depths = case.reference_spectrum(catalog, scene, fractions, channels=channels)
    error = case.relative(arrays["spectrum"], reference)
    peak = depths.max(axis=(0, 1, 3))
    balance = float(np.max(solution.relative_balance_error))
    report = {
        **provenance, "jax_version": jax.__version__, "backend": jax.default_backend(),
        "dtype": str(fractions.dtype), "device_environment": case.device_environment(),
        "grid_shape": list(scene.hydrogen_m3.shape), "cell_size_pc": (scene.spacing_m / parsec).tolist(),
        "angles": len(weights), "angular_rule": "cartesian_axes" if args.cartesian_axes else [args.polar, 4],
        "channels": channels.size, "channel_velocity_range_m_s": channels[[0, -1]].tolist(),
        "ray_batch_size": args.ray_batch_size, "spectral_batch_size": args.spectral_batch_size,
        "geometry_mode": "streamed", "operation": "value_and_gradient" if args.gradient else "forward",
        "gradient_of_1e17_mean_spectrum": arrays["gradient"].tolist() if args.gradient else None,
        "gradient_log_control_order": [
            "hydrogen density", "abundance", "temperature", "velocity scale", "microturbulent width",
            "abundance in voxel (0,0,0)",
        ] if args.gradient else None,
        "iterations": int(solution.iterations), "relative_balance_error": balance,
        "linear_tolerance_override": args.linear_tolerance,
        "levels": args.levels, "peak_optical_depth_by_line": peak.tolist(),
        "peak_optical_depth_1_0_and_2_1": peak[:2].tolist(), "same_population_spectrum_relative_error": error,
        "checks": {
            "converged_finite_depth": bool(solution.converged and balance < 2e-9 and case.depth_check(peak, args.levels)),
            "same_population_camera_matches_scipy": error < 2e-7,
        },
        "tracing_and_lowering_seconds": lowering, "compilation_seconds": compilation,
        "first_execution_seconds": durations[0], "warm_seconds": durations[1:],
        "warm_median_seconds": float(np.median(durations[1:])),
        "compiler_estimated_temporary_bytes": int(memory.temp_size_in_bytes) if memory else None,
        "linux_process_peak_rss_bytes_including_compilation": rss,
    }
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, required=True)
    parser.add_argument("--size", type=int, default=10, help="cells per edge of the cubic grid")
    parser.add_argument(
        "--levels", type=int, choices=(3, 6), default=3, help="two thick lines or a mixed five-line CO ladder",
    )
    parser.add_argument("--linear-tolerance", type=float, help="override the implicit linear residual tolerance")
    parser.add_argument("--channels", type=int, default=41, help="velocity samples per transition")
    parser.add_argument("--polar", type=int, default=2, help="Gauss-Legendre nodes with four azimuths each")
    parser.add_argument("--cartesian-axes", action="store_true", help="use the six signed axes")
    parser.add_argument("--ray-batch-size", type=int, default=32)
    parser.add_argument("--spectral-batch-size", type=int, default=64)
    parser.add_argument("--gradient", action="store_true", help="also differentiate the scaled mean spectrum")
    parser.add_argument("--repeats", type=int, default=5, help="synchronized executions after the first call")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--arrays", type=Path, help="NPZ for fractions, occupations, spectrum and optional gradient")
    args = parser.parse_args()
    if min(args.size, args.channels, args.polar) < 2 or min(
        args.ray_batch_size, args.spectral_batch_size, args.repeats,
    ) < 1:
        parser.error("size, channels and polar nodes must be at least two, and batches and repeats must be positive")
    jax.config.update("jax_enable_x64", True)
    report, arrays = benchmark(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not all(report["checks"].values()):
        raise SystemExit("CO scaling validation failed")
    if args.arrays:
        args.arrays.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.arrays, **arrays)


if __name__ == "__main__":
    main()
