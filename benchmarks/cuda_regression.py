"""Run the integrated scientific regression suite on an actual NVIDIA device."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def allocator_environment():
    """Record JAX allocator controls without initializing the CUDA backend."""
    return {key: os.environ.get(key) for key in (
        "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR",
        "XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB",
    )}


def _cuda_metadata():
    import jax
    import jax.numpy as jnp

    try:
        device = jax.devices("cuda")[0]
    except (AssertionError, IndexError, RuntimeError) as error:
        detail = f" ({error})" if str(error) else ""
        raise SystemExit(f"CUDA regression requires a usable NVIDIA device and the matching CUDA extra{detail}") from None

    probe = jax.jit(lambda value: value + 1)(jnp.array(1, dtype=jnp.float64)).block_until_ready()
    if probe.devices() != {device} or probe.dtype != jnp.float64 or probe.item() != 2:
        raise SystemExit("The JAX FP64 probe did not execute correctly on the CUDA device")
    return {
        "jax_version": jax.__version__,
        "requested_platform": "cuda",
        "backend": jax.default_backend(),
        "device_kind": device.device_kind,
        "device_id": device.id,
        "dtype": str(probe.dtype),
        "allocator_environment": allocator_environment(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-only", action="store_true", help="check CUDA and FP64 device placement only")
    parser.add_argument("--report-dir", type=Path, default=Path("benchmarks/results/local/cuda"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    # Run standalone scripts against this checkout, including when PyPI is installed.
    os.environ.update(
        PYTHONPATH=str(repo), JAX_PLATFORMS="cuda", JAX_ENABLE_X64="1", JAX_DEFAULT_MATMUL_PRECISION="highest",
    )
    report = args.report_dir.resolve()
    if args.probe_only:
        report.mkdir(parents=True, exist_ok=True)
        # A failed CUDA initialization can terminate before a device exists.
        (report / "allocator_environment.json").write_text(json.dumps(allocator_environment(), indent=2) + "\n")
        metadata = json.dumps(_cuda_metadata(), indent=2) + "\n"
        (report / "device.json").write_text(metadata, encoding="utf-8")
        print(metadata, end="", flush=True)
        return

    # Release the probe's CUDA allocator before the first scientific check starts.
    driver = Path(__file__).resolve()
    probe = subprocess.run([sys.executable, driver, "--probe-only", "--report-dir", report])
    if probe.returncode:
        raise SystemExit(probe.returncode)
    # Exercise the library's own contraction policy without a global
    # precision override. The main regression keeps its pinned FP64 setup.
    fp32 = dict(os.environ, JAX_ENABLE_X64="0")
    fp32.pop("JAX_DEFAULT_MATMUL_PRECISION", None)
    failed = []
    print("Running FP32 without x64", flush=True)
    if subprocess.run([sys.executable, "tests/test_single_precision.py"], cwd=repo, env=fp32).returncode:
        failed.append("FP32 without x64")
    checks = (
        ("Numerical regression suite", "-m", "pytest", "-q"),
        ("Scientific stress", "benchmarks/scientific_stress.py", "--strict",
         "--report", report / "scientific_stress_report.json"),
        ("Decimal scattering audit", "benchmarks/scattering_decimal_audit.py", "--strict",
         "--report", report / "scattering_decimal_report.json"),
        ("Mueller scattering", "-m", "benchmarks.mueller_cartesian",
         "--report", report / "mueller_cartesian_report.json"),
        ("Mueller source iteration", "-m", "benchmarks.mueller_cartesian", "--linear-solver", "source_iteration",
         "--report", report / "mueller-source.json"),
        ("Mueller oblique sweep", "-m", "benchmarks.mueller_cartesian", "--oblique-sweep",
         "--report", report / "mueller-sweep.json"),
        ("Restricted Mueller GMRES", "-m", "benchmarks.mueller_cartesian", "--restricted", "--oblique-sweep",
         "--report", report / "mueller-restricted.json"),
        ("Sparse Mueller camera", "-m", "benchmarks.mueller_cartesian", "--camera-only", "--restricted",
         "--oblique-sweep", "--report", report / "mueller-camera.json"),
        ("Mueller angular correction", "-m", "benchmarks.mueller_cartesian", "--angular-rank", "9", "--oblique-sweep",
         "--report", report / "mueller-angular.json"),
        ("Mueller high optical depth", "benchmarks/mueller_thick.py", "--strict",
         "--report", report / "mueller-thick.json"),
        ("Aligned scattering", "-m", "benchmarks.aligned_cartesian",
         "--report", report / "aligned_cartesian_report.json"),
        ("Analytic camera and visibilities", "benchmarks/analytic_observation.py",
         "--output", report / "analytic_observation_report.json"),
    )
    for name, *command in checks:
        print(f"Running {name}", flush=True)
        if subprocess.run([sys.executable, *command], cwd=repo).returncode != 0:
            failed.append(name)
    if failed:
        raise SystemExit(f"CUDA validation failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
