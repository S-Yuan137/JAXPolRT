"""Compare the full cameras and gradients saved by cuda_followup.sh."""

import argparse
import json
from pathlib import Path

import numpy as np

from solver_resources import _compare_cartesian


def compare(directory, *, large):
    """Use the existing component and gradient tolerances at fixed sampling."""
    def read(name):
        return json.loads((directory / f"{name}.json").read_text())

    def check(first, second):
        for key in ("camera_stokes_iquv", "gradient"):
            if first[key] is None or np.shape(first[key]) != np.shape(second[key]):
                raise ValueError(f"missing or incompatible {key}")
        return _compare_cartesian(first, second)

    checks = {}
    for fixture in ("rayleigh-cartesian", "mueller-cartesian"):
        cpu, gpu = (read(f"{fixture}-12-{backend}") for backend in ("cpu", "cuda"))
        for geometry in ("explicit", "streamed"):
            checks[f"{fixture}-{geometry}"] = check(cpu[geometry]["gradient"], gpu[geometry]["gradient"])
    original = read("rayleigh-cartesian-12-cuda")["streamed"]["gradient"]
    checks["rayleigh-repeat-12"] = check(original, read("rayleigh-repeat-12"))
    if large:
        def load_arrays(backend):
            with np.load(directory / f"scalar-{backend}.npz") as data:
                return {key: data[key] for key in ("gradient", "camera_stokes_iquv")}

        cpu, gpu = load_arrays("cpu"), load_arrays("cuda")
        checks["scalar-camera"] = check(cpu, gpu)
        # Compare weak components against their own window and product.
        for index in np.ndindex(cpu["camera_stokes_iquv"].shape[:2]):
            pair = [{"gradient": None, "camera_stokes_iquv": data["camera_stokes_iquv"][index]}
                    for data in (cpu, gpu)]
            checks[f"scalar-product-{index[0]}-line-{index[1]}"] = _compare_cartesian(*pair)
        for side in (14, 24, 32):
            gmres = read(f"mueller-{side}-gmres")
            for solver in ("source_iteration", "bicgstab"):
                name = f"mueller-{side}-{solver}"
                checks[name] = check(gmres, read(name))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", choices=("laptop", "large"))
    args = parser.parse_args()
    results = compare(args.directory, large=args.profile == "large")
    (args.directory / "parity.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if failures := [name for name, result in results.items() if not result["pass"]]:
        raise SystemExit("Camera or gradient mismatch in " + ", ".join(failures))
