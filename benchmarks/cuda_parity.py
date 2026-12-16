"""Compare full cameras and gradients, retaining independent checks on partial runs."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from solver_resources import _compare_cartesian


def compare(directory, *, large):
    """Use the existing component and gradient tolerances at fixed sampling."""
    checks = {}

    def read(name, geometry):
        result = json.loads((directory / f"{name}.json").read_text())
        if name.startswith("scalar-"):
            with np.load(directory / f"{name}.npz") as data:
                camera = data["camera_stokes_iquv"]
                if hashlib.sha256(camera.tobytes()).hexdigest() != result["camera_stokes_sha256"]:
                    raise ValueError(f"{name} camera does not match the resource report")
                if not np.array_equal(data["gradient"], result["gradient"]):
                    raise ValueError(f"{name} gradient does not match the resource report")
                result["camera_stokes_iquv"] = camera
        if geometry and geometry in result:
            result = result[geometry]["gradient"]
        if geometry and result["geometry"] != geometry:
            raise ValueError(f"{name} needs {geometry} geometry")
        expected = "cpu" if name.endswith("-cpu") else "gpu"
        if result["platform"] != expected or not result.get("converged", result.get("finite")):
            raise ValueError(f"{name} needs a converged {expected} result")
        if name.startswith("core-"):
            count = result["nonzero_scattering_cells"]
            bound = count if "-restricted-" in name else None
            if not 0 < count < np.prod(result["grid_shape"]) or result["mueller_active_cells"] != bound:
                raise ValueError(f"{name} has an unexpected scattering support or bound")
        return result

    def pair(label, left, right, geometry=None, right_geometry=None):
        try:
            first = read(left, geometry)
            second = read(right, right_geometry or geometry)
            for key in ("fixture", "grid_shape", "quadrature", "operation", "jax", "precision",
                        "catalog_sha256", "nonzero_scattering_cells"):
                if first.get(key) != second.get(key):
                    raise ValueError(f"mismatched {key}")
            for key in ("camera_stokes_iquv", "gradient"):
                a, b = np.asarray(first[key]), np.asarray(second[key])
                if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"missing, nonfinite or incompatible {key}")
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                checks[label] = _compare_cartesian(first, second)
                if label == "scalar-camera":
                    # Compare weak components against their own window and product.
                    for index in np.ndindex(first["camera_stokes_iquv"].shape[:2]):
                        window = [{"gradient": None, "camera_stokes_iquv": data["camera_stokes_iquv"][index]}
                                  for data in (first, second)]
                        checks[f"scalar-product-{index[0]}-line-{index[1]}"] = _compare_cartesian(*window)
        except (OSError, EOFError, KeyError, ValueError, TypeError, IndexError, FloatingPointError, BadZipFile) as exc:
            checks[label] = {"pass": False, "error": str(exc)}

    for label, case in (("rayleigh-cartesian", "rayleigh-cartesian-12"),
                        ("mueller-cartesian", "mueller-cartesian-12"),
                        ("mueller-oblique", "mueller-8-oblique")):
        for geometry in ("explicit", "streamed"):
            pair(f"{label}-{geometry}", f"{case}-cpu", f"{case}-cuda", geometry)
    pair("mueller-sweep", "mueller-8-sweep-cpu", "mueller-8-sweep-cuda", "sweep")
    for mode in ("full", "restricted"):
        pair(f"core-8-{mode}", f"core-8-{mode}-cpu", f"core-8-{mode}-cuda", "sweep")
    for backend in ("cpu", "cuda"):
        pair(f"core-8-{backend}", f"core-8-full-{backend}", f"core-8-restricted-{backend}", "sweep")
        pair(f"mueller-sweep-{backend}", f"mueller-8-oblique-{backend}", f"mueller-8-sweep-{backend}",
             "streamed", "sweep")
    pair("rayleigh-repeat-12", "rayleigh-cartesian-12-cuda", "rayleigh-repeat-12", "streamed")
    if large:
        pair("core-20-cuda", "core-20-full-cuda", "core-20-restricted-cuda", "sweep")
        pair("scalar-camera", "scalar-cpu", "scalar-cuda")
        pair("mueller-14-sweep", "mueller-14-gmres", "mueller-14-sweep", "streamed", "sweep")
        for side in (14, 24, 32):
            for solver in ("source_iteration", "bicgstab"):
                name = f"mueller-{side}-{solver}"
                pair(name, f"mueller-{side}-gmres", name)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", choices=("laptop", "large"))
    args = parser.parse_args()
    results = compare(args.directory, large=args.profile == "large")
    (args.directory / "parity.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if failures := [name for name, result in results.items() if not result["pass"]]:
        raise SystemExit("Missing or mismatched cameras or gradients in " + ", ".join(failures))
