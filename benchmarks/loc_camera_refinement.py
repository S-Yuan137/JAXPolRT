"""Refine the LOC camera's channel grid at fixed, verified final populations."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys

import numpy as np
from scipy.constants import c, k, parsec

from jaxpolrt import load_lamda_catalog
from loc_camera import loc_camera_column, round_loc_velocity
from nonlocal_co import BACKGROUND_K, LEVELS, Cloud, _reference_spectrum, _weights
from nonlocal_loc import (
    _CAMERA_DISCRETIZATION_TOLERANCE,
    _loc_camera_provenance,
    _loc_case_inputs,
    _loc_convergence,
    _peak_error,
    _population_column,
    _prepare_loc_camera_source,
    _read_camera_population,
    _read_spectra,
)


_POPULATION_INPUT = "camera_population_input.bin"
_LINES = ("01-00", "02-01")
# The camera stores binary32 spectra. Allow small OpenCL rounding differences.
_BASE_CAMERA_TOLERANCE = 64 * np.finfo(np.float32).eps


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _verify_base_provenance(case, loc, catalog_path):
    path = case.parent / "loc_comparison.json"
    if not path.is_file():
        raise ValueError(f"Missing original comparison report {path}. Rerun benchmarks/nonlocal_loc.py")
    report = json.loads(path.read_text(encoding="utf-8"))
    record = next((row for row in report["cases"] if row.get("case_directory") == case.name), None)
    if record is None:
        raise ValueError("The original report does not identify this case. Rerun benchmarks/nonlocal_loc.py")
    provenance = _loc_camera_provenance(loc, catalog_path)
    for name, expected in provenance.items():
        if report.get(name) != expected:
            raise ValueError(f"{name} differs from the original LOC comparison")
    expected_inputs = record.get("camera_input_sha256", {})
    for name, digest in _loc_case_inputs(case).items():
        if expected_inputs.get(name) != digest:
            raise ValueError(f"{name} differs from the original LOC case")
    snapshot = record["camera_population_snapshot"]
    for line in _LINES:
        if snapshot["spectrum_sha256"].get(line) != _sha256((case / f"loc_CO_{line}.spe").read_bytes()):
            raise ValueError(f"CO({line}) spectrum differs from the original LOC case")
    return record, provenance


def _column(case, settings, catalog):
    with (case / "cloud.bin").open("rb") as stream:
        nx, ny, nz = map(int, np.fromfile(stream, np.int32, 3))
        cells = np.fromfile(stream, np.float32).reshape(nz, ny, nx, 7)
    hydrogen, temperature, doppler, vx, vy, velocity, abundance = cells[:, ny // 2, nx // 2].astype(float).T
    if np.any(vx != 0) or np.any(vy != 0):
        raise ValueError("the column comparison requires a purely axial velocity field")
    micro_sigma_squared = 0.5 * (1e3 * doppler)**2 - k * temperature / catalog.mass_kg
    if np.any(micro_sigma_squared < 0):
        raise ValueError("the central column Doppler width is smaller than its thermal width")
    cell_size_m = parsec * float(settings["distance"]) * np.deg2rad(float(settings["angle"]) / 3600)
    cloud = Cloud(1e6 * hydrogen, abundance, temperature, 1e3 * velocity, np.sqrt(micro_sigma_squared),
                  np.full(nz, cell_size_m))
    return (nx, ny, nz), cloud


def _replay(python, instrumented, case, target, config, catalog_path, channels, populations):
    target.mkdir()
    for filename in ("cloud.bin", "partners.bin"):
        copyfile(case / filename, target / filename)
    shape_xyz = populations.shape[:3][::-1]
    payload = np.asarray((*shape_xyz, LEVELS), np.int32).tobytes() + populations.tobytes()
    (target / _POPULATION_INPUT).write_bytes(payload)
    replay = re.sub(r"(?m)^(?:save|load) .*\n", "", config)
    replay = re.sub(r"(?m)^iterations .*$", "iterations 0", replay)
    replay = re.sub(r"(?m)^molecule .*$", lambda _: f"molecule {catalog_path}", replay)
    replay = re.sub(r"(?m)^channels .*$", f"channels {channels}", replay)
    (target / "cloud.ini").write_text(replay + f"\nload {_POPULATION_INPUT}\n", encoding="ascii")
    stdout = target / "loc.stdout"
    with stdout.open("wb") as log:
        subprocess.run([python, "-u", str(instrumented), "cloud.ini"], cwd=target, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    text = stdout.read_text(encoding="utf-8", errors="replace")
    replayed = _read_camera_population(target, shape_xyz, LEVELS, expected_iteration=0)
    if (f"Level populations read from: {_POPULATION_INPUT}" not in text or "ITERATION" in text
            or replayed.tobytes() != populations.tobytes()):
        raise ValueError("LOC replay did not carry the exact final populations through to its camera")
    return _sha256(payload)


def _camera_metrics(work, catalog, cloud, fractions, central, channels):
    velocity, rays, _ = _read_spectra(work, catalog.frequency_hz[:2])
    if velocity.size != channels:
        raise ValueError("LOC replay did not use the requested camera channel grid")
    measured = rays[:, rays.shape[1] // 2, rays.shape[2] // 2]
    continuous = _reference_spectrum(catalog, cloud, velocity, fractions)[0][:2]
    rounded_velocity = round_loc_velocity(cloud.velocity_z_m_s, work)
    rounded_cloud = cloud._replace(velocity_z_m_s=rounded_velocity)
    rounded = _reference_spectrum(catalog, rounded_cloud, velocity, fractions)[0][:2]
    exact_cells = loc_camera_column(work, catalog, central, BACKGROUND_K, match_ray_steps=False)[:2]
    discrete = loc_camera_column(work, catalog, central, BACKGROUND_K)[:2]
    weights = (_weights(velocity) / 1000)[None, :] * (c / catalog.frequency_hz[:2, None])**2 / (2 * k)
    return {
        "maximum_doppler_rounding_change_m_s": float(np.max(np.abs(rounded_velocity - cloud.velocity_z_m_s))),
        "continuous_doppler_peak_relative_difference": _peak_error(continuous, measured).tolist(),
        "rounded_doppler_peak_relative_difference": _peak_error(rounded, measured).tolist(),
        "rounded_doppler_with_loc_profile_on_exact_cells_peak_relative_difference": _peak_error(
            exact_cells, measured,
        ).tolist(),
        "loc_camera_discretization_peak_relative_difference": _peak_error(discrete, measured).tolist(),
        "loc_integrated_contrast_k_km_s": np.sum(weights * measured, axis=1).tolist(),
        "continuous_reference_integrated_contrast_k_km_s": np.sum(weights * continuous, axis=1).tolist(),
    }


def _compare_base_cameras(case, replay, catalog):
    base_velocity, base_spectra, _ = _read_spectra(case, catalog.frequency_hz[:2])
    replay_velocity, replay_spectra, _ = _read_spectra(replay, catalog.frequency_hz[:2])
    if not np.array_equal(base_velocity, replay_velocity) or base_spectra.shape != replay_spectra.shape:
        raise ValueError("the original and replayed LOC cameras have different grids")
    if not np.all(np.isfinite(base_spectra)) or not np.all(np.isfinite(replay_spectra)):
        raise ValueError("the original or replayed LOC camera spectrum is nonfinite")
    peak = np.max(np.abs(base_spectra), axis=(1, 2, 3))
    if np.any(peak == 0):
        raise ValueError("the base fixture requires nonzero peak contrast for both CO lines")
    return (np.max(np.abs(replay_spectra - base_spectra), axis=(1, 2, 3)) / peak).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", type=Path, required=True, help="completed nonlocal_loc.py case with loc_comparison.json in its parent",
    )
    parser.add_argument("--workdir", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--loc", type=Path, required=True, help="path to the LOC_OT.py used for the population solve")
    parser.add_argument("--loc-python", default=sys.executable, help="Python with PyOpenCL and CPU OpenCL")
    parser.add_argument("--channels", type=int, nargs="+", default=(121, 241, 481, 961))
    args = parser.parse_args()
    if (len(args.channels) < 2 or tuple(args.channels) != tuple(sorted(set(args.channels)))
            or any(channels < 3 or channels % 2 == 0 for channels in args.channels)):
        parser.error("require at least two unique, increasing odd channel counts of at least three")
    case, root, loc = (path.resolve() for path in (args.case, args.workdir, args.loc))
    config = (case / "cloud.ini").read_text(encoding="ascii")
    settings = dict(line.split(maxsplit=1) for line in config.splitlines() if line and not line.startswith("#"))
    if (settings["cloud"] != "cloud.bin" or settings["cabfile"] != "partners.bin"
            or int(settings["levels"]) != LEVELS or float(settings["isotropic"]) != BACKGROUND_K
            or int(settings["thermaldv"]) or settings["spectra"].split() != ["1", "0", "2", "1"]):
        raise ValueError("the base config must be the standard nonlocal_loc camera case")
    catalog_path = (case / settings["molecule"]).resolve()
    base, provenance = _verify_base_provenance(case, loc, catalog_path)
    catalog = load_lamda_catalog(catalog_path, levels=LEVELS)
    shape_xyz, cloud = _column(case, settings, catalog)
    base_iteration = _loc_convergence(case / "loc.stdout")["iteration"]
    populations = _read_camera_population(case, shape_xyz, LEVELS, base_iteration)
    snapshot = base["camera_population_snapshot"]
    population_hash = _sha256(populations.tobytes())
    if (snapshot["iteration"] != base_iteration or snapshot["population_cm3_float32_sha256"] != population_hash
            or not snapshot["verified_unchanged_at_each_camera_call"]):
        raise ValueError("camera populations differ from the verified original LOC snapshot")
    if not np.all(np.isfinite(populations) & (populations > 0)):
        raise ValueError("the base case requires finite positive populations throughout the box")
    nx, ny, _ = shape_xyz
    central = populations[:, ny // 2, nx // 2]
    camera_cloud, fractions = _population_column(cloud, central)
    root.mkdir(parents=True)
    instrumented = _prepare_loc_camera_source(loc, root)
    base_channels = int(settings["channels"])
    baseline = root / f"c{base_channels}"
    baseline_input = _replay(
        args.loc_python, instrumented, case, baseline, config, catalog_path, base_channels, populations,
    )
    baseline_error = _compare_base_cameras(case, baseline, catalog)
    rows = []
    for channels in args.channels:
        work = root / f"c{channels}"
        input_hash = baseline_input if channels == base_channels else _replay(
            args.loc_python, instrumented, case, work, config, catalog_path, channels, populations,
        )
        rows.append({
            "channels": channels,
            "velocity_channel_spacing_m_s": float(settings["bandwidth"]) * 1e3 / channels,
            "input_population_binary_sha256": input_hash,
            "population_snapshot_verified_at_each_replay_camera_call": True,
            "loc_spectrum_sha256": {line: _sha256((work / f"loc_CO_{line}.spe").read_bytes()) for line in _LINES},
            **_camera_metrics(work, catalog, camera_cloud, fractions, central, channels),
        })
    for row in rows:
        for name in ("loc", "continuous_reference"):
            key = f"{name}_integrated_contrast_k_km_s"
            relative_change = np.abs(np.asarray(row[key]) / rows[-1][key] - 1)
            row[f"{name}_absolute_integrated_relative_change_to_finest_camera_grid"] = relative_change.tolist()
    revision = subprocess.run(["git", "-C", str(loc.parent), "rev-parse", "HEAD"], capture_output=True, text=True)
    cameras_match = all(
        0 <= error <= _CAMERA_DISCRETIZATION_TOLERANCE
        for row in rows for error in row["loc_camera_discretization_peak_relative_difference"]
    )
    baseline_matches = all(0 <= error <= _BASE_CAMERA_TOLERANCE for error in baseline_error)
    report = {
        "purpose": "Camera spectral refinement with byte-identical held LOC level populations",
        "loc_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        **provenance,
        "camera_input_sha256": base["camera_input_sha256"],
        "base_camera_replay": {
            "channels": base_channels,
            "original_spectrum_sha256": snapshot["spectrum_sha256"],
            "replayed_spectrum_sha256": {line: _sha256((baseline / f"loc_CO_{line}.spe").read_bytes()) for line in _LINES},
            "full_cube_peak_relative_difference": baseline_error,
            "relative_tolerance": float(_BASE_CAMERA_TOLERANCE),
        },
        "geometry": "Central +z ray, finite stratified Cartesian cloud",
        "grid_shape_xyz": shape_xyz,
        "line_order": ["CO(1-0)", "CO(2-1)"],
        "population_solve_nside": int(settings["nside"]),
        "population_solve_iterations": base_iteration,
        "population_values_sha256": population_hash,
        "replay_population_iterations": 0,
        "bandwidth_km_s": float(settings["bandwidth"]),
        "peak_normalization": "per-transition peak absolute LOC contrast",
        "comparison_scope": "Spectral camera refinement only, with fixed angle grid, geometry and populations",
        "cases": rows,
        "checks": {
            "original_camera_replay_matches": baseline_matches,
            "all_same_population_cameras_match_loc_discretization": cameras_match,
        },
    }
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (root / "loc_camera_refinement_report.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    if not baseline_matches:
        raise SystemExit("fixed-population replay does not reproduce the original LOC camera")
    if not cameras_match:
        raise SystemExit("one or more fixed-population cameras did not match the LOC discretization")


if __name__ == "__main__":
    main()
