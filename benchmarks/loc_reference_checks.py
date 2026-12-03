"""Audit collision input and full-box thermal equilibrium in the pinned LOC."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from scipy.constants import atomic_mass, k


PINNED_REVISION = "4fec8e76f0545ad14ec7760c4c1494e27e20d948"
SHAPE_XYZ = (4, 3, 2)
LEVELS = 3
TEMPERATURE_K = 2.725
CHANNELS = 121
STOP = 1e-6
COLLISION_AGREEMENT_K = 5e-5
THERMAL_AGREEMENT_K = 1e-3
CO_MASS_KG = 28.0 * atomic_mass


def _check_source(loc):
    command = ("git", "-C", str(loc.parent))
    revision = subprocess.check_output((*command, "rev-parse", "HEAD"), text=True).strip()
    changes = subprocess.check_output((*command, "status", "--porcelain", "--untracked-files=no"), text=True)
    if revision != PINNED_REVISION or changes or loc.name != "LOC_OT.py":
        raise ValueError("use an unmodified LOC_OT.py at the pinned LOC revision")


def _corrected_loc(loc, destination):
    shutil.copytree(loc.parent, destination, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    patched = destination / loc.name
    text = patched.read_text(encoding="utf-8")
    seek = "\n                CABFP.seek(4*4+a*PARTNERS)"
    if text.count(seek) != 1:
        raise ValueError("could not uniquely match the Cartesian SolveCL collision seek")
    patched.write_text(text.replace(seek, "\n                CABFP.seek(4*4+4*a*PARTNERS)"), encoding="utf-8")
    return patched


def _write_cloud(work, catalog, nside, clsolve, *, thermal):
    nx, ny, nz = SHAPE_XYZ
    z, y, x = np.indices((nz, ny, nx))
    row = x + nx * (y + ny * z)
    fraction = 0.02 + 0.96 * ((7 * row + 1) % 23) / 22
    hydrogen = (18.0 + 4 * x + 7 * y + 5 * z) if thermal else (620.0 + 300 * x + 210 * y + 400 * z)
    temperature = np.full_like(hydrogen, TEMPERATURE_K) if thermal else (8.0 + x + 2 * y + 9 * z)
    abundance = np.full_like(hydrogen, 2e-5)
    if hydrogen.size < 20 or np.any(hydrogen < 1e-2) or np.any(abundance < 1e-20):
        raise ValueError("LOC's host reader requires at least 20 cells and reads collision data only for active cells")
    # Vary the turbulent width even in the isothermal fixture. LOC rounds
    # the geometric width-table ratio to four decimal places at compilation.
    micro = (87.0 + 3 * x + 4 * y + 2 * z) if thermal else 98.0
    width = 1e-3 * np.sqrt(2 * (k * temperature / CO_MASS_KG + micro**2))
    empty = np.zeros_like(hydrogen)
    cloud = np.stack((hydrogen, temperature, width, empty, empty, empty, abundance), axis=-1)
    with (work / "cloud.bin").open("wb") as stream:
        np.asarray(SHAPE_XYZ, dtype=np.int32).tofile(stream)
        cloud.astype(np.float32).tofile(stream)
    with (work / "partners.bin").open("wb") as stream:
        np.asarray((*SHAPE_XYZ, 2), dtype=np.int32).tofile(stream)
        np.stack((fraction, 1 - fraction), axis=-1).astype(np.float32).tofile(stream)

    config = work / "cloud.ini"
    config.write_text(
        f"cloud cloud.bin\nmolecule {catalog}\ncabfile partners.bin\n"
        "distance 100\nangle 51.5662015618\ngrid 51.5662015618\ngpu 0\nplatform 0\nlocal 1\n"
        f"iterations 120\nuppermost {LEVELS - 1}\nstop {STOP}\nnside {nside}\nclsolve {clsolve}\n"
        f"offsets 1\nlevels {LEVELS}\nthermaldv 0\nisotropic {TEMPERATURE_K}\n"
        f"spectra 1 0 2 1\ntransitions 1 0 2 1\nbandwidth 2.4\nchannels {CHANNELS}\n"
        f"prefix loc\nmapview 0 0 {nx} {ny}\nfits 0\n",
        encoding="ascii",
    )
    return config


def _read_result(work):
    tex, brightness_peak = [], []
    for label in ("01-00", "02-01"):
        with (work / f"loc_CO_{label}.tex").open("rb") as stream:
            nx, ny, nz, levels = np.fromfile(stream, np.int32, 4)
            values = np.fromfile(stream, np.float32)
        if (nx, ny, nz, levels) != (*SHAPE_XYZ, LEVELS) or values.size != nx * ny * nz:
            raise ValueError("unexpected LOC Tex grid")
        # LOC writes Tex from its final in-memory populations after the stop.
        tex.append(values.astype(float))
        with (work / f"loc_CO_{label}.spe").open("rb") as stream:
            mx, my, channels = np.fromfile(stream, np.int32, 3)
            np.fromfile(stream, np.float32, 2)
            cube = np.fromfile(stream, np.float32).reshape(my, mx, channels + 2)[..., 2:]
        if (mx, my, channels) != (*SHAPE_XYZ[:2], CHANNELS):
            raise ValueError("unexpected LOC camera shape")
        brightness_peak.append(float(np.max(np.abs(cube))))
    log = (work / "loc.stdout").read_text(encoding="utf-8", errors="replace")
    iterations = re.findall(r"(?m)^\s+ITERATION\s+(\d+)/\d+\b", log)
    updates = re.findall(r"(?m)^\s+(?:SolveCL\s+)?AVE\s+(\S+)\s+MAX\s+(\S+)", log)
    if not iterations or len(iterations) != len(updates) or not np.isfinite(tex).all():
        raise ValueError("incomplete LOC diagnostics")
    if not np.isfinite(brightness_peak).all():
        raise ValueError("non-finite LOC spectrum")
    return np.asarray(tex), {
        "iteration": int(iterations[-1]),
        "average_population_update": float(updates[-1][0]),
        "maximum_population_update": float(updates[-1][1]),
        "peak_absolute_camera_brightness_k": brightness_peak,
    }


def _run(python, loc, work, catalog, nside, clsolve, *, thermal=False):
    work.mkdir()
    config = _write_cloud(work, catalog, nside, clsolve, thermal=thermal)
    with (work / "loc.stdout").open("wb") as output:
        subprocess.run([python, str(loc), config.name], cwd=work, stdout=output, stderr=subprocess.STDOUT, check=True)
    return _read_result(work)


def audit(python, loc, catalog, work, nsides):
    _check_source(loc)
    corrected = _corrected_loc(loc, work / "loc-corrected-offset")
    compare_nside = 2
    host, host_info = _run(python, loc, work / "collisions-host", catalog, compare_nside, 0)
    unpatched, unpatched_info = _run(python, loc, work / "collisions-unpatched", catalog, compare_nside, 1)
    repaired, repaired_info = _run(python, corrected, work / "collisions-corrected", catalog, compare_nside, 1)
    unpatched_difference = np.max(np.abs(unpatched - host), axis=1)
    repaired_difference = np.max(np.abs(repaired - host), axis=1)
    thermal = {}
    for nside in nsides:
        tex, info = _run(python, loc, work / f"thermal-nside-{nside}", catalog, nside, 0, thermal=True)
        error_k = np.max(np.abs(tex - TEMPERATURE_K), axis=1)
        thermal[nside] = {
            **info,
            "excitation_temperature_range_k": np.stack((tex.min(axis=1), tex.max(axis=1)), axis=-1).tolist(),
            "maximum_full_box_excitation_temperature_error_k": error_k.tolist(),
            "meets_full_box_thermal_bound": bool(np.max(error_k) < THERMAL_AGREEMENT_K),
            "debug_angular_rule": nside == 0,
        }
    checks = {
        "all_cases_meet_loc_average_update_stop": all(
            info["average_population_update"] <= STOP
            for info in (host_info, unpatched_info, repaired_info, *thermal.values())
        ),
        "unpatched_cartesian_device_defect_is_detectable": bool(np.max(unpatched_difference) > COLLISION_AGREEMENT_K),
        "patched_cartesian_device_matches_host": bool(np.max(repaired_difference) < COLLISION_AGREEMENT_K),
        "finest_healpix_rule_meets_full_box_thermal_bound": thermal[max(nsides)]["meets_full_box_thermal_bound"],
    }
    return {
        "loc_revision": PINNED_REVISION,
        "loc_source_sha256": hashlib.sha256(loc.read_bytes()).hexdigest(),
        "offset_corrected_source_sha256": hashlib.sha256(corrected.read_bytes()).hexdigest(),
        "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "grid_shape_xyz": SHAPE_XYZ,
        "levels": LEVELS,
        "channels": CHANNELS,
        "line_order": ["CO(1-0)", "CO(2-1)"],
        "boundary_and_thermal_test_kinetic_temperature_k": TEMPERATURE_K,
        "loc_average_update_stop": STOP,
        "collision_host_device_agreement_k": COLLISION_AGREEMENT_K,
        "thermal_full_box_agreement_k": THERMAL_AGREEMENT_K,
        "cell_varying_collision_partner_cases": {
            "nside": compare_nside,
            "host": host_info,
            "unpatched_device": unpatched_info,
            "offset_corrected_device": repaired_info,
            "max_excitation_temperature_difference_unpatched_device_vs_host_k": unpatched_difference.tolist(),
            "max_excitation_temperature_difference_corrected_device_vs_host_k": repaired_difference.tolist(),
        },
        "full_box_thermal_cases": thermal,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loc", type=Path, required=True, help="pinned upstream LOC_OT.py path")
    parser.add_argument("--loc-python", default=sys.executable, help="Python with PyOpenCL and CPU OpenCL")
    parser.add_argument("--catalog", type=Path, required=True, help="two-partner CO LAMDA data file")
    parser.add_argument("--workdir", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--nsides", type=int, nargs="+", default=(0, 2, 4, 8, 16))
    args = parser.parse_args()
    if min(args.nsides) < 0 or max(args.nsides) < 2 or len(set(args.nsides)) != len(args.nsides):
        parser.error("provide distinct nonnegative NSIDE values including a value of at least 2")
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    report = audit(args.loc_python, args.loc.resolve(), args.catalog.resolve(), work, args.nsides)
    json_text = json.dumps(report, indent=2, allow_nan=False)
    (work / "loc_reference_checks.json").write_text(json_text + "\n", encoding="utf-8")
    print(json_text)
    if not all(report["checks"].values()):
        raise SystemExit("one or more LOC reference checks failed")


if __name__ == "__main__":
    main()
