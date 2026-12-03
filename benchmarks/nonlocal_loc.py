"""Compare the non-local CO slab reference with the centre of a finite LOC cloud."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from shutil import which
import subprocess
import sys

import numpy as np
from scipy.constants import c, k, parsec

from jaxpolrt import load_lamda_catalog
from loc_camera import loc_camera_column, round_loc_velocity
from nonlocal_co import (
    BACKGROUND_K,
    LEVELS,
    PARTNER_FRACTIONS,
    _angles,
    _cloud,
    _np_reference,
    _reference_spectrum,
    _weights,
)


_MAX_ITERATIONS = 60
_AVERAGE_UPDATE_TOLERANCE = 5e-5
_CAMERA_DISCRETIZATION_TOLERANCE = 1e-4
_CAMERA_FILE = "camera_populations.npz"


def _loc_camera_provenance(loc, catalog_path):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "loc_source_sha256": digest(loc),
        "loc_camera_kernel_sha256": digest(loc.parent / "kernel_update_py_OT.c"),
        "loc_camera_dependencies_sha256": {
            name: digest(loc.parent / name)
            for name in ("LOC_aux.py", "kernel_LOC_aux.c", "kernel_update_py_OT_OL.c")
        },
        "catalog_sha256": digest(catalog_path),
    }


def _loc_case_inputs(work):
    return {
        name: hashlib.sha256((work / name).read_bytes()).hexdigest()
        for name in ("cloud.ini", "cloud.bin", "partners.bin")
    }


def _prepare_loc_camera_source(loc: Path, workdir: Path) -> Path:
    """Instrument the LOC script in the benchmark directory, leaving its checkout intact."""
    source = loc.read_text(encoding="utf-8")
    install = "INSTALL_DIR  = os.path.dirname(os.path.realpath(__file__))"
    output = "# Save spectra\n"
    render = "        WriteSpectra(INI, ul[2*i], ul[2*i+1])\n"
    if any(source.count(marker) != 1 for marker in (install, output, render)):
        raise ValueError("could not locate the camera hooks in this LOC source, use the pinned LOC revision")
    capture = f"""
# The benchmark reads the exact binary32 input to the final camera.
_jaxpolrt_camera_populations = np.array(NI_ARRAY, dtype=np.float32, copy=True)
with open({_CAMERA_FILE!r}, 'xb') as _jaxpolrt_camera_stream:
    np.savez(_jaxpolrt_camera_stream, iteration=1 + globals().get('ITER', -1),
             shape_xyz=np.asarray([NX, NY, NZ], dtype=np.int32),
             population_cm3=_jaxpolrt_camera_populations)

def _jaxpolrt_verify_camera_input():
    if not np.array_equal(NI_ARRAY, _jaxpolrt_camera_populations, equal_nan=True):
        raise RuntimeError('LOC camera inputs changed after the population snapshot')

"""
    guard = "        _jaxpolrt_verify_camera_input()\n"
    source = source.replace(install, f"INSTALL_DIR = {str(loc.parent)!r}", 1)
    source = source.replace(output, f"{capture}{output}", 1)
    source = source.replace(render, f"{guard}{render}{guard}", 1)
    instrumented = workdir / "LOC_OT.camera_snapshot.py"
    with instrumented.open("x", encoding="utf-8") as stream:
        stream.write(source)
    return instrumented


def _read_camera_population(work: Path, shape_xyz: tuple[int, int, int], levels: int, expected_iteration: int) -> np.ndarray:
    """Read the final population snapshot and verify its grid and iteration."""
    with np.load(work / _CAMERA_FILE, allow_pickle=False) as snapshot:
        population = snapshot["population_cm3"]
        if (tuple(snapshot["shape_xyz"]) != tuple(shape_xyz)
                or int(snapshot["iteration"]) != expected_iteration
                or population.shape != (np.prod(shape_xyz), levels)
                or population.dtype != np.float32):
            raise ValueError("LOC camera snapshot does not match the final iteration and input grid")
    return population.reshape(*shape_xyz[::-1], levels)


def _write_inputs(work, catalog_path, catalog, cloud, size, nside, channels):
    depth = cloud.temperature_k.size
    if not np.all(cloud.thickness_m == cloud.thickness_m[0]):
        raise ValueError("LOC requires equally sized Cartesian cells")
    sigma = np.sqrt(k * cloud.temperature_k / catalog.mass_kg + cloud.micro_sigma_m_s**2)
    # LOC expects H2 in cm^-3, Doppler b and velocity in km/s. Its Cartesian
    # kernels sample exp[-(v/b)^2], so the supplied b includes thermal width.
    rows = np.column_stack((
        1e-6 * cloud.hydrogen_m3, cloud.temperature_k, (np.sqrt(2) * 1e-3) * sigma,
        np.zeros((depth, 2)), 1e-3 * cloud.velocity_z_m_s, cloud.abundance,
    )).astype(np.float32)
    # LOC's host solve reads its next partner row only after these density
    # guards, so skipped cells could desynchronize a per-cell partner file.
    if size * size * depth < 20 or np.any(rows[:, 0] < 1e-2) or np.any(rows[:, 6] < 1e-20):
        raise ValueError("the pinned LOC host solve requires at least 20 cells and no skipped partner rows")
    dims = np.asarray([size, size, depth], dtype=np.int32)
    with (work / "cloud.bin").open("wb") as stream:
        dims.tofile(stream)
        np.broadcast_to(rows[:, None, None, :], (depth, size, size, 7)).tofile(stream)
    fractions = np.asarray([PARTNER_FRACTIONS[p.lamda_id] for p in catalog.partners], dtype=np.float32)
    with (work / "partners.bin").open("wb") as stream:
        np.append(dims, np.int32(fractions.size)).tofile(stream)
        np.broadcast_to(fractions, (int(np.prod(dims)), fractions.size)).tofile(stream)

    distance_pc = 100.0
    angle = np.degrees(cloud.thickness_m[0] / (distance_pc * parsec)) * 3600
    config = work / "cloud.ini"
    config.write_text(
        f"cloud cloud.bin\nmolecule {catalog_path}\ncabfile partners.bin\n"
        f"distance {distance_pc}\nangle {angle:.12g}\ngrid {angle:.12g}\n"
        f"gpu 0\nplatform 0\nlocal 1\nclsolve 0\niterations {_MAX_ITERATIONS}\nuppermost {LEVELS - 1}\n"
        f"stop {_AVERAGE_UPDATE_TOLERANCE:.0e}\n"
        f"nside {nside}\noffsets 1\nlevels {LEVELS}\nthermaldv 0\nisotropic {BACKGROUND_K}\n"
        f"spectra 1 0 2 1\ntransitions 1 0 2 1\nbandwidth 2.4\nchannels {channels}\n"
        "prefix loc\nsave levels.bin\nmapview 0 0 3 3\nfits 0\ntausave 1\n",
        encoding="ascii",
    )
    return config


def _read_spectra(work, rest_hz):
    spectra, depths = [], []
    velocity_grid = None
    for index, label in enumerate(("01-00", "02-01")):
        with (work / f"loc_CO_{label}.spe").open("rb") as stream:
            nx, ny, channels = np.fromfile(stream, np.int32, 3)
            start, spacing = np.fromfile(stream, np.float32, 2).astype(float)
            cube = np.fromfile(stream, np.float32).reshape(ny, nx, channels + 2)[..., 2:]
        # The LOC observer sits on +z. Its reported velocity is positive
        # for redshift, while the slab coordinate here is frequency offset.
        transition_velocity = -1e3 * (start + np.arange(channels)[::-1] * spacing)
        if velocity_grid is not None and not np.array_equal(transition_velocity, velocity_grid):
            raise ValueError("the two LOC transitions do not share a camera velocity grid")
        velocity_grid = transition_velocity
        spectra.append(cube[..., ::-1].astype(float) * (2 * k * (rest_hz[index] / c)**2))
        depths.append(float(np.fromfile(work / f"loc_CO_{label}.tau", np.float32).reshape(ny, nx)[ny // 2, nx // 2]))
    return velocity_grid, np.stack(spectra), depths


def _peak_error(actual, expected, *, peak_reference=None):
    reference = expected if peak_reference is None else peak_reference
    return np.max(np.abs(actual - expected), axis=-1) / np.max(np.abs(reference), axis=-1)


def _loc_convergence(log_path):
    log = log_path.read_text(encoding="utf-8", errors="replace")
    iterations = list(re.finditer(r"(?m)^[ \t]+ITERATION\s+(\d+)/(\d+)\b", log))
    checkpoints, updates = [], []
    for index, iteration in enumerate(iterations):
        end = iterations[index + 1].start() if index + 1 < len(iterations) else len(log)
        block = log[iteration.end():end]
        update = re.findall(r"(?m)^[ \t]+(?:SolveCL\s+)?AVE\s+(\S+)\s+MAX\s+(\S+)", block)
        if len(update) != 1:
            raise ValueError(f"could not find the update for LOC iteration {iteration[1]} in {log_path}")
        updates.extend(update)
        if "... save level populations" in block:
            checkpoints.append(int(iteration[1]))
    if not iterations or not checkpoints:
        raise ValueError(f"could not find all LOC iterations and update diagnostics in {log_path}")
    final, maximum_iterations = map(int, iterations[-1].groups())
    average, maximum = map(float, updates[-1])
    converged = np.isfinite(average) and np.isfinite(maximum) and average < _AVERAGE_UPDATE_TOLERANCE
    return {
        "iteration": final,
        "last_periodic_checkpoint_iteration": checkpoints[-1],
        "iteration_limit": maximum_iterations,
        "average_population_update_tolerance": _AVERAGE_UPDATE_TOLERANCE,
        "average_population_update": average if np.isfinite(average) else None,
        "maximum_population_update": maximum if np.isfinite(maximum) else None,
        "meets_loc_average_update_stop": bool(converged),
    }


def _checkpoint_population(work, shape_xyz, levels):
    with (work / "levels.bin").open("rb") as stream:
        dims = tuple(np.fromfile(stream, np.int32, 4))
        if dims != (*shape_xyz, levels):
            raise ValueError("LOC checkpoint does not match the input grid")
        return np.fromfile(stream, np.float32).reshape(*shape_xyz[::-1], levels)


def _population_column(cloud, absolute_cm3):
    # Preserve the molecule density in the actual camera state instead of
    # substituting the ideal product written before LOC's FP32 solve.
    molecule_cm3 = absolute_cm3.astype(float).sum(axis=-1)
    fractions = absolute_cm3 / molecule_cm3[:, None]
    return cloud._replace(abundance=1e6 * molecule_cm3 / cloud.hydrogen_m3), fractions


def _compare(work, catalog, cloud, size, nside, channels):
    nx, ny, nz = shape = (size, size, cloud.temperature_k.size)
    convergence = _loc_convergence(work / "loc.stdout")
    population = _read_camera_population(work, shape, LEVELS, convergence["iteration"])
    checkpoint = _checkpoint_population(work, shape, LEVELS)
    if any(not np.all(np.isfinite(values) & (values > 0)) for values in (population, checkpoint)):
        raise ValueError("this positive-density fixture requires finite positive LOC populations")
    location = ny // 2, nx // 2
    central = population[:, location[0], location[1]]
    camera_cloud, fractions = _population_column(cloud, central)
    checkpoint_cloud, checkpoint_fractions = _population_column(cloud, checkpoint[:, location[0], location[1]])
    column_density_error = np.max(np.abs(camera_cloud.abundance / cloud.abundance - 1))
    shifted_velocity, spectrum, depth = _read_spectra(work, catalog.frequency_hz[:2])
    if shifted_velocity.size != channels:
        raise ValueError("LOC camera velocity grid does not match the requested number of channels")
    centre = spectrum[:, spectrum.shape[1] // 2, spectrum.shape[2] // 2, :]
    expected_fractions, _, slab, _, _ = _np_reference(catalog, cloud, shifted_velocity, *_angles(8))
    continuous, _ = _reference_spectrum(catalog, camera_cloud, shifted_velocity, fractions)
    old_continuous, _ = _reference_spectrum(catalog, checkpoint_cloud, shifted_velocity, checkpoint_fractions)
    rounded_cloud = camera_cloud._replace(velocity_z_m_s=round_loc_velocity(cloud.velocity_z_m_s, work))
    rounded, _ = _reference_spectrum(catalog, rounded_cloud, shifted_velocity, fractions)
    table_on_exact_cells = loc_camera_column(work, catalog, central, BACKGROUND_K, match_ray_steps=False)
    discrete = loc_camera_column(work, catalog, central, BACKGROUND_K)
    brightness_scale = (c / catalog.frequency_hz[:2])**2 / (2 * k)
    weights = _weights(shifted_velocity) / 1000
    integral = np.sum(spectrum * weights, axis=-1) * brightness_scale[:, None, None]
    slab_integral = (slab[:2] @ weights) * brightness_scale
    relative_integral_error = np.abs(integral / slab_integral[:, None, None] - 1)
    return {
        "case_directory": work.name,
        "camera_input_sha256": _loc_case_inputs(work),
        "transverse_extent_in_slab_depths": size / nz,
        "grid_shape_xyz": [int(nx), int(ny), int(nz)],
        "healpix_nside": nside,
        "line_channels": channels,
        "loc_population_iteration": convergence,
        "camera_population_snapshot": {
            "iteration": convergence["iteration"],
            "verified_unchanged_at_each_camera_call": True,
            "population_cm3_float32_sha256": hashlib.sha256(population.tobytes()).hexdigest(),
            "spectrum_sha256": {
                line: hashlib.sha256((work / f"loc_CO_{line}.spe").read_bytes()).hexdigest()
                for line in ("01-00", "02-01")
            },
        },
        "central_populations_max_absolute_fraction_difference": float(np.max(np.abs(fractions - expected_fractions))),
        "central_population_conservation_relative_error": float(column_density_error),
        "central_spectra_peak_relative_difference": _peak_error(centre, slab[:2]).tolist(),
        "fixed_population_camera": {
            "peak_normalization": "per-transition peak absolute LOC contrast",
            "loc_camera_discretization_tolerance": _CAMERA_DISCRETIZATION_TOLERANCE,
            "periodic_checkpoint_vs_final_population_effect": _peak_error(
                old_continuous[:2], continuous[:2], peak_reference=centre,
            ).tolist(),
            "continuous_doppler_peak_relative_difference": _peak_error(continuous[:2], centre).tolist(),
            "rounded_doppler_peak_relative_difference": _peak_error(rounded[:2], centre).tolist(),
            "rounded_doppler_with_loc_profile_on_exact_cells_peak_relative_difference": _peak_error(
                table_on_exact_cells[:2], centre,
            ).tolist(),
            "loc_camera_discretization_peak_relative_difference": _peak_error(discrete[:2], centre).tolist(),
        },
        "central_optical_depth_peak": depth,
        "central_integrated_brightness_k_km_s": integral[:, spectrum.shape[1] // 2, spectrum.shape[2] // 2].tolist(),
        "slab_integrated_brightness_k_km_s": slab_integral.tolist(),
        "central_map_3x3_max_integrated_relative_difference": relative_integral_error.max(axis=(1, 2)).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loc", type=Path, required=True, help="path to LOC_OT.py")
    parser.add_argument("--loc-python", default=sys.executable, help="Python with pyopencl and a CPU OpenCL platform")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=(17, 33))
    parser.add_argument("--nside", type=int, default=2)
    parser.add_argument("--channels", type=int, default=121)
    args = parser.parse_args()
    if any(size < 5 for size in args.sizes) or args.nside < 1 or args.channels < 3:
        parser.error("require sizes >= 5, nside >= 1 and at least three channels")
    loc, catalog_path = args.loc.resolve(), args.catalog.resolve()
    python = which(args.loc_python)
    if python is None:
        parser.error(f"Python executable {args.loc_python} was not found")
    catalog = load_lamda_catalog(catalog_path, levels=LEVELS)
    cloud = _cloud()
    args.workdir.mkdir(parents=True, exist_ok=True)
    camera_source = _prepare_loc_camera_source(loc, args.workdir.resolve())
    revision = subprocess.run(
        ["git", "-C", str(loc.parent), "rev-parse", "HEAD"], capture_output=True, text=True,
    )
    report = {
        "loc_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        **_loc_camera_provenance(loc, catalog_path),
        "loc_equilibrium_solver": "clsolve 0 (host solve with sequential reading of collider fractions)",
        "comparison_geometry": "central +z rays through a finite Cartesian LOC cloud versus an infinite plane slab",
        "comparison_scope": "same-population metrics isolate the camera; finite-to-slab metrics include discretization and geometry",
        "cases": [],
    }
    for size in args.sizes:
        work = args.workdir / f"w{size:02d}_n{args.nside}_c{args.channels}"
        work.mkdir()
        config = _write_inputs(work, catalog_path, catalog, cloud, size, args.nside, args.channels)
        with (work / "loc.stdout").open("wb") as output:
            subprocess.run([python, str(camera_source), config.name], cwd=work, stdout=output, stderr=subprocess.STDOUT, check=True)
        report["cases"].append(_compare(work, catalog, cloud, size, args.nside, args.channels))
    converged = all(case["loc_population_iteration"]["meets_loc_average_update_stop"] for case in report["cases"])
    cameras_match = all(
        0 <= error <= _CAMERA_DISCRETIZATION_TOLERANCE for case in report["cases"]
        for error in case["fixed_population_camera"]["loc_camera_discretization_peak_relative_difference"]
    )
    report["checks"] = {
        "all_cases_meet_loc_average_population_update_stop": converged,
        "all_same_population_cameras_match_loc_discretization": cameras_match,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.workdir / "loc_comparison.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    if not converged:
        raise SystemExit("one or more LOC cases did not meet its average population-update stopping rule")
    if not cameras_match:
        raise SystemExit("one or more synchronized cameras did not match the LOC discretization")


if __name__ == "__main__":
    main()
