"""Cross-check a finite-depth longitudinal H I triplet against POLARIS.

Use the official input/gas/h1.dat and input/gas/h1_zeeman.dat catalogs.
Tested with POLARIS 4.13.02, revision 03280f5a555952bd5c6c3dcd7c881454ed637c24.
https://github.com/polaris-MCRT/POLARIS
"""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from astropy.io import fits
import jax
import numpy as np
from scipy.special import wofz

from jaxpolrt import planck_nu, render_zeeman_triplet


# Constants from POLARIS src/Typedefs.hpp and the neutral-hydrogen catalogs.
C = 299792458.0
H = 6.62607004e-34
KB = 1.38064852e-23
MASS = 1e-3 / 6.02214129e23
ZEEMAN = 9.274009994e-24 / H
BOHR_RADIUS = 5.2917721067e-11
SPECIES_RADIUS = 3.1e-11
REST_FREQUENCY = 1_420_405_800.0
UPPER_ENERGY = 0.04737964 * 100 * H * C
EINSTEIN_A = 2.876e-15

CUBE_SIZE = 4e16
NUMBER_DENSITY = 2e8
TEMPERATURE = 80.0
FIELD = float(np.float32(3e-7))  # POLARIS octree cells store float32 values.
DISTANCE = 3.08567758149e18
CHANNELS = 65


def _check_catalog(path, expected):
    rows = [line.split("!")[0].strip() for line in path.read_text().splitlines()]
    rows = [line for line in rows if line]
    numbers = tuple(tuple(map(float, row.split())) for row in rows[1:])
    if not rows or rows[0] != "H1" or numbers != expected:
        raise ValueError(f"Expected the official POLARIS H1 benchmark catalog at {path}")


def _run_polaris(executable, gas, zeeman, directory, field):
    directory.mkdir()
    grid = directory / "grid.dat"
    with grid.open("wb") as stream:
        fields = (0, 3, 4, 5, 6, 7, 8, 9)  # n, T, Bxyz, vxyz in SI.
        stream.write(struct.pack("<10H", 20, len(fields), *fields))
        stream.write(struct.pack("<dHH", CUBE_SIZE, 0, 0))  # Root branch.
        cell = struct.pack("<HH8f", 1, 1, NUMBER_DENSITY, TEMPERATURE, 0, 0, field, 0, 0, 0)
        stream.write(cell * 8)

    command_file = directory / "setup.cmd"
    output = directory / "results"
    command_file.write_text(f'''<task> 1
<cmd> CMD_LINE_EMISSION
<path_grid> "{grid}"
<path_out> "{output}/"
<max_subpixel_lvl> 0
<nr_threads> 1
<conv_dens> 1
<conv_len> 1
<conv_mag> 1
<conv_vel> 1
<turbulent_velocity> 0
<axis1> 1 0 0
<axis2> 0 1 0
<source_background nr_photons = "1"> 0 2.725 0 0 0 0 0
<gas_species> "{gas}" 1 1 "{zeeman}"
<detector_line nr_pixel = "2" vel_channels = "{CHANNELS}"> 1 1 1 6000 0 0 {DISTANCE}
</task>
''')
    log = directory / "polaris.log"
    with log.open("w") as stream:
        result = subprocess.run(
            [executable, str(command_file)], cwd=directory, stdout=stream, stderr=subprocess.STDOUT
        )
    spectrum = output / "data" / "line_spectrum_species_0001_line_0001.fits.gz"
    if result.returncode or not spectrum.is_file():
        raise RuntimeError(f"POLARIS did not produce the Zeeman spectrum. See {log}")

    with fits.open(spectrum) as hdus:
        header = hdus[0].header
        data = np.asarray(hdus[0].data, dtype=float)
    if (
        data.shape != (5, 1, CHANNELS) or not np.isfinite(data).all()
        or not header["ZEEMAN"] or header["FREQ"] != REST_FREQUENCY
    ):
        raise RuntimeError(f"Unexpected spectrum in {spectrum}")

    pixels = np.arange(CHANNELS) + 1
    velocity = header["CRVAL1"] + (pixels - header["CRPIX1"]) * header["CDELT1"]
    frequency = REST_FREQUENCY * (1 - velocity / C)
    solid_angle = (CUBE_SIZE / header["DISTANCE"]) ** 2
    stokes = data[:4, 0, :].T * (1e-26 / solid_angle)  # Whole-cube Jy → SI intensity.
    return frequency, stokes, data[4, 0, :]


def _compare(frequency, observed, observed_tau, field):
    sigma_velocity = np.sqrt(KB * TEMPERATURE / MASS)
    sigma = REST_FREQUENCY * sigma_velocity / C
    boltzmann = np.exp(-UPPER_ENERGY / (KB * TEMPERATURE))
    # The catalog gives equal total LTE degeneracies and equal σ strengths.
    net_population = -np.expm1(-UPPER_ENERGY / (KB * TEMPERATURE)) / (1 + boltzmann)
    einstein_b = EINSTEIN_A * C**2 / (2 * H * REST_FREQUENCY**3)
    # Each σ component contributes fully to one of I+V and I−V on the LOS.
    opacity = 2 * NUMBER_DENSITY * H * REST_FREQUENCY * net_population * einstein_b / (4 * np.pi)
    source = 2 * H * REST_FREQUENCY**3 / (C**2 * np.expm1(UPPER_ENERGY / (KB * TEMPERATURE)))
    collision_rate = NUMBER_DENSITY * np.pi * (BOHR_RADIUS + SPECIES_RADIUS)**2 * np.sqrt(2) * sigma_velocity
    gamma = EINSTEIN_A + 2 * collision_rate
    damping = gamma / (4 * np.pi * np.sqrt(2) * sigma)

    # POLARIS labels the circular mode on the blue side positive for B_z>0.
    separation = ZEEMAN * field
    offsets = (frequency - REST_FREQUENCY)[:, None] + np.array([-separation, separation])
    optical_depth = (opacity * CUBE_SIZE / (np.sqrt(2 * np.pi) * sigma)) * np.real(
        wofz(offsets / (np.sqrt(2) * sigma) + 1j * damping)
    )
    modes = -source * np.expm1(-optical_depth)
    reference = np.column_stack((modes.mean(axis=-1), 0.5 * (modes[:, 0] - modes[:, 1])))
    actual = np.asarray(render_zeeman_triplet(
        frequency[:, None], REST_FREQUENCY, sigma, opacity, [0.0, 0.0, field],
        -ZEEMAN, TEMPERATURE, CUBE_SIZE,
    ))
    # POLARIS's Einstein source uses the line center and catalog energy.
    matched = actual * (source / np.asarray(planck_nu(frequency, TEMPERATURE)))[:, None]
    observed_iv = observed[:, [0, 3]]
    scale = np.max(np.abs(observed_iv), axis=0)

    def error(candidate):
        return np.max(np.abs(candidate - observed_iv), axis=0) / scale

    raw_error = error(actual[:, [0, 3]])
    analytic_error = error(reference)
    matched_error = error(matched[:, [0, 3]])
    depth_error = np.max(np.abs(optical_depth.mean(axis=-1) - observed_tau))
    linear_error = np.max(np.abs(observed[:, 1:3])) / scale[0]
    np.testing.assert_array_less(raw_error, 1e-4)
    np.testing.assert_array_less(analytic_error, 1e-6)
    np.testing.assert_array_less(matched_error, 1e-6)
    np.testing.assert_array_less(depth_error, 1e-8)
    np.testing.assert_array_less(linear_error, 1e-12)
    return {
        "voigt_damping": float(damping),
        "abs_split_over_sigma": abs(separation) / sigma,
        "peak_individual_mode_optical_depth": float(
            opacity * CUBE_SIZE / (np.sqrt(2 * np.pi) * sigma)
        ),
        "peak_polaris_optical_depth": float(observed_tau.max()),
        "jax_iv_error_raw": raw_error.tolist(),
        "jax_iv_error_source_matched": matched_error.tolist(),
        "voigt_modes_iv_error": analytic_error.tolist(),
        "optical_depth_max_abs_error": float(depth_error),
        "polaris_max_linear_over_peak_i": float(linear_error),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polaris", default="polaris", help="POLARIS executable")
    parser.add_argument("--gas", type=Path, required=True, help="Official input/gas/h1.dat")
    parser.add_argument("--zeeman", type=Path, required=True, help="Official input/gas/h1_zeeman.dat")
    parser.add_argument("--workdir", type=Path, required=True, help="Parent directory for run files")
    args = parser.parse_args()

    executable = shutil.which(args.polaris)
    if executable is None:
        raise FileNotFoundError(f"POLARIS executable not found: {args.polaris}")
    gas, zeeman = args.gas.resolve(), args.zeeman.resolve()
    _check_catalog(gas, (
        (1,), (2,), (1, 0, 3, 1, 0), (2, 0.04737964, 3, 1, 1),
        (1,), (1, 2, 1, EINSTEIN_A, 1.4204058, 0.07),
    ))
    _check_catalog(zeeman, ((SPECIES_RADIUS,), (1,), (1,), (1,), (0,), (3,), (1,), (1,), (0.5,), (0.5,)))
    jax.config.update("jax_enable_x64", True)
    args.workdir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="polaris-zeeman-", dir=args.workdir.resolve()))
    positive = _run_polaris(str(Path(executable).resolve()), gas, zeeman, directory / "positive", FIELD)
    negative = _run_polaris(str(Path(executable).resolve()), gas, zeeman, directory / "negative", -FIELD)
    np.testing.assert_array_equal(positive[0], negative[0])
    np.testing.assert_allclose(positive[1], negative[1] * [1, 1, 1, -1], rtol=1e-9, atol=1e-32)
    report = {
        "jax": jax.__version__,
        "channels": CHANNELS,
        "positive_b_z": _compare(*positive, FIELD),
        "negative_b_z": _compare(*negative, -FIELD),
        "run_directory": str(directory),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
