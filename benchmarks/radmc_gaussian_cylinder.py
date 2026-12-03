"""RADMC-3D reference runner for the finite Gaussian-cylinder benchmark."""

import operator
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from benchmarks.radmc3d import _RADMC_AU_CM, _read_stokes_image


def _write_model(directory, density, cell_cm, temperature, wavelength, kappa_abs, kappa_sca):
    nx, ny, nz = density.shape
    with (directory / "amr_grid.inp").open("w") as stream:
        stream.write(f"1\n0\n0\n0\n1 1 1\n{nx} {ny} {nz}\n")
        for count in density.shape:
            walls = (np.arange(count + 1) - 0.5 * count) * cell_cm
            np.savetxt(stream, walls, fmt="%.17e")

    for filename, values in (
        ("dust_density.inp", 1e-3 * density),
        ("dust_temperature.dat", temperature),
    ):
        np.savetxt(
            directory / filename, values.ravel(order="F"),
            header=f"1\n{density.size}\n1", comments="", fmt="%.17e",
        )
    wavelengths = wavelength * np.array([0.9, 1.0, 1.1])
    np.savetxt(
        directory / "wavelength_micron.inp", wavelengths,
        header=str(wavelengths.size), comments="", fmt="%.17e",
    )
    (directory / "dustopac.inp").write_text(
        "2\n1\n================\n10\n0\nrayleigh\n----------------\n"
    )

    # Style 10 opacities use cm^2/g. The Rayleigh Z11 element integrates
    # to kappa_sca, with Z12 negative at 90 degrees in the scattering basis.
    absorption_cgs, scattering_cgs = 10 * kappa_abs, 10 * kappa_sca
    angles = np.linspace(0, 180, 361)
    cosine = np.cos(np.deg2rad(angles))
    z = (3 * scattering_cgs / (16 * np.pi)) * np.column_stack((
        1 + cosine**2, cosine**2 - 1, 1 + cosine**2, 2 * cosine,
        np.zeros_like(cosine), 2 * cosine,
    ))
    opacities = np.column_stack((
        wavelengths, np.tile((absorption_cgs, scattering_cgs, 0.0), (wavelengths.size, 1))
    ))
    with (directory / "dustkapscatmat_rayleigh.inp").open("w") as stream:
        stream.write(f"1\n{wavelengths.size}\n{angles.size}\n\n")
        np.savetxt(stream, opacities, fmt="%.17e")
        np.savetxt(stream, angles, fmt="%.17e")
        np.savetxt(stream, np.tile(z, (wavelengths.size, 1)), fmt="%.17e")


def run_radmc_gaussian_cylinder(
    executable,
    density,
    cell_length_m,
    temperature_k,
    wavelength_um,
    kappa_abs,
    kappa_sca,
    workdir,
    *,
    photons,
    seed,
) -> np.ndarray:
    """Render a finite vacuum-bounded cube with spherical Rayleigh scattering.

    Supply density in kg m^-3 as (nx, ny, nz), cell length in metres,
    and opacities in m^2 kg^-1 on the same mass basis as density.
    Temperature in kelvin broadcasts to the density shape. The prescribed
    temperatures supply the thermal source for all scattering orders.

    The result is SI specific intensity (nx, ny, 4) in (I, Q, U, V) order.
    Radiation propagates along +z. Image axes are world x and y, with
    positive Q along +x and positive U at +45 degrees toward +y.
    Each sampled seed retains inputs, log and raw image under workdir.
    """
    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 3 or density.size == 0:
        raise ValueError("density must be a nonempty three-dimensional array")
    if not np.isfinite(density).all() or np.any(density < 0) or not np.any(density > 0):
        raise ValueError("density must be finite and nonnegative with positive dust in the cube")
    temperature = np.broadcast_to(np.asarray(temperature_k, dtype=np.float64), density.shape)
    if not np.isfinite(temperature).all() or np.any(temperature <= 0):
        raise ValueError("temperature must be finite and positive")
    physical_parameters = (cell_length_m, wavelength_um, kappa_abs, kappa_sca)
    if not np.isfinite(physical_parameters).all() or min(physical_parameters) <= 0:
        raise ValueError("cell length, wavelength and both opacities must be finite and positive")
    photons, seed = operator.index(photons), operator.index(seed)
    if photons < 1 or seed < 1:
        raise ValueError("photons and seed must be positive integers")

    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError(f"RADMC-3D executable not found: {executable}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"radmc-cylinder-{seed}-", dir=workdir))
    cell_cm = 100 * cell_length_m
    _write_model(directory, density, cell_cm, temperature, wavelength_um, kappa_abs, kappa_sca)
    # No stars or external source files means vacuum at all six boundaries.
    (directory / "radmc3d.inp").write_text(
        f"nphot_scat = {photons}\nscattering_mode_max = 5\nsetthreads = 1\niseed = {-seed}\n"
    )

    nx, ny, _ = density.shape
    half_x = nx * cell_cm / (2 * _RADMC_AU_CM)
    half_y = ny * cell_cm / (2 * _RADMC_AU_CM)
    command = [
        str(Path(binary).resolve()), "image", "stokes", "lambda", f"{wavelength_um:.17g}",
        "incl", "0", "phi", "0", "posang", "0", "npixx", str(nx), "npixy", str(ny),
        "zoomau", f"{-half_x:.17g}", f"{half_x:.17g}", f"{-half_y:.17g}", f"{half_y:.17g}",
        "truepix", "nostar", "norefine",
    ]
    log = directory / "radmc3d.log"
    with log.open("w") as stream:
        run = subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT)
    image = directory / "image.out"
    if run.returncode or not image.is_file():
        raise RuntimeError(f"RADMC-3D did not produce a Stokes image. See {log}")
    return _read_stokes_image(image, nx, ny, cell_cm, wavelength_um)
