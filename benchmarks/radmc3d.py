"""Optional RADMC-3D cross-check for thermal emission from a Cartesian cube."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


# Conversion applied by the upstream zoomau command-line option.
_RADMC_AU_CM = 1.496e13


def _write_model(
    directory, density, magnetic_field, cell_cm, temperature, wavelength, kappa_i, kappa_p, alignment
):
    nx, ny, nz = density.shape
    cells = density.size
    wavelengths = wavelength * np.array([0.9, 1.0, 1.1])

    with (directory / "amr_grid.inp").open("w") as stream:
        stream.write(f"1\n0\n0\n0\n1 1 1\n{nx} {ny} {nz}\n")
        for count in density.shape:
            walls = (np.arange(count + 1) - count / 2) * cell_cm
            np.savetxt(stream, walls, fmt="%.17e")

    np.savetxt(
        directory / "dust_density.inp",
        (density * 1e-3).ravel(order="F"),
        header=f"1\n{cells}\n1", comments="", fmt="%.17e",
    )
    np.savetxt(
        directory / "dust_temperature.dat",
        temperature.ravel(order="F"),
        header=f"1\n{cells}\n1", comments="", fmt="%.17e",
    )
    np.savetxt(
        directory / "wavelength_micron.inp", wavelengths,
        header=str(wavelengths.size), comments="", fmt="%.17e",
    )

    field = np.stack(
        [component.ravel(order="F") for component in np.moveaxis(magnetic_field, -1, 0)],
        axis=-1,
    )
    scale = np.max(np.abs(field), axis=-1, keepdims=True)
    scaled = np.divide(field, scale, out=np.zeros_like(field), where=scale > 0)
    magnitude = np.linalg.norm(scaled, axis=-1, keepdims=True)
    # The RADMC aligned kernel clips |cos(inclination)|=1 slightly below
    # one. Exactly longitudinal fields have identical mode opacities.
    inclined = np.any(scaled[:, :2] != 0, axis=-1, keepdims=True)
    directions = np.divide(scaled, magnitude, out=np.zeros_like(field), where=inclined)
    np.savetxt(
        directory / "grainalign_dir.inp", alignment.ravel(order="F")[:, None] * directions,
        header=f"1\n{cells}", comments="", fmt="%.17e",
    )

    (directory / "dustopac.inp").write_text(
        "2\n1\n================\n20\n0\nbenchmark\n----------------\n"
    )
    (directory / "radmc3d.inp").write_text(
        "alignment_mode = -1\nscattering_mode_max = 4\nnphot_scat = 1000\nsetthreads = 1\n"
    )

    # The aligned camera requires scattering mode 4 or higher. Include an
    # isotropic scattering matrix with negligible opacity to meet that check.
    absorption_cgs = 10 * kappa_i
    scattering_cgs = 1e-15 * absorption_cgs
    scattering_angles = np.linspace(0, 180, 5)
    opacity = np.column_stack(
        (wavelengths, np.full(wavelengths.size, absorption_cgs),
         np.full(wavelengths.size, scattering_cgs), np.zeros(wavelengths.size))
    )
    z = scattering_cgs / (4 * np.pi)
    scattering_matrix = np.tile([z, 0, z, z, 0, z], (wavelengths.size * scattering_angles.size, 1))
    with (directory / "dustkapscatmat_benchmark.inp").open("w") as stream:
        stream.write(f"1\n{wavelengths.size}\n{scattering_angles.size}\n\n")
        np.savetxt(stream, opacity, fmt="%.17e")
        np.savetxt(stream, scattering_angles, fmt="%.17e")
        np.savetxt(stream, scattering_matrix, fmt="%.17e")

    # The mean of the two eigenmode opacities stays at kappa_i. Their
    # half-difference gives kappa_p * sin(inclination)**2 for full alignment.
    mu = np.linspace(1, 0, 4097)
    alignment_angles = np.rad2deg(np.arccos(mu))
    polarization = (kappa_p / kappa_i) * (1 - mu**2)
    factors = np.column_stack((1 + polarization, 1 - polarization))
    # Without this separate grid the camera resamples the table to 20 angles.
    np.savetxt(
        directory / "alignment_angular_grid.inp", alignment_angles,
        header=f"1\n{alignment_angles.size}", comments="", fmt="%.17e",
    )
    with (directory / "dustkapalignfact_benchmark.inp").open("w") as stream:
        stream.write(f"1\n{wavelengths.size}\n{mu.size}\n\n")
        np.savetxt(stream, wavelengths, fmt="%.17e")
        np.savetxt(stream, alignment_angles, fmt="%.17e")
        for _ in wavelengths:
            np.savetxt(stream, factors, fmt="%.17e")


def _read_stokes_image(image, nx, ny, cell_cm, wavelength_um):
    with image.open() as stream:
        image_format = int(stream.readline())
        image_shape = tuple(map(int, stream.readline().split()))
        frequencies = int(stream.readline())
        if image_format != 3 or image_shape != (nx, ny) or frequencies != 1:
            raise RuntimeError(f"Unexpected RADMC-3D image header in {image}")
        pixel_size = tuple(map(float, stream.readline().split()))
        if len(pixel_size) != 2 or not np.allclose(pixel_size, cell_cm, rtol=1e-10, atol=0):
            raise RuntimeError(f"RADMC-3D image pixel size differs from the cell size in {image}")
        image_wavelength = float(stream.readline())
        if not np.isclose(image_wavelength, wavelength_um, rtol=1e-12, atol=0):
            raise RuntimeError(f"RADMC-3D image wavelength differs from the requested wavelength in {image}")
        data = np.loadtxt(stream, ndmin=2)
    if data.shape != (nx * ny, 4) or not np.isfinite(data).all():
        raise RuntimeError(f"Invalid Stokes data in {image}")
    # RADMC-3D stores x as the fastest-changing axis and writes cgs intensities.
    return data.reshape(ny, nx, 4).transpose(1, 0, 2) * 1e-3


def run_radmc3d(
    executable: str,
    density: np.ndarray,
    magnetic_field: np.ndarray,
    *,
    cell_length_m: float,
    temperature_k: float | np.ndarray,
    wavelength_um: float,
    kappa_i: float,
    kappa_p: float,
    alignment: float | np.ndarray,
    workdir: Path,
) -> np.ndarray:
    """Render one pixel per column along +z and return SI Stokes intensities.

    The density is in kg m^-3, the opacities are in m^2 kg^-1, and the
    magnetic field has one trailing axis of Cartesian components in a common
    unit. The supplied density and opacities must use the same mass basis.
    Temperature in kelvin and dimensionless alignment in [0, 1] may each be
    uniform scalars or broadcast to the density cube. The run retains model
    inputs and the external log in a unique directory under workdir. The
    output shape is (nx, ny, 4) in (I, Q, U, V) order with +Q referenced to
    the x axis. The external calculation includes absorption and dichroism.
    """
    density = np.asarray(density, dtype=np.float64)
    magnetic_field = np.asarray(magnetic_field, dtype=np.float64)
    if density.ndim != 3 or density.size == 0 or magnetic_field.shape != (*density.shape, 3):
        raise ValueError(
            "expected a nonempty Cartesian density cube and magnetic_field with a final axis of 3"
        )
    if not np.isfinite(density).all() or np.any(density < 0) or not np.isfinite(magnetic_field).all():
        raise ValueError("density and magnetic_field must be finite and density nonnegative")
    physical_parameters = (cell_length_m, wavelength_um, kappa_i, kappa_p)
    if (
        not np.isfinite(physical_parameters).all()
        or min(cell_length_m, wavelength_um, kappa_i) <= 0
        or abs(kappa_p) > kappa_i
    ):
        raise ValueError("invalid cell length, wavelength or opacity")
    try:
        temperature_k = np.broadcast_to(np.asarray(temperature_k, dtype=np.float64), density.shape)
        alignment = np.broadcast_to(np.asarray(alignment, dtype=np.float64), density.shape)
    except ValueError as exc:
        raise ValueError("temperature and alignment must broadcast to the density cube") from exc
    if not np.isfinite(temperature_k).all() or np.any(temperature_k <= 0):
        raise ValueError("temperature must be positive and finite")
    if not np.isfinite(alignment).all() or np.any((alignment < 0) | (alignment > 1)):
        raise ValueError("alignment must be finite and between 0 and 1")

    resolved = shutil.which(executable)
    if resolved is None:
        raise FileNotFoundError(f"RADMC-3D executable not found: {executable}")
    workdir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="radmc3d-", dir=workdir))
    cell_cm = 100 * cell_length_m
    _write_model(
        directory, density, magnetic_field, cell_cm, temperature_k, wavelength_um,
        kappa_i, kappa_p, alignment,
    )

    nx, ny, _ = density.shape
    half_x = 0.5 * nx * cell_cm / _RADMC_AU_CM
    half_y = 0.5 * ny * cell_cm / _RADMC_AU_CM
    command = [
        str(Path(resolved).resolve()), "image", "lambda", f"{wavelength_um:.17g}",
        "incl", "0", "phi", "0", "posang", "0", "npixx", str(nx), "npixy", str(ny),
        "zoomau", f"{-half_x:.17g}", f"{half_x:.17g}", f"{-half_y:.17g}", f"{half_y:.17g}",
        "truepix", "nostar", "norefine", "stokes",
    ]
    log = directory / "radmc3d.log"
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT)
    image = directory / "image.out"
    if result.returncode or not image.is_file():
        raise RuntimeError(f"RADMC-3D did not produce a Stokes image. See {log}")
    return _read_stokes_image(image, nx, ny, cell_cm, wavelength_um)
