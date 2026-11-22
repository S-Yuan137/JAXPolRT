"""RADMC-3D references for CO excitation and channel maps on Cartesian grids."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from radmc3d import _RADMC_AU_CM


_C = 299_792_458.0
_H = 6.62607015e-34
_K = 1.380649e-23


def _run_directory(executable, workdir):
    resolved = shutil.which(str(executable))
    if resolved is None:
        raise FileNotFoundError(f"RADMC-3D executable not found at {executable}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    return Path(resolved).resolve(), Path(tempfile.mkdtemp(prefix="radmc-co-", dir=workdir))


def _run(executable, directory, command, output):
    log = directory / "radmc3d.log"
    with log.open("w") as stream:
        result = subprocess.run(
            [str(executable), *command], cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
        )
    if result.returncode or not output.is_file():
        raise RuntimeError(f"RADMC-3D did not produce {output.name}. See {log}")


def _grid_values(value, shape, name, *, strictly_positive=False):
    array = np.broadcast_to(np.asarray(value, dtype=float), shape)
    if not np.isfinite(array).all() or np.any(array < 0) or (strictly_positive and np.any(array == 0)):
        raise ValueError(f"invalid values for {name}")
    return array


def _write_grid(directory, shape, cell_cm, temperature_k, velocity_m_s, micro_sigma_m_s):
    if len(shape) != 3 or min(shape) < 1 or not np.isfinite(cell_cm) or cell_cm <= 0:
        raise ValueError("expected a nonempty Cartesian grid and positive cell length")
    nx, ny, nz = shape
    with (directory / "amr_grid.inp").open("w") as stream:
        stream.write(f"1\n0\n0\n0\n1 1 1\n{nx} {ny} {nz}\n")
        for count in shape:
            walls = (np.arange(count + 1) - count / 2) * cell_cm
            np.savetxt(stream, walls, fmt="%.17e")

    temperature = _grid_values(temperature_k, shape, "gas temperature", strictly_positive=True)
    micro = _grid_values(micro_sigma_m_s, shape, "microturbulent standard deviation")
    velocity = np.asarray(velocity_m_s, dtype=float)
    if velocity.shape in ((), shape):
        toward = np.broadcast_to(velocity, shape).ravel(order="F") * 100
        velocity_cm_s = np.column_stack((np.zeros_like(toward), np.zeros_like(toward), toward))
    else:
        velocity_cm_s = np.broadcast_to(velocity, (*shape, 3)).reshape(-1, 3, order="F") * 100
    if not np.isfinite(velocity_cm_s).all():
        raise ValueError("invalid gas velocities")

    cells = nx * ny * nz
    header = f"1\n{cells}"
    for filename, data in (
        ("gas_temperature.inp", temperature.ravel(order="F")),
        ("gas_velocity.inp", velocity_cm_s),
        ("microturbulence.inp", 100 * np.sqrt(2) * micro.ravel(order="F")),
    ):
        # RADMC's Gaussian uses the 1/e width sqrt(2)*sigma rather than sigma.
        np.savetxt(directory / filename, data, header=header, comments="", fmt="%.17e")


def _write_frequency_grid(directory, frequencies_hz, background_k):
    # RADMC interpolates in its monotonic global wavelength grid. Extra
    # end points keep all requested image channels inside that grid.
    # A camera file separately preserves the caller's order of channels.
    wavelengths = np.unique(_C * 1e6 / frequencies_hz)
    wavelengths = np.r_[0.99 * wavelengths[0], wavelengths, 1.01 * wavelengths[-1]]
    np.savetxt(
        directory / "wavelength_micron.inp", wavelengths, header=str(wavelengths.size),
        comments="", fmt="%.17e",
    )
    np.savetxt(
        directory / "camera_frequency.inp", frequencies_hz, header=str(frequencies_hz.size),
        comments="", fmt="%.17e",
    )
    if background_k > 0:
        frequency = _C * 1e6 / wavelengths
        intensity_cgs = (2 * _H / _C**2) * frequency**3 / np.expm1(_H * frequency / (_K * background_k)) * 1e3
        np.savetxt(
            directory / "external_source.inp", np.r_[wavelengths, intensity_cgs],
            header=f"2\n{wavelengths.size}", comments="", fmt="%.17e",
        )


def _read_image(image, shape, cell_cm, frequencies_hz):
    with image.open() as stream:
        iformat = int(stream.readline())
        nx, ny = map(int, stream.readline().split())
        channels = int(stream.readline())
        pixel_sizes = np.array(stream.readline().split(), dtype=float)
        wavelengths = np.array([float(stream.readline()) for _ in range(channels)])
        values = np.loadtxt(stream)
    if (
        iformat != 1 or (nx, ny) != shape or channels != frequencies_hz.size
        or pixel_sizes.shape != (2,) or not np.allclose(pixel_sizes, cell_cm, rtol=1e-10, atol=0)
        or not np.allclose(_C * 1e6 / wavelengths, frequencies_hz, rtol=1e-10, atol=0)
        or values.size != nx * ny * channels or not np.isfinite(values).all()
    ):
        raise RuntimeError(f"Unexpected RADMC-3D CO image in {image}")
    return values.reshape(channels, ny, nx).transpose(0, 2, 1) * 1e-3


def run_radmc_co(
    executable, catalog, populations_m3, temperature_k, velocity_m_s, *, cell_length_m,
    frequencies_hz, background_k, micro_sigma_m_s, workdir,
):
    """Render supplied CO populations with official RADMC-3D in mode 50.

    Populations have Cartesian axes (nx, ny, nz) and a final level axis,
    ordered from the catalog ground state, in m^-3. Velocities are in m/s
    as a vector field or signed toward the +z observer. Microturbulence is a
    one-dimensional standard deviation in m/s. The returned intensity has
    shape (n_freq, nx, ny) in W m^-2 Hz^-1 sr^-1, including the background.
    Work directories retain the input files and the external log.
    """
    populations = np.asarray(populations_m3, dtype=float)
    frequencies = np.asarray(frequencies_hz, dtype=float)
    if populations.ndim != 4 or populations.shape[-1] < 2:
        raise ValueError("expected a 3D grid with a final level axis")
    if not np.isfinite(populations).all() or np.any(populations < 0):
        raise ValueError("populations must be finite and nonnegative")
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.isfinite(frequencies).all() or np.any(frequencies <= 0):
        raise ValueError("expected a nonempty vector of positive frequencies")
    if not np.isfinite(background_k) or background_k < 0:
        raise ValueError("background temperature must be nonnegative and finite")

    executable, directory = _run_directory(executable, workdir)
    nx, ny, nz, levels = populations.shape
    cell_cm = 100 * cell_length_m
    _write_grid(directory, (nx, ny, nz), cell_cm, temperature_k, velocity_m_s, micro_sigma_m_s)
    _write_frequency_grid(directory, frequencies, background_k)
    shutil.copyfile(catalog, directory / "molecule_co.inp")
    (directory / "lines.inp").write_text(f"1\n1\nco leiden 0 {levels}\n")
    (directory / "radmc3d.inp").write_text("lines_mode = 50\nlines_autosubset = 0\nsetthreads = 1\n")
    level_ids = " ".join(map(str, range(1, levels + 1)))
    np.savetxt(
        directory / "levelpop_co.dat", populations.reshape(-1, levels, order="F") * 1e-6,
        header=f"1\n{nx * ny * nz}\n{levels}\n{level_ids}", comments="", fmt="%.17e",
    )

    half_x = 0.5 * nx * cell_cm / _RADMC_AU_CM
    half_y = 0.5 * ny * cell_cm / _RADMC_AU_CM
    command = [
        "image", "loadlambda", "incl", "0", "phi", "0", "posang", "0",
        "npixx", str(nx), "npixy", str(ny),
        "zoomau", f"{-half_x:.17g}", f"{half_x:.17g}", f"{-half_y:.17g}", f"{half_y:.17g}",
        "truepix", "nostar", "norefine", "nodust", "inclline",
    ]
    image = directory / "image.out"
    _run(executable, directory, command, image)
    return _read_image(image, (nx, ny), cell_cm, frequencies)


def _write_lvg_catalog(catalog, destination, levels):
    # Merely selecting a RADMC output subset still solves for all catalog
    # levels. Restrict the data file itself to match the statistical model.
    rows = [
        row for line in Path(catalog).read_text().splitlines()
        if (row := line.split("!", 1)[0].strip())
    ]
    if not 2 <= levels <= int(rows[2]):
        raise ValueError("cannot select this many levels from the CO catalog")
    position = 3 + int(rows[2])
    output = [
        "!MOLECULE", rows[0], "!MOLECULAR WEIGHT", rows[1],
        "!NUMBER OF ENERGY LEVELS", str(levels), "!LEVELS", *rows[3:3 + levels],
    ]

    def selected_transitions(start, count):
        selected = [
            row for row in rows[start:start + count]
            if max(map(int, row.split()[1:3])) <= levels
        ]
        return [f"{index} {row.split(maxsplit=1)[1]}" for index, row in enumerate(selected, 1)]

    line_count = int(rows[position])
    lines = selected_transitions(position + 1, line_count)
    output.extend(["!NUMBER OF RADIATIVE TRANSITIONS", str(len(lines)), "!LINES", *lines])
    position += 1 + line_count
    partners = int(rows[position])
    if partners != 2:
        raise ValueError("expected p-H2 and o-H2 collisions in the CO catalog")
    output.extend(["!NUMBER OF COLL PARTNERS", str(partners)])
    position += 1
    for expected_id in (2, 3):
        if int(rows[position].split()[0]) != expected_id:
            raise ValueError("unexpected order of p-H2 and o-H2 in the CO catalog")
        rate_count, temp_count = int(rows[position + 1]), int(rows[position + 2])
        temperatures = rows[position + 3]
        if len(temperatures.split()) != temp_count:
            raise ValueError("expected one line of collider temperatures")
        rates = selected_transitions(position + 4, rate_count)
        output.extend([
            "!COLL PARTNER", rows[position], "!NUMBER OF COLL TRANS", str(len(rates)),
            "!NUMBER OF COLL TEMPS", str(temp_count), "!COLL TEMPS", temperatures,
            "!COLL RATES", *rates,
        ])
        position += 4 + rate_count
    destination.write_text("\n".join(output) + "\n")


def run_radmc_co_lvg(
    executable, catalog, number_density_m3, temperature_k, para_h2_m3, ortho_h2_m3, *,
    escape_length_m, n_levels, background_k, micro_sigma_m_s, workdir,
):
    """Solve a static finite-escape-length CO excitation model in RADMC-3D.

    Inputs are SI fields on a Cartesian grid. The velocity is identically
    zero so the finite escape length controls the opacity in the LVG
    prescription. The returned absolute populations are in m^-3 with
    shape (nx, ny, nz, n_levels), in catalog level order.
    """
    density = np.asarray(number_density_m3, dtype=float)
    shape = density.shape
    _grid_values(density, shape, "CO number density")
    if not np.isfinite(background_k) or background_k < 0:
        raise ValueError("background temperature must be nonnegative and finite")
    executable, directory = _run_directory(executable, workdir)
    length = _grid_values(escape_length_m, shape, "escape length", strictly_positive=True)
    _write_grid(directory, shape, 100 * float(np.max(length)), temperature_k, 0.0, micro_sigma_m_s)
    # An image is unnecessary for calcpop, but RADMC initializes its frequency grid.
    _write_frequency_grid(directory, np.array([100e9, 250e9]), background_k=0)
    _write_lvg_catalog(catalog, directory / "molecule_co.inp", n_levels)
    (directory / "lines.inp").write_text("2\n1\nco leiden 0 0 2\np-h2\no-h2\n")
    (directory / "radmc3d.inp").write_text(
        "lines_mode = 3\nlines_autosubset = 0\nsetthreads = 1\nrto_style = 3\nrto_single = 0\n"
        f"lines_tbg = {background_k:.17g}\nlines_nonlte_convcrit = 1e-9\nlines_nonlte_maxiter = 400\n"
    )
    for filename, data in (
        ("numberdens_co.inp", density * 1e-6),
        ("numberdens_p-h2.inp", _grid_values(para_h2_m3, shape, "p-H2 density") * 1e-6),
        ("numberdens_o-h2.inp", _grid_values(ortho_h2_m3, shape, "o-H2 density") * 1e-6),
        ("escprob_lengthscale.inp", length * 100),
    ):
        np.savetxt(directory / filename, data.ravel(order="F"), header=f"1\n{density.size}", comments="", fmt="%.17e")

    output = directory / "levelpop_co.bdat"
    _run(executable, directory, ["calcpop", "nodust", "inclline"], output)
    with output.open("rb") as stream:
        header = np.fromfile(stream, dtype=np.int64, count=4)
        indices = np.fromfile(stream, dtype=np.int64, count=n_levels)
        table = np.fromfile(stream, dtype=np.float64)
    if (
        not np.array_equal(header, [1, 8, density.size, n_levels])
        or not np.array_equal(indices, np.arange(1, n_levels + 1))
        or table.size != density.size * n_levels or not np.isfinite(table).all() or np.any(table < 0)
    ):
        raise RuntimeError(f"Unexpected level populations in {output}")
    return table.reshape(density.size, n_levels).reshape((*shape, n_levels), order="F") * 1e6
