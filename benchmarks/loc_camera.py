"""Independent transfer of a central axial LOC ray at fixed populations.

The table lookup and integer shifts here reproduce the pinned LOC camera
discretization. They are only used for a controlled benchmark comparison.
"""

import re

import numpy as np
from scipy.constants import c, k


def _camera_settings(work):
    stdout = (work / "loc.stdout").read_text(encoding="utf-8", errors="replace")
    options = re.findall(r"(?m)^\s+-D NX=.*$", stdout)
    if len(options) != 1:
        raise ValueError(f"expected one LOC kernel configuration in {work}")
    defines = dict(re.findall(r"-D (\w+)=([-+.eE\d]+)f?(?=\s|$)", options[0]))
    for name in ("WITH_HALF", "WITH_OCTREE", "WITH_CRT", "WITH_HFS", "WITH_OVERLAP", "DOUBLE_POS"):
        if int(defines[name]) != 0:
            raise ValueError(f"LOC camera comparison needs {name}=0")
    if int(defines["MAP_INTERPOLATION"]) > 0 or int(defines["MINMAPLEVEL"]) >= 0:
        raise ValueError("LOC camera comparison needs un-interpolated Cartesian ray segments")
    config = dict(
        line.strip().split(maxsplit=1) for line in (work / "cloud.ini").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    if config["mapview"].split() != ["0", "0", "3", "3"]:
        raise ValueError("LOC camera comparison needs the centred +z mapview")
    channels = int(defines["CHANNELS"])
    host_spacing = float(config["bandwidth"]) / channels
    return defines, channels, host_spacing


def _round_away_from_zero(value):
    """OpenCL round, including halfway cases."""
    return np.copysign(np.floor(np.abs(value.astype(float)) + 0.5), value).astype(np.intp)


def round_loc_velocity(velocity_z_m_s, work):
    """Put column velocities at the channels selected by the LOC camera."""
    defines, _, host_spacing = _camera_settings(work)
    velocity = (np.asarray(velocity_z_m_s, dtype=float) * 1e-3).astype(np.float32)
    return (1e3 * host_spacing) * _round_away_from_zero(velocity / np.float32(defines["WIDTH"]))


def _segment_lengths(depth):
    """Cartesian LOC axial step lengths in grid units, ordered rear to front."""
    epsilon = np.float32(2e-4)
    outside = np.float32(1000 + 0.5 * depth)
    position = outside - (outside - np.float32(depth) + np.float32(1e-4))
    lengths = np.empty(depth)
    for index in range(depth - 1, -1, -1):
        length = np.fmod(position, np.float32(1)) + epsilon + epsilon
        lengths[index] = length
        position -= length
    return lengths


def loc_camera_column(work, catalog, population_cm3, background_k, *, match_ray_steps=True):
    """Render a +z CO ray using LOC profile rows and absolute saved populations.

    The supplied population array has shape ``(z, level)`` in cm⁻³. The
    output is background-subtracted SI intensity, ordered by transition and
    increasing frequency offset. LOC traverses from the near face toward
    the far face with an epsilon cell crossing. The reference uses that
    axial path and integrates the resulting cell emissivities in float64.
    Set ``match_ray_steps=False`` to integrate the same profiles across
    nominal unit cells and isolate the ray-entry and crossing offsets.
    """
    defines, channels, host_spacing = _camera_settings(work)
    with (work / "cloud.bin").open("rb") as stream:
        nx, ny, depth = np.fromfile(stream, np.int32, 3)
        column = np.fromfile(stream, np.float32).reshape(depth, ny, nx, 7)[:, ny // 2, nx // 2]
    if (nx, ny, depth) != tuple(int(defines[key]) for key in ("NX", "NY", "NZ")):
        raise ValueError("LOC camera log and cloud have different grid shapes")
    population = np.asarray(population_cm3, dtype=float)
    if population.shape != (depth, catalog.weights.size) or not np.all(np.isfinite(population) & (population >= 0)):
        raise ValueError("LOC central column populations must be nonnegative and have axes (z, level)")
    if not np.isfinite(background_k) or background_k < 0:
        raise ValueError("LOC camera background must be finite and nonnegative")

    table = np.fromfile(work / "gauss_py.dat", np.float32).reshape(int(defines["GNO"]), channels)
    # The host creates and normalizes the table before the kernel quantizes
    # the width to one row and translates its finite support. The output
    # header uses host_spacing, whereas round(doppler/WIDTH) uses a build define.
    width_ratio = np.float32(defines["SIGMAX"])
    if width_ratio <= 1:
        raise ValueError("LOC kernel width lookup is undefined when its SIGMAX build constant rounds to 1")
    log_width = np.log(column[:, 2] / np.float32(defines["SIGMA0"])) / np.log(width_ratio)
    row = np.clip(_round_away_from_zero(log_width), 0, table.shape[0] - 1)
    shift = _round_away_from_zero(-column[:, 5] / np.float32(defines["WIDTH"]))
    source_channel = np.arange(channels)[None, :] - shift[:, None]
    values = table[row[:, None], np.clip(source_channel, 0, channels - 1)]
    valid = (source_channel >= 0) & (source_channel < channels) & (values > 2e-5)
    profile = np.where(valid, values, 0)

    # LOC stores catalog frequencies and Einstein A coefficients in FP32.
    frequency = np.asarray(catalog.frequency_hz, dtype=np.float32).astype(float)
    coefficient = np.asarray(catalog.einstein_a_s, dtype=np.float32).astype(float)
    photon_occupation = 1 / np.expm1((4.799243348e-11 / background_k) * frequency) if background_k > 0 else 0 * frequency
    ratio = catalog.weights[catalog.upper] / catalog.weights[catalog.lower]
    upper = population[:, catalog.upper].T
    difference = population[:, catalog.lower].T * ratio[:, None] - upper
    if np.any(difference < 0):
        raise ValueError("LOC central column comparison requires passive transitions")
    lengths = _segment_lengths(int(depth)) if match_ray_steps else np.ones(depth)
    path_cm = float(defines["GL"]) * lengths
    # Integrated Einstein-A transfer in occupation units, using cm and km/s
    # exactly where LOC reads those units. The profile is per channel.
    coupling = coefficient * (100 * c / frequency)**3 / (8 * np.pi * 1e5 * host_spacing)
    scale = coupling[:, None, None] * path_cm[None, :, None] * profile
    tau = scale * difference[..., None]
    foreground = np.cumsum(tau[:, ::-1], axis=1)[:, ::-1] - tau
    net = scale * upper[..., None] - photon_occupation[:, None, None] * tau
    normalizer = np.where(tau != 0, tau, 1)
    mean_transmission = np.where(tau != 0, -np.expm1(-tau) / normalizer, 1)
    contrast = np.sum(net * np.exp(-foreground) * mean_transmission, axis=1)
    # Convert the LOC occupation through its Rayleigh–Jeans temperature,
    # then use the physical constants applied to the saved spectrum.
    rj_scale = (6.62606957e-27 / 1.3806488e-16) * frequency * 2 * k * (catalog.frequency_hz / c)**2
    return (contrast * rj_scale[:, None])[:, ::-1]
