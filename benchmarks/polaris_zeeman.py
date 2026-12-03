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
from scipy.constants import h, k
from scipy.special import wofz

from jaxpolrt import lte_line_integrated_extinction, planck_nu, render_zeeman_triplet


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
CATALOG_AREA_RTOL = 1e-8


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
    zeeman_argument = "" if zeeman is None else f' "{zeeman}"'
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
<gas_species> "{gas}" 1 1{zeeman_argument}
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
        raise RuntimeError(f"POLARIS did not produce the H I spectrum. See {log}")

    with fits.open(spectrum) as hdus:
        header = hdus[0].header
        data = np.asarray(hdus[0].data, dtype=float)
    if (
        data.shape != (5, 1, CHANNELS) or not np.isfinite(data).all()
        or bool(header["ZEEMAN"]) != (zeeman is not None) or header["FREQ"] != REST_FREQUENCY
    ):
        raise RuntimeError(f"Unexpected spectrum in {spectrum}")

    pixels = np.arange(CHANNELS) + 1
    velocity = header["CRVAL1"] + (pixels - header["CRPIX1"]) * header["CDELT1"]
    solid_angle = (CUBE_SIZE / header["DISTANCE"]) ** 2
    stokes = data[:4, 0, :].T * (1e-26 / solid_angle)  # Whole-cube Jy → SI intensity.
    return velocity, stokes, data[4, 0, :]


def _compare(velocity, observed, observed_tau, field):
    frequency = REST_FREQUENCY * (1 - velocity / C)
    detuning = -REST_FREQUENCY * (velocity / C)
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
        frequency[:, None], None, sigma, opacity, [0.0, 0.0, field],
        -ZEEMAN, TEMPERATURE, CUBE_SIZE, detuning_hz=detuning[:, None],
    ))
    # POLARIS's Einstein source uses the line center and catalog energy.
    matched = actual * (source / np.asarray(planck_nu(frequency, TEMPERATURE)))[:, None]
    observed_iv = observed[:, [0, 3]]
    actual_iv = actual[:, [0, 3]]
    scale = np.max(np.abs(observed_iv), axis=0)

    def error(candidate):
        return np.max(np.abs(candidate - observed_iv), axis=0) / scale

    raw_error = error(actual_iv)
    analytic_error = error(reference)
    matched_error = error(matched[:, [0, 3]])
    depth_error = np.max(np.abs(optical_depth.mean(axis=-1) - observed_tau))
    linear_error = np.max(np.abs(observed[:, 1:3])) / scale[0]
    np.testing.assert_array_less(raw_error, 1e-4)
    np.testing.assert_array_less(analytic_error, 1e-6)
    np.testing.assert_array_less(matched_error, 1e-6)
    np.testing.assert_array_less(depth_error, 1e-8)
    np.testing.assert_array_less(linear_error, 1e-12)
    report = {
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
    return report, actual_iv


def _catalog_audit(executable, gas, zeeman, directory, split):
    """Compare the two archived catalog weights with the hyperfine multiplicities."""
    scalar = _run_polaris(executable, gas, None, directory / "scalar", FIELD)
    zero_field = _run_polaris(executable, gas, zeeman, directory / "zero_field", 0.0)
    velocity, observed, _ = split
    np.testing.assert_array_equal(velocity, scalar[0])
    np.testing.assert_array_equal(velocity, zero_field[0])
    detuning = -REST_FREQUENCY * (velocity / C)
    channels = np.argsort(detuning)
    column = NUMBER_DENSITY * CUBE_SIZE
    prefactor = EINSTEIN_A * (C / REST_FREQUENCY)**2 * column / (8 * np.pi)

    def lte_area(lower_weight, gap_k):
        boltzmann = np.exp(-gap_k / TEMPERATURE)
        partition = lower_weight + 3 * boltzmann
        return float(prefactor * 3 * -np.expm1(-gap_k / TEMPERATURE) / partition)

    catalog_gap_k = UPPER_ENERGY / KB
    physical_gap_k = h * REST_FREQUENCY / k
    catalog_scalar_area = lte_area(3, catalog_gap_k)
    physical_area = lte_area(1, physical_gap_k)
    # Under the pinned split LTE path the lower state's lone sublevel
    # retains its catalog g=3. Its B_lu is 1/3 of the major-level value,
    # and each upper sublevel retains the full major B_ul. Summing the
    # three branches therefore recovers the same population factor as the
    # catalog scalar case, with the split camera angular factor of two.
    predictions = {"pinned_scalar": catalog_scalar_area, "pinned_split_finite_field": 2 * catalog_scalar_area,
                   "pinned_split_zero_field": 2 * catalog_scalar_area}
    measured = {
        name: float(np.trapezoid(case[2][channels], detuning[channels]))
        for name, case in zip(predictions, (scalar, split, zero_field), strict=True)
    }
    errors = {name: abs(measured[name] / expected - 1) for name, expected in predictions.items()}
    gaussian_width = REST_FREQUENCY / C * np.sqrt(KB * TEMPERATURE / MASS)
    physical_extinction = lte_line_integrated_extinction(
        NUMBER_DENSITY, TEMPERATURE, [0.0, physical_gap_k], [1.0, 3.0], 1, 0, REST_FREQUENCY, EINSTEIN_A,
    )
    physical_stokes = np.asarray(render_zeeman_triplet(
        (REST_FREQUENCY + detuning)[:, None], None, gaussian_width, physical_extinction, [0, 0, FIELD],
        -ZEEMAN, TEMPERATURE, CUBE_SIZE, detuning_hz=detuning[:, None],
    ))[:, [0, 3]]
    observed_iv = observed[:, [0, 3]]
    normalized_iv_error = np.max(np.abs(physical_stokes - observed_iv), axis=0) / np.max(np.abs(observed_iv), axis=0)
    jax_area_error = abs(float(physical_extinction) * CUBE_SIZE / physical_area - 1)
    report = {
        "polaris_revision": "03280f5a555952bd5c6c3dcd7c881454ed637c24",
        "jax_version": jax.__version__,
        "temperature_k": TEMPERATURE,
        "column_m2": column,
        "physical_hyperfine_f_lower_upper": [0, 1],
        "physical_g_lower_upper": [1, 3],
        "pinned_g_lower_upper": [3, 3],
        "pinned_resolved_sublevels_lower_upper": [1, 3],
        "pinned_catalog_gap_k": catalog_gap_k,
        "physical_rest_frequency_gap_k": physical_gap_k,
        "predicted_physical_integrated_opacity_hz": physical_area,
        "pinned_scalar_to_physical_area_holding_gap_fixed": catalog_scalar_area / lte_area(1, catalog_gap_k),
        "predicted_pinned_integrated_opacity_hz": predictions,
        "measured_pinned_integrated_opacity_hz": measured,
        "measured_pinned_vs_physical_opacity_ratio": {name: area / physical_area for name, area in measured.items()},
        "measured_pinned_vs_source_prediction_relative_error": errors,
        "pinned_split_finite_field_to_scalar_ratio": measured["pinned_split_finite_field"] / measured["pinned_scalar"],
        "pinned_split_zero_field_to_scalar_ratio": measured["pinned_split_zero_field"] / measured["pinned_scalar"],
        "physical_jax_integrated_opacity_relative_error": jax_area_error,
        "same_column_physical_jax_vs_raw_polaris_peak_error_iv": normalized_iv_error.tolist(),
        "pinned_area_relative_tolerance": CATALOG_AREA_RTOL,
        "checks": {"pinned_depth_areas_match_source": max(errors.values()) < CATALOG_AREA_RTOL,
                   "physical_jax_opacity_matches_einstein_area": jax_area_error < CATALOG_AREA_RTOL},
    }
    return report


def _plot_comparison(path, velocity, observed, model):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    velocity_km_s = velocity / 1e3
    residual_ppm = (model - observed) / np.max(np.abs(observed), axis=0) * 1e6
    residual_limit = 1.18 * np.max(np.abs(residual_ppm))
    fig, axes = plt.subplots(
        2, 2, figsize=(9.6, 5.8), sharex="col", gridspec_kw={"height_ratios": (3, 1.2)}
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.74, bottom=0.18, wspace=0.25, hspace=0.14)
    fig.text(
        0.11, 0.952, "H I 21 cm Zeeman transfer", fontsize=18, fontweight="bold", color="#182a39"
    )
    fig.text(
        0.11, 0.902, r"Uniform LTE cube, $B_z=+3$ mG along the line of sight, 65 velocity channels",
        fontsize=10, color="#425365",
    )

    for column, component in enumerate(("I", "V")):
        spectrum, residual = axes[:, column]
        spectrum.set_title(f"Stokes {component}", loc="left", color="#182a39", fontsize=11)
        spectrum.plot(
            velocity_km_s, model[:, column] / 1e-20, color="#17608b", lw=2,
            label="JAXPolRT Gaussian LTE",
        )
        spectrum.plot(
            velocity_km_s, observed[:, column] / 1e-20, linestyle="none", marker="o",
            markerfacecolor="none", markeredgecolor="#ad4e2a", markeredgewidth=0.85,
            markersize=3.8, label="POLARIS Voigt LTE",
        )
        if component == "V":
            spectrum.axhline(0, color="#aebbc5", lw=0.8, zorder=0)
        residual.axhline(0, color="#aebbc5", lw=0.8, zorder=0)
        residual.plot(velocity_km_s, residual_ppm[:, column], color="#17608b", lw=1.4)
        residual.set_ylim(-residual_limit, residual_limit)
        residual.text(
            0.98, 0.07, f"Peak |residual| {np.max(np.abs(residual_ppm[:, column])):.2f} ppm",
            transform=residual.transAxes, ha="right", va="bottom", fontsize=8, color="#425365",
        )
        residual.set_xlabel(r"Radio velocity (km s$^{-1}$)", labelpad=5)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#aebbc5")
        axis.tick_params(colors="#364758", labelsize=9)
        axis.grid(axis="y", color="#e5ebef", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.set_xlim(velocity_km_s[0], velocity_km_s[-1])
    axes[0, 0].set_ylabel("Specific intensity\n" r"($10^{-20}$ W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$)")
    axes[1, 0].set_ylabel("Residual (ppm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.105, 0.875), ncol=2, frameon=False)
    fig.text(
        0.11, 0.065, "Raw residuals are JAXPolRT minus POLARIS, in ppm of each POLARIS Stokes peak.",
        fontsize=9, color="#425365",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polaris", default="polaris", help="POLARIS executable")
    parser.add_argument("--gas", type=Path, required=True, help="Official input/gas/h1.dat")
    parser.add_argument("--zeeman", type=Path, required=True, help="Official input/gas/h1_zeeman.dat")
    parser.add_argument("--workdir", type=Path, required=True, help="Parent directory for run files")
    parser.add_argument("--plot", type=Path, help="Save an optional figure of the positive-field comparison")
    parser.add_argument("--catalog-audit", action="store_true", help="Also verify physical and pinned H I opacity areas")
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
    positive_report, positive_model = _compare(*positive, FIELD)
    negative_report, _ = _compare(*negative, -FIELD)
    report = {
        "jax": jax.__version__,
        "channels": CHANNELS,
        "positive_b_z": positive_report,
        "negative_b_z": negative_report,
        "run_directory": str(directory),
    }
    if args.plot is not None:
        _plot_comparison(args.plot, positive[0], positive[1][:, [0, 3]], positive_model)
        report["plot"] = str(args.plot.resolve())
    if args.catalog_audit:
        catalog = _catalog_audit(str(Path(executable).resolve()), gas, zeeman, directory, positive)
        catalog_path = args.workdir / "polaris_hi_catalog_report.json"
        catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
        report["catalog_audit"] = catalog
        if not all(catalog["checks"].values()):
            raise SystemExit(f"The H I catalog audit failed. See {catalog_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
