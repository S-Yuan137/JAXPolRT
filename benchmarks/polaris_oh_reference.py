"""Compare the two OH main lines with the official POLARIS solver."""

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

from cats import BOLTZMANN_CONSTANT, LIGHT_SPEED, PARSEC, PLANCK_CONSTANT
from jaxpolrt import (
    gaussian_doppler_offsets, lte_line_integrated_extinction, planck_nu, render_zeeman_triplet,
)
from oh_zeeman import ATOMIC_MASS_UNIT, BOHR_MAGNETON, load_oh_catalog


DISTANCE_M = 140.0 * PARSEC
OH_TRANSITIONS = (2, 3)
OH_REST_HZ = (1_665_402_000.0, 1_667_359_000.0)
# POLARIS constants used only to reproduce its catalog and profile conventions.
POLARIS_H = 6.62607004e-34
POLARIS_K = 1.38064852e-23
POLARIS_MU_B = 9.274009994e-24
POLARIS_AVOGADRO = 6.02214129e23
POLARIS_BOHR_RADIUS_M = 5.2917721067e-11
OH_COLLISION_RADIUS_M = 9.7e-11


def _channel_velocities(channels, velocity_max_m_s):
    # POLARIS samples normalized velocities in float32 before scaling.
    fractions = (2 * np.arange(channels, dtype=np.float32) / np.float32(channels - 1)).astype(np.float64)
    return (fractions - 1) * velocity_max_m_s


def _write_octree(path, number_density, temperature, magnetic_field, velocity, abundance, cell_length_m):
    fields = (0, 3, 4, 5, 6, 7, 8, 9, 17)
    n = number_density.shape[0]
    leaves = np.concatenate(
        (number_density[..., None], temperature[..., None], magnetic_field, velocity, abundance[..., None]),
        axis=-1,
    )
    header = struct.Struct("<" + "H" * (2 + len(fields)) + "d")
    branch = struct.Struct("<2H")
    leaf = struct.Struct("<2H9f")
    with path.open("wb") as stream:
        stream.write(header.pack(20, len(fields), *fields, n * cell_length_m))

        def write_node(x, y, z, size, level):
            if size == 1:
                stream.write(leaf.pack(1, level, *leaves[x, y, z]))
                return
            stream.write(branch.pack(0, level))
            half = size // 2
            for child in range(8):
                write_node(
                    x + half * (child & 1), y + half * ((child >> 1) & 1),
                    z + half * ((child >> 2) & 1), half, level + 1,
                )

        write_node(0, 0, 0, n, 0)


def run_polaris_oh(executable, gas, zeeman, workdir, **options):
    """Render OH 1665 and 1667 MHz in that order. See run_polaris_lines for units."""
    return run_polaris_lines(
        executable, gas, zeeman, workdir, species="OH", transitions=OH_TRANSITIONS,
        rest_frequencies_hz=OH_REST_HZ, **options,
    )


def run_polaris_lines(
    executable, gas, zeeman, workdir, *, species, transitions, rest_frequencies_hz,
    number_density, temperature, magnetic_field, velocity,
    cell_length_m, microturbulence_m_s, velocity_max_m_s, channels, abundance=1.0, background_k=2.725,
    background_fraction_quv=(0.0, 0.0, 0.0),
):
    """Return frequency, IQUV specific intensity and scalar optical depth.

    The cube is a uniform power-of-two grid viewed along +z and the arrays
    have XYZ axes. Use H2 number density [m^-3] and the species/H2 ratio
    for a physical number density of colliders. Temperature is in kelvins,
    field is in tesla and velocity in m/s. The microturbulent velocity is a
    one-dimensional standard deviation and includes no thermal contribution.
    POLARIS interpolates line-of-sight velocities through the cell centers
    and requires at least five centers for a nonzero projected velocity.
    Pass a Zeeman catalog path for polarized transfer or None for its scalar
    mode.

    The nline catalog lines are returned in the requested order.
    Frequencies [Hz] have shape (nline, nchan). The outgoing Stokes values,
    including the transmitted blackbody background, and optical depth have
    shapes (nline, nchan, nx, ny, 4) and (nline, nchan, nx, ny). Stokes values use
    W m^-2 Hz^-1 sr^-1, +Q along +x, and POLARIS's V sign.
    The optional background fractions use the same detector basis.
    """
    path = shutil.which(str(executable))
    if path is None:
        raise FileNotFoundError(f"POLARIS executable not found at {executable}")
    executable, gas = (Path(value).resolve(strict=True) for value in (path, gas))
    zeeman_argument = "" if zeeman is None else f' "{Path(zeeman).resolve(strict=True)}"'
    density, temperature, magnetic_field, velocity, abundance = (
        np.asarray(value) for value in (number_density, temperature, magnetic_field, velocity, abundance)
    )
    if density.ndim != 3 or len(set(density.shape)) != 1:
        raise ValueError("POLARIS requires a cubic number-density array")
    n = density.shape[0]
    if n < 2 or n & (n - 1):
        raise ValueError("the POLARIS octree side must be a power of two and at least two cells")
    if channels < 6:
        raise ValueError("POLARIS requires at least six Zeeman velocity channels")
    temperature, abundance = (np.broadcast_to(value, density.shape) for value in (temperature, abundance))
    magnetic_field, velocity = (np.broadcast_to(vector, density.shape + (3,)) for vector in (magnetic_field, velocity))
    if n < 5 and np.any(velocity[..., 2]):
        raise ValueError("POLARIS needs at least five LOS cells to interpolate a nonzero velocity")
    fraction = np.asarray(background_fraction_quv, dtype=float)
    if fraction.shape != (3,) or not np.isfinite(fraction).all() or np.linalg.norm(fraction) > 1:
        raise ValueError("background_fraction_quv must be a physical fractional polarization vector")
    background_polarization = " ".join(str(value) for value in fraction)
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="polaris-lines-", dir=workdir))
    grid = directory / "grid.dat"
    _write_octree(grid, density, temperature, magnetic_field, velocity, abundance, cell_length_m)

    command = directory / "setup.cmd"
    output = directory / "results"
    detectors = "\n".join(
        f'<detector_line nr_pixel = "{n}" vel_channels = "{channels}"> '
        f'1 {transition} 1 {velocity_max_m_s} 0 0 {DISTANCE_M}'
        for transition in transitions
    )
    command.write_text(f'''<task> 1
<cmd> CMD_LINE_EMISSION
<path_grid> "{grid}"
<path_out> "{output}/"
<max_subpixel_lvl> 0
<vel_maps> 1
<nr_threads> 1
<conv_dens> 1
<conv_len> 1
<conv_mag> 1
<conv_vel> 1
<turbulent_velocity> {np.sqrt(2) * microturbulence_m_s}
<axis1> 1 0 0
<axis2> 0 1 0
<source_background nr_photons = "1"> 1 {background_k} {background_polarization} 0 0
<gas_species> "{gas}" 1 -1{zeeman_argument}
{detectors}
</task>
''', encoding="utf-8")
    log = directory / "polaris.log"
    with log.open("w") as stream:
        result = subprocess.run([executable, str(command)], cwd=directory, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"POLARIS exited with code {result.returncode}. See {log}")

    cube = np.empty((len(transitions), channels, n, n, 5))
    for line, (transition, rest_hz) in enumerate(zip(transitions, rest_frequencies_hz, strict=True)):
        for channel in range(channels):
            filename = f"vel_channel_maps_species_0001_line_{line + 1:04d}_vel_{channel + 1:04d}.fits.gz"
            image = output / "data" / filename
            if not image.is_file():
                raise RuntimeError(f"POLARIS did not write {image.name}. See {log}")
            with fits.open(image) as hdus:
                header, values = hdus[0].header, hdus[0].data
                if (
                    values.shape != (5, n, n) or not np.isfinite(values).all()
                    or header["GAS_SPECIES"] != species or header["TRANS"] != transition
                    or header["FREQ"] != rest_hz or header["VCH"] != channel
                    or bool(header["ZEEMAN"]) != (zeeman is not None)
                ):
                    raise RuntimeError(f"Unexpected {species} data in {image}")
                cube[line, channel] = values.transpose(2, 1, 0)

    # Positive velocity is projected along light propagation toward the observer.
    channel_velocity = _channel_velocities(channels, velocity_max_m_s)
    frequency = np.asarray(rest_frequencies_hz)[:, None] * (1 + channel_velocity / LIGHT_SPEED)
    solid_angle = (cell_length_m / DISTANCE_M) ** 2
    return frequency, cube[..., :4] * (1e-26 / solid_angle), cube[..., 4]


def _voigt_modes(
    frequencies, line, energies, weights, density, abundance, temperature, field,
    velocity, layer_length, mass, microturbulence, background,
):
    """Integrate longitudinal circular eigenmodes with a direct SciPy Voigt profile."""
    rest = line.frequency_hz
    boltzmann = np.exp(-energies[:, None] / temperature)
    populations = weights[:, None] * boltzmann / (weights @ boltzmann)
    relative_lower = populations[line.lower] * weights[line.upper] / weights[line.lower]
    net_population = relative_lower - populations[line.upper]
    width = np.sqrt(POLARIS_K * temperature / mass + microturbulence**2)
    doppler_width = (rest / LIGHT_SPEED) * np.sqrt(2) * width
    radius_sum = POLARIS_BOHR_RADIUS_M + OH_COLLISION_RADIUS_M
    damping_rate = line.einstein_a_s + 2 * density * np.pi * radius_sum**2 * np.sqrt(2) * width
    damping = damping_rate / (4 * np.pi * doppler_width)
    integrated_extinction = (
        2 * line.einstein_a_s / (8 * np.pi) * (LIGHT_SPEED / rest)**2
        * density * abundance * net_population
    )
    splitting = field * line.lande * POLARIS_MU_B / POLARIS_H
    offset = frequencies[:, None, None] - rest * (1 + velocity / LIGHT_SPEED)
    x = (offset + splitting * np.array([1, -1])[None, :, None]) / doppler_width
    optical_depth = (
        integrated_extinction * layer_length / (np.sqrt(np.pi) * doppler_width)
        * wofz(x + 1j * damping).real
    )
    source = (2 * POLARIS_H * rest**3 / LIGHT_SPEED**2) / np.expm1(
        (energies[line.upper] - energies[line.lower]) / temperature
    )
    circular = np.broadcast_to(background[:, None], optical_depth.shape[:2])
    for layer in range(temperature.size):
        tau = optical_depth[..., layer]
        circular = circular * np.exp(-tau) - source[layer] * np.expm1(-tau)
    return np.column_stack((circular.mean(axis=1), (circular[:, 0] - circular[:, 1]) / 2)), (
        optical_depth.sum(axis=-1).mean(axis=1)
    )


def benchmark(executable, gas, zeeman, workdir):
    """Measure the raw and convention-matched differences on both field polarities."""
    lines, energies, weights, mass = load_oh_catalog(gas, zeeman)
    cells = 8
    layer_length = 1e16
    subdivisions = cells // 2
    # The two slabs retain the same physical length when split. At least
    # five velocity nodes are required to initialize POLARIS's LOS spline.
    density = np.array([8.0e9, 3.5e9])
    abundance = np.array([3.0e-7, 4.0e-7], dtype=np.float32).astype(np.float64)
    temperature = np.array([15.0, 6.0])
    field = np.array([24e-9, -12e-9], dtype=np.float32).astype(np.float64)
    velocity, microturbulence, background_k = 400.0, 70.0, 2.725
    reference_mass = (mass / ATOMIC_MASS_UNIT) * 1e-3 / POLARIS_AVOGADRO
    h_over_k = PLANCK_CONSTANT / BOLTZMANN_CONSTANT
    energies_external = energies * (POLARIS_H / POLARIS_K) / h_over_k
    reports, observations = [], []
    grid_parameters = {
        "number_density": np.broadcast_to(np.repeat(density, subdivisions), (cells, cells, cells)),
        "temperature": np.repeat(temperature, subdivisions),
        "velocity": (0.0, 0.0, velocity),
        "abundance": np.repeat(abundance, subdivisions),
        "cell_length_m": layer_length / subdivisions,
        "microturbulence_m_s": microturbulence,
        "velocity_max_m_s": 1600.0,
        "channels": 65,
        "background_k": background_k,
    }
    channel_velocity = _channel_velocities(grid_parameters["channels"], grid_parameters["velocity_max_m_s"])

    for sign in (1, -1):
        signed_field = sign * field
        field_xyz = np.stack((np.zeros_like(field), np.zeros_like(field), signed_field), axis=-1)
        frequencies, stokes, depths = run_polaris_oh(
            executable, gas, zeeman, workdir, magnetic_field=np.repeat(field_xyz, subdivisions, axis=0),
            **grid_parameters,
        )
        observations.append(stokes)
        line_reports = []

        for index, (line, freq) in enumerate(zip(lines, frequencies, strict=True)):
            rest = line.frequency_hz
            strength = lte_line_integrated_extinction(
                density * abundance, temperature, energies, weights, line.upper, line.lower,
                rest, line.einstein_a_s,
            )
            center_offset, sigma = gaussian_doppler_offsets(rest, velocity, temperature, mass, microturbulence)
            channel_offset = rest * (channel_velocity / LIGHT_SPEED)
            detuning = channel_offset[:, None] - center_offset
            boundary = np.zeros((freq.size, 4))
            boundary[:, 0] = planck_nu(freq, background_k)
            raw = np.array(render_zeeman_triplet(
                freq[:, None], None, sigma, strength, field_xyz, line.lande * BOHR_MAGNETON / PLANCK_CONSTANT,
                temperature, layer_length, stokes_in=boundary, detuning_hz=detuning,
            ))
            raw[:, 0] -= boundary[:, 0]

            # POLARIS evaluates the source with catalog level differences
            # and a rest-frequency numerator. Its Zeeman angular weights
            # give twice the scalar Einstein-A extinction normalization.
            catalog_gap_k = energies_external[line.upper] - energies_external[line.lower]
            reference_strength = lte_line_integrated_extinction(
                density * abundance, temperature, energies_external, weights, line.upper, line.lower,
                rest, line.einstein_a_s,
            )
            gap_ratio = np.expm1(-catalog_gap_k / temperature) / np.expm1(-h_over_k * rest / temperature)
            matched_strength = 2 * reference_strength * gap_ratio
            _, matched_sigma = gaussian_doppler_offsets(
                rest, velocity, temperature * POLARIS_K / BOLTZMANN_CONSTANT, reference_mass, microturbulence,
            )
            matched_boundary = (2 * POLARIS_H * rest**3 / LIGHT_SPEED**2) / np.expm1(
                POLARIS_H * rest / (POLARIS_K * background_k)
            ) * rest / freq
            source_scale = (POLARIS_H / PLANCK_CONSTANT) * (rest / freq)**3
            boundary[:, 0] = matched_boundary / source_scale
            source_temperature = temperature * h_over_k * freq[:, None] / catalog_gap_k
            matched = np.asarray(render_zeeman_triplet(
                freq[:, None], None, matched_sigma, matched_strength, field_xyz,
                line.lande * POLARIS_MU_B / POLARIS_H, source_temperature, layer_length, stokes_in=boundary,
                detuning_hz=detuning,
            )) * source_scale[:, None]
            matched[:, 0] -= matched_boundary

            modes, model_tau = _voigt_modes(
                freq, line, energies_external, weights, density, abundance, temperature, signed_field, velocity,
                layer_length, reference_mass, microturbulence, matched_boundary,
            )
            modes[:, 0] -= matched_boundary
            observed = stokes[index, :, 0, 0, :].copy()
            observed[:, 0] -= matched_boundary
            observed_iv = observed[:, [0, 3]]
            norm = np.max(np.abs(observed_iv), axis=0)
            observed_tau = depths[index, :, 0, 0]
            tau_peak_velocity = channel_velocity[np.argmax(observed_tau)]
            line_reports.append({
                "rest_frequency_hz": rest,
                "raw_same_column_iv_peak_normalized_error": (
                    np.max(np.abs(raw[:, [0, 3]] - observed_iv), axis=0) / norm
                ).tolist(),
                "matched_iv_peak_normalized_error": (
                    np.max(np.abs(matched[:, [0, 3]] - observed_iv), axis=0) / norm
                ).tolist(),
                "independent_voigt_iv_peak_normalized_error": (
                    np.max(np.abs(modes - observed_iv), axis=0) / norm
                ).tolist(),
                "polaris_peak_scalar_optical_depth": float(observed_tau.max()),
                "voigt_optical_depth_max_abs_error": float(np.max(np.abs(model_tau - observed_tau))),
                "polaris_tau_peak_velocity_m_s": float(tau_peak_velocity),
                "polaris_linear_peak_over_peak_i": float(np.max(np.abs(observed[:, 1:3])) / norm[0]),
            })
        reports.append(line_reports)

    cases = [line for report in reports for line in report]
    positive, negative = observations
    even_i_error = float(np.max(np.abs(positive[..., 0] - negative[..., 0])) / np.max(np.abs(positive[..., 0])))
    odd_v_error = float(np.max(np.abs(positive[..., 3] + negative[..., 3])) / np.max(np.abs(positive[..., 3])))
    # Isolate the angular normalization by toggling the official Zeeman
    # catalog at zero field on the same cells, temperatures and abundances.
    _, _, zero_zeeman_depth = run_polaris_oh(
        executable, gas, zeeman, workdir, magnetic_field=(0.0, 0.0, 0.0), **grid_parameters,
    )
    _, _, scalar_depth = run_polaris_oh(
        executable, gas, None, workdir, magnetic_field=(0.0, 0.0, 0.0), **grid_parameters,
    )
    zero_field_depth_ratio = zero_zeeman_depth.max(axis=(1, 2, 3)) / scalar_depth.max(axis=(1, 2, 3))
    return {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "polaris_reference_commit": "03280f5a555952bd5c6c3dcd7c881454ed637c24",
        "cells_xyz": [cells] * 3,
        "layer_length_m": layer_length,
        "layer_h2_number_density_m3": density.tolist(),
        "layer_oh_abundance": abundance.tolist(),
        "layer_temperature_k": temperature.tolist(),
        "layer_los_field_microgauss_before_reversal": (field * 1e10).tolist(),
        "velocity_toward_observer_m_s": velocity,
        "microturbulent_sigma_m_s": microturbulence,
        "background_k": background_k,
        "results_both_field_polarities": reports,
        "field_reversal_even_i_peak_normalized_error": even_i_error,
        "field_reversal_odd_v_peak_normalized_error": odd_v_error,
        "zero_field_zeeman_to_scalar_polaris_peak_tau_ratio": zero_field_depth_ratio.tolist(),
        "checks": {
            "raw_polaris_normalization_difference_is_resolved": all(
                max(line["raw_same_column_iv_peak_normalized_error"]) > 0.1 for line in cases
            ) and bool(np.allclose(zero_field_depth_ratio, 2.0, rtol=0.0, atol=1e-7)),
            "matched_jax_iquv_and_voigt_agree_with_polaris": all(
                max(line["matched_iv_peak_normalized_error"]) < 5e-6
                and max(line["independent_voigt_iv_peak_normalized_error"]) < 5e-6
                and line["voigt_optical_depth_max_abs_error"] < 1e-7
                and line["polaris_linear_peak_over_peak_i"] < 1e-12 for line in cases
            ),
            "both_lines_are_opaque_and_velocity_offset_preserved": all(
                line["polaris_peak_scalar_optical_depth"] > 1.0
                and abs(line["polaris_tau_peak_velocity_m_s"] - velocity) < 1e-4 for line in cases
            ),
            "field_reversal_preserves_i_and_reverses_v": max(even_i_error, odd_v_error) < 1e-12,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polaris", required=True)
    parser.add_argument("--gas", required=True, type=Path)
    parser.add_argument("--zeeman", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.polaris, args.gas, args.zeeman, args.workdir)
    result = json.dumps(report, indent=2) + "\n"
    (args.workdir / "polaris_oh_report.json").write_text(result, encoding="utf-8")
    print(result, end="")
    if not all(report["checks"].values()):
        raise SystemExit("POLARIS OH acceptance checks failed")


if __name__ == "__main__":
    main()
