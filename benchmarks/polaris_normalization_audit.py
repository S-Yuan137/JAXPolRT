"""Audit raw same-column POLARIS OH opacities against scalar Einstein-A."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from cats import BOLTZMANN_CONSTANT, LIGHT_SPEED, PLANCK_CONSTANT
from jaxpolrt import lte_line_integrated_extinction, zeeman_triplet_coefficients
from oh_zeeman import BOHR_MAGNETON, load_oh_catalog
from polaris_oh_reference import (
    POLARIS_H, POLARIS_K, _channel_velocities, run_polaris_oh,
)


REVISION = "03280f5a555952bd5c6c3dcd7c881454ed637c24"
TEMPERATURE = 10.0
NUMBER_DENSITY = 1.0e8
# POLARIS stores cell abundance as float32.
ABUNDANCE = float(np.float32(3e-7))
TURBULENCE = 70.0
BACKGROUND = 2.725
MAX_VELOCITY = 1600.0
CHANNELS = 65
FIELDS = ((0.0, 0.0, 0.0), (3e-8, 2e-8, 2e-8))


def scalar_einstein_column(line, energies_k, weights, temperature, column_density, *, excitation_gap_k):
    """Independent integrated scalar opacity in Hz for a Boltzmann column."""
    population = weights * np.exp(-(energies_k - energies_k.min()) / temperature)
    population /= population.sum()
    stimulated = -np.expm1(-excitation_gap_k / temperature)
    occupation_difference = population[line.lower] * (weights[line.upper] / weights[line.lower]) * stimulated
    einstein_b = line.einstein_a_s * LIGHT_SPEED**2 / (2 * PLANCK_CONSTANT * line.frequency_hz**3)
    return (PLANCK_CONSTANT * line.frequency_hz / (4 * np.pi)) * einstein_b * column_density * occupation_difference


def integrated_depth(frequencies, tau):
    return float(np.trapezoid(tau, frequencies))


def catalog_components(path):
    """Compare the raw OH weights with equal-J dipole matrix elements."""
    rows = [text for line in path.read_text(encoding="utf-8").splitlines() if (text := line.split("!", 1)[0].strip())]
    cursor = 3
    errors = []
    for _ in range(int(rows[2])):
        transition = int(rows[cursor])
        gu, gl = (int(float(value)) for value in rows[cursor + 3:cursor + 5])
        if gu != gl:
            raise ValueError("the OH dipole check assumes equal upper and lower angular momentum")
        cursor += 5
        j = (gu - 1) / 2
        m = np.arange(gu) - j
        mu, ml = np.broadcast_arrays(m[:, None], m)
        group_sums = []
        largest_error = 0.0
        for q in (0, -1, 1):
            selected = mu - ml == q
            count = int(selected.sum())
            weights = np.array(rows[cursor:cursor + count], dtype=float)
            cursor += count
            group_sums.append(float(weights.sum()))
            polaris_strengths = weights * (1 / 3 if q == 0 else 2 / 3)
            jsq = j * (j + 1)
            dipole_strengths = mu**2 / (gu * jsq) if q == 0 else (jsq - mu * ml) / (2 * gu * jsq)
            largest_error = max(largest_error, float(np.max(np.abs(polaris_strengths - dipole_strengths[selected]))))
        errors.append({"transition": transition, "raw_branch_sums_pi_sigma_sigma": group_sums,
                       "largest_strength_difference": largest_error})
    return errors


def case(executable, gas, zeeman, workdir, length, catalog):
    lines, energies, weights, mass = catalog
    setup = dict(
        number_density=np.full((2, 2, 2), NUMBER_DENSITY),
        temperature=TEMPERATURE, velocity=(0, 0, 0), abundance=ABUNDANCE, cell_length_m=length / 2,
        microturbulence_m_s=TURBULENCE, velocity_max_m_s=MAX_VELOCITY, channels=CHANNELS, background_k=BACKGROUND,
    )
    _, scalar_stokes, scalar = run_polaris_oh(executable, gas, None, workdir, magnetic_field=FIELDS[0], **setup)
    sigma_v = np.sqrt(BOLTZMANN_CONSTANT * TEMPERATURE / mass + TURBULENCE**2)
    vendor_energies = energies * (POLARIS_H / POLARIS_K) / (PLANCK_CONSTANT / BOLTZMANN_CONSTANT)
    output = {"length_m": length, "oh_column_m2": NUMBER_DENSITY * ABUNDANCE * length, "polarized_cases": []}
    for field in FIELDS:
        frequencies, polarized_stokes, polarized = run_polaris_oh(
            executable, gas, zeeman, workdir, magnetic_field=field, **setup,
        )
        rows = []
        for i, (line, nu) in enumerate(zip(lines, frequencies, strict=True)):
            predicted_scalar = scalar_einstein_column(
                line, vendor_energies, weights, TEMPERATURE, output["oh_column_m2"],
                excitation_gap_k=vendor_energies[line.upper] - vendor_energies[line.lower],
            )
            predicted_spectroscopic = scalar_einstein_column(
                line, energies, weights, TEMPERATURE, output["oh_column_m2"],
                excitation_gap_k=PLANCK_CONSTANT * line.frequency_hz / BOLTZMANN_CONSTANT,
            )
            strength = lte_line_integrated_extinction(
                NUMBER_DENSITY * ABUNDANCE, TEMPERATURE, energies, weights, line.upper, line.lower,
                line.frequency_hz, line.einstein_a_s,
            )
            matrix, _ = zeeman_triplet_coefficients(
                nu, None, line.frequency_hz * sigma_v / LIGHT_SPEED, strength, np.float32(field),
                -line.lande * BOHR_MAGNETON / PLANCK_CONSTANT, TEMPERATURE,
                detuning_hz=line.frequency_hz * (_channel_velocities(CHANNELS, MAX_VELOCITY) / LIGHT_SPEED),
            )
            jax_tau = np.asarray(matrix[:, 0, 0]) * length
            scalar_tau, polarized_tau = scalar[i, :, 0, 0], polarized[i, :, 0, 0]
            area_scalar = integrated_depth(nu, scalar_tau)
            area_polarized = integrated_depth(nu, polarized_tau)
            area_jax = integrated_depth(nu, jax_tau)
            row = {
                "rest_frequency_hz": line.frequency_hz,
                "peak_tau_polaris_scalar": float(scalar_tau.max()),
                "peak_tau_polaris_zeeman": float(polarized_tau.max()),
                "peak_tau_jax_polrt": float(jax_tau.max()),
                "integrated_polaris_scalar_to_einstein": area_scalar / predicted_scalar,
                "integrated_jax_polrt_to_einstein_catalog_gap": area_jax / predicted_scalar,
                "integrated_jax_polrt_to_einstein_spectroscopic_gap": area_jax / predicted_spectroscopic,
                "integrated_polaris_zeeman_to_scalar": area_polarized / area_scalar,
            }
            if field == FIELDS[0]:
                # At line centre the pinned camera reports the rest-frequency
                # blackbody, with no channel-dependent conversion factor.
                middle = CHANNELS // 2
                rest = line.frequency_hz
                incident = (2 * POLARIS_H * rest**3 / LIGHT_SPEED**2) / np.expm1(
                    POLARIS_H * rest / (POLARIS_K * BACKGROUND)
                )
                scalar_contrast = scalar_stokes[i, middle, 0, 0, 0] - incident
                zeeman_contrast = polarized_stokes[i, middle, 0, 0, 0] - incident
                row["line_center_contrast_zeeman_to_scalar"] = float(zeeman_contrast / scalar_contrast)
                row["line_center_contrast_ratio_from_tau"] = float(1 + np.exp(-scalar_tau[middle]))
            rows.append(row)
        output["polarized_cases"].append({"field_xyz_t": list(field), "lines": rows})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polaris", required=True, type=Path)
    parser.add_argument("--gas", required=True, type=Path)
    parser.add_argument("--zeeman", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    args.workdir.mkdir(parents=True, exist_ok=True)
    catalog = load_oh_catalog(args.gas, args.zeeman)
    mu, weights = np.polynomial.legendre.leggauss(8)
    dipole = np.stack((1.5 * (1 - mu**2), 0.75 * (1 + mu**2), 0.75 * (1 + mu**2)))
    report = {
        "polaris_revision": REVISION,
        "jax_version": jax.__version__,
        "dipole_solid_angle_averages": (dipole @ weights / 2).tolist(),
        "catalog_components": catalog_components(args.zeeman),
        "cases": [
            case(args.polaris, args.gas, args.zeeman, args.workdir, length, catalog)
            for length in (1e14, 1e18)
        ],
    }
    result = json.dumps(report, indent=2) + "\n"
    (args.workdir / "polaris_normalization_report.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
