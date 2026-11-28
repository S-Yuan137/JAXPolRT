"""Audit oblique OH LTE dispersion against the pinned POLARIS line camera."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import expm
from scipy.special import wofz

from anomalous_reference import _sky_dipole_stokes
from cats import BOLTZMANN_CONSTANT, LIGHT_SPEED, PLANCK_CONSTANT
from jaxpolrt import lte_line_integrated_extinction, render_zeeman_pattern
from oh_zeeman import ATOMIC_MASS_UNIT, BOHR_MAGNETON, load_oh_catalog
from polaris_normalization_audit import REVISION, scalar_einstein_column
from polaris_oh_reference import (
    OH_COLLISION_RADIUS_M, POLARIS_AVOGADRO, POLARIS_BOHR_RADIUS_M, POLARIS_H,
    POLARIS_K, POLARIS_MU_B, _channel_velocities, run_polaris_oh,
)


LAYERS_M = 1.2e16
TEMPERATURE_K = np.array([13.0, 7.0])
H2_DENSITY_M3 = np.array([6.0e9, 4.0e9])
ABUNDANCE = np.array([3.0e-7, 4.0e-7], dtype=np.float32).astype(np.float64)
FIELD_T = np.array([[4.5e-8, 2.5e-8, 3.5e-8], [-2.5e-8, 5.0e-8, -4.0e-8]], dtype=np.float32).astype(np.float64)
BACKGROUND_K = 3.5
BACKGROUND_QUV = np.array([0.31, -0.24, 0.13])
TURBULENCE_M_S = 70.0
CHANNELS = 65
VELOCITY_MAX_M_S = 1600.0
POLARIS_RTOL = 5e-5
JAX_RTOL = 2e-8
FIELD_JVP_RTOL = 2e-6
MIN_DISPERSION_EFFECT = 1e-3
FIELD_STEP = 1e-4
FIELD_DIRECTION_T = np.array([[0.37, -0.49, 0.62], [0.0, 0.0, 0.0]]) * 1e-8
V_CONVENTION = np.array([1, 1, 1, -1])


def _stokes_matrix(eta, rho):
    """Build optical-depth matrices independently of the production solver."""
    i, q, u, v = np.moveaxis(eta, -1, 0)
    rq, ru, rv = np.moveaxis(rho, -1, 0)
    return np.moveaxis(np.array([[i, q, u, v], [q, i, rv, -ru], [u, -rv, i, rq], [v, ru, -rq, i]]), (0, 1), (-2, -1))


def _contrast_pair(eta, rho, source, boundary):
    propagator = expm(-_stokes_matrix(eta, rho))
    midpoint = (boundary / source.max())[:, None] * np.array([1, 0, 0, 0])
    differential = (boundary / source.max())[:, None] * np.r_[0, BACKGROUND_QUV]
    for layer in range(len(source)):
        equilibrium = source[layer] / source.max() * np.array([1, 0, 0, 0])
        step = propagator[:, layer]
        midpoint = equilibrium + np.einsum("fij,fj->fi", step, midpoint - equilibrium)
        differential = np.einsum("fij,fj->fi", step, differential)
    midpoint = midpoint * source.max() - boundary[:, None] * np.array([1, 0, 0, 0])
    return midpoint, differential * source.max()


def _profile(detuning, sigma, damping, splitting_per_t, field):
    """Complex optical profiles projected from independent sky dipoles."""
    width = np.sqrt(2) * sigma
    splitting = np.linalg.norm(field, axis=-1) * splitting_per_t
    branch_split = splitting[:, None] * np.array([0, 1, -1])
    z = (detuning[:, None, None] - branch_split + 1j * damping[:, None]) / width[:, None]
    return np.einsum("flg,lgs->fls", wofz(z), _sky_dipole_stokes(field)) / (width[:, None] * np.sqrt(np.pi))


def _error(actual, reference):
    return np.max(np.abs(actual - reference), axis=0) / np.max(np.abs(reference), axis=0)


def _polaris_line(line, nu, detuning, mass, energies, weights, observations, tau):
    rest = line.frequency_hz
    mass = mass / ATOMIC_MASS_UNIT * 1e-3 / POLARIS_AVOGADRO
    energies = energies * (POLARIS_H / POLARIS_K) / (PLANCK_CONSTANT / BOLTZMANN_CONSTANT)
    gap_k = energies[line.upper] - energies[line.lower]
    area = np.array([
        scalar_einstein_column(line, energies, weights, t, n * a * LAYERS_M, excitation_gap_k=gap_k)
        for t, n, a in zip(TEMPERATURE_K, H2_DENSITY_M3, ABUNDANCE, strict=True)
    ])
    speed = np.sqrt(POLARIS_K * TEMPERATURE_K / mass + TURBULENCE_M_S**2)
    sigma = rest * speed / LIGHT_SPEED
    damping_rate = line.einstein_a_s + 2 * H2_DENSITY_M3 * np.pi * (
        POLARIS_BOHR_RADIUS_M + OH_COLLISION_RADIUS_M
    )**2 * np.sqrt(2) * speed
    splitting_per_t = line.lande * POLARIS_MU_B / POLARIS_H
    projected = area[:, None] * _profile(detuning, sigma, damping_rate / (4 * np.pi), splitting_per_t, FIELD_T)
    # The camera doubles scalar real opacity and its Stokes V has the
    # opposite sign. The B projection functions reverse the two transverse
    # signs relative to each A function. With the 1/2 imaginary multiplier,
    # every raw antisymmetric coefficient is -Im(projected).
    eta = 2 * projected.real * V_CONVENTION
    rho = -projected[..., 1:].imag
    numerator = 2 * POLARIS_H * rest**3 / LIGHT_SPEED**2
    source = numerator / np.expm1(gap_k / TEMPERATURE_K)
    boundary = (numerator / np.expm1(POLARIS_H * rest / (POLARIS_K * BACKGROUND_K))) * rest / nu
    average = np.mean(observations, axis=0) - boundary[:, None] * np.array([1, 0, 0, 0])
    difference = (observations[0] - observations[1]) / 2
    results = {}
    variants = {
        "source_derived": 1,
        "omit_dispersion": 0,
        "double_vendor_dispersion": 2,
        "physical_sign_at_vendor_dispersion_magnitude": V_CONVENTION[1:],
        "full_profile_in_physical_v_convention": 2 * V_CONVENTION[1:],
    }
    for label, multiplier in variants.items():
        midpoint, differential = _contrast_pair(eta, multiplier * rho, source, boundary)
        results[label] = {"emission_plus_unpolarized_transfer_error_iquv": _error(midpoint, average).tolist(),
                          "polarized_transfer_error_iquv": _error(differential, difference).tolist()}
    return {"rest_frequency_hz": rest, "peak_scalar_optical_depth": float(tau.max()),
            "optical_depth_max_absolute_error": float(np.max(np.abs(eta[..., 0].sum(axis=-1) - tau))),
            "polarized_cases": results}


def _physical_line(line, nu, detuning, mass, energies, weights):
    rest = line.frequency_hz
    strength = np.asarray(lte_line_integrated_extinction(
        H2_DENSITY_M3 * ABUNDANCE, TEMPERATURE_K, energies, weights, line.upper,
        line.lower, rest, line.einstein_a_s,
    ))
    sigma = rest / LIGHT_SPEED * np.sqrt(BOLTZMANN_CONSTANT * TEMPERATURE_K / mass + TURBULENCE_M_S**2)
    damping = np.full_like(sigma, line.einstein_a_s / (4 * np.pi))
    splitting_per_t = line.lande * BOHR_MAGNETON / PLANCK_CONSTANT
    gap_k = PLANCK_CONSTANT * rest / BOLTZMANN_CONSTANT
    reference_area = np.array([
        scalar_einstein_column(line, energies, weights, t, n * a * LAYERS_M, excitation_gap_k=gap_k)
        for t, n, a in zip(TEMPERATURE_K, H2_DENSITY_M3, ABUNDANCE, strict=True)
    ])
    # The physical source varies across channels; compute both incident
    # states with the same channel-dependent LTE source.
    source = 2 * PLANCK_CONSTANT * nu[:, None]**3 / LIGHT_SPEED**2 / np.expm1(
        PLANCK_CONSTANT * nu[:, None] / (BOLTZMANN_CONSTANT * TEMPERATURE_K)
    )
    boundary_i = 2 * PLANCK_CONSTANT * nu**3 / LIGHT_SPEED**2 / np.expm1(
        PLANCK_CONSTANT * nu / (BOLTZMANN_CONSTANT * BACKGROUND_K)
    )
    # Same physical input polarization in the +V convention; changing the
    # sign of the boundary circular fraction accounts for the basis change.
    unit = np.array([1, 0, 0, 0])
    boundary = boundary_i[:, None] * (unit + np.r_[0, BACKGROUND_QUV] * V_CONVENTION)

    def reference(field):
        projected = reference_area[:, None] * _profile(detuning, sigma, damping, splitting_per_t, field)
        propagator = expm(-_stokes_matrix(projected.real, projected[..., 1:].imag))
        signal = boundary.copy()
        for layer in range(len(TEMPERATURE_K)):
            equilibrium = source[:, layer, None] * unit
            signal = equilibrium + np.einsum("fij,fj->fi", propagator[:, layer], signal - equilibrium)
        return signal - boundary

    def model(field):
        result = render_zeeman_pattern(
            nu[:, None], None, sigma[:, None], strength[:, None], field,
            splitting_per_t * np.array([[[0], [1], [-1]]]), np.ones((1, 3, 1)), TEMPERATURE_K, LAYERS_M,
            damping_hz=damping[:, None], stokes_in=boundary, detuning_hz=detuning[:, None, None],
        )
        return result - boundary

    actual, jvp = jax.jvp(model, (FIELD_T,), (FIELD_DIRECTION_T,))
    derivative = (reference(FIELD_T + FIELD_STEP * FIELD_DIRECTION_T)
                  - reference(FIELD_T - FIELD_STEP * FIELD_DIRECTION_T)) / (2 * FIELD_STEP)
    return {"contrast_error_iquv": _error(np.asarray(actual), reference(FIELD_T)).tolist(),
            "additive_one_layer_field_jvp_error_iquv": _error(np.asarray(jvp), derivative).tolist()}


def benchmark(executable, gas, zeeman, workdir):
    lines, energies, weights, mass = load_oh_catalog(gas, zeeman)
    setup = {"number_density": np.broadcast_to(H2_DENSITY_M3, (2, 2, 2)), "temperature": TEMPERATURE_K,
             "magnetic_field": FIELD_T, "velocity": (0, 0, 0), "abundance": ABUNDANCE,
             "cell_length_m": LAYERS_M, "microturbulence_m_s": TURBULENCE_M_S,
             "velocity_max_m_s": VELOCITY_MAX_M_S, "channels": CHANNELS, "background_k": BACKGROUND_K}
    positive, negative = (run_polaris_oh(
        executable, gas, zeeman, workdir, background_fraction_quv=sign * BACKGROUND_QUV, **setup,
    ) for sign in (1, -1))
    frequencies, plus, tau = positive
    channels = _channel_velocities(CHANNELS, VELOCITY_MAX_M_S)
    reports = []
    for i, (line, nu) in enumerate(zip(lines, frequencies, strict=True)):
        detuning = line.frequency_hz * (channels / LIGHT_SPEED)
        inputs = (line, nu, detuning, mass, energies, weights)
        report = _polaris_line(*inputs, (plus[i, :, 0, 0], negative[1][i, :, 0, 0]), tau[i, :, 0, 0])
        report["physical_jax_vs_scipy"] = _physical_line(*inputs)
        reports.append(report)
    checks = {"source_derived_polaris_camera_matches_iquv": all(
        max(max(errors) for errors in row["polarized_cases"]["source_derived"].values()) < POLARIS_RTOL
        and row["optical_depth_max_absolute_error"] / row["peak_scalar_optical_depth"] < POLARIS_RTOL
        for row in reports),
        "omission_amplitude_and_sign_of_dispersion_are_distinguished": all(
            max(result["polarized_transfer_error_iquv"][1:]) > MIN_DISPERSION_EFFECT
            for row in reports for label, result in row["polarized_cases"].items() if label != "source_derived"),
        "physical_jax_matches_independent_scipy": all(
            max(row["physical_jax_vs_scipy"]["contrast_error_iquv"]) < JAX_RTOL
            and max(row["physical_jax_vs_scipy"]["additive_one_layer_field_jvp_error_iquv"]) < FIELD_JVP_RTOL
            for row in reports),
    }
    return {"polaris_revision": REVISION, "jax_version": jax.__version__, "backend": jax.default_backend(),
            "field_xyz_t": FIELD_T.tolist(), "incident_fraction_quv_positive_run": BACKGROUND_QUV.tolist(),
            "layer_length_m": LAYERS_M, "layer_temperature_k": TEMPERATURE_K.tolist(),
            "layer_h2_number_density_m3": H2_DENSITY_M3.tolist(), "layer_oh_abundance": ABUNDANCE.tolist(),
            "physical_jvp_field_direction_xyz_t": FIELD_DIRECTION_T.tolist(), "physical_jvp_reference_step": FIELD_STEP,
            "thresholds": {"polaris_peak_normalized": POLARIS_RTOL, "physical_jax_peak_normalized": JAX_RTOL,
                           "physical_jvp_peak_normalized": FIELD_JVP_RTOL,
                           "minimum_quv_change_at_incorrect_dispersion": MIN_DISPERSION_EFFECT},
            "checks": checks, "lines": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polaris", required=True, type=Path)
    parser.add_argument("--gas", required=True, type=Path)
    parser.add_argument("--zeeman", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.polaris, args.gas, args.zeeman, args.workdir)
    output = json.dumps(report, indent=2) + "\n"
    (args.workdir / "polaris_dispersion_report.json").write_text(output, encoding="utf-8")
    print(output, end="")
    if args.strict and not all(report["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
