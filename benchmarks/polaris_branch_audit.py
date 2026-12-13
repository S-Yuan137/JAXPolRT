"""Audit OH and CN dipole strengths and same-column POLARIS line areas.

See polaris_normalization.md for the angular momentum construction, units
and the distinction between a reproduced discrepancy and physical equality.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import jax
import numpy as np
import scipy
from scipy.constants import c, h, k, physical_constants
from scipy.special import wofz

from jaxpolrt import (
    load_anomalous_catalog, population_line_coefficients, propagate_cell, zeeman_population_pattern_coefficients,
)
from polaris_normalization_audit import REVISION
from polaris_oh_reference import POLARIS_H, POLARIS_K, _channel_velocities, run_polaris_lines


CASES = (
    ("oh@hfs", (2, 3), 1e8, 3e-7),
    ("cn", tuple(range(11, 18)), 1e9, 1e-8),
)
FIELDS_T = {
    "zero": (0., 0., 0.),
    "weak_transverse": (1e-13, 0., 0.),
    "transverse": (1e-8, 0., 0.),
    "longitudinal": (0., 0., 1e-8),
    "oblique": (3e-8, 0., 4e-8),
}
TEMPERATURE_K, SIGMA_M_S = 10., 70.
CHANNELS, V_MAX_M_S = 65, 1600.
LENGTH_M = 1e12
THICK_LENGTH_M = 1e18
LIMITS = {
    "jax_max_branch_weight_error": 1e-13,
    "max_K_and_j_area_error_per_line": 1e-10,
    "max_K_and_j_area_jvp_per_line": 1e-10,
    "max_source_K_error": 1e-7,
    "max_source_j_IQUV_error": 1e-7,
    "max_Q_fraction_error": 5e-5,
    "peak_relative_Stokes_error": 2e-8,
    "peak_relative_V_jvp_error": 2e-8,
    "projected_V_vjp_error": 2e-8,
}


def angular_momentum(j):
    """J_z and J_+ in ascending m order, in units of h-bar."""
    m = np.arange(-j, j + 1)
    return np.diag(m), np.diag(np.sqrt((j - m[:-1]) * (j + m[:-1] + 1)), -1)


def dipoles(gu, gl):
    """Squared Clebsch-Gordan coefficients / gu from a spectral projector."""
    upper, lower = (gu - 1) / 2, (gl - 1) / 2
    z, plus = (
        np.kron(a, np.eye(3)) + np.kron(np.eye(gl), b)
        for a, b in zip(angular_momentum(lower), angular_momentum(1), strict=True)
    )
    j2 = z @ z + (plus @ plus.T + plus.T @ plus) / 2
    identity = np.eye(3 * gl)
    projector = identity
    for j in np.arange(abs(lower - 1), lower + 2):
        if j != upper:
            eigenvalue = j * (j + 1)
            projector = projector @ (j2 - eigenvalue * identity) / (upper * (upper + 1) - eigenvalue)
    strengths = np.diag(projector).reshape(gl, 3) / gu
    ml = np.arange(gl) - lower
    return {q: strengths[abs(ml + q) <= upper, q + 1] for q in (0, -1, 1)}


def check_catalog(path, catalog):
    """Read raw strengths independently of the production catalog parser."""
    rows = iter(text for row in path.read_text().splitlines() if (text := row.split("!", 1)[0].strip()))
    next(rows)  # molecule
    next(rows)  # radius
    summaries = {}
    for _ in range(int(next(rows))):
        index = int(next(rows))
        next(rows)  # Landé factors
        next(rows)
        gu, gl = int(float(next(rows))), int(float(next(rows)))
        reference = dipoles(gu, gl)
        line = next(t for t in catalog.transitions if t.catalog_index == index)
        raw_sums, raw_error, jax_error = [], 0., 0.
        for q, values in reference.items():
            raw = np.array([float(next(rows)) for _ in values])
            raw_sums.append(float(raw.sum()))
            raw_error = max(raw_error, np.max(abs(raw * (1 if q == 0 else 2) / 3 - values)))
            weights = line.component_weights[(0, 1, -1).index(q)]
            expected = np.pad(3 * values, (0, len(weights) - len(values)))
            jax_error = max(jax_error, np.max(abs(weights - expected)))
        summaries[index] = dict(
            transition_id=index, sums_q_zero_minus_plus=raw_sums, polaris_max_strength_error=raw_error,
            jax_max_branch_weight_error=jax_error,
        )
    if next(rows, None) is not None:
        raise ValueError(f"unexpected trailing data in {path}")
    return [summaries[t.catalog_index] for t in catalog.transitions]


def populations(catalog, density, h_over_k):
    levels = catalog.energies_k * (h_over_k / (h / k))
    boltzmann = catalog.weights * np.exp(-levels / TEMPERATURE_K)
    n = density * boltzmann / boltzmann.sum()
    lower = [t.lower for t in catalog.transitions]
    upper = [t.upper for t in catalog.transitions]
    return n[lower], n[upper], catalog.weights[upper] / catalog.weights[lower]


def einstein(catalog, density, planck, boltzmann):
    """Independent scalar areas in Hz/m and W/m^3/sr at the catalog gap."""
    nl, nu, ratio = populations(catalog, density, planck / boltzmann)
    rest = np.array([t.frequency_hz for t in catalog.transitions])
    a = np.array([t.einstein_a_s for t in catalog.transitions])
    b = a * c**2 / (2 * planck * rest**3)
    return planck * rest / (4 * np.pi) * np.array([b * (ratio * nl - nu), a * nu])


def jax_coefficients(catalog, density, offset):
    """Evaluate each isolated transition on its own relative frequency grid."""
    lines = catalog.transitions
    sigma = np.sqrt(k * TEMPERATURE_K / catalog.mass_kg + SIGMA_M_S**2)

    def single(nl, nu, ratio, rest, a, shifts, weights, damping, detuning, field):
        extinction, emission = population_line_coefficients(nl, nu, ratio, rest, a)
        matrix, source = zeeman_population_pattern_coefficients(
            rest + detuning, None, rest * sigma / c, extinction, emission, field[:, None, :],
            shifts[None], weights[None], damping_hz=damping, detuning_hz=detuning[:, None],
        )
        return matrix, source

    def spectra(field):
        return jax.vmap(single, in_axes=(0,) * 9 + (None,))(
            *populations(catalog, density, h / k), np.array([t.frequency_hz for t in lines]),
            np.array([t.einstein_a_s for t in lines]), np.stack([t.component_shifts_hz_t for t in lines]),
            np.stack([t.component_weights for t in lines]), np.array([t.radiative_hwhm_hz for t in lines]),
            offset, field,
        )

    return spectra


def jax_areas(catalog, density, offset, coefficients):
    """Integrate K[I,:] and j[:] and their JVP for an additive 10 nT perturbation."""
    def spectra(field):
        matrix, source = coefficients(field)
        return matrix[..., 0, :], source

    fields = np.array(list(FIELDS_T.values()))
    tangent = np.broadcast_to(np.array([6e-9, 0., 8e-9]), fields.shape)
    primal, jvp = jax.jvp(jax.jit(spectra), (fields,), (tangent,))
    areas = np.trapezoid(np.array([primal, jvp]), offset[:, None, :, None], axis=-2)
    scaled = areas / einstein(catalog, density, h, k)[:, :, None, None]
    scaled[0, :, :, :, 0] -= 1
    return dict(
        max_K_and_j_area_error_per_line=np.max(abs(scaled[0]), axis=(0, 2, 3)).tolist(),
        max_K_and_j_area_jvp_per_line=np.max(abs(scaled[1]), axis=(0, 2, 3)).tolist(),
    )


def eigenmodes(catalog, density, offset, field_z):
    """Analytic circular transfer and dV/dBz from projected dipole strengths."""
    k0, j0 = einstein(catalog, density, h, k)
    mu_b = physical_constants["Bohr magneton"][0]
    spectra, derivatives = [], []
    for i, line in enumerate(catalog.transitions):
        gu, gl = (int(catalog.weights[level]) for level in (line.upper, line.lower))
        # q=+1 and q=-1 are mirrors. Signed Bz interchanges the modes.
        ml = np.arange(gl) - (gl - 1) / 2
        ml = ml[abs(ml + 1) <= (gu - 1) / 2]
        shift = mu_b / h * (line.lande_upper * (ml + 1) - line.lande_lower * ml)
        signed = np.array([1., -1.])[:, None] * shift
        strength = 3 * dipoles(gu, gl)[1]
        speed = np.sqrt(k * TEMPERATURE_K / catalog.mass_kg + SIGMA_M_S**2)
        width = np.sqrt(2) * speed * line.frequency_hz / c
        scale = k0[i] * THICK_LENGTH_M / (np.sqrt(np.pi) * width)
        z = (offset[i, :, None, None] + 1j * line.radiative_hwhm_hz - field_z[:, None, None, None] * signed) / width
        w = wofz(z)
        tau = scale * (w.real @ strength)
        dtau = scale * ((2 * (z * w).real * signed / width) @ strength)
        modes = (j0[i] / k0[i]) * -np.expm1(-tau)
        dmodes = (j0[i] / k0[i]) * np.exp(-tau) * dtau
        plus, minus = np.moveaxis(modes, -1, 0)
        zero = np.zeros_like(plus)
        spectra.append(np.stack((plus + minus, zero, zero, plus - minus), axis=-1) / 2)
        derivatives.append((dmodes[..., 0] - dmodes[..., 1]) / 2)
    return np.array(spectra), np.array(derivatives)


def thick_camera(catalog, density, offset, coefficients):
    """Test finite-depth Stokes and signed field derivatives through the matrix exponential."""
    fields = np.array([-1., 0., 1.]) * (3e-8 if catalog.species == "OH" else 3e-6)
    reference, derivative = eigenmodes(catalog, density, offset, fields)

    def camera(bz):
        matrix, source = coefficients(bz[:, None] * np.array([0., 0., 1.]))
        propagate = jax.vmap(propagate_cell, in_axes=(0, 0, None, None))
        stokes = propagate(matrix.reshape(-1, 4, 4), source.reshape(-1, 4), THICK_LENGTH_M, np.zeros(4))
        return stokes.reshape(source.shape)

    jit_camera = jax.jit(camera)
    value, jvp = jax.jvp(jit_camera, (fields,), (np.ones_like(fields),))
    # Project each field derivative onto the analytic response. Its squared
    # norm is positive also at Bz=0, where V itself vanishes.
    _, pullback = jax.vjp(lambda b: jit_camera(b)[..., 3], fields)
    adjoint, = pullback(derivative)
    projected = (derivative**2).sum(axis=(0, 2))
    peak = np.abs(reference).max(axis=(1, 2))
    divisor = np.where(peak > 0, peak, peak[:, :1])
    error = np.abs(value - reference).max(axis=(1, 2)) / divisor
    grad_error = np.abs(jvp[..., 3] - derivative).max(axis=2) / np.abs(derivative).max(axis=2)
    return dict(
        field_z_t=fields.tolist(), peak_relative_Stokes_error=error.tolist(),
        peak_relative_V_jvp_error=grad_error.tolist(),
        projected_V_vjp_error=np.abs(adjoint / projected - 1).tolist(),
    )


def polaris_column(args, catalog, gas, zeeman, density, abundance, length, field):
    _, spectra, tau = run_polaris_lines(
        args.polaris, gas, zeeman, args.workdir, species=catalog.species,
        transitions=[t.catalog_index for t in catalog.transitions],
        rest_frequencies_hz=[t.frequency_hz for t in catalog.transitions],
        number_density=np.full((2, 2, 2), density), temperature=TEMPERATURE_K,
        magnetic_field=field, velocity=(0., 0., 0.), abundance=abundance,
        cell_length_m=length / 2, microturbulence_m_s=SIGMA_M_S, velocity_max_m_s=V_MAX_M_S,
        channels=CHANNELS, background_k=0.,
    )
    return spectra[:, :, 0, 0], tau[:, :, 0, 0]


def measure(column, offset, field, *, scalar):
    """Extrapolate j from two zero-background slabs with identical local conditions."""
    emissions = []
    for length in (LENGTH_M, 2 * LENGTH_M):
        spectra, tau = column(length, field, scalar=scalar)
        emissions.append(np.trapezoid(spectra, offset[..., None], axis=1) / length)
    return (np.trapezoid(tau, offset, axis=1) / length,
            2 * emissions[0] - emissions[1], tau.max())


def audit(args, stem, ids, density, abundance):
    gas = args.source / "input/gas" / f"{stem}.dat"
    zeeman = gas.with_name(f"{stem}_zeeman.dat")
    catalog = load_anomalous_catalog(gas, zeeman, transition_ids=ids)
    abundance = float(np.float32(abundance))  # identical to the octree's stored value
    rest = np.array([t.frequency_hz for t in catalog.transitions])
    offset = rest[:, None] * (_channel_velocities(CHANNELS, V_MAX_M_S) / c)
    branches = check_catalog(zeeman, catalog)
    coefficients = jax_coefficients(catalog, density * abundance, offset)
    result = dict(
        transition_ids=ids, rest_hz=rest.tolist(), h2_m3=density, abundance=abundance, strengths=branches,
        jax=jax_areas(catalog, density * abundance, offset, coefficients),
        thick_jax=thick_camera(catalog, density * abundance, offset, coefficients),
    )
    p, sm, sp = np.array([entry["sums_q_zero_minus_plus"] for entry in branches]).T
    k0, j0 = einstein(catalog, density * abundance, POLARIS_H, POLARIS_K)

    def column(length, field, *, scalar=False):
        return polaris_column(args, catalog, gas, None if scalar else zeeman, density, abundance, length, field)

    raw = {}
    for name, field in {"scalar": (0., 0., 0.), **FIELDS_T}.items():
        field = np.asarray(field, dtype=np.float32).astype(np.float64)
        opacity, emission, tau = measure(column, offset, field, scalar=name == "scalar")
        mu2 = 1. if not any(field) else field[2]**2 / np.dot(field, field)
        expected = np.zeros_like(emission)
        expected[:, 0] = p * (1 - mu2) + (sm + sp) * (1 + mu2)
        expected[:, 1] = (p - sm - sp) * (1 - mu2)
        if name == "scalar":
            expected[:, 0] = 1.
        raw[name] = dict(
            max_tau=tau, K_I_over_scalar=(opacity / k0).tolist(),
            j_I_over_scalar=(emission[:, 0] / j0).tolist(), j_Q_over_scalar=(emission[:, 1] / j0).tolist(),
            max_source_K_error=np.max(abs(opacity / k0 - expected[:, 0])),
            max_source_j_IQUV_error=np.max(abs(emission / j0[:, None] - expected)),
        )
    result["polaris"] = raw
    _, tau = column(THICK_LENGTH_M, FIELDS_T["zero"], scalar=True)
    stokes, _ = column(THICK_LENGTH_M, FIELDS_T["weak_transverse"])
    # In the transverse B -> 0 limit, the raw POLARIS linear modes
    # I +/- Q see the scalar depths times 2p and 2(sm+sp), respectively.
    plus = -np.expm1(-2 * p[:, None] * tau)
    minus = -np.expm1(-2 * (sm + sp)[:, None] * tau)
    core = tau >= 0.01
    expected_q = (plus[core] - minus[core]) / (plus[core] + minus[core])
    measured_q = stokes[..., 1][core] / stokes[..., 0][core]
    center = stokes[:, CHANNELS // 2]

    result["thick_polaris"] = dict(
        scalar_peak_tau=tau.max(axis=1).tolist(),
        weak_transverse_Q_over_I_line_center=(center[:, 1] / center[:, 0]).tolist(),
        scalar_tau_cutoff=0.01, core_channel_counts=core.sum(axis=1).tolist(),
        max_Q_fraction_error=np.max(abs(measured_q - expected_q)),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polaris", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="require the physical JAX checks and vendor predictions")
    args = parser.parse_args()
    args.polaris = args.polaris.resolve()
    args.source = args.source.resolve()
    args.workdir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    revision = subprocess.check_output(["git", "-C", args.source, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"expected POLARIS at {REVISION}")
    # A checkout at the right commit may still contain local catalog edits.
    hashes = {}
    for stem, *_ in CASES:
        for suffix in (".dat", "_zeeman.dat"):
            path = f"input/gas/{stem}{suffix}"
            original = subprocess.check_output(["git", "-C", args.source, "show", f"{revision}:{path}"])
            if (args.source / path).read_bytes() != original:
                raise ValueError(f"modified catalog {path}")
            hashes[path] = sha256(original).hexdigest()
    report = dict(
        scipy_version=scipy.__version__, numpy_version=np.__version__, precision="float64",
        input_sha256=hashes, backend=jax.default_backend(), thick_length_m=THICK_LENGTH_M, limits=LIMITS,
        polaris_revision=revision, polaris_sha256=sha256(args.polaris.read_bytes()).hexdigest(),
        jax_version=jax.__version__, fields_t=FIELDS_T, temperature_k=TEMPERATURE_K,
        sigma_m_s=SIGMA_M_S, channels=CHANNELS, max_velocity_m_s=V_MAX_M_S, length_m=LENGTH_M,
        species={case[0]: audit(args, *case) for case in CASES},
    )
    rows = [
        row for result in report["species"].values()
        for row in (*result["strengths"], result["jax"], result["thick_jax"],
                    *result["polaris"].values(), result["thick_polaris"])
    ]
    report["checks"] = {
        key: bool(max(np.max(row[key]) for row in rows if key in row) <= limit)
        for key, limit in LIMITS.items()
    }
    # Keep physical equality visible separately from the checks against the
    # independently predicted behavior of the pinned POLARIS implementation.
    report["raw_split_matches_scalar_area"] = all(
        np.max(np.abs(np.array(row["K_I_over_scalar"]) - 1)) < LIMITS["max_source_K_error"]
        for species in report["species"].values() for label, row in species["polaris"].items() if label != "scalar"
    )
    output = args.workdir / "polaris_branch_report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)
    if args.strict and not all(report["checks"].values()):
        raise SystemExit("branch normalization or camera prediction check failed")


if __name__ == "__main__":
    main()
