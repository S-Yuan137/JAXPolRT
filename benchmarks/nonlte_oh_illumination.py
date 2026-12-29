"""Audit the illuminated finite-depth OH workflow against independent equations."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import root
from scipy.special import wofz

from jaxpolrt import config_from_mapping, prepare_forward_illumination, prepare_line_catalogs, render_forward
from jaxpolrt.catalogs import load_lamda_catalog


H = 6.62607015e-34
K = 1.380649e-23
C = 299792458.0
MASS_PER_H2 = 2.8 * 1.6735575e-27
POLARIS_REVISION = "03280f5a555952bd5c6c3dcd7c881454ed637c24"

GRID_SHAPE = (1, 1, 2)
CELL_SIZE = np.array([6e14, 6e14, 8e14])
HYDROGEN = np.array([8e9, 2e10])
DENSITY = HYDROGEN * MASS_PER_H2
GAS_TEMPERATURE = np.array([16., 21.])
DUST_TEMPERATURE = np.array([12., 14.])
COLLIDERS = {"2": 0.9, "3": 0.1}
ABUNDANCE = 1e-7
ESCAPE_LENGTH = 8e14
MICRO_WIDTH = 170.
MAGNETIC_FIELD = np.array([2.1e-9, -3.8e-9, 8.6e-9])
CAMERA_TEMPERATURE = 2.73
CHANNELS = np.linspace(-700, 700, 13)

# The unsorted continuum bands bracket the 18 cm, 6 GHz and far-IR groups.
BANDS = np.array([2.52e12, 1.5e9, 5.9e9, 2.49e12, 6.2e9, 1.8e9])
OPACITY = np.where(BANDS > 1e12, 3., 1e-6)
INCIDENT = (2 * H * BANDS**3 / C**2) / np.expm1(H * BANDS / (K * np.where(BANDS > 1e12, 10., 4.5)))
FACE_FRACTIONS = np.array([1., 1.05, 0.95, 1., 0.90, 1.1])
SOURCE = np.array([-4.1e14, 3.2e14, 5.3e14])
LUMINOSITY = 16 * np.pi**2 * (6e14)**2 * INCIDENT * 0.125


def make_model(gas, zeeman):
    config = config_from_mapping({
        "input": {"cell_size_m": CELL_SIZE},
        "illumination": {
            "frequencies_hz": BANDS, "kappa_abs_m2_kg": OPACITY,
            "sources": {"star": {"position_m": SOURCE, "spectral_luminosity_w_hz": LUMINOSITY}},
        },
        "lines": {"oh": {
            "mode": "zeeman_escape_probability", "catalog": str(gas), "zeeman_catalog": str(zeeman),
            "transitions": [3], "levels": 8, "escape_length_m": ESCAPE_LENGTH, "micro_sigma_m_s": MICRO_WIDTH,
            "abundance_per_h2": ABUNDANCE, "collider_fractions": COLLIDERS, "excitation_radiation": "illumination",
            "background_temperature_k": CAMERA_TEMPERATURE,
        }},
        "observation": {
            "los_axis": "+z", "line_velocity_min_m_s": CHANNELS[0],
            "line_velocity_max_m_s": CHANNELS[-1], "line_channels": int(CHANNELS.size),
        },
    })
    fields = {
        "density": DENSITY.reshape(GRID_SHAPE),
        "velocity": np.zeros((*GRID_SHAPE, 3)),
        "magnetic_field": MAGNETIC_FIELD,
        "gas_temperature_k": GAS_TEMPERATURE.reshape(GRID_SHAPE),
        "illumination_temperature_k": DUST_TEMPERATURE.reshape(GRID_SHAPE),
        "illumination_boundary_intensity": INCIDENT[:, None, None, None] * FACE_FRACTIONS[None, :, None, None],
    }
    illumination = prepare_forward_illumination(config, fields)
    catalogs = prepare_line_catalogs(config)

    @jax.jit
    def model(source_scale):
        output = render_forward(
            config, {**fields, "illumination_source_luminosity_w_hz": LUMINOSITY[:, None] * source_scale},
            line_catalogs=catalogs, illumination=illumination,
        )
        return (
            output["illumination_mean_intensity"][:, 0, 0],
            output["line_oh_population_fraction"][0, 0],
            output["line_oh_excitation_converged"].ravel(),
            output["line_oh_excitation_relative_balance_error"].ravel(),
            output["line_oh_iquv"][:, 0, 0],
        )

    return model


def segments(start, direction, limit):
    """Open Cartesian box intersections, returned in far-to-near order."""
    intersections = []
    for layer in range(GRID_SHAPE[2]):
        lower = np.array([0., 0., layer * CELL_SIZE[2]])
        upper = lower + CELL_SIZE
        fixed = direction == 0
        if np.any(fixed & ((start < lower) | (start > upper))):
            continue
        safe_direction = np.where(fixed, 1., direction)
        a, b = (lower - start) / safe_direction, (upper - start) / safe_direction
        near = max(0., np.where(fixed, -np.inf, np.minimum(a, b)).max())
        far = min(limit, np.where(fixed, np.inf, np.maximum(a, b)).min())
        if far > near:
            intersections.append((near, far - near, layer))
    return sorted(intersections, reverse=True)


def reference_continuum():
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    upstream_faces = (0, 2, 4, 1, 3, 5)
    extinction = OPACITY[:, None] * DENSITY
    thermal = (2 * H * BANDS[:, None]**3 / C**2) / np.expm1(H * BANDS[:, None] / (K * DUST_TEMPERATURE))
    incident = np.zeros_like(extinction)
    direct = np.zeros_like(extinction)
    for layer in range(GRID_SHAPE[2]):
        center = CELL_SIZE * np.array([0.5, 0.5, layer + 0.5])
        for direction, face in zip(directions, upstream_faces, strict=True):
            ray = INCIDENT * FACE_FRACTIONS[face]
            for _, length, site in segments(center, -direction, np.inf):
                depth = extinction[:, site] * length
                ray = ray * np.exp(-depth) - thermal[:, site] * np.expm1(-depth)
            incident[:, layer] += ray / 6
        delta = SOURCE - center
        distance = np.linalg.norm(delta)
        depth = sum(extinction[:, site] * length for _, length, site in segments(center, delta / distance, distance))
        direct[:, layer] = LUMINOSITY / (16 * np.pi**2 * distance**2) * np.exp(-depth)
    return incident + direct, direct


def reference_populations(catalog, continuum, direct, *, temperatures=GAS_TEMPERATURE,
                          abundance=ABUNDANCE, colliders=COLLIDERS, bands=BANDS, hydrogen=HYDROGEN, audit=None,
                          micro_width=MICRO_WIDTH, escape_length=ESCAPE_LENGTH):
    low, high = catalog.lower, catalog.upper
    ratio = catalog.weights[high] / catalog.weights[low]
    order = np.argsort(bands)
    rayleigh_occupation = C**2 / (2 * H * catalog.frequency_hz**3)
    populations, depths, slopes = [], [], []
    for layer, (density, temperature) in enumerate(zip(hydrogen, temperatures, strict=True)):
        occupation = rayleigh_occupation * np.interp(catalog.frequency_hz, bands[order], continuum[order, layer])
        perturbation = rayleigh_occupation * np.interp(catalog.frequency_hz, bands[order], direct[order, layer])
        collisions = np.zeros((8, 8))
        for partner in catalog.partners:
            collider_density = density * colliders.get(str(partner.lamda_id), 0)
            for u, l, rates in zip(partner.upper, partner.lower, partner.downward_m3_s, strict=True):
                down = collider_density * np.interp(temperature, partner.temperature_k, rates)
                up = down * catalog.weights[u] / catalog.weights[l]
                up *= np.exp(-(catalog.energies_k[u] - catalog.energies_k[l]) / temperature)
                collisions[u, l] += down
                collisions[l, u] += up
        width = np.sqrt(K * temperature / catalog.mass_kg + micro_width**2)
        depth_factor = catalog.einstein_a_s * (C / catalog.frequency_hz)**3 / (8 * np.pi * np.sqrt(2 * np.pi))
        depth_factor *= density * abundance * escape_length / width

        def depth(fractions):
            return depth_factor * (ratio * fractions[low] - fractions[high])

        def escape(fractions):
            tau = depth(fractions)
            thin = abs(tau) < 1e-3
            safe = np.where(thin, 1., tau)
            series = 1 + tau * (-0.5 + tau * (1 / 6 + tau * (-1 / 24 + tau * (1 / 120 - tau / 720))))
            return np.where(thin, series, -np.expm1(-safe) / safe)

        def rates(fractions, occupation, collisional, spontaneous):
            beta_a = escape(fractions) * catalog.einstein_a_s
            matrix = collisional.astype(fractions.dtype, copy=True)
            np.add.at(matrix, (high, low), beta_a * (spontaneous + occupation))
            np.add.at(matrix, (low, high), beta_a * ratio * occupation)
            return matrix

        def flow(matrix, fractions):
            return matrix.T @ fractions - fractions * matrix.sum(axis=1)

        initial = catalog.weights * np.exp(-catalog.energies_k / temperature)
        initial /= initial.sum()
        initial_rates = rates(initial, occupation, collisions, 1.)
        row_scale = (initial_rates.T @ initial + initial * initial_rates.sum(axis=1))[1:]

        def residual(fractions):
            balance = flow(rates(fractions, occupation, collisions, 1.), fractions)
            return np.r_[fractions.sum() - 1, balance[1:] / row_scale]

        def jacobian(fractions):
            # Complex-step on the independent smooth equations avoids the
            # subtraction of much larger FIR rates in finite differences.
            return np.stack([residual(fractions + 1e-16j * direction).imag / 1e-16 for direction in np.eye(8)], axis=1)

        answer = root(residual, initial, jac=jacobian, tol=1e-11)
        if np.max(np.abs(answer.fun)) >= 1e-11:
            raise ValueError(f"independent OH equilibrium failed: {answer.message}")
        fractions = answer.x
        if audit is not None:
            audit(layer, lambda p: flow(rates(p, occupation, collisions, 1.), p))
        forcing = flow(rates(fractions, perturbation, np.zeros_like(collisions), 0.), fractions)
        slope = np.linalg.solve(jacobian(fractions), -np.r_[0., forcing[1:] / row_scale])
        populations.append(fractions)
        depths.append(depth(fractions))
        slopes.append(slope)
    return np.stack(populations), np.stack(depths), np.stack(slopes)


def reference_stokes(populations, full_catalog, *, transition=3, temperatures=GAS_TEMPERATURE,
                     abundance=ABUNDANCE, magnetic=MAGNETIC_FIELD * [-1, 1, -1],
                     velocity=(0., 0.), length=CELL_SIZE[2], channels=CHANNELS,
                     hydrogen=HYDROGEN, micro_width=MICRO_WIDTH, bath=CAMERA_TEMPERATURE, boundary=None):
    # For each equal-Landé OH main line all components in a branch coincide.
    low, high, rest, einstein_a, lande = {
        2: (0, 2, 1.665402e9, 7.070e-11, 1.16828926744),
        3: (1, 3, 1.667359e9, 7.663e-11, 0.700973560462),
    }[transition]
    damping = full_catalog.einstein_a_s[np.isin(full_catalog.upper, [low, high])].sum() / (4 * np.pi)
    detuning = -(rest / C) * channels
    frequency = rest + detuning
    if boundary is None:
        incident = (2 * H * frequency**3 / C**2) / np.expm1(H * frequency / (K * bath))
        boundary = np.column_stack((incident, np.zeros((channels.size, 3))))
    scale = np.max(boundary[:, 0]) or 1e-21
    state = np.column_stack((boundary / scale, np.ones(channels.size)))
    count = len(temperatures)
    fields = np.broadcast_to(magnetic, (count, 3))
    for layer in reversed(range(count)):
        norm = np.linalg.norm(fields[layer])
        x, y, z = fields[layer] / norm
        splitting = (9.2740100657e-24 / H) * lande * norm
        # The +z-depth observer receives light through the far layer first.
        sigma = (rest / C) * np.sqrt(K * temperatures[layer] / full_catalog.mass_kg + micro_width**2)
        offset = detuning + (rest / C) * velocity[layer]
        argument = (offset[:, None] - np.array([0., splitting, -splitting]) + 1j * damping) / (np.sqrt(2) * sigma)
        pi, blue, red = (wofz(argument) / (np.sqrt(2 * np.pi) * sigma)).T
        mean = (blue + red) / 2
        profile = np.column_stack((
            (1 - z**2) / 2 * pi + (1 + z**2) / 2 * mean,
            (x**2 - y**2) / 2 * (pi - mean), x * y * (pi - mean), z / 2 * (blue - red),
        ))
        n_l, n_u = hydrogen[layer] * abundance * populations[layer, [low, high]]
        opacity = einstein_a * (C / rest)**2 / (8 * np.pi) * (n_l - n_u)
        spontaneous = H * rest * einstein_a * n_u / (4 * np.pi)
        for i, phi in enumerate(profile):
            eta_i, q, u, v = opacity * phi.real
            rq, ru, rv = opacity * phi.imag[1:]
            generator = np.zeros((5, 5))
            generator[:4, :4] = -np.array([
                [eta_i, q, u, v], [q, eta_i, rv, -ru], [u, -rv, eta_i, rq], [v, ru, -rq, eta_i],
            ])
            generator[:4, 4] = spontaneous * phi.real / scale
            state[i] = expm(np.broadcast_to(length, (count,))[layer] * generator) @ state[i]
    return state[:, :4] * scale


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(gas, zeeman):
    catalog = load_lamda_catalog(gas, levels=8)
    model = make_model(gas, zeeman)
    intensity, fractions, converged, balance, stokes = model(1.)
    exact_intensity, direct = reference_continuum()
    exact_fractions, depth, exact_slope = reference_populations(catalog, exact_intensity, direct)
    exact_stokes = reference_stokes(exact_fractions, load_lamda_catalog(gas))
    peak = np.max(abs(exact_stokes), axis=0)

    def populations(scale):
        return model(scale)[1]

    slope = jax.jvp(populations, (1.,), (1.,))[1]
    weight = (np.arange(16).reshape(2, 8) / 16)**2
    adjoint = jax.grad(lambda scale: jnp.vdot(populations(scale), weight))(1.)
    exact_adjoint = np.vdot(exact_slope, weight)
    return {
        "jax_version": jax.__version__,
        "catalog_revision": POLARIS_REVISION,
        "gas_catalog_sha256": sha256(gas),
        "zeeman_catalog_sha256": sha256(zeeman),
        "cells": 2,
        "levels": int(catalog.energies_k.size),
        "retained_transition_ids": catalog.transition_ids.tolist(),
        "continuum_frequencies_hz": BANDS.tolist(),
        "hydrogen_density_m3": HYDROGEN.tolist(),
        "kinetic_temperature_k": GAS_TEMPERATURE.tolist(),
        "dust_temperature_k": DUST_TEMPERATURE.tolist(),
        "oh_abundance_per_h2": ABUNDANCE,
        "escape_length_m": ESCAPE_LENGTH,
        "all_excitation_converged": bool(np.asarray(converged).all()),
        "excitation_relative_residual_by_cell": np.asarray(balance).tolist(),
        "line_center_optical_depth_1667_by_cell": depth[:, 2].tolist(),
        "max_retained_transition_optical_depth": float(np.max(depth)),
        "stokes_peak_iquv_si": peak.tolist(),
        "continuum_mean_intensity_max_relative_error": float(np.max(abs((intensity - exact_intensity) / exact_intensity))),
        "population_max_absolute_error": float(np.max(abs(fractions - exact_fractions))),
        "population_max_relative_error": float(np.max(abs((fractions - exact_fractions) / exact_fractions))),
        "population_jvp_peak_relative_error": float(np.max(abs(slope - exact_slope)) / np.max(abs(exact_slope))),
        "population_projected_vjp_relative_error": float(abs(adjoint - exact_adjoint) / abs(exact_adjoint)),
        "stokes_peak_relative_errors_iquv": (np.max(abs(stokes - exact_stokes), axis=0) / peak).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gas", type=Path, required=True, help="pinned OH gas and collision catalog")
    parser.add_argument("--zeeman", type=Path, required=True, help="matching OH Zeeman catalog")
    parser.add_argument("--report", type=Path, help="write JSON verification metrics")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.gas, args.zeeman)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    print(encoded)
    assert report["all_excitation_converged"]
    assert max(report["excitation_relative_residual_by_cell"]) < 1e-10
    assert report["continuum_mean_intensity_max_relative_error"] < 2e-13
    assert report["population_max_relative_error"] < 2e-9
    assert report["population_jvp_peak_relative_error"] < 2e-8
    assert report["population_projected_vjp_relative_error"] < 2e-8
    assert max(report["stokes_peak_relative_errors_iquv"]) < 1e-9
    if args.report:
        args.report.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
