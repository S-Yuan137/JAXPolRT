"""Check three-dimensional non-LTE CO against independent characteristics and rates."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k, parsec
from scipy.optimize import root
from scipy.special import exprel

from jaxpolrt import (
    cell_center_ray_paths, downward_collision_rates, load_lamda_catalog,
    population_line_coefficients, render_gaussian_spectrum,
)
from jaxpolrt.nonlocal_cartesian import solve_nonlocal_cartesian
from jaxpolrt.nonlocal_excitation import solve_nonlocal_slab


BACKGROUND_K = 2.725
COLLIDER_FRACTIONS = {2: 0.95, 3: 0.05}
CHANNELS = np.linspace(-1375.0, 1375.0, 81)
RAY_BATCH_SIZE = 5
CO_CATALOG_SHA256 = "dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9"
CO_CATALOG_SOURCE = {
    "repository": "https://github.com/dullemond/radmc3d-2.0",
    "revision": "669afb6063f8052c9d0f8a95e590a96afc3563a5",
    "path": "examples/run_lines_lte_3d_1/molecule_co.inp",
}


class Cloud(NamedTuple):
    spacing_m: np.ndarray
    hydrogen_m3: np.ndarray
    abundance: np.ndarray
    kinetic_k: np.ndarray
    velocity_m_s: np.ndarray
    micro_m_s: np.ndarray
    variance_m2_s2: np.ndarray


def cloud(size=None):
    """Evaluate the benchmark fields on the original box or a cubic grid of the same extent."""
    if size is None:
        x, y, z = np.indices((2, 2, 3))
        spacing = np.array([0.021, 0.018, 0.025]) * parsec
    else:
        if size < 2:
            raise ValueError("the scaling grid needs at least two samples on each axis")
        x, y, z = np.indices((size,) * 3) / (size - 1)
        z *= 2
        spacing = np.array([0.042, 0.036, 0.075]) * parsec / size
    return Cloud(
        spacing,
        1e9 * (1.6 + 0.63 * x + 0.34 * y + 0.51 * z + 0.36 * x * z),
        1e-5 * (2.15 + 0.16 * x - 0.25 * y + 0.21 * z),
        9.6 + 1.5 * x + 2.7 * y + 2.3 * z,
        np.stack((-60 + 84 * x + 26 * y * z, 37 + 53 * y - 29 * z, -145 + 63 * x - 34 * y + 104 * z), axis=-1),
        88 + 12 * x + 7 * y + 5 * z,
        (1 + 0.1 * z[..., None]) * np.array([18., 30., 42.])**2,
    )


def perturb(scene, parameters, xp):
    site = np.zeros(scene.hydrogen_m3.shape)
    site[0, 0, 0] = 1
    return scene._replace(
        hydrogen_m3=scene.hydrogen_m3 * xp.exp(parameters[0]),
        abundance=scene.abundance * xp.exp(parameters[1] + parameters[5] * site),
        kinetic_k=scene.kinetic_k * xp.exp(parameters[2]),
        velocity_m_s=scene.velocity_m_s * xp.exp(parameters[3]),
        micro_m_s=scene.micro_m_s * xp.exp(parameters[4]),
    )


def angular_rule(*, cartesian_axes=False, polar_nodes=4):
    if cartesian_axes:
        return np.concatenate((np.eye(3), -np.eye(3))), np.full(6, 4 * np.pi / 6)

    mu, weights = np.polynomial.legendre.leggauss(polar_nodes)
    azimuth = (np.arange(4) + 0.25) * np.pi / 2
    transverse = np.sqrt(1 - mu**2)[:, None]
    directions = np.stack((
        transverse * np.cos(azimuth), transverse * np.sin(azimuth),
        np.broadcast_to(mu[:, None], (mu.size, azimuth.size)),
    ), axis=-1).reshape(-1, 3)
    return directions, np.repeat(weights * np.pi / 2, azimuth.size)


def spectral_weights(channels):
    intervals = np.diff(channels)
    return np.r_[intervals[0], intervals[:-1] + intervals[1:], intervals[-1]] / 2


def intersect_voxels(shape, spacing, directions):
    """Intersect each full ray with every box using independent slab geometry."""
    lower = np.indices(shape).reshape(3, -1).T * spacing
    upper = lower + spacing
    centers = (lower + upper) / 2
    geometry = []
    for direction in directions:
        target_paths = []
        for target, center in enumerate(centers):
            # The ray in physical travel order is center + t * direction.
            fixed = direction == 0
            safe = np.where(fixed, 1, direction)
            entries, exits = (lower - center) / safe, (upper - center) / safe
            near = np.where(fixed, -np.inf, np.minimum(entries, exits)).max(axis=-1)
            far = np.where(fixed, np.inf, np.maximum(entries, exits)).min(axis=-1)
            hits = np.all(~fixed | ((center >= lower) & (center <= upper)), axis=-1) & (far > near)
            upstream = np.flatnonzero(hits & (far <= 0))
            upstream = upstream[np.argsort(near[upstream])]
            target_paths.append((upstream, far[upstream] - near[upstream], far[target] - near[target]))
        geometry.append(target_paths)
    return geometry


def collision_rates(catalog, scene):
    """Build all collisional flows from the catalog tables with NumPy."""
    n_levels = catalog.energies_k.size
    kinetic = scene.kinetic_k.ravel()
    down = np.zeros((kinetic.size, n_levels, n_levels))
    for partner in catalog.partners:
        collider = scene.hydrogen_m3.ravel() * COLLIDER_FRACTIONS[partner.lamda_id]
        for upper, lower, coefficients in zip(partner.upper, partner.lower, partner.downward_m3_s, strict=True):
            down[:, upper, lower] += collider * np.interp(kinetic, partner.temperature_k, coefficients)
    delta = np.maximum(catalog.energies_k[None, :] - catalog.energies_k[:, None], 0)
    ratio = catalog.weights[None, :] / catalog.weights[:, None]
    return down + down.swapaxes(-2, -1) * ratio * np.exp(-delta / kinetic[:, None, None])


def background(catalog):
    return 1 / np.expm1((h / k) * catalog.frequency_hz / BACKGROUND_K)


def profiles(catalog, scene, channels, directions):
    variance = k * scene.kinetic_k.ravel() / catalog.mass_kg + scene.micro_m_s.ravel()**2
    sigma = np.sqrt(variance[None, :] + directions**2 @ scene.variance_m2_s2.reshape(-1, 3).T)
    velocity = directions @ scene.velocity_m_s.reshape(-1, 3).T
    offsets = (channels - velocity[..., None]) / sigma[..., None]
    return np.exp(-0.5 * offsets**2) / (np.sqrt(2 * np.pi) * sigma[..., None])


def line_strength(catalog, scene):
    molecules = (scene.hydrogen_m3 * scene.abundance).ravel()
    return molecules[:, None] * catalog.einstein_a_s * (c / catalog.frequency_hz)**3 / (8 * np.pi)


def source_mean(tau):
    """Average of the integrated exponential kernel over the target chord."""
    small = np.abs(tau) < 1e-4
    x = np.where(small, tau, 0)
    safe = np.where(small, 1, tau)
    return np.where(small, 0.5 - x / 6 + x**2 / 24 - x**3 / 120, (1 - exprel(-safe)) / safe)


def reference(
    catalog, scene, directions, angular_weights, geometry, *, channels=CHANNELS, collisions=None, root_tolerance=2e-11,
):
    """Solve directly for populations using full angular occupations in the rates.

    The default CO fixture builds its rates from the catalog. Other fixtures
    can supply a (cell, from_level, to_level) matrix of collision rates in s⁻¹.
    The root tolerance controls SciPy's step size. All fixtures must also
    satisfy the original independent balance residual threshold.
    """
    profile = profiles(catalog, scene, channels, directions)
    frequency_weights = profile * spectral_weights(channels)
    frequency_weights /= frequency_weights.sum(axis=-1, keepdims=True)
    angular_weights = angular_weights / angular_weights.sum()
    strength = line_strength(catalog, scene)
    if collisions is None:
        collisions = collision_rates(catalog, scene)
    incident = background(catalog)[:, None]
    upper, lower = catalog.upper, catalog.lower
    ratios = catalog.weights[upper] / catalog.weights[lower]
    cells = scene.hydrogen_m3.size
    levels = catalog.weights.size

    def occupation(fractions):
        lower_minus_upper = fractions[:, lower] * ratios - fractions[:, upper]
        absorption = strength * lower_minus_upper
        spontaneous = strength * fractions[:, upper]
        mean = np.zeros((cells, upper.size))
        for direction, rays in enumerate(geometry):
            profile_i = profile[direction, :, None, :]
            alpha = absorption[..., None] * profile_i
            emissivity = spontaneous[..., None] * profile_i
            for target, (upstream, lengths, chord) in enumerate(rays):
                arriving = incident
                for site, length in zip(upstream, lengths, strict=True):
                    optical_depth = alpha[site] * length
                    arriving = arriving * np.exp(-optical_depth) + length * emissivity[site] * exprel(-optical_depth)
                tau = alpha[target] * chord
                mean_radiation = arriving * exprel(-tau) + emissivity[target] * chord * source_mean(tau)
                mean[target] += angular_weights[direction] * (mean_radiation @ frequency_weights[direction, target])
        return mean

    def residual(values):
        fractions = values.reshape(cells, levels)
        photon = occupation(fractions)
        rates = collisions.copy()
        rates[:, upper, lower] += catalog.einstein_a_s * (1 + photon)
        rates[:, lower, upper] += catalog.einstein_a_s * ratios * photon
        balance = (np.einsum("...ij,...i->...j", rates, fractions) - rates.sum(axis=-1) * fractions)
        balance /= catalog.einstein_a_s.max()
        balance[:, 0] = fractions.sum(axis=-1) - 1
        return balance.ravel()

    initial = catalog.weights * np.exp(-catalog.energies_k / scene.kinetic_k.reshape(-1, 1))
    initial /= initial.sum(axis=-1, keepdims=True)
    solution = root(residual, initial.ravel(), tol=root_tolerance)
    error = np.max(np.abs(residual(solution.x)))
    fractions = solution.x.reshape(cells, levels)
    if not np.isfinite(error) or error > 2e-10 or np.any(fractions <= 0):
        raise RuntimeError(f"independent balance failed ({solution.message}, residual {error:.3e})")
    shape = scene.hydrogen_m3.shape
    return fractions.reshape(*shape, levels), occupation(fractions).reshape(*shape, upper.size), float(error)


def reference_spectrum(catalog, scene, fractions, *, channels=CHANNELS):
    """Render the +z photon direction with independently ordered z segments."""
    shape = scene.hydrogen_m3.shape
    profile = profiles(catalog, scene, channels, np.array([[0., 0., 1.]]))[0]
    profile = profile.reshape(*shape, 1, channels.size)
    strength = line_strength(catalog, scene).reshape(*shape, -1, 1)
    ratio = catalog.weights[catalog.upper] / catalog.weights[catalog.lower]
    upper = fractions[..., catalog.upper, None]
    difference = fractions[..., catalog.lower, None] * ratio[:, None] - upper
    coefficients = strength * profile * scene.spacing_m[2]
    depth = coefficients * difference
    source = coefficients * upper
    outgoing = np.broadcast_to(background(catalog)[:, None], (*shape[:2], depth.shape[-2], channels.size))
    for site in range(shape[2]):
        tau = depth[:, :, site]
        outgoing = np.exp(-tau) * outgoing + source[:, :, site] * exprel(-tau)
    unit = 2 * h * catalog.frequency_hz * (catalog.frequency_hz / c)**2
    return outgoing * unit[:, None], depth.sum(axis=2)


def jax_inputs(catalog, scene):
    down = sum(
        downward_collision_rates(
            scene.kinetic_k, scene.hydrogen_m3 * COLLIDER_FRACTIONS[partner.lamda_id],
            partner.temperature_k, partner.upper, partner.lower, partner.downward_m3_s,
            n_levels=catalog.weights.size,
        ) for partner in catalog.partners
    )
    width = jnp.sqrt(k * scene.kinetic_k / catalog.mass_kg + scene.micro_m_s**2)
    return down, scene.hydrogen_m3 * scene.abundance, width


def jax_spectrum(catalog, scene, molecules, width, fractions, *, channels=CHANNELS):
    unit = 2 * h * catalog.frequency_hz * (catalog.frequency_hz / c)**2
    sigma_z = jnp.sqrt(width**2 + scene.variance_m2_s2[..., 2])
    spectra = []
    for i, (upper, lower, frequency, a) in enumerate(zip(
        catalog.upper, catalog.lower, catalog.frequency_hz, catalog.einstein_a_s, strict=True,
    )):
        extinction, emission = population_line_coefficients(
            molecules * fractions[..., lower], molecules * fractions[..., upper],
            catalog.weights[upper] / catalog.weights[lower], frequency, a,
        )
        spectrum = render_gaussian_spectrum(
            (frequency / c) * channels, (frequency / c) * scene.velocity_m_s[..., 2],
            (frequency / c) * sigma_z, extinction, emission, scene.spacing_m[2],
            intensity_in=unit[i] * background(catalog)[i],
        )
        spectra.append(jnp.moveaxis(spectrum, 0, -1))
    return jnp.stack(spectra, axis=-2)


def predict(catalog, scene, paths, directions, angular_weights, *, channels=CHANNELS,
            ray_batch_size=RAY_BATCH_SIZE, spectral_batch_size=64, linear_tolerance=None):
    down, molecules, width = jax_inputs(catalog, scene)
    geometry = {"cell_size_m": scene.spacing_m} if paths is None else {"paths": paths}
    result = solve_nonlocal_cartesian(
        catalog.energies_k, catalog.weights, catalog.upper, catalog.lower, catalog.frequency_hz,
        catalog.einstein_a_s, down, molecules, width, scene.kinetic_k,
        velocity_m_s=scene.velocity_m_s, velocity_variance_m2_s2=scene.variance_m2_s2,
        channel_velocity_m_s=channels, directions=directions, angle_weights=angular_weights,
        background_temperature_k=BACKGROUND_K, ray_batch_size=ray_batch_size,
        spectral_batch_size=spectral_batch_size, linear_tolerance=linear_tolerance, **geometry,
    )
    return result, jax_spectrum(catalog, scene, molecules, width, result.fractions, channels=channels)


def plane_parallel_limit(catalog, scene, *, streamed=False):
    # Even the most oblique ordinates reach a z face before the side faces.
    dz = scene.spacing_m[2]
    velocity = np.zeros((1, 1, 3, 3))
    velocity[..., 2] = scene.velocity_m_s[:1, :1, :, 2]
    slab = Cloud(np.array([80 * dz, 80 * dz, dz]), scene.hydrogen_m3[:1, :1], scene.abundance[:1, :1],
                 scene.kinetic_k[:1, :1], velocity, scene.micro_m_s[:1, :1], np.zeros_like(velocity))
    nodes, weights = np.polynomial.legendre.leggauss(3)
    mu, angular = (nodes + 1) / 2, weights / 2
    directions = np.column_stack((np.sqrt(1 - mu**2), np.zeros_like(mu), mu))
    directions = np.concatenate((directions, -directions))
    angular_3d = 2 * np.pi * np.tile(angular, 2)
    paths = None if streamed else cell_center_ray_paths(slab.hydrogen_m3.shape, slab.spacing_m, directions)
    result, spectrum = jax.jit(lambda: predict(catalog, slab, paths, directions, angular_3d))()
    down, molecules, sigma = jax_inputs(catalog, slab)
    reference_slab = jax.jit(lambda: solve_nonlocal_slab(
        catalog.energies_k, catalog.weights, catalog.upper, catalog.lower, catalog.frequency_hz,
        catalog.einstein_a_s, down[0, 0], molecules[0, 0], dz, sigma[0, 0], slab.kinetic_k[0, 0],
        velocity_m_s=slab.velocity_m_s[0, 0, :, 2], channel_velocity_m_s=CHANNELS, mu=mu,
        angle_weights=angular, background_temperature_k=BACKGROUND_K,
    ))()
    return {
        "all_converged": bool(result.converged & reference_slab.converged),
        "max_absolute_fraction_error": float(np.max(abs(result.fractions[0, 0] - reference_slab.fractions))),
        "peak_relative_occupation_error": relative(result.mean_photon_occupation[0, 0], reference_slab.mean_photon_occupation),
        "peak_relative_spectrum_error": relative(spectrum[0, 0], reference_slab.emergent_intensity),
    }


def relative(value, expected):
    return float(np.max(np.abs(value - expected)) / np.max(np.abs(expected)))


def device_environment():
    processor = platform.processor()
    if not processor and platform.system() == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        except OSError:
            cpuinfo = ""
        processor = next((row.split(":", 1)[1].strip() for row in cpuinfo.splitlines() if row.startswith("model name")), "")
    return {"system": platform.system(), "machine": platform.machine(), "processor": processor or None,
            "jax_device_kind": jax.devices()[0].device_kind}


def co_catalog(catalog_path, *, levels=3):
    if levels not in (3, 6):
        raise ValueError("the CO fixtures use three or six levels")
    catalog = load_lamda_catalog(catalog_path, levels=levels)
    if {partner.lamda_id for partner in catalog.partners} != COLLIDER_FRACTIONS.keys():
        raise ValueError("supply the CO catalog with LAMDA para- and ortho-H2 partner IDs 2 and 3")
    digest = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    source = CO_CATALOG_SOURCE if digest == CO_CATALOG_SHA256 else None
    return catalog, {"catalog_sha256": digest, "catalog_source": source}


def depth_check(peak_depth, levels):
    """The original two thick lines or a mixed ladder with one thin upper line."""
    if levels == 3:
        return peak_depth.min() > 1
    return peak_depth[:4].min() > 1 and 0 < peak_depth[4] < 1


def benchmark(catalog_path, *, streamed=False, cartesian_axes=False, levels=3):
    catalog, provenance = co_catalog(catalog_path, levels=levels)
    scene = cloud()
    directions, angular = angular_rule(cartesian_axes=cartesian_axes)
    shape = scene.hydrogen_m3.shape
    geometry = intersect_voxels(shape, scene.spacing_m, directions)
    paths = None if streamed else cell_center_ray_paths(shape, scene.spacing_m, directions)
    parameters = np.zeros(6)

    def calculate(p):
        return predict(catalog, perturb(scene, p, jnp), paths, directions, angular)

    def independent(p):
        model = perturb(scene, p, np)
        fractions, photons, balance = reference(catalog, model, directions, angular, geometry)
        spectra, depths = reference_spectrum(catalog, model, fractions)
        return fractions, photons, spectra, depths, balance

    expected_fractions, expected_occupation, expected_spectrum, depths, scipy_balance = independent(parameters)
    compile_start = perf_counter()
    executable = jax.jit(calculate).lower(parameters).compile()
    compilation_seconds = perf_counter() - compile_start
    result, spectrum = jax.block_until_ready(executable(parameters))
    execution_seconds = []
    for _ in range(3):
        start = perf_counter()
        jax.block_until_ready(executable(parameters))
        execution_seconds.append(perf_counter() - start)
    compiled_memory = executable.memory_analysis()

    @jax.jit
    def observables(p):
        model, spectrum = calculate(p)
        return model.fractions, model.mean_photon_occupation, spectrum

    direction = np.array([0.17, -0.09, 0.13, 0.22, -0.1, 0.33])
    _, tangent = jax.jvp(observables, (parameters,), (direction,))
    step = 2e-4
    lower, upper = independent(parameters - step * direction), independent(parameters + step * direction)
    reference_tangent = tuple((a - b) / (2 * step) for a, b in zip(upper[:3], lower[:3], strict=True))
    tangent_errors = [relative(jax_value, expected) for jax_value, expected in zip(tangent, reference_tangent, strict=True)]

    # This voxel receives line radiation from a different cell whose
    # abundance is varied independently by the final parameter.
    remote_voxel = (0, 0, 1, 1)
    gradient = jax.grad(lambda p: observables(p)[0][remote_voxel])(parameters)
    expected_vjp = reference_tangent[0][remote_voxel]
    vjp_error = relative(jnp.vdot(gradient, direction), expected_vjp)
    emitter = np.eye(6)[-1]
    remote_slope = (independent(step * emitter)[0][remote_voxel] - independent(-step * emitter)[0][remote_voxel]) / (2 * step)
    remote_error = relative(gradient[-1], remote_slope)
    slab = plane_parallel_limit(catalog, scene, streamed=streamed)

    population_error = float(np.max(abs(result.fractions - expected_fractions)))
    intensity_error = relative(spectrum, expected_spectrum)
    intensity_unit = 2 * h * catalog.frequency_hz * (catalog.frequency_hz / c)**2
    incident = (intensity_unit * background(catalog))[:, None]
    contrast_error = relative(spectrum - incident, expected_spectrum - incident)
    occupation_error = relative(result.mean_photon_occupation, expected_occupation)
    balance = float(np.max(np.asarray(result.relative_balance_error)))
    peak_depth = depths.max(axis=(0, 1, -1))
    spectrum_errors = [
        relative(spectrum[..., i, :], expected_spectrum[..., i, :]) for i in range(peak_depth.size)
    ]
    jvp_errors = [
        relative(tangent[2][..., i, :], reference_tangent[2][..., i, :]) for i in range(peak_depth.size)
    ]
    checks = {
        "converged_finite_depth_and_resolved_profiles": bool(
            result.converged and balance < 2e-9 and result.minimum_profile_coverage > 0.99999
            and result.maximum_profile_coverage < 1.00001 and depth_check(peak_depth, levels)
        ),
        "populations_radiation_and_spectra_match_independent_solution": (
            population_error < 2e-8 and occupation_error < 2e-7 and max(intensity_error, contrast_error) < 2e-7
        ),
        "implicit_jvp_and_projected_vjp_match_independent_reference": max(*tangent_errors, vjp_error) < 2e-5,
        "abundance_perturbation_changes_a_different_voxels_population": bool(abs(remote_slope) > 1e-5 and remote_error < 2e-5),
        "wide_box_recovers_the_plane_parallel_limit": slab["all_converged"] and max(
            slab["max_absolute_fraction_error"], slab["peak_relative_occupation_error"], slab["peak_relative_spectrum_error"],
        ) < 2e-8,
    }
    if levels == 6:
        checks["each_transition_spectrum_and_jvp_match_scipy"] = max(spectrum_errors) < 2e-7 and max(jvp_errors) < 2e-5
    return {
        "jax_version": jax.__version__, "backend": jax.default_backend(), "dtype": str(result.fractions.dtype),
        "device_environment": device_environment(),
        **provenance,
        "grid_shape": list(shape), "cell_size_pc": (scene.spacing_m / parsec).tolist(),
        "angular_rule": "cartesian_axes" if cartesian_axes else "gauss_legendre_azimuth",
        "angles": int(angular.size), "channels": int(CHANNELS.size), "levels": int(catalog.weights.size),
        "ray_batch_size": RAY_BATCH_SIZE,
        "hydrogen_density_m3_range": [float(scene.hydrogen_m3.min()), float(scene.hydrogen_m3.max())],
        "kinetic_temperature_k_range": [float(scene.kinetic_k.min()), float(scene.kinetic_k.max())],
        "peak_optical_depth_1_0_and_2_1": peak_depth[:2].tolist(), "iterations": int(result.iterations),
        "peak_optical_depth_by_line": peak_depth.tolist(),
        "peak_relative_spectrum_error_by_line": spectrum_errors,
        "peak_relative_spectrum_jvp_error_by_line": jvp_errors,
        "minimum_profile_coverage": float(result.minimum_profile_coverage),
        "maximum_profile_coverage": float(result.maximum_profile_coverage), "relative_balance_error": balance,
        "scipy_scaled_balance_residual": scipy_balance, "max_absolute_population_error": population_error,
        "peak_relative_occupation_error": occupation_error, "peak_relative_spectrum_error": intensity_error,
        "peak_relative_contrast_error": contrast_error,
        "peak_relative_jvp_errors_population_occupation_spectrum": tangent_errors, "projected_vjp_relative_error": vjp_error,
        "remote_population_partial_derivative": float(remote_slope), "remote_population_partial_relative_error": remote_error,
        "plane_parallel_limit": slab,
        "compile_seconds": compilation_seconds, "warm_median_seconds": float(np.median(execution_seconds)),
        "geometry_mode": "streamed" if streamed else "stored",
        "explicit_path_table_bytes": 0 if paths is None else int(paths.length.nbytes + paths.cell_index.nbytes),
        "compiler_estimated_temporary_bytes": int(compiled_memory.temp_size_in_bytes) if compiled_memory else None,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, required=True, help="LAMDA CO table with para- and ortho-H2 colliders")
    parser.add_argument(
        "--levels", type=int, choices=(3, 6), default=3, help="two thick lines or a mixed five-line CO ladder",
    )
    parser.add_argument("--streamed", action="store_true", help="test the bounded-storage open Cartesian geometry")
    parser.add_argument("--cartesian-axes", action="store_true", help="use the six signed axis directions for the 3D cloud")
    parser.add_argument("--report", type=Path, help="write the checked benchmark report as JSON")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.co_catalog, streamed=args.streamed, cartesian_axes=args.cartesian_axes, levels=args.levels)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(encoded, end="")
    if not all(report["checks"].values()):
        raise SystemExit("three-dimensional CO validation failed")
    if args.report is not None:
        args.report.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
