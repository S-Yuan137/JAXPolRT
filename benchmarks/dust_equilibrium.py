"""Cross-check a non-gray externally illuminated cloud against RADMC-3D."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import root

from jaxpolrt import cell_center_ray_paths, render_thermal_dust, trace_cartesian_rays
from jaxpolrt.dust_equilibrium import solve_dust_equilibrium

from radmc3d import _RADMC_AU_CM


_H = 6.62607015e-34
_K = 1.380649e-23
_C = 299792458.0
_CELL_M = 1.1e14
_SHAPE = (5, 6, 7)
_RADMC_REVISION = "669afb6063f8052c9d0f8a95e590a96afc3563a5"
_CAMERA_RTOL = 1e-5
_EQUILIBRIUM_CONTRAST_RTOL = 0.06
# Rounded coefficients from rtglobal_module.f90::bplanck, converted to SI.
_RADMC_PLANCK_PREFACTOR_SI = 1.47455e-50
_RADMC_PHOTON_TEMPERATURE_PER_HZ = 4.7989e-11
# dust_module.f90::read_dustkappa_file uses 2.9979e14 um/s.
# camera_module.f90::set_camera_frequencies uses exact c.
_RADMC_OPACITY_LIGHT_SPEED = 299790000.0


def _planck(frequency, temperature):
    return 2 * _H * frequency**3 / _C**2 / np.expm1((_H / _K) * frequency / temperature)


def _scene():
    xyz = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in _SHAPE], indexing="ij"), axis=-1)
    x, y, z = np.moveaxis(xyz, -1, 0)
    r2 = ((x + 0.24) / 0.65)**2 + ((y - 0.31) / 0.73)**2 + ((z + 0.17) / 0.88)**2
    ring = ((x - 0.45) / 0.54)**2 + ((y + 0.40) / 0.43)**2 + ((z - 0.54) / 0.44)**2
    density = 1.8e-15 * (0.24 + 0.10 * (1 + z) + 0.97 * np.exp(-r2) + 0.55 * np.exp(-ring))
    frequency = np.geomspace(_C / 0.006, _C / 10e-6, 72)
    # RADMC-3D constructs the frequency weights using the same trapezoidal rule.
    weights = np.empty_like(frequency)
    weights[1:-1] = 0.5 * (frequency[2:] - frequency[:-2])
    weights[[0, -1]] = 0.5 * np.diff(frequency)[[0, -1]]
    opacity = 0.42 * (frequency / (_C / 200e-6))**1.65 / (1 + (frequency / (_C / 35e-6))**1.65)
    external = 0.035 * _planck(frequency, 55.0) + _planck(frequency, 7.0)
    bands = np.array([np.argmin(abs(_C * 1e6 / frequency - wave)) for wave in (160.0, 350.0, 850.0)])
    return density, frequency, weights, opacity, external, bands


def _angular_rule(n_mu, n_phi, *, hemisphere=False):
    mu, weights = np.polynomial.legendre.leggauss(n_mu)
    if hemisphere:
        mu, weights = 0.5 * (mu + 1), 0.5 * weights
    phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    radius = np.sqrt(1 - mu[:, None]**2)
    mu_grid = np.broadcast_to(mu[:, None], (n_mu, n_phi))
    vectors = np.stack((radius * np.cos(phi), radius * np.sin(phi), mu_grid), axis=-1)
    return vectors.reshape(-1, 3), np.repeat(weights * 2 * np.pi / n_phi, n_phi)


def _write_radmc_scene(directory, density, frequency, opacity, external, photons, seed):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "amr_grid.inp").open("w", encoding="utf-8") as stream:
        stream.write("1\n0\n0\n0\n1 1 1\n" + " ".join(map(str, density.shape)) + "\n")
        for n in density.shape:
            np.savetxt(stream, (np.arange(n + 1) - 0.5 * n) * (_CELL_M * 100), fmt="%.17e")
    np.savetxt(
        directory / "dust_density.inp", (density * 1e-3).ravel(order="F"),
        header=f"1\n{density.size}\n1", comments="", fmt="%.17e",
    )
    # RADMC-3D expects ascending wavelength rather than ascending frequency.
    wavelength = (_C * 1e6 / frequency)[::-1]
    count = wavelength.size
    np.savetxt(directory / "wavelength_micron.inp", wavelength, header=str(count), comments="", fmt="%.17e")
    np.savetxt(
        directory / "external_source.inp", np.concatenate((wavelength, 1e3 * external[::-1])),
        header=f"2\n{count}", comments="", fmt="%.17e",
    )
    (directory / "dustopac.inp").write_text("2\n1\n======\n1\n0\nbenchmark\n------\n", encoding="utf-8")
    np.savetxt(
        directory / "dustkappa_benchmark.inp", np.column_stack((wavelength, 10 * opacity[::-1])),
        header=f"1\n{count}", comments="", fmt="%.17e",
    )
    (directory / "radmc3d.inp").write_text(
        f"nphot = {photons}\nscattering_mode_max = 0\niseed = {-seed}\nsetthreads = 1\n",
        encoding="utf-8",
    )


def _run_radmc(binary, directory, label, *arguments):
    log_path = directory / f"{label}.log"
    with log_path.open("w", encoding="utf-8") as output:
        result = subprocess.run([str(binary), *arguments], cwd=directory, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"RADMC-3D {label} process failed. See {log_path}")
    return log_path


def _temperature_file(path, shape):
    with path.open() as stream:
        format_number, count, species = (int(stream.readline()) for _ in range(3))
        if (format_number, count, species) != (1, int(np.prod(shape)), 1):
            raise RuntimeError(f"Unexpected RADMC-3D temperature header in {path}")
        result = np.loadtxt(stream).reshape(shape, order="F")
    if np.any(~np.isfinite(result) | (result <= 0)):
        raise RuntimeError(f"RADMC-3D returned invalid temperatures in {path}")
    return result


def _images_file(path, shape, wavelength):
    with path.open() as stream:
        header = int(stream.readline()), tuple(map(int, stream.readline().split())), int(stream.readline())
        if header != (1, shape, wavelength.size):
            raise RuntimeError(f"Unexpected RADMC-3D image header in {path}")
        pixel = np.fromstring(stream.readline(), sep=" ")
        if pixel.shape != (2,) or not np.allclose(pixel, _CELL_M * 100, rtol=1e-10):
            raise RuntimeError(f"Unexpected RADMC-3D image pixel size in {path}")
        actual_wavelength = np.array([float(stream.readline()) for _ in wavelength])
        if not np.allclose(actual_wavelength, wavelength, rtol=1e-11, atol=0):
            raise RuntimeError(f"Unexpected RADMC-3D image wavelengths in {path}")
        data = np.loadtxt(stream)
    if not np.all(np.isfinite(data)):
        raise RuntimeError(f"RADMC-3D returned invalid intensities in {path}")
    nx, ny = shape
    return data.reshape(wavelength.size, ny, nx).transpose(0, 2, 1) * 1e-3


def _radmc_reference(binary, directory, density, frequency, opacity, external, bands, photons, seeds):
    temperatures, images = [], []
    wavelength = _C * 1e6 / frequency[bands]
    nx, ny, _ = density.shape
    half_x, half_y = np.array((nx, ny)) * (_CELL_M * 100 / (2 * _RADMC_AU_CM))
    for seed in seeds:
        case = directory / f"seed-{seed}"
        _write_radmc_scene(case, density, frequency, opacity, external, photons, seed)
        temperature_file = case / "dust_temperature.dat"
        temperature_file.unlink(missing_ok=True)
        log = _run_radmc(binary, case, "mctherm", "mctherm")
        if not temperature_file.exists():
            raise RuntimeError(f"RADMC-3D did not produce a temperature file. See {log}")
        temperatures.append(_temperature_file(temperature_file, density.shape))
        np.savetxt(
            case / "camera_wavelength_micron.inp", wavelength,
            header=str(wavelength.size), comments="", fmt="%.17e",
        )
        image_file = case / "image.out"
        image_file.unlink(missing_ok=True)
        log = _run_radmc(
            binary, case, "image", "image", "loadlambda", "incl", "0", "phi", "0", "posang", "0",
            "npixx", str(nx), "npixy", str(ny), "zoomau",
            f"{-half_x:.17g}", f"{half_x:.17g}", f"{-half_y:.17g}", f"{half_y:.17g}",
            "truepix", "nostar", "norefine",
        )
        if not image_file.exists():
            raise RuntimeError(f"RADMC-3D did not produce an image. See {log}")
        images.append(_images_file(image_file, density.shape[:2], wavelength))
    return np.stack(temperatures), np.stack(images)


def _face_luminosities(density, temperature, frequency, weights, opacity, external, *,
                       angular_order=(4, 8), subpixels=2):
    """Integrate absorbed external and escaping thermal power over the box faces."""
    directions, solid_angle = _angular_rule(*angular_order, hemisphere=True)
    flux_weights = solid_angle * directions[:, 2]
    rho = density.reshape(-1)
    planck = _planck(frequency, temperature.reshape(-1, 1))
    absorbed = escaping = 0.0
    for axis in range(3):
        tangents = ((axis + 1) % 3, (axis + 2) % 3)
        offsets = [(np.arange(subpixels * density.shape[i]) + 0.5) * (_CELL_M / subpixels) for i in tangents]
        face_xy = np.stack(np.meshgrid(*offsets, indexing="ij"), axis=-1).reshape(-1, 2)
        area_per_ray = (_CELL_M / subpixels)**2
        target = np.empty((face_xy.shape[0], 3))
        target[:, tangents] = face_xy
        for side in (-1, 1):
            target[:, axis] = density.shape[axis] * _CELL_M if side > 0 else 0
            incident_to_target = np.empty_like(directions)
            incident_to_target[:, tangents] = directions[:, :2]
            incident_to_target[:, axis] = side * directions[:, 2]
            path = trace_cartesian_rays(
                density.shape, _CELL_M, target[None], incident_to_target[:, None],
            )
            accumulated = np.sum(path.length * rho[path.cell_index], axis=-1)[..., None] * opacity
            absorbed += area_per_ray * np.sum(
                flux_weights[:, None, None] * (-np.expm1(-accumulated)) * external * weights
            )
            brightness = np.zeros(accumulated.shape)
            for layer in range(path.length.shape[-1] - 1, -1, -1):
                cell = path.cell_index[..., layer]
                tau = (path.length[..., layer] * rho[cell])[..., None] * opacity
                brightness += (-np.expm1(-tau)) * (planck[cell] - brightness)
            escaping += area_per_ray * np.sum(flux_weights[:, None, None] * brightness * weights)
    return {"absorbed_external_w": absorbed, "escaping_thermal_w": escaping,
            "fractional_net_energy": (escaping - absorbed) / absorbed}


def _continuum_map(density, temperature, frequency, opacity, external, bands):
    def channel(nu, kappa, bg):
        return render_thermal_dust(
            nu, temperature, density, kappa, 0, jnp.zeros(3), _CELL_M,
            stokes_in=jnp.stack((bg, 0, 0, 0)),
        )[..., 0]

    return jax.vmap(channel)(frequency[bands], opacity[bands], external[bands])


def _explicit_lambda(paths, angular_weights, density, opacity):
    """Build an independent dense cell-to-cell transport matrix for the reference."""
    n_cells = density.size
    n_angles = angular_weights.size
    a = angular_weights / np.sum(angular_weights)
    indices, lengths = paths
    columns = density.reshape(-1)[indices] * lengths
    prefix = np.concatenate((np.zeros_like(columns[..., :1]), np.cumsum(columns[..., :-1], axis=-1)), axis=-1)
    target = np.broadcast_to(np.arange(n_cells)[None, :, None], indices.shape)
    exchange = np.zeros((opacity.size, n_cells, n_cells))
    transmitted = np.empty((opacity.size, n_cells))
    for index, kappa in enumerate(opacity):
        response = np.exp(-kappa * prefix) * -np.expm1(-kappa * columns)
        np.add.at(exchange[index], (target, indices), response * a.reshape(n_angles, 1, 1))
        transmitted[index] = a @ np.exp(-kappa * np.sum(columns, axis=-1))
    return exchange, transmitted


def _independent_temperature(paths, angular_weights, density, frequency, weights, opacity, external):
    exchange, transmitted = _explicit_lambda(paths, angular_weights, density, opacity)
    radiative_weight = weights * opacity
    incident = (radiative_weight * external) @ transmitted
    scale = np.dot(radiative_weight, external)
    theta = _H * frequency[:, None] / _K

    def balance(tem):
        source = _planck(frequency[:, None], tem[None])
        intensity = np.einsum("fij,fj->fi", exchange, source)
        return (radiative_weight @ (source - intensity) - incident) / scale

    def jacobian(tem):
        x = theta / tem[None]
        derivative = _planck(frequency[:, None], tem[None]) * x / (tem[None] * -np.expm1(-x))
        return (
            np.diag(radiative_weight @ derivative) - np.einsum("f,fij,fj->ij", radiative_weight, exchange, derivative)
        ) / scale

    solution = root(balance, np.full(density.size, 27.0), jac=jacobian, tol=1e-10)
    if not solution.success or np.max(np.abs(balance(solution.x))) > 1e-9:
        raise RuntimeError("Explicit Lambda reference failed its global energy solve")
    return solution.x.reshape(density.shape)


def _image_peak_error(actual, reference, scale):
    peak = np.max(np.abs(scale), axis=(-2, -1))
    return np.max(np.abs(actual - reference), axis=(-2, -1)) / peak


def _closed_form_camera(density, opacity, source, background, *, radmc_thin_step=False):
    """Sum cell contributions weighted by their foreground transmission."""
    tau = density * _CELL_M * opacity[:, None, None, None]
    foreground = np.concatenate((
        np.cumsum(tau[..., :0:-1], axis=-1)[..., ::-1], np.zeros_like(tau[..., :1]),
    ), axis=-1)
    emitted_fraction = -np.expm1(-tau)
    contribution = emitted_fraction * (source - background[:, None, None, None])
    if radmc_thin_step:
        # The first-order camera uses tau for the source contribution below
        # this cutoff, while retaining exp(-tau) for the incident intensity.
        contribution += np.where(tau <= 1e-4, (tau - emitted_fraction) * source, 0.0)
    return background[:, None, None] + np.sum(contribution * np.exp(-foreground), axis=-1)


def _fixed_temperature_camera(density, frequency, opacity, external, bands, mc_temperature, mc_images):
    def render(temperature, kappa, background):
        return np.asarray(_continuum_map(density, temperature, frequency, kappa, background, bands))

    raw_maps = np.stack([render(t, opacity, external) for t in mc_temperature])
    source_scale = _RADMC_PLANCK_PREFACTOR_SI / (2 * _H / _C**2)
    temperature_scale = (_H / _K) / _RADMC_PHOTON_TEMPERATURE_PER_HZ
    planck_matched_maps = np.stack([
        source_scale * render(t * temperature_scale, opacity, external / source_scale) for t in mc_temperature
    ])
    # The camera bands lie strictly inside the opacity table, where
    # dust_module.f90::find_dust_kappa_interpol interpolates linearly in frequency.
    table_frequency = (_RADMC_OPACITY_LIGHT_SPEED / _C) * frequency
    band_frequency = frequency[bands]
    if np.any((band_frequency <= table_frequency[0]) | (band_frequency >= table_frequency[-1])):
        raise ValueError("The camera audit requires bands inside the original RADMC-3D opacity table")
    vendor_opacity = opacity.copy()
    vendor_opacity[bands] = np.interp(band_frequency, table_frequency, opacity)
    vendor_matched_maps = np.stack([
        source_scale * render(t * temperature_scale, vendor_opacity, external / source_scale)
        for t in mc_temperature
    ])

    # Independent NumPy integral using unmodified cell temperatures and
    # explicit Planck functions. The signed difference predicts the raw
    # camera residual without any pixel values from RADMC-3D or JAXPolRT.
    nu = band_frequency[:, None, None, None]
    background = external[bands]
    physical_formal = np.stack([
        _closed_form_camera(density, opacity[bands], _planck(nu, t), background)
        for t in mc_temperature
    ])
    vendor_formal = np.stack([
        _closed_form_camera(
            density, vendor_opacity[bands],
            _RADMC_PLANCK_PREFACTOR_SI * nu**3 / np.expm1(_RADMC_PHOTON_TEMPERATURE_PER_HZ * nu / t),
            background, radmc_thin_step=True,
        ) for t in mc_temperature
    ])
    scales = mc_images - background[:, None, None]
    errors = {
        "unmatched_vendor_conventions": _image_peak_error(raw_maps, mc_images, scales),
        "matching_planck_only": _image_peak_error(planck_matched_maps, mc_images, scales),
        "matching_planck_and_opacity_lookup": _image_peak_error(vendor_matched_maps, mc_images, scales),
        "exact_si_camera_integral": _image_peak_error(raw_maps, physical_formal, scales),
        "vendor_camera_integral": _image_peak_error(vendor_formal, mc_images, scales),
    }
    observed_residual = raw_maps - mc_images
    predicted_residual = physical_formal - vendor_formal
    errors["predicted_signed_raw_residual"] = _image_peak_error(observed_residual, predicted_residual, scales)
    return vendor_opacity[bands], errors, observed_residual, predicted_residual


def benchmark(directory, density, frequency, spectral_weights, opacity, external, bands,
              mc_temperature, mc_images, mc_seconds, photons, seeds, *, strict_raw_camera=False):
    direction, weights = _angular_rule(6, 12)
    paths = cell_center_ray_paths(density.shape, _CELL_M, direction)
    coarse_direction, coarse_weights = _angular_rule(4, 8)
    coarse_paths = cell_center_ray_paths(density.shape, _CELL_M, coarse_direction)

    def temperature(parameters, rule, ray_paths):
        return solve_dust_equilibrium(
            frequency, spectral_weights, opacity, density * jnp.exp(parameters[0]), rule, ray_paths,
            external * jnp.exp(parameters[1]), initial_temperature_k=25.0,
            tolerance=5e-9,
        )

    nominal = jnp.zeros(2, dtype=jnp.float64)
    start = perf_counter()
    fine = jax.jit(lambda p: temperature(p, weights, paths))(nominal)
    fine.temperature_k.block_until_ready()
    fine_seconds = perf_counter() - start
    coarse_model = jax.jit(lambda p: temperature(p, coarse_weights, coarse_paths).temperature_k)
    coarse = np.asarray(coarse_model(nominal))
    fitted = np.asarray(fine.temperature_k)
    average_mc = np.mean(mc_temperature, axis=0)
    map_jax = np.asarray(_continuum_map(density, fine.temperature_k, frequency, opacity, external, bands))
    map_mc = np.mean(mc_images, axis=0)
    contrast_mc = map_mc - external[bands, None, None]
    vendor_opacity, camera_errors, observed_residual, predicted_residual = _fixed_temperature_camera(
        density, frequency, opacity, external, bands, mc_temperature, mc_images,
    )
    camera_pass = {name: bool(error.max() < _CAMERA_RTOL) for name, error in camera_errors.items()}
    prediction_error = _image_peak_error(observed_residual, predicted_residual, predicted_residual)

    perturbation = np.array([0.69, -0.35])
    _, tangent = jax.jvp(coarse_model, (nominal,), (jnp.asarray(perturbation),))
    step = 2e-4
    reference_t = []
    for sign in (-1, 1):
        log_density, log_boundary = sign * step * perturbation
        reference_t.append(_independent_temperature(
            coarse_paths, coarse_weights, density * np.exp(log_density), frequency,
            spectral_weights, opacity, external * np.exp(log_boundary),
        ))
    finite_difference = (reference_t[1] - reference_t[0]) / (2 * step)
    gradient_error = np.linalg.norm(tangent - finite_difference) / np.linalg.norm(finite_difference)
    independent_coarse = _independent_temperature(
        coarse_paths, coarse_weights, density, frequency, spectral_weights, opacity, external,
    )
    coarse_reference_error = np.max(np.abs(independent_coarse - coarse)) / np.max(independent_coarse)
    energy = {}
    for name, state in (("jax_72_directions", fitted), ("radmc3d_seed_mean", average_mc)):
        energy[name] = _face_luminosities(
            density, state, frequency, spectral_weights, opacity, external, angular_order=(6, 12), subpixels=3,
        )
        energy[name]["coarse_fractional_net_energy"] = _face_luminosities(
            density, state, frequency, spectral_weights, opacity, external,
        )["fractional_net_energy"]

    temperature_error = np.abs(fitted - average_mc)
    map_error = _image_peak_error(map_jax, map_mc, contrast_mc)
    temperature_noise = np.std(mc_temperature, axis=0, ddof=1) / np.sqrt(len(seeds))
    image_noise = np.std(mc_images, axis=0, ddof=1) / np.sqrt(len(seeds))
    contrast_peak = np.max(np.abs(contrast_mc), axis=(1, 2))
    report = {
        "jax": jax.__version__, "backend": jax.default_backend(), "dtype": str(fine.temperature_k.dtype),
        "radmc_revision": _RADMC_REVISION, "photons_per_seed": photons, "seeds": list(seeds),
        "fixture": {
            "grid_shape": list(density.shape), "cell_size_m": _CELL_M, "frequency_count": frequency.size,
            "deterministic_angles": weights.size, "coarse_angles": coarse_weights.size,
            "map_wavelengths_micron": (_C * 1e6 / frequency[bands]).tolist(),
            "peak_axial_tau_at_warm_spectrum_peak": float(np.max(density.sum(axis=-1)) * _CELL_M
                                                         * opacity[np.argmax(external)]),
        },
        "convergence": {
            "iterations": int(fine.iterations),
            "relative_cell_energy_error_max": float(np.max(fine.relative_energy_error)),
            "jax_temperature_k_range": [float(fitted.min()), float(fitted.max())],
            "radmc_seed_mean_temperature_k_range": [float(average_mc.min()), float(average_mc.max())],
            "temperature_max_difference_k": float(temperature_error.max()),
            "temperature_rms_error_k": float(np.sqrt(np.mean(temperature_error**2))),
            "radmc_temperature_mc_standard_error_k_rms": float(np.sqrt(np.mean(temperature_noise**2))),
            "temperature_angle_refinement_max_difference_k": float(np.max(np.abs(fitted - coarse))),
            "temperature_relative_error_same_geometry_explicit_lambda": float(coarse_reference_error),
            "relative_directional_derivative_error_explicit_lambda_fd": float(gradient_error),
        },
        "observables": {
            "contrast_peak_normalized_image_error": map_error.tolist(),
            "radmc_mc_image_standard_error_rms_over_peak": (
                np.sqrt(np.mean(image_noise**2, axis=(1, 2))) / contrast_peak
            ).tolist(),
            "radmc_image_error_when_using_radmc_temperatures": float(
                camera_errors["unmatched_vendor_conventions"].max()
            ),
            "radmc_image_error_with_matching_planck_constants": float(camera_errors["matching_planck_only"].max()),
            "radmc_image_error_with_matching_planck_and_opacity_lookup": float(
                camera_errors["matching_planck_and_opacity_lookup"].max()
            ),
            "radmc_camera_opacity_relative_shift": (vendor_opacity / opacity[bands] - 1).tolist(),
            "camera_max_error_over_contrast_peak_per_band": {
                name: error.max(axis=0).tolist() for name, error in camera_errors.items()
            },
            "camera_crosscheck_at_1e-5": camera_pass,
            "unexplained_fraction_of_predicted_camera_residual_per_band": prediction_error.max(axis=0).tolist(),
            "surface_energy_budget": energy,
            "jax_temperature_seconds_first_call": fine_seconds, "radmc_three_runs_seconds": mc_seconds,
        },
    }
    historical_checks = {
        "radmc_continuum_contrast_agreement": bool(
            map_error.max() < _EQUILIBRIUM_CONTRAST_RTOL and camera_pass["unmatched_vendor_conventions"]
        ),
    }
    checks = {
        "nontrivial_external_shielding": bool(np.ptp(fitted) > 0.8),
        "converged_energy_equilibrium": bool(fine.converged and np.max(fine.relative_energy_error) < 1e-8),
        "explicit_lambda_agreement": bool(coarse_reference_error < 2e-8 and gradient_error < 2e-5),
        "radmc_temperature_agreement": bool(temperature_error.max() < 0.30),
        "radmc_equilibrium_continuum_contrast_agreement": bool(map_error.max() < _EQUILIBRIUM_CONTRAST_RTOL),
        "physical_camera_closed_form_agreement": camera_pass["exact_si_camera_integral"],
        "source_derived_vendor_camera_agreement": (
            camera_pass["matching_planck_and_opacity_lookup"] and camera_pass["vendor_camera_integral"]
        ),
        "source_derived_camera_residual_agreement": bool(
            camera_pass["predicted_signed_raw_residual"] and prediction_error.max() < _CAMERA_RTOL
        ),
        "surface_energy_balance": bool(max(abs(value["fractional_net_energy"]) for value in energy.values()) < 0.015),
    }
    report["checks"] = checks
    report["historical_checks"] = historical_checks
    (directory / "dust_equilibrium_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(directory / "dust_equilibrium_arrays.npz", density=density, frequency_hz=frequency,
                        kappa_abs_m2_kg=opacity, external_intensity_si=external, jax_temperature_k=fitted,
                        radmc_temperature_k=mc_temperature, jax_images_si=map_jax, radmc_images_si=mc_images,
                        fixed_temperature_camera_residual_si=observed_residual,
                        predicted_fixed_temperature_camera_residual_si=predicted_residual)
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("M16 acceptance check failed")
    if strict_raw_camera and not all(historical_checks.values()):
        raise SystemExit("M16 historical raw camera acceptance check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radmc3d", default="radmc3d", help="RADMC-3D executable")
    parser.add_argument("--photons", type=int, default=1_500_000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--strict-raw-camera", action="store_true", help="also enforce the original raw fixed-temperature camera gate",
    )
    args = parser.parse_args()
    if args.photons < 1:
        raise ValueError("--photons must be positive")
    binary = shutil.which(args.radmc3d)
    if binary is None:
        raise FileNotFoundError(f"RADMC-3D executable not found: {args.radmc3d}")
    jax.config.update("jax_enable_x64", True)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    density, frequency, spectral_weights, opacity, external, bands = _scene()
    seeds = (743, 3473, 6719)
    mc_start = perf_counter()
    mc_temperature, mc_images = _radmc_reference(
        Path(binary).resolve(), directory, density, frequency, opacity, external, bands, args.photons, seeds,
    )
    mc_seconds = perf_counter() - mc_start
    benchmark(directory, density, frequency, spectral_weights, opacity, external, bands,
              mc_temperature, mc_images, mc_seconds, args.photons, seeds, strict_raw_camera=args.strict_raw_camera)


if __name__ == "__main__":
    main()
