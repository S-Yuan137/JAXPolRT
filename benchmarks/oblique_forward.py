"""Check oblique Stokes transfer against independent voxel intersections on CATS."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cats import BOLTZMANN_CONSTANT, CATS_CROP, CELL_LENGTH, LIGHT_SPEED, PLANCK_CONSTANT, load_crop
from jaxpolrt import config_from_mapping, prepare_forward_camera, render_forward


SHAPE = (6, 5, 7)
LOS = (1.0, -0.6, 0.47)
SKY_UP = (0.0, 0.0, 1.0)
PIXEL_M = (0.9 * CELL_LENGTH, 0.9 * CELL_LENGTH)
IMAGE_SHAPE = (10, 11)
SUBPIXELS = 2
DUST_FREQUENCY_HZ = 353.0e9
LINE_REST_HZ = 1.667359e9
LINE_SIGMA_M_S = 95.0
ZEEMAN_HZ_T = 9.81e9
LINE_VELOCITY_M_S = np.linspace(-1900.0, 1900.0, 51)
BACKGROUND_K = 2.725


def _sky_basis():
    receding = np.asarray(LOS) / np.linalg.norm(LOS)
    sky_y = SKY_UP - np.dot(SKY_UP, receding) * receding
    sky_y /= np.linalg.norm(sky_y)
    photon = -receding
    return np.stack((np.cross(sky_y, photon), sky_y, photon))


def _independent_segments(basis, subpixels):
    """Intersect each ray with every voxel and sort by physical distance."""
    half_extent = np.asarray(SHAPE) * (CELL_LENGTH / 2)
    lower = np.indices(SHAPE).reshape(3, -1).T * CELL_LENGTH - half_extent
    upper = lower + CELL_LENGTH
    coordinates = [
        (np.arange(size * subpixels) + 0.5) * (spacing / subpixels) - size * spacing / 2
        for size, spacing in zip(IMAGE_SHAPE, PIXEL_M)
    ]
    sky_x, sky_y = np.meshgrid(*coordinates, indexing="ij")
    start = sky_x.ravel()[:, None] * basis[0] + sky_y.ravel()[:, None] * basis[1]
    # All three components in this test are nonzero. The ray parameter
    # increases from the observer into the cloud, in metres.
    plane = (np.stack((lower, upper))[:, None, :, :] - start[None, :, None, :]) / -basis[2]
    entry = plane.min(axis=0).max(axis=-1)
    exit_ = plane.max(axis=0).min(axis=-1)
    length = np.maximum(exit_ - entry, 0.0)
    active = length > 1e-13 * CELL_LENGTH
    order = np.argsort(np.where(active, -entry, np.inf), axis=-1)
    order = order[:, :int(active.sum(axis=-1).max())]
    return order, np.take_along_axis(np.where(active, length, 0.0), order, axis=-1)


def _pixel_average(values, subpixels):
    fine_shape = (IMAGE_SHAPE[0], subpixels, IMAGE_SHAPE[1], subpixels)
    return values.reshape(values.shape[0], *fine_shape, values.shape[-1]).mean(axis=(2, 4))


def _planck(frequency, temperature):
    return (2 * PLANCK_CONSTANT * frequency**3 / LIGHT_SPEED**2) / np.expm1(
        PLANCK_CONSTANT * frequency / (BOLTZMANN_CONSTANT * temperature)
    )


def _trace(eta, frequency, temperature, order, lengths):
    """Independent matrix spectral decomposition in each homogeneous voxel."""
    matrix = eta[..., 0, None, None] * np.eye(4)
    matrix[..., 0, 1:] = eta[..., 1:]
    matrix[..., 1:, 0] = eta[..., 1:]
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    state = np.zeros((frequency.size, order.shape[0], 4))
    state[..., 0] = _planck(frequency, BACKGROUND_K)[:, None]
    source = _planck(frequency[:, None], temperature)
    for indices, distance in zip(order.T, lengths.T):
        rotation = eigenvectors[:, indices, :, :]
        equilibrium = source[:, indices]
        relative = state.copy()
        relative[..., 0] -= equilibrium
        modes = np.einsum("...ij,...i->...j", rotation, relative)
        modes *= np.exp(-eigenvalues[:, indices, :] * distance[:, None])
        state = np.einsum("...ij,...j->...i", rotation, modes)
        state[..., 0] += equilibrium
    return _pixel_average(state, SUBPIXELS)


def _reference(fields, settings, basis, order, lengths):
    density = fields["density"].ravel()
    field = fields["magnetic_field"].reshape(-1, 3) @ basis.T
    velocity = fields["velocity"].reshape(-1, 3) @ -basis[2]
    b_norm = np.linalg.norm(field, axis=-1)
    bx, by, bz = (field / np.where(b_norm > 0, b_norm, 1.0)[:, None]).T
    continuum = settings["dust"]
    dust_i = density * continuum["kappa_i_m2_kg"]
    dust_p = -density * continuum["kappa_p_m2_kg"] * continuum["alignment"]
    dust = np.array([dust_i, dust_p * (bx**2 - by**2), 2 * dust_p * bx * by, np.zeros_like(dust_i)]).T[None]

    line = settings["zeeman"]
    width = LINE_REST_HZ * LINE_SIGMA_M_S / LIGHT_SPEED
    detuning = (velocity - LINE_VELOCITY_M_S[:, None]) * (LINE_REST_HZ / LIGHT_SPEED)
    # Convert the receding-positive public coefficient to photon-frame Bz.
    splitting = -ZEEMAN_HZ_T * b_norm

    def gaussian(offset):
        return np.exp(-0.5 * (offset / width)**2) / (width * np.sqrt(2 * np.pi))

    pi = gaussian(detuning)
    plus, minus = gaussian(detuning + splitting), gaussian(detuning - splitting)
    average = (plus + minus) / 2
    linear = (pi - average) / 2
    zeeman = np.stack([
        average + linear * (1 - bz**2), linear * (bx**2 - by**2),
        linear * (2 * bx * by), (plus - minus) * (bz / 2),
    ], axis=-1) * (density * line["integrated_extinction_hz_m2_kg"])[None, :, None]
    frequency = LINE_REST_HZ * (1 - LINE_VELOCITY_M_S / LIGHT_SPEED)
    spectra = {
        "dust": _trace(dust, np.array([DUST_FREQUENCY_HZ]), fields["dust_temperature_k"].ravel(), order, lengths),
        "zeeman": _trace(zeeman, frequency, fields["gas_temperature_k"].ravel(), order, lengths),
    }
    depths = [
        float(np.max(np.sum(opacity[:, order, 0] * lengths, axis=-1)))
        for opacity in (dust, zeeman)
    ]
    return spectra, depths


def _physical_scene(path):
    crop = load_crop(path)
    if any(n < k for n, k in zip(crop[0].shape, SHAPE)):
        raise ValueError(f"CATS input must contain at least {SHAPE} cells")
    region = tuple(slice((n - k) // 2, (n - k) // 2 + k) for n, k in zip(crop[0].shape, SHAPE))
    density, field, velocity = (array[region] for array in crop)
    depth = (np.indices(SHAPE)[0] + 0.5) / SHAPE[0]
    fields = {
        "density": density, "magnetic_field": field, "velocity": velocity,
        "dust_temperature_k": 12 + 14 * depth,
        "gas_temperature_k": 8 + 15 * depth,
    }
    opacity = 0.8 / (density.max() * CELL_LENGTH)
    width = LINE_REST_HZ * LINE_SIGMA_M_S / LIGHT_SPEED
    settings = {
        "input": {"cell_size_m": CELL_LENGTH},
        "dust": {
            "kappa_i_m2_kg": opacity, "kappa_p_m2_kg": opacity * 0.24,
            "alignment": 0.85, "background_temperature_k": BACKGROUND_K,
        },
        "zeeman": {
            "rest_frequency_hz": LINE_REST_HZ, "coefficient_hz_per_t": ZEEMAN_HZ_T,
            "sigma_velocity_m_s": LINE_SIGMA_M_S, "background_temperature_k": BACKGROUND_K,
            "integrated_extinction_hz_m2_kg": 2 * opacity * width * np.sqrt(2 * np.pi),
        },
        "observation": {
            "oblique": {
                "los_direction": LOS, "sky_up": SKY_UP, "pixel_size_m": PIXEL_M,
                "image_shape": IMAGE_SHAPE, "subpixels": SUBPIXELS, "ray_batch_size": 13,
                "column_density": True,
            },
            "dust_frequencies_hz": [DUST_FREQUENCY_HZ],
            "line_velocity_min_m_s": float(LINE_VELOCITY_M_S[0]),
            "line_velocity_max_m_s": float(LINE_VELOCITY_M_S[-1]),
            "line_channels": LINE_VELOCITY_M_S.size,
        },
    }
    return fields, settings


def _perturb(fields, delta, xp):
    return {
        **fields,
        "density": fields["density"] * xp.exp(0.23 * delta),
        "magnetic_field": fields["magnetic_field"] * xp.exp(0.17 * delta),
        "velocity": fields["velocity"] + delta * xp.asarray((11.0, -16.0, 6.0)),
        "dust_temperature_k": fields["dust_temperature_k"] * xp.exp(-0.15 * delta),
        "gas_temperature_k": fields["gas_temperature_k"] * xp.exp(0.11 * delta),
    }


def benchmark(path):
    fields, settings = _physical_scene(path)
    config = config_from_mapping(settings)
    geometry = prepare_forward_camera(config, fields)
    basis = _sky_basis()
    np.testing.assert_allclose(geometry.camera.basis, basis, atol=2e-15, rtol=0)
    assert np.all(np.abs(basis[:2]) @ SHAPE < np.asarray(IMAGE_SHAPE) * 0.9)
    order, length = _independent_segments(basis, SUBPIXELS)
    reference, depths = _reference(fields, settings, basis, order, length)
    step = 2e-4
    plus, _ = _reference(_perturb(fields, step, np), settings, basis, order, length)
    minus, _ = _reference(_perturb(fields, -step, np), settings, basis, order, length)

    @jax.jit
    def render(delta):
        return render_forward(config, _perturb(fields, delta, jnp), camera=geometry)

    actual, tangent = jax.jvp(render, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    errors, tangent_errors = {}, {}
    for name in reference:
        boundary = actual[f"{name}_boundary_iquv"][:, None, None, :]
        nstokes = 3 if name == "dust" else 4
        peak = np.max(np.abs(reference[name][..., :nstokes] - boundary[..., :nstokes]), axis=(0, 1, 2))
        delta = actual[f"{name}_iquv"][..., :nstokes] - reference[name][..., :nstokes]
        errors[name] = np.max(np.abs(delta) / peak, axis=(0, 1, 2)).tolist()
        finite = (plus[name] - minus[name])[..., :nstokes] / (2 * step * peak)
        directional = tangent[f"{name}_iquv"][..., :nstokes] / peak
        tangent_errors[name] = float(np.linalg.norm(directional - finite) / np.linalg.norm(finite))

    column = np.asarray(actual["column_density_kg_m2"])
    mass = fields["density"].sum() * CELL_LENGTH**3
    mass_error = float(abs(column.sum() * np.prod(PIXEL_M) / mass - 1))
    quadrature = {}
    for count in (1, 2, 4, 8):
        indices, distances = _independent_segments(basis, count)
        line_column = np.sum(fields["density"].ravel()[indices] * distances, axis=-1)
        average = _pixel_average(line_column[None, :, None], count)[0, ..., 0]
        quadrature[count] = {
            "absolute_mass_error": float(abs(average.sum() * np.prod(PIXEL_M) / mass - 1)),
            "column_peak_normalized_error": float(np.max(np.abs(column - average)) / column.max()),
        }
    checks = {
        "supports_nontrivial_optical_depths": min(depths) > 1,
        "matches_independent_ordered_transfer": max(map(max, errors.values())) < 2e-7,
        "matches_independent_directional_derivatives": max(tangent_errors.values()) < 2e-6,
        "conserves_full_aperture_mass": mass_error < 1e-13,
        "midpoint_column_error_decreases_under_refinement": (
            quadrature[8]["column_peak_normalized_error"] < quadrature[1]["column_peak_normalized_error"]
        ),
    }
    return {
        "jax": jax.__version__, "backend": jax.default_backend(), "crop": path.name, "grid_shape": SHAPE,
        "los_direction": LOS, "subpixels_per_axis": SUBPIXELS, "image_shape": IMAGE_SHAPE,
        "peak_optical_depth": dict(zip(reference, depths)), "peak_normalized_stokes_error": errors,
        "directional_derivative_relative_error": tangent_errors, "conservative_mass_relative_error": mass_error,
        "midpoint_quadrature_column": quadrature, "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark(args.crop)
    output = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    if not all(report["checks"].values()):
        raise SystemExit("Oblique forward checks failed")


if __name__ == "__main__":
    main()
