"""Prepared geometry and continuum transport for configured illumination."""

from dataclasses import dataclass

from jax import checkpoint, lax
import jax.numpy as jnp
import numpy as np

from .cartesian_rays import RayPaths, cell_center_ray_paths
from .dust import planck_nu
from .illumination import blackbody_spectral_luminosity, point_source_flux, prepare_point_source_paths
from .illumination_boundary import (
    prepare_camera_boundary_samples,
    prepare_volume_boundary_samples,
    sample_boundary_intensity,
)
from .illumination_camera import prepare_stellar_camera, render_stellar_camera
from .illumination_input import load_illumination_inputs
from .rayleigh_cartesian import rayleigh_point_source_moments, render_rayleigh_cartesian, solve_rayleigh_cartesian


ILLUMINATION_FIELDS = (
    "illumination_boundary_intensity", "illumination_kappa_abs_m2_kg", "illumination_kappa_sca_m2_kg",
    "illumination_source_luminosity_w_hz", "illumination_source_positions_m", "illumination_temperature_k",
)


@dataclass(frozen=True, eq=False)
class _IlluminationView:
    camera: object
    boundary: object
    stars: object
    boundary_active: bool


@dataclass(frozen=True, eq=False)
class _PreparedIllumination:
    model: object
    observation: object
    inputs: object
    shape: tuple[int, int, int]
    spacing: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    paths: RayPaths
    stars: object
    positions: np.ndarray
    volume_boundary: object
    boundary_angles: np.ndarray | None
    boundary_shape: tuple[int, ...] | None
    views: tuple[_IlluminationView, ...]


def _prepare_illumination(model, observation, fields, shape, spacing, cameras):
    inputs = load_illumination_inputs(model)
    if model.directions is None:
        directions = np.concatenate((np.eye(3), -np.eye(3)))
        weights = np.full(6, 4 * np.pi / 6)
    else:
        directions, weights = np.asarray(model.directions), np.asarray(model.weights_sr)
    paths = cell_center_ray_paths(shape, spacing, directions)
    positions = np.asarray(fields.get("illumination_source_positions_m", inputs.source_positions_m))
    if positions.shape == (3,):
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("illumination_source_positions_m must have shape (source, 3) with finite coordinates")
    if positions.shape[0] != len(inputs.source_positions_m) and "illumination_source_luminosity_w_hz" not in fields:
        raise ValueError("supply illumination_source_luminosity_w_hz for the new source positions")
    stars = prepare_point_source_paths(shape, spacing, positions, grid_origin_m=model.grid_origin_m) if len(positions) else None
    boundary = fields.get("illumination_boundary_intensity", inputs.boundary_intensity)
    boundary_shape = None if boundary is None else np.shape(boundary)
    volume_boundary = boundary_angles = None
    beam = model.boundary_direction
    threshold = None if beam is None else np.cos(np.deg2rad(model.boundary_half_angle_deg))
    if beam is not None:
        if boundary_shape is None:
            raise ValueError("directional illumination requires a boundary file or illumination_boundary_intensity")
        # Geometry uses FP64. Include nominally tangential samples even
        # when roundoff in the cosine or dot product falls a few ULP short.
        threshold = max(-1.0, threshold - 8 * np.finfo(np.float64).eps)
        boundary_angles = directions @ beam >= threshold
        if not boundary_angles.any():
            raise ValueError("no angular ordinate samples the illumination beam; refine illumination.directions")
    if boundary_shape is not None:
        if len(boundary_shape) != 4 or boundary_shape[:2] != (len(model.frequencies_hz), 6) or min(boundary_shape[2:]) < 1:
            raise ValueError("illumination_boundary_intensity must have shape (frequency, 6, nu, nv)")
        volume_boundary = prepare_volume_boundary_samples(shape, spacing, directions, boundary_shape[2:])
    views = tuple(
        _IlluminationView(
            camera,
            prepare_camera_boundary_samples(camera, boundary_shape[2:]) if boundary_shape is not None else None,
            prepare_stellar_camera(camera, positions, grid_origin_m=model.grid_origin_m) if stars is not None else None,
            bool(beam is None or camera.basis[2] @ beam >= threshold),
        ) for camera in cameras
    )
    return _PreparedIllumination(
        model, observation, inputs, shape, spacing, directions, weights, paths, stars, positions.copy(),
        volume_boundary, boundary_angles, boundary_shape, views,
    )


def _band_grid(array, frequency, density, name):
    array = jnp.asarray(array, dtype=density.dtype)
    if array.shape == frequency.shape:
        array = array.reshape((-1, 1, 1, 1))
    shape = (*frequency.shape, *density.shape)
    try:
        return jnp.broadcast_to(array, shape)
    except ValueError as error:
        raise ValueError(f"{name} must broadcast to {shape}") from error


def _diffuse_camera(view, absorption, scattering, thermal, moments, incident, batch):
    camera = view.camera
    dtype = absorption.dtype
    nx, ny, subpixels, segments = camera.paths.length.shape
    count = nx * ny
    batch = min(count, batch)
    padding = (-count) % batch

    def tiles(value, tail):
        flat = jnp.asarray(value).reshape(count, *tail)
        return jnp.pad(flat, ((0, padding), *((0, 0),) * len(tail))).reshape(-1, batch, *tail)

    indices = tiles(camera.paths.cell_index, (subpixels, segments))
    lengths = tiles(camera.paths.length, (subpixels, segments)).astype(dtype)
    incident_tiles = None if incident is None else tiles(incident, (subpixels,))
    photon = jnp.asarray(camera.basis[2], dtype=dtype)
    sky_x = jnp.asarray(camera.basis[0], dtype=dtype)

    def render_tile(data):
        index, length, background = data
        absolute, contrast = render_rayleigh_cartesian(
            absorption, scattering, thermal, moments, photon, RayPaths(index, length),
            incident_intensity=background, sky_x=sky_x, return_contrast=True,
        )
        return absolute.mean(axis=-2), contrast.mean(axis=-2)

    absolute, contrast = lax.map(checkpoint(render_tile), (indices, lengths, incident_tiles))
    return tuple(value.reshape(-1, 4)[:count].reshape(nx, ny, 4) for value in (absolute, contrast))


def _render_illumination(model, fields, density, prepared, *, include_mean_intensity=False):
    inputs, dtype = prepared.inputs, density.dtype
    frequency = jnp.asarray(model.frequencies_hz, dtype=dtype)

    def material(name):
        configured = getattr(model, name)
        default = getattr(inputs, name) if configured is None else configured
        key = f"illumination_{name}"
        return density * _band_grid(fields.get(key, default), frequency, density, key)

    absorption = material("kappa_abs_m2_kg")
    scattering = material("kappa_sca_m2_kg")
    temperature = fields.get("illumination_temperature_k", fields.get("dust_temperature_k", fields.get(
        "temperature_k", model.temperature_k,
    )))
    temperature = jnp.broadcast_to(jnp.asarray(temperature, dtype=dtype), density.shape)
    boundary = fields.get("illumination_boundary_intensity", inputs.boundary_intensity)
    if (None if boundary is None else np.shape(boundary)) != prepared.boundary_shape:
        raise ValueError("rebuild illumination geometry after changing the boundary array shape")
    boundary = None if boundary is None else jnp.asarray(boundary, dtype=dtype)
    count = 0 if prepared.stars is None else prepared.stars.distance_m.shape[0]
    luminosity = fields.get("illumination_source_luminosity_w_hz")
    if luminosity is None:
        luminosity = jnp.asarray(inputs.source_spectral_luminosity_w_hz, dtype=dtype)
        if count:
            luminosity += blackbody_spectral_luminosity(
                frequency, jnp.asarray(inputs.source_temperatures_k, dtype=dtype),
                jnp.asarray(inputs.source_radii_m, dtype=dtype),
            )
    luminosity = jnp.asarray(luminosity, dtype=dtype)
    if luminosity.shape != (frequency.size, count):
        raise ValueError(f"illumination_source_luminosity_w_hz must have shape ({frequency.size}, {count})")
    batch = 64 if prepared.observation.oblique is None else prepared.observation.oblique.ray_batch_size
    directions = jnp.asarray(prepared.directions, dtype=dtype)
    weights = jnp.asarray(prepared.weights, dtype=dtype)
    paths = RayPaths(prepared.paths.cell_index, jnp.asarray(prepared.paths.length, dtype=dtype))
    stars = prepared.stars
    if stars is not None:
        stars = stars._replace(
            length=jnp.asarray(stars.length, dtype=dtype), distance_m=jnp.asarray(stars.distance_m, dtype=dtype),
            directions=jnp.asarray(stars.directions, dtype=dtype),
        )
    boundary_angles = prepared.boundary_angles

    def band(data):
        nu, alpha, sigma, power, faces = data
        thermal = planck_nu(nu, temperature)
        extinction = alpha + sigma
        direct_mean = jnp.zeros_like(density)
        direct_moments = None
        if stars is not None:
            flux = point_source_flux(power[None], extinction, stars)[0]
            direct_mean = flux.sum(axis=0) / (4 * jnp.pi)
            direct_moments = rayleigh_point_source_moments(flux, stars.directions)
        incoming = None if faces is None else sample_boundary_intensity(faces, prepared.volume_boundary)
        if boundary_angles is not None:
            incoming = jnp.where(jnp.asarray(boundary_angles)[:, None], incoming, 0)
        solution = solve_rayleigh_cartesian(
            alpha, sigma, thermal, directions, weights, paths,
            incident_intensity=incoming, direct_moments=direct_moments,
        )
        # The trace of the angular coherency is the scalar angle-averaged
        # Stokes I, including the direct radiation already in the moments.
        mean_intensity = solution.moments[..., :3].sum(axis=-1) if include_mean_intensity else None
        views = []
        for view in prepared.views:
            incident = None if faces is None or not view.boundary_active else sample_boundary_intensity(faces, view.boundary)
            diffuse, contrast = _diffuse_camera(view, alpha, sigma, thermal, solution.moments, incident, batch)
            background = jnp.zeros_like(diffuse)
            if incident is not None:
                background = background.at[..., 0].set(incident.mean(axis=-1))
            direct = jnp.zeros_like(diffuse) if view.stars is None else render_stellar_camera(
                power[None], extinction, view.stars,
            )[0].astype(dtype)
            views.append({
                "illumination_iquv": diffuse + direct,
                "illumination_diffuse_iquv": diffuse,
                "illumination_direct_iquv": direct,
                "illumination_boundary_iquv": background,
                "illumination_contrast_iquv": contrast + direct,
            })
        return direct_mean, mean_intensity, solution.relative_residual, solution.converged, tuple(views)

    direct_mean, mean, residual, converged, views = lax.map(
        checkpoint(band), (frequency, absorption, scattering, luminosity, boundary),
    )
    scene = {
        "illumination_frequency_hz": frequency,
        "illumination_direct_mean_intensity": direct_mean,
        "illumination_relative_residual": residual,
        "illumination_converged": converged,
    }
    if include_mean_intensity:
        scene["illumination_mean_intensity"] = mean
    return scene, views
