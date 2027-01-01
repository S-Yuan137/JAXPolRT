"""Prepared geometry and continuum transport for configured illumination."""

from dataclasses import dataclass
from functools import cached_property

from jax import Array, checkpoint, lax
from jax.core import Tracer
import jax.numpy as jnp
import numpy as np

from ._parallel import map_tiles, pixel_tiles
from .aligned_cartesian import (
    aligned_cartesian_sources,
    aligned_point_sources,
    render_aligned_rays,
    render_aligned_stellar_camera,
    solve_aligned_cartesian,
)
from .aligned_optics import _relative_phase, prepare_aligned_material
from .cartesian_rays import RayPaths, cell_center_ray_paths
from .dust import planck_nu
from .illumination import (
    blackbody_spectral_luminosity,
    point_source_flux,
    point_source_flux_blocked,
    point_source_rayleigh_blocked,
    prepare_point_source_paths,
    prepare_point_source_positions,
)
from .illumination_boundary import (
    prepare_camera_boundary_samples,
    prepare_volume_boundary_samples,
    sample_boundary_intensity,
)
from .illumination_camera import prepare_stellar_camera, render_stellar_camera
from .illumination_input import (
    ALIGNED_OPTICAL_FIELDS,
    AlignedOpticalInputs,
    _is_real_dtype,
    _valid_grain_frame,
    aligned_grain_frame,
    broadcast_aligned_optics,
    load_illumination_inputs,
    prepare_aligned_optical_inputs,
    validate_mueller_table,
)
from .mueller_cartesian import (
    mueller_cartesian_emissivity, render_mueller_emissivity, solve_mueller_camera, solve_mueller_cartesian,
)
from .rayleigh_cartesian import rayleigh_point_source_moments, render_rayleigh_cartesian, solve_rayleigh_cartesian
from .streamed_cartesian import is_cartesian_axis_rule


ILLUMINATION_FIELDS = (
    "illumination_boundary_intensity", "illumination_kappa_abs_m2_kg", "illumination_kappa_sca_m2_kg",
    "illumination_source_luminosity_w_hz", "illumination_source_positions_m", "illumination_temperature_k",
    "illumination_scattering_cosine", "illumination_mueller_matrix",
    *ALIGNED_OPTICAL_FIELDS,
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
    positions: np.ndarray
    positions_grid: np.ndarray
    volume_boundary: object
    boundary_angles: np.ndarray | None
    boundary_shape: tuple[int, ...] | None
    views: tuple[_IlluminationView, ...]
    scattering_cosine: np.ndarray | None
    mueller_matrix: np.ndarray | None
    aligned_optics: AlignedOpticalInputs | None
    grain_frame: np.ndarray | None

    @cached_property
    def paths(self):
        if self.aligned_optics is None:
            return cell_center_ray_paths(self.shape, self.spacing, self.directions)

    @cached_property
    def stars(self):
        if self.aligned_optics is None and len(self.positions_grid):
            return prepare_point_source_paths(self.shape, self.spacing, self.positions_grid)


def _prepare_illumination(model, observation, fields, shape, spacing, cameras):
    inputs = load_illumination_inputs(model)
    cosine = matrix = None
    aligned = model.phase_function == "aligned_dipole"
    optics = frame = None
    if aligned:
        optics, frame = prepare_aligned_optical_inputs(model, fields, shape, optical_inputs=inputs.aligned_optics)
    if model.phase_function == "mueller":
        cosine = fields.get("illumination_scattering_cosine", inputs.scattering_cosine)
        matrix = fields.get("illumination_mueller_matrix", inputs.mueller_matrix)
        if cosine is None or matrix is None:
            raise ValueError(
                "illumination.phase_function=mueller requires scattering_cosine and mueller_matrix in the optical file, "
                "or illumination_scattering_cosine and illumination_mueller_matrix in the scene arrays"
            )
        cosine, matrix = validate_mueller_table(cosine, matrix)
        # Keep a snapshot even if the caller later edits the scene in place.
        cosine = cosine.copy()
        if matrix.ndim == 4 and matrix.shape[0] not in (1, len(model.frequencies_hz)):
            raise ValueError("illumination_mueller_matrix must supply one table or one table per illumination frequency")
    if model.directions is None:
        directions = np.concatenate((np.eye(3), -np.eye(3)))
        weights = np.full(6, 4 * np.pi / 6)
    else:
        directions, weights = np.asarray(model.directions), np.asarray(model.weights_sr)
    if aligned:
        normalized_weights = weights / (4 * np.pi)
        second_moment = np.einsum("a,ai,aj->ij", normalized_weights, directions, directions)
        if np.max(np.abs(second_moment - np.eye(3) / 3)) > 1e-6 / 1.5:
            raise ValueError(
                "aligned_dipole needs an angular rule that integrates the direction second moments. "
                "Use the default Cartesian axes or a symmetric Gauss–Legendre × azimuth rule."
            )
    positions = np.asarray(fields.get("illumination_source_positions_m", inputs.source_positions_m))
    if positions.shape == (3,):
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("illumination_source_positions_m must have shape (source, 3) with finite coordinates")
    if positions.shape[0] != len(inputs.source_positions_m) and "illumination_source_luminosity_w_hz" not in fields:
        raise ValueError("supply illumination_source_luminosity_w_hz for the new source positions")
    positions_grid = positions.copy()
    if len(positions):
        positions_grid = prepare_point_source_positions(shape, spacing, positions, grid_origin_m=model.grid_origin_m)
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
            prepare_stellar_camera(camera, positions, grid_origin_m=model.grid_origin_m) if len(positions) else None,
            bool(beam is None or camera.basis[2] @ beam >= threshold),
        ) for camera in cameras
    )
    return _PreparedIllumination(
        model, observation, inputs, shape, spacing.copy(), directions, weights, positions.copy(), positions_grid,
        volume_boundary, boundary_angles, boundary_shape, views, cosine, matrix, optics, frame,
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


def _diffuse_camera_tiles(camera, incident, batch, dtype, render, ray_mesh=None):
    nx, ny, subpixels, segments = camera.paths.length.shape
    count = nx * ny
    batch, padding = pixel_tiles(count, min(count, batch), ray_mesh)

    def tiles(value, tail):
        flat = jnp.asarray(value).reshape(count, *tail)
        return jnp.pad(flat, ((0, padding), *((0, 0),) * len(tail))).reshape(-1, batch, *tail)

    indices = tiles(camera.paths.cell_index, (subpixels, segments))
    lengths = tiles(camera.paths.length, (subpixels, segments)).astype(dtype)
    incident_tiles = None if incident is None else tiles(incident, (subpixels,))

    def render_tile(data):
        index, length, background = data
        absolute, contrast = render(RayPaths(index, length), background)
        return absolute.mean(axis=-2), contrast.mean(axis=-2)

    absolute, contrast = map_tiles(render_tile, (indices, lengths, incident_tiles), ray_mesh)
    return tuple(value.reshape(-1, 4)[:count].reshape(nx, ny, 4) for value in (absolute, contrast))


def _unpolarized(intensity):
    if intensity is None:
        return None
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, zero), axis=-1)


def _mueller_inputs(prepared, fields, dtype):
    if prepared.scattering_cosine is None:
        return None, None
    cosine = fields.get("illumination_scattering_cosine", prepared.scattering_cosine)
    if not isinstance(cosine, Tracer) and not np.array_equal(cosine, prepared.scattering_cosine):
        raise ValueError("rebuild illumination geometry after changing the scattering cosine nodes")
    nodes = np.asarray(prepared.scattering_cosine, dtype=np.dtype(dtype))
    if np.any(np.diff(nodes) <= 0):
        raise ValueError("scattering cosine nodes must remain distinct in the run precision. Use float64.")
    tables = jnp.asarray(fields.get("illumination_mueller_matrix", prepared.mueller_matrix))
    if not _is_real_dtype(tables.dtype):
        raise ValueError("illumination_mueller_matrix must be real-valued")
    if tables.ndim not in (3, 4) or tables.shape[-3:] != (nodes.size, 4, 4):
        raise ValueError("illumination_mueller_matrix must end in (scattering_cosine, 4, 4)")
    bands = len(prepared.model.frequencies_hz)
    if tables.ndim == 4 and tables.shape[0] not in (1, bands):
        raise ValueError("illumination_mueller_matrix must supply one table or one table per illumination frequency")
    tables = tables.astype(dtype)
    if isinstance(cosine, Tracer):
        # Never interpret a replacement table on stale nodes under jit.
        # Multiplication invalidates the table tangent as well as its value.
        matches = jnp.array_equal(cosine, prepared.scattering_cosine)
        tables *= jnp.where(matches, 1., jnp.nan)
    return jnp.asarray(nodes), jnp.broadcast_to(tables, (bands, nodes.size, 4, 4))


def _volume_incident(faces, prepared):
    incoming = None if faces is None else sample_boundary_intensity(faces, prepared.volume_boundary)
    if prepared.boundary_angles is not None:
        incoming = jnp.where(jnp.asarray(prepared.boundary_angles)[:, None], incoming, 0)
    return incoming


def _camera_incident(faces, view):
    if faces is None or not view.boundary_active:
        return None
    return sample_boundary_intensity(faces, view.boundary)


def _continuum_camera_products(diffuse, contrast, direct, incident):
    background = jnp.zeros_like(diffuse)
    if incident is not None:
        background = background.at[..., 0].set(incident.mean(axis=-1))
    products = {
        "illumination_iquv": diffuse + direct,
        "illumination_diffuse_iquv": diffuse,
        "illumination_direct_iquv": direct,
        "illumination_boundary_iquv": background,
        "illumination_contrast_iquv": contrast + direct,
    }
    products["illumination_camera_valid"] = jnp.all(jnp.stack([
        jnp.all(jnp.isfinite(image)) for image in products.values()
    ]))
    return products


def _aligned_band_function(model, fields, density, temperature, prepared, batch, include_mean,
                           angle_mesh, ray_mesh, shard_krylov_basis):
    optics = prepared.aligned_optics
    optics = optics._replace(**{
        name: fields[f"illumination_{name}"] for name in optics._fields if f"illumination_{name}" in fields
    })
    if "illumination_retardance_tensor_rad_m2_kg" in fields:
        retardance = optics.retardance_tensor_rad_m2_kg
        traced = isinstance(retardance, (Array, Tracer))
        xp = jnp if traced else np
        retardance = xp.asarray(retardance)
        if retardance.shape[-2:] != (3, 3) or not _is_real_dtype(retardance.dtype):
            raise ValueError("illumination_retardance_tensor_rad_m2_kg must be real-valued and end in (3, 3)")
        dtype = jnp.promote_types(jnp.result_type(retardance, 0.0), jnp.float32) if traced else np.float64
        optics = optics._replace(retardance_tensor_rad_m2_kg=_relative_phase(retardance.astype(dtype), xp=xp))
    dtype = density.dtype
    optics = broadcast_aligned_optics(optics, len(model.frequencies_hz), density.shape, xp=jnp)
    optics = type(optics)(*(value.astype(dtype) for value in optics))
    frame = fields.get("illumination_grain_frame", prepared.grain_frame)
    grain_frame = aligned_grain_frame(frame, density.shape, xp=jnp).astype(dtype)
    if "illumination_grain_frame" in fields:
        # A degenerate rotation can otherwise make a grain appear transparent.
        grain_frame *= jnp.where(_valid_grain_frame(grain_frame, xp=jnp), 1., jnp.nan)
    positions = jnp.asarray(prepared.positions_grid, dtype=dtype)
    spacing = jnp.asarray(prepared.spacing, dtype=dtype)

    def band(data):
        nu, power, faces, coefficients = data
        real, imag = jnp.broadcast_arrays(
            coefficients.scattering_jones_real_sqrt_m2_kg, coefficients.scattering_jones_imag_sqrt_m2_kg,
        )
        material = prepare_aligned_material(
            density, coefficients.absorption_tensor_m2_kg, coefficients.retardance_tensor_rad_m2_kg,
            lax.complex(real, imag), grain_frame,
        )
        thermal = planck_nu(nu, temperature)
        direct_moments = None
        direct_mean = jnp.zeros_like(density)
        if positions.shape[0]:
            direct_moments, direct_mean = aligned_point_sources(
                material, power, positions, spacing, ray_batch_size=model.ray_batch_size,
            )
        incoming = _volume_incident(faces, prepared)
        solution = solve_aligned_cartesian(
            material, thermal, prepared.directions, prepared.weights, spacing, incident_stokes=_unpolarized(incoming),
            direct_moments=direct_moments, ray_batch_size=model.ray_batch_size, krylov_restart=model.krylov_restart,
            linear_solver=model.linear_solver, angle_mesh=angle_mesh, shard_krylov_basis=shard_krylov_basis,
        )
        mean = jnp.trace(solution.moments, axis1=-2, axis2=-1).real if include_mean else None
        views = []
        for view in prepared.views:
            incident = _camera_incident(faces, view)
            photon = jnp.asarray(view.camera.basis[2], dtype=dtype)
            sky_x = jnp.asarray(view.camera.basis[0], dtype=dtype)
            propagation, emissivity = aligned_cartesian_sources(material, thermal, solution.moments, photon, sky_x=sky_x)

            def render(ray_paths, background):
                return render_aligned_rays(
                    propagation, emissivity, ray_paths, incident_stokes=_unpolarized(background), return_contrast=True,
                )

            diffuse, contrast = _diffuse_camera_tiles(view.camera, incident, batch, dtype, render, ray_mesh)
            direct = jnp.zeros_like(diffuse) if view.stars is None else render_aligned_stellar_camera(
                material, power, view.stars, photon, sky_x=sky_x,
            )
            views.append(_continuum_camera_products(diffuse, contrast, direct, incident))
        return direct_mean, mean, solution.relative_residual, solution.converged, solution.angular_conservation_error, tuple(views)

    return band, optics


def _illumination_products(frequency, results):
    direct_mean, mean, residual, converged, angular_error, views = results
    scene = {
        "illumination_frequency_hz": frequency,
        "illumination_direct_mean_intensity": direct_mean,
        "illumination_relative_residual": residual,
        "illumination_converged": converged,
    }
    if mean is not None:
        scene["illumination_mean_intensity"] = mean
    if angular_error is not None:
        scene["illumination_angular_conservation_error"] = angular_error
    return scene, views


def _render_illumination(
    model, fields, density, prepared, *, include_mean_intensity=False, angle_mesh=None, ray_mesh=None,
    shard_krylov_basis=False, cell_mesh=None,
):
    model._validate_camera_only(len(prepared.views), include_mean_intensity)
    inputs, dtype = prepared.inputs, density.dtype
    frequency = jnp.asarray(model.frequencies_hz, dtype=dtype)

    def material(name):
        configured = getattr(model, name)
        default = getattr(inputs, name) if configured is None else configured
        key = f"illumination_{name}"
        return density * _band_grid(fields.get(key, default), frequency, density, key)

    temperature = fields.get("illumination_temperature_k", fields.get("dust_temperature_k", fields.get(
        "temperature_k", model.temperature_k,
    )))
    temperature = jnp.broadcast_to(jnp.asarray(temperature, dtype=dtype), density.shape)
    boundary = fields.get("illumination_boundary_intensity", inputs.boundary_intensity)
    if (None if boundary is None else np.shape(boundary)) != prepared.boundary_shape:
        raise ValueError("rebuild illumination geometry after changing the boundary array shape")
    boundary = None if boundary is None else jnp.asarray(boundary, dtype=dtype)
    count = prepared.positions.shape[0]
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
    if count:
        # A brighter source can mask negative power in the summed radiation
        # field. Reject the band before summing, including its power tangent.
        valid = jnp.all(jnp.isfinite(luminosity) & (luminosity >= 0), axis=1, keepdims=True)
        luminosity *= jnp.where(valid, 1., jnp.nan)
    batch = 64 if prepared.observation.oblique is None else prepared.observation.oblique.ray_batch_size
    if prepared.aligned_optics is not None:
        band, optics = _aligned_band_function(
            model, fields, density, temperature, prepared, batch, include_mean_intensity,
            angle_mesh, ray_mesh, shard_krylov_basis,
        )
        return _illumination_products(frequency, lax.map(checkpoint(band), (frequency, luminosity, boundary, optics)))

    directions = jnp.asarray(prepared.directions, dtype=dtype)
    weights = jnp.asarray(prepared.weights, dtype=dtype)
    absorption = material("kappa_abs_m2_kg")
    scattering = material("kappa_sca_m2_kg")
    open_rays = model.volume_geometry in ("streamed", "sweep")
    if open_rays and dtype != jnp.float64:
        raise ValueError(f"illumination.volume_geometry={model.volume_geometry!r} requires float64 for path geometry")

    if cell_mesh is not None:
        if model.volume_geometry not in ("auto", "streamed") or model.linear_solver != "gmres":
            raise ValueError("column_mesh Rayleigh requires auto or streamed geometry and GMRES")
        if dtype != jnp.float64 and (count or not is_cartesian_axis_rule(prepared.directions)):
            raise ValueError("column_mesh Rayleigh requires float64 for stars or oblique volume directions")

    def stream_volume(n_rays, *, axes=False):
        if cell_mesh is not None:
            # Axial half-cell lengths require no oblique crossing decisions.
            return True
        # Small oblique tables are faster to reuse in the repeated solves.
        # The estimate bounds indices and FP64 lengths before ray tracing.
        if dtype != jnp.float64 or model.volume_geometry == "explicit":
            return False
        bytes_per_segment = 12 if density.size <= np.iinfo(np.int32).max else 16
        path_bytes = n_rays * density.size * (sum(prepared.shape) - 2) * bytes_per_segment
        return open_rays or axes or path_bytes >= 32 * 2**20

    streamed = stream_volume(len(prepared.directions), axes=is_cartesian_axis_rule(prepared.directions))
    streamed_stars = count > 0 and stream_volume(count)
    cell_size = prepared.spacing if streamed else None
    paths = None if streamed else RayPaths(prepared.paths.cell_index, jnp.asarray(prepared.paths.length, dtype=dtype))
    solve_directions = prepared.directions if streamed else directions
    stars = None if streamed_stars else prepared.stars
    if stars is not None:
        stars = stars._replace(
            length=jnp.asarray(stars.length, dtype=dtype), distance_m=jnp.asarray(stars.distance_m, dtype=dtype),
            directions=jnp.asarray(stars.directions, dtype=dtype),
        )
    cosine, phase = _mueller_inputs(prepared, fields, dtype)
    solve_mueller = solve_mueller_camera if model.mueller_camera_only else solve_mueller_cartesian
    mueller_view = dict(angle_mesh=angle_mesh, shard_krylov_basis=shard_krylov_basis)
    if model.mueller_camera_only:
        basis = prepared.views[0].camera.basis
        mueller_view = dict(direction=jnp.asarray(basis[2], dtype=dtype), sky_x=jnp.asarray(basis[0], dtype=dtype))

    def band(data):
        nu, alpha, sigma, power, faces, matrix = data
        thermal = planck_nu(nu, temperature)
        extinction = alpha + sigma
        direct_mean = jnp.zeros_like(density)
        direct_moments = None
        flux = star_directions = None
        if streamed_stars and matrix is None:
            direct_moments, direct_mean = point_source_rayleigh_blocked(
                power, extinction, prepared.positions_grid, prepared.spacing, ray_batch_size=model.ray_batch_size,
                cell_mesh=cell_mesh,
            )
        elif streamed_stars:
            flux, star_directions = point_source_flux_blocked(
                power, extinction, prepared.positions_grid, prepared.spacing, ray_batch_size=model.ray_batch_size,
            )
        elif stars is not None:
            flux = point_source_flux(power[None], extinction, stars)[0]
            star_directions = stars.directions
        if flux is not None:
            direct_mean = flux.sum(axis=0) / (4 * jnp.pi)
            if matrix is None:
                direct_moments = rayleigh_point_source_moments(flux, star_directions)
        incoming = _volume_incident(faces, prepared)
        mean_intensity = angular_error = None
        if matrix is None:
            solution = solve_rayleigh_cartesian(
                alpha, sigma, thermal, solve_directions, weights, paths, angle_mesh=angle_mesh, cell_mesh=cell_mesh,
                shard_krylov_basis=shard_krylov_basis,
                cell_size_m=cell_size, ray_batch_size=model.ray_batch_size, krylov_restart=model.krylov_restart,
                oblique_sweep=model.volume_geometry == "sweep",
                linear_solver=model.linear_solver, incident_intensity=incoming, direct_moments=direct_moments,
            )
            if include_mean_intensity:
                # The Rayleigh moments already include the direct beam.
                mean_intensity = solution.moments[..., :3].sum(axis=-1)
        else:
            solution = solve_mueller(
                alpha, sigma, thermal, solve_directions, weights, paths, cosine, matrix,
                cell_size_m=cell_size, ray_batch_size=model.ray_batch_size, krylov_restart=model.krylov_restart,
                oblique_sweep=model.volume_geometry == "sweep",
                linear_solver=model.linear_solver, incident_stokes=_unpolarized(incoming),
                mueller_preconditioner=model.mueller_preconditioner, mueller_active_cells=model.mueller_active_cells,
                mueller_angular_rank=model.mueller_angular_rank,
                direct_flux=flux, direct_directions=star_directions, **mueller_view,
            )
            angular_error = solution.angular_conservation_error
            if include_mean_intensity:
                mean_intensity = direct_mean + jnp.einsum("a,axyz->xyz", weights / (4 * jnp.pi), solution.intensity[..., 0])
        views = []
        for view in prepared.views:
            incident = _camera_incident(faces, view)
            photon = jnp.asarray(view.camera.basis[2], dtype=dtype)
            sky_x = jnp.asarray(view.camera.basis[0], dtype=dtype)
            if matrix is None:
                def render(ray_paths, background):
                    return render_rayleigh_cartesian(
                        alpha, sigma, thermal, solution.moments, photon, ray_paths,
                        incident_intensity=background, sky_x=sky_x, return_contrast=True,
                    )
            else:
                emissivity = solution.emissivity if model.mueller_camera_only else mueller_cartesian_emissivity(
                    alpha, sigma, thermal, solution.intensity, directions, weights, photon, cosine, matrix,
                    direct_flux=flux, direct_directions=star_directions, sky_x=sky_x,
                )

                def render(ray_paths, background):
                    return render_mueller_emissivity(
                        extinction, emissivity, ray_paths, incident_stokes=_unpolarized(background), return_contrast=True,
                    )
            diffuse, contrast = _diffuse_camera_tiles(view.camera, incident, batch, dtype, render, ray_mesh)
            direct = jnp.zeros_like(diffuse) if view.stars is None else render_stellar_camera(
                power[None], extinction, view.stars,
            )[0]
            views.append(_continuum_camera_products(diffuse, contrast, direct, incident))
        return direct_mean, mean_intensity, solution.relative_residual, solution.converged, angular_error, tuple(views)

    results = lax.map(
        checkpoint(band), (frequency, absorption, scattering, luminosity, boundary, phase),
    )
    return _illumination_products(frequency, results)
