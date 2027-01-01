"""Array-native forward rendering in a receding-positive observer frame."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from math import log, pi, sqrt
from typing import TYPE_CHECKING

from jax import Array, checkpoint, config as jax_config, lax, shard_map, tree, vmap
from jax.core import Tracer
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.typing import ArrayLike
import numpy as np

from ._constants import _LIGHT_SPEED, _MASS_PER_H2_KG
from ._parallel import map_tiles, pixel_tiles, transport_mesh
from ._slabs import SlabCamera, prepare_slabs, route_field
from ._velocity import covariance_field, diagonal_variance, projected_variance
from .cartesian_rays import RayPaths, _grid, cell_center_ray_paths
from .chord_quadrature import _ChordPaths, prepare_chord_quadrature
from .config import (
    _NONLOCAL_LINE_MODES, _OBSERVER_AXES, _POLARIZED_LINE_MODES, _PRESCRIBED_POPULATION_MODES,
    _opposite_axis, _receiver_rule,
)
from .coupled import _planck_boundary, _render_triplet_channel
from .dust import _render_thermal_dust_pair, render_thermal_dust
from .illumination_forward import _prepare_illumination, _render_illumination
from .instrument import apply_spectral_channels, convolve_stokes_beam, gaussian_beam_kernel, spectral_channel_weights
from .line_model import _line_spectrum, _local_groups, _nonlocal_populations, _render_line_images, prepare_cloud_line
from .molecular import _map_channels, gaussian_doppler_offsets, lte_line_integrated_extinction, radio_frequency_offset
from .oblique import ObliqueCamera, prepare_oblique_camera
from .parameters import _bind_parameters
from .projection import ConservativeProjection, prepare_conservative_projection, project_column

if TYPE_CHECKING:
    from .config import ForwardConfig, NonlocalExcitationConfig, ObliqueConfig


_AXES = {"x": (1, 2, 0), "y": (2, 0, 1), "z": (0, 1, 2)}


@dataclass(frozen=True, eq=False)
class _ForwardCamera:
    camera: ObliqueCamera
    projection: ConservativeProjection | None
    settings: ObliqueConfig
    depth_groups: tuple[RayPaths, RayPaths, np.ndarray] | None = None


def _depth_groups(paths, batch):
    """Split at a complete pixel tile, minimizing total padded segment slots."""
    nx, ny, nsub, depth = paths.length.shape
    count = nx * ny
    if count <= batch:
        return None
    # Each subray is a near-first prefix followed by zeros. Keep subpixels
    # together, including misses, and leave one zero slot on shortened rays.
    sizes = np.count_nonzero(paths.length, axis=-1).max(axis=-1).ravel()
    order = np.argsort(sizes, kind="stable")
    cuts = np.arange(batch, count, batch)
    widths = sizes[order[cuts - 1]] + 1
    saved = cuts * (depth - widths)
    best = np.argmax(saved)
    if saved[best] <= 0:
        return None
    cut = cuts[best]

    def group(ids, width):
        arrays = RayPaths(*(a.reshape(count, nsub, depth)[ids, :, :width] for a in paths))
        for a in arrays:
            a.setflags(write=False)
        return arrays

    inverse = np.empty_like(order)
    inverse[order] = np.arange(count)
    inverse.setflags(write=False)
    return group(order[:cut], widths[best]), group(order[cut:], depth), inverse


@dataclass(frozen=True, eq=False)
class _NonlocalGeometry:
    settings: NonlocalExcitationConfig
    shape: tuple[int, int, int]
    spacing: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    chord_paths: RayPaths | _ChordPaths | None = None

    @cached_property
    def paths(self) -> RayPaths | _ChordPaths:
        """Prepared chord paths, or materialized central rays for comparisons."""
        if self.chord_paths is not None:
            return self.chord_paths
        return cell_center_ray_paths(self.shape, self.spacing, self.directions)


def _cell_size_value(config, fields):
    size = config.input.cell_size_m
    if size is None:
        size = fields.get("cell_size_m")
    if size is None:
        raise ValueError("supply cell_size_m through the input config or fields")
    return size


def _parameter_group(values, name):
    group = values.get(name) if isinstance(values, Mapping) else None
    return group if isinstance(group, Mapping) else {}


def _requires_magnetic_field(config, parameters):
    if config.zeeman is not None:
        return True
    if config.dust is not None and config.observation.dust_frequencies_hz is not None:
        opacity = config.dust.kappa_p_m2_kg
        bands = opacity if isinstance(opacity, tuple) else (opacity,)
        if any(value != 0 for value in bands) or "kappa_p_m2_kg" in _parameter_group(parameters, "dust"):
            return True
    overrides = _parameter_group(parameters, "lines")
    return any(
        line.mode in _POLARIZED_LINE_MODES
        or line.dust_kappa_p_m2_kg != 0
        or "dust_kappa_p_m2_kg" in _parameter_group(overrides, line.name)
        for line in config.lines
    )


def prepare_forward_camera(config: ForwardConfig, fields: Mapping[str, ArrayLike], *, column_mesh=None) -> _ForwardCamera | SlabCamera | None:
    """Build static ray and optional pixel-volume geometry before JIT.

    For oblique column_mesh, use the unpadded density shape and pass the
    resulting camera as a dynamic JIT argument. Its axis is the world
    dimension to partition, chosen by maximum cell crossings per metre.
    """
    oblique = config.observation.oblique
    if oblique is None:
        return None
    if "density" not in fields:
        raise ValueError("fields require density in kg m^-3")
    if column_mesh is not None and (not transport_mesh(column_mesh) or oblique.column_density):
        raise ValueError("oblique column_mesh needs an RT mesh without column_density projection")
    if column_mesh is not None and config.run.precision == "float64" and not jax_config.x64_enabled:
        raise ValueError("float64 requires JAX_ENABLE_X64=1 before preparing slab paths")
    camera = prepare_oblique_camera(
        np.shape(fields["density"]), _cell_size_value(config, fields), oblique.los_direction,
        sky_up=oblique.sky_up, pixel_size_m=oblique.pixel_size_m, image_shape=oblique.image_shape,
        subpixels=oblique.subpixels,
    )
    projection = prepare_conservative_projection(camera) if oblique.column_density else None
    groups = _depth_groups(camera.paths, oblique.ray_batch_size) if oblique.group_by_depth else None
    geometry = _ForwardCamera(camera, projection, oblique, groups)
    if column_mesh is not None:
        return prepare_slabs(geometry, column_mesh, np.dtype(config.run.precision))
    return geometry


def prepare_forward_illumination(config: ForwardConfig, fields: Mapping[str, ArrayLike], *, camera=None):
    """Load source/optical models and prepare fixed stellar and boundary paths outside JIT."""
    if config.illumination is None:
        return None
    if "density" not in fields:
        raise ValueError("fields require density in kg m^-3")
    shape, spacing = _grid(np.shape(fields["density"]), _cell_size_value(config, fields))
    observation = config.observation
    if observation.oblique is not None:
        if camera is None:
            camera = prepare_forward_camera(config, fields)
        if camera.camera.grid_shape != shape or camera.settings != observation.oblique or not np.array_equal(
            camera.camera.cell_size_m, spacing,
        ):
            raise ValueError("prepare_forward_camera must match the illumination observation and grid")
        cameras = (camera.camera,)
    else:
        cameras = []
        for los_axis in observation.los_axes or (observation.los_axis,):
            axes, sign = _view(None, los_axis)
            cameras.append(prepare_oblique_camera(
                shape, spacing, -sign * np.eye(3)[axes[2]], sky_up=np.eye(3)[axes[1]],
                pixel_size_m=spacing[list(axes[:2])], image_shape=tuple(shape[i] for i in axes[:2]), subpixels=1,
            ))
    return _prepare_illumination(config.illumination, observation, fields, shape, spacing, cameras)


def prepare_nonlocal_geometry(config: ForwardConfig, fields: Mapping[str, ArrayLike]):
    """Prepare fixed open-boundary geometry for each configured non-local line group.

    Supply the same SI fields and configuration as render_forward. Models
    with identical angular and chord rules share geometry. Call outside JIT
    and rebuild after changing grid or excitation settings.
    """
    lines = tuple(line for line in config.lines if line.mode in _NONLOCAL_LINE_MODES)
    if not lines:
        return {}
    if "density" not in fields:
        raise ValueError("fields require density in kg m^-3")
    shape, spacing = _grid(np.shape(fields["density"]), _cell_size_value(config, fields))
    rules = {}
    geometries = {}
    quadratures = {}
    for line in lines:
        settings = line.nonlocal_excitation
        key = (settings.polar_order, settings.azimuth_count, settings.directions, settings.weights_sr)
        if key not in rules:
            if settings.directions is None:
                mu, mu_weights = np.polynomial.legendre.leggauss(settings.polar_order)
                azimuth = np.arange(settings.azimuth_count) * (2 * np.pi / settings.azimuth_count)
                radius = np.sqrt(1 - mu[:, None]**2)
                directions = np.stack((
                    radius * np.cos(azimuth), radius * np.sin(azimuth),
                    np.broadcast_to(mu[:, None], (mu.size, azimuth.size)),
                ), axis=-1).reshape(-1, 3)
                weights = np.repeat(mu_weights, azimuth.size) * (2 * np.pi / azimuth.size)
            else:
                directions = np.asarray(settings.directions, dtype=np.float64)
                weights = np.asarray(settings.weights_sr, dtype=np.float64)
            rules[key] = directions, weights
        if settings.chord_order == 1 and settings.chord_layout == "compact":
            geometries[line.name] = _NonlocalGeometry(settings, shape, spacing, *rules[key])
            continue
        selection = key, settings.chord_order, settings.chord_layout
        if selection not in quadratures:
            quadratures[selection] = prepare_chord_quadrature(
                shape, spacing, *rules[key], order=settings.chord_order, layout=settings.chord_layout,
            )
        geometries[line.name] = _NonlocalGeometry(settings, shape, spacing, *quadratures[selection])
    return geometries


def _view(view: str | None, los_axis: str | None = None) -> tuple[tuple[int, int, int], int]:
    if (view is None) == (los_axis is None):
        raise ValueError("choose los_axis or legacy view")
    if los_axis is not None:
        if los_axis not in _OBSERVER_AXES:
            raise ValueError("los_axis must be one of +x, -x, +y, -y, +z or -z")
        view = _opposite_axis(los_axis)
    if view not in _OBSERVER_AXES:
        raise ValueError("view must be one of +x, -x, +y, -y, +z or -z")
    return _AXES[view[1]], 1 if view[0] == "+" else -1


def observer_axes(view: str | None = None, *, los_axis: str | None = None) -> tuple[str, str, str]:
    """Return the signed world axes of the right-handed photon basis.

    The third basis vector points toward the observer. Supply los_axis
    from the observer into the cloud or the legacy view on the opposite side.
    """
    axes, sign = _view(view, los_axis)
    direction = "+" if sign > 0 else "-"
    return direction + "xyz"[axes[0]], "+" + "xyz"[axes[1]], direction + "xyz"[axes[2]]


def view_product_prefix(los_axis: str) -> str:
    """Return the array-key prefix used for a view in a multi-view result."""
    _view(None, los_axis)
    return "view_" + ("p" if los_axis[0] == "+" else "m") + los_axis[1] + "__"


def observer_projection(vector: ArrayLike, view: str | None = None, *, los_axis: str | None = None) -> Array:
    """Project XYZ vectors onto the receding-positive line of sight.

    los_axis points from the observer into the cloud. With los_axis="+z",
    positive world-z velocity or field has a positive projection. The
    legacy positional view names the observer side instead. Input spatial
    axes are left in world order.
    """
    axes, sign = _view(view, los_axis)
    vector = jnp.asarray(vector)
    if vector.shape[-1:] != (3,):
        raise ValueError("vector must have a final axis of three XYZ components")
    return -sign * vector[..., axes[2]].astype(jnp.result_type(vector, 0.0))


def _real_array(value, dtype, name: str) -> Array:
    source_dtype = getattr(value, "dtype", None)
    if isinstance(value, (bool, complex)) or (
        source_dtype is not None
        and not (jnp.issubdtype(source_dtype, jnp.floating) or jnp.issubdtype(source_dtype, jnp.integer))
    ):
        raise ValueError(f"{name} must be real-valued")
    return jnp.asarray(value, dtype=dtype)


def _in_camera(field: Array, axes: tuple[int, int, int], sign: int) -> Array:
    if field.ndim == 0:
        return field
    field = field.transpose(axes)
    return field if sign > 0 else field[::-1, :, ::-1]


def _scalar_field(fields, name, default, shape, dtype):
    value = fields.get(name, default)
    if value is None:
        raise ValueError(f"supply {name} in the fields or set its model value in the config")
    value = _real_array(value, dtype, name)
    if value.ndim:
        try:
            value = jnp.broadcast_to(value, shape)
        except ValueError as error:
            raise ValueError(f"{name} must broadcast to the density grid {shape}") from error
    return value


def _vector_field(fields, name, shape, dtype):
    if name not in fields or fields[name] is None:
        raise ValueError(f"fields require {name} for the selected physics")
    array = _real_array(fields[name], dtype, name)
    if array.shape[-1:] != (3,):
        raise ValueError(f"{name} must end in three XYZ components")
    # Keep a uniform vector scalar across the volume until the solver
    # broadcasts it alongside the other coefficient arrays.
    if array.ndim == 1:
        return array
    try:
        return jnp.broadcast_to(array, (*shape, 3))
    except ValueError as error:
        raise ValueError(f"{name} must broadcast to the density grid {shape} with a final XYZ axis") from error


def _prepare_spectra(config, prepared, dtype):
    """Build differentiable channel grids and boundaries once for all views and tiles."""
    observation = config.observation
    spectra = {}
    if config.dust is not None and observation.dust_frequencies_hz is not None:
        frequency = jnp.asarray(observation.dust_frequencies_hz, dtype=dtype)
        spectra["dust"] = {
            "frequency_hz": frequency,
            "boundary_iquv": _planck_boundary(frequency, config.dust.background_temperature_k),
        }
    if config.zeeman is not None:
        line = config.zeeman
        rest = jnp.asarray(line.rest_frequency_hz, dtype=dtype)
        velocity = jnp.linspace(
            observation.line_velocity_min_m_s, observation.line_velocity_max_m_s, observation.line_channels, dtype=dtype,
        )
        offsets = radio_frequency_offset(rest, -velocity)
        frequency = rest + offsets
        spectra["zeeman"] = {
            "frequency_hz": frequency,
            "frequency_offset_hz": offsets,
            "velocity_receding_m_s": velocity,
            "boundary_iquv": _planck_boundary(frequency, line.background_temperature_k),
        }
    for line, state in zip(config.lines, prepared, strict=True):
        if observation.receiver_gauss_order is None:
            velocity = jnp.linspace(
                line.line_velocity_min_m_s, line.line_velocity_max_m_s, line.line_channels, dtype=dtype,
            )
        else:
            nodes, _ = _receiver_rule(
                observation.receiver_velocity_edges_m_s, observation.receiver_gauss_order, config.run.precision,
            )
            velocity = jnp.asarray(nodes, dtype=dtype)
        spectra["line_" + line.name] = _line_spectrum(line, state, velocity)
    return spectra


def _render_dust(dust, spectrum, density, temperature, field, alignment, ds, *, output_contrast):
    frequency, boundary = spectrum["frequency_hz"], spectrum["boundary_iquv"]
    kappa_i, kappa_p = (
        jnp.broadcast_to(jnp.asarray(value, dtype=density.dtype), frequency.shape)
        for value in (dust.kappa_i_m2_kg, dust.kappa_p_m2_kg)
    )

    if output_contrast:
        def image(band):
            nu, opacity, dichroic_opacity, incident = band
            return _render_thermal_dust_pair(
                nu, temperature, density, opacity, dichroic_opacity, field, ds, alignment, incident,
                dust.background_temperature_k,
            )

        return lax.map(checkpoint(image), (frequency, kappa_i, kappa_p, boundary))

    def image(band):
        nu, opacity, dichroic_opacity, incident = band
        return render_thermal_dust(
            nu, temperature, density, opacity, dichroic_opacity, field, ds,
            alignment, stokes_in=incident,
        )

    return lax.map(checkpoint(image), (frequency, kappa_i, kappa_p, boundary)), None


def _render_zeeman(line, spectrum, run, density, temperature, velocity, field, ds, *, output_contrast, continuum=None):
    dtype = density.dtype
    rest = jnp.asarray(line.rest_frequency_hz, dtype=dtype)
    if line.sigma_velocity_m_s is None:
        _, sigma = gaussian_doppler_offsets(
            rest, 0.0, temperature,
            jnp.asarray(line.molecular_mass_kg, dtype=dtype),
            jnp.asarray(line.micro_sigma_m_s, dtype=dtype),
        )
    else:
        sigma = rest * (line.sigma_velocity_m_s / _LIGHT_SPEED)

    if line.integrated_extinction_hz_m2_kg is None:
        strength = lte_line_integrated_extinction(
            density * (line.abundance_per_h2 / _MASS_PER_H2_KG), temperature,
            jnp.asarray(line.level_energies_k, dtype=dtype),
            jnp.asarray(line.level_weights, dtype=dtype),
            line.upper_level, line.lower_level, rest,
            jnp.asarray(line.einstein_a_s, dtype=dtype),
        )
    else:
        strength = density * line.integrated_extinction_hz_m2_kg

    # The low-level kernel takes Cartesian Bz toward the observer.
    # Convert the coefficient so the public relation is V=C B_los dI/dnu
    # for the receding-positive B_los.
    coefficient = jnp.asarray(-line.coefficient_hz_per_t, dtype=dtype)
    compute_contrast = output_contrast or continuum is not None

    def spectrum_channel(channel):
        nu, channel_velocity_receding, incident = channel
        detuning = radio_frequency_offset(rest, velocity - channel_velocity_receding)
        return _render_triplet_channel(
            nu, detuning, sigma, strength, field, coefficient, temperature, ds, incident,
            direct=compute_contrast, continuum=continuum, background=line.background_temperature_k,
        )

    channels = spectrum["frequency_hz"], spectrum["velocity_receding_m_s"], spectrum["boundary_iquv"]

    def spectrum_block(data):
        # Explicit channel and ray axes keep the matrix response's early
        # skip scalar across the whole coupled line and dust block.
        nu, channel_v, incident = data
        volume_shape = (nu.size,) + (1,) * density.ndim
        boundary_shape = (nu.size,) + (1,) * (density.ndim - 1) + (4,)
        return spectrum_channel((
            nu.reshape(volume_shape), channel_v.reshape(volume_shape), incident.reshape(boundary_shape),
        ))

    coupled = continuum is not None
    return _map_channels(
        spectrum_block if coupled else spectrum_channel, channels, run.channel_batch_size, batched=coupled,
    )


def _beam_planes(cube, mesh):
    # FFTs need complete spatial planes. Redistribute pixels onto native
    # frequencies after any transition axis. XLA handles uneven partitions.
    spec = P()
    if cube.shape[-4] >= mesh.devices.shape[-1]:
        spec = P(*([None] * (cube.ndim - 4)), mesh.axis_names[-1])
    return lax.with_sharding_constraint(cube, NamedSharding(mesh, spec))


def _beam(observation, pixel_size):
    if observation.beam_fwhm_arcsec is None:
        return None
    major, minor = observation.beam_fwhm_arcsec
    sigma_per_arcsec = (pi / (180 * 3600)) / sqrt(8 * log(2))
    return gaussian_beam_kernel(
        pixel_size / observation.distance_m, major * sigma_per_arcsec, minor * sigma_per_arcsec,
        observation.beam_position_angle_deg * pi / 180, half_width=observation.beam_half_width,
    )


def _observe_line(outputs, stem, cube, boundary, velocity, beam, receiver_edges, gauss_weights=None):
    if beam is None and receiver_edges is None:
        return
    contrast = outputs.get(stem + "_contrast_iquv")
    if contrast is None:
        contrast = cube - boundary[..., None, None, :]
    if beam is not None:
        contrast = convolve_stokes_beam(contrast, beam)
        outputs[stem + "_beam_iquv"] = contrast
    if gauss_weights is not None:
        # Node order is (receiver channel, Gauss node), before the two image axes.
        blocks = contrast.reshape(receiver_edges.size - 1, gauss_weights.size, *contrast.shape[1:])
        outputs[stem + "_receiver_iquv"] = jnp.einsum("q,bq...->b...", gauss_weights, blocks)
    elif receiver_edges is not None:
        # The radio velocity coordinate is linear in frequency detuning.
        # Overlap weights in velocity therefore equal those in Hz.
        left = velocity[0] - 0.5 * (velocity[1] - velocity[0])
        right = velocity[-1] + 0.5 * (velocity[-1] - velocity[-2])
        edges = jnp.concatenate((left[None], velocity[:-1] + 0.5 * jnp.diff(velocity), right[None]))
        weights = spectral_channel_weights(edges, receiver_edges)
        if cube.ndim == 5:
            contrast = vmap(apply_spectral_channels, in_axes=(0, None))(contrast, weights)
        else:
            contrast = apply_spectral_channels(contrast, weights)
        outputs[stem + "_receiver_iquv"] = contrast


def _render_transport(config, fields, density, prepared, spectra, orient, ds, velocity, field, los_variance):
    outputs = {}
    observation = config.observation
    dtype, shape = density.dtype, density.shape
    camera_density = orient(density)
    dust = config.dust
    if dust is not None:
        dust_temperature = orient(_scalar_field(
            fields, "dust_temperature_k", fields.get("temperature_k", dust.temperature_k), shape, dtype,
        ))
        alignment = orient(_scalar_field(fields, "dust_alignment", dust.alignment, shape, dtype))
        if observation.dust_frequencies_hz is not None:
            cube, contrast = _render_dust(
                dust, spectra["dust"], camera_density, dust_temperature, field, alignment, ds,
                output_contrast=observation.output_contrast,
            )
            outputs["dust_iquv"] = cube
            if contrast is not None:
                outputs["dust_contrast_iquv"] = contrast

    def line_continuum(line):
        if line.dust_kappa_i_m2_kg is None:
            return None
        if dust is None:
            raise ValueError("line-window dust opacity requires a dust model")
        return (
            camera_density, dust_temperature, alignment, field,
            line.dust_kappa_i_m2_kg, line.dust_kappa_p_m2_kg,
        )

    line = config.zeeman
    if line is not None:
        temperature = _scalar_field(
            fields, "gas_temperature_k", fields.get("temperature_k", line.temperature_k), shape, dtype,
        )
        cube, contrast = _render_zeeman(
            line, spectra["zeeman"], config.run, camera_density, orient(temperature), velocity, field, ds,
            output_contrast=observation.output_contrast, continuum=line_continuum(line),
        )
        outputs["zeeman_iquv"] = cube
        if contrast is not None:
            outputs["zeeman_contrast_iquv"] = contrast
    for line, state in zip(config.lines, prepared, strict=True):
        prefix = "line_" + line.name
        products = _render_line_images(
            line, state, spectra[prefix], velocity, field, ds, orient=orient,
            channel_batch_size=config.run.channel_batch_size, velocity_variance=los_variance,
            output_contrast=observation.output_contrast or observation.receiver_gauss_order is not None,
            continuum=line_continuum(line),
        )
        outputs.update({prefix + "_" + key: value for key, value in products.items()})
    return outputs


def _apply_observation(config, outputs, pixel_size, spectra):
    for stem, spectrum in spectra.items():
        for key, value in spectrum.items():
            # The original triplet API uses line_* coordinates and zeeman_* intensities.
            prefix = "line" if stem == "zeeman" and key != "boundary_iquv" else stem
            outputs[prefix + "_" + key] = value
    outputs["pixel_size_m"] = pixel_size
    observation = config.observation
    beam = _beam(observation, pixel_size)
    receiver = observation.receiver_velocity_edges_m_s
    gauss_weights = None
    if observation.receiver_gauss_order is not None:
        _, weights = _receiver_rule(receiver, observation.receiver_gauss_order, config.run.precision)
        gauss_weights = jnp.asarray(weights, dtype=pixel_size.dtype)
        outputs["receiver_gauss_weights"] = gauss_weights
        outputs["receiver_gauss_order"] = jnp.asarray(observation.receiver_gauss_order, dtype=jnp.int32)
    if receiver is not None:
        receiver = jnp.asarray(receiver, dtype=pixel_size.dtype)
        outputs["receiver_velocity_edges_receding_m_s"] = receiver
    if "dust_iquv" in outputs and beam is not None:
        contrast = outputs.get("dust_contrast_iquv")
        if contrast is None:
            contrast = outputs["dust_iquv"] - outputs["dust_boundary_iquv"][:, None, None, :]
        outputs["dust_beam_iquv"] = convolve_stokes_beam(contrast, beam)
    if config.zeeman is not None:
        _observe_line(
            outputs, "zeeman", outputs["zeeman_iquv"], outputs["zeeman_boundary_iquv"],
            outputs["line_velocity_receding_m_s"], beam, receiver,
        )
    for line in config.lines:
        stem = f"line_{line.name}"
        _observe_line(
            outputs, stem, outputs[stem + "_iquv"], outputs[stem + "_boundary_iquv"],
            outputs[stem + "_velocity_receding_m_s"], beam, receiver, gauss_weights,
        )
    return outputs


def _render_view(config, fields, density, cell_size, world_velocity, world_field, variance, prepared, spectra, los_axis):
    axes, sign = _view(None, los_axis)

    def orient(value):
        return _in_camera(value, axes, sign)

    field = jnp.stack((
        sign * orient(world_field[..., axes[0]]),
        orient(world_field[..., axes[1]]),
        sign * orient(world_field[..., axes[2]]),
    ), axis=-1)
    velocity = None if world_velocity is None else -sign * orient(world_velocity[..., axes[2]])
    los_variance = None if variance is None else orient(diagonal_variance(variance)[..., axes[2]])
    rows = density.shape[axes[0]]
    width = config.run.axial_tile_rows

    def render(select):
        return _render_transport(
            config, fields, density, prepared, spectra, lambda x: select(orient(x)), cell_size[axes[2]],
            select(velocity), select(field), select(los_variance),
        )

    if width is None or width >= rows:
        products = render(lambda x: x)
    else:
        # Tile complete ordered rays after global excitation. Repeat the
        # final valid row only inside transport, before any beam or loss.
        def tile(start):
            ids = jnp.minimum(start + jnp.arange(width), rows - 1)
            return render(lambda x: x[ids] if x is not None and x.ndim >= 3 else x)

        def assemble(x):
            # tile, [window,] channel, row, column, Stokes
            x = jnp.moveaxis(x, 0, -4)
            return x.reshape(*x.shape[:-4], -1, *x.shape[-2:])[..., :rows, :, :]

        products = tree.map(assemble, lax.map(checkpoint(tile), jnp.arange(0, rows, width)))
    pixel_size = jnp.stack((cell_size[axes[0]], cell_size[axes[1]]))
    return products, pixel_size


def _render_oblique(config, fields, density, world_velocity, world_field, variance, prepared, spectra, geometry, ray_mesh, routes=None):
    camera = geometry.camera if routes is None else geometry
    basis = jnp.asarray(camera.basis, dtype=density.dtype)
    world_los_velocity = None if world_velocity is None else world_velocity @ -basis[2]
    world_los_variance = None if variance is None else projected_variance(
        variance, basis[2], full=variance.ndim == 5,
    )
    fields_camera_basis = world_field @ basis.T

    def render_tile(tile):
        indices, lengths = tile[-2:]

        def orient(value):
            if routes is not None:
                return route_field(value, tile[0], indices, ray_mesh.axis_names[-1])
            return value if value.ndim == 0 else value.reshape(-1)[indices]

        field = jnp.stack(tuple(orient(fields_camera_basis[..., i]) for i in range(3)), axis=-1)
        velocity = None if world_los_velocity is None else orient(world_los_velocity)
        los_variance = None if world_los_variance is None else orient(world_los_variance)
        products = _render_transport(
            config, fields, density, prepared, spectra, orient, lengths, velocity, field, los_variance,
        )
        return {key: product.mean(axis=-2) for key, product in products.items()}

    if routes is not None:
        def local_group(route):
            tiles = lax.map(checkpoint(render_tile), tree.map(lambda x: x[0], route))
            return tree.map(lambda x: jnp.moveaxis(x, -2, 1).reshape(-1, *x.shape[1:-2], 4), tiles)
        return tuple(map(local_group, routes))

    nx, ny, nsub, _ = camera.paths.length.shape

    # Bound material gathers and transport intermediates separately from the
    # output cube. Reverse-mode AD recomputes each pixel tile as needed.
    def render_group(paths):
        depth = paths.length.shape[-1]
        size = paths.length.size // (nsub * depth)
        batch, padding = pixel_tiles(size, min(geometry.settings.ray_batch_size, nx * ny), ray_mesh)

        def ray_tiles(value):
            flat = jnp.asarray(value).reshape(size, nsub, depth)
            # Stored near first. Transfer runs far to near.
            padded = jnp.pad(flat, ((0, padding), (0, 0), (0, 0)))
            return padded.reshape(-1, batch, nsub, depth)[..., ::-1]

        tiles = map_tiles(render_tile, (
            ray_tiles(paths.cell_index), ray_tiles(paths.length).astype(density.dtype),
        ), ray_mesh)
        pixels = {}
        for name, value in tiles.items():
            image = jnp.moveaxis(value, 0, -3)
            pixels[name] = image.reshape(*image.shape[:-3], size + padding, 4)[..., :size, :]
        return pixels

    if geometry.depth_groups is None:
        pixels = render_group(camera.paths)
    else:
        short, long, inverse = geometry.depth_groups
        left, right = render_group(short), render_group(long)
        pixels = {k: jnp.concatenate((left[k], right[k]), axis=-2)[..., inverse, :] for k in left}
    outputs = {k: a.reshape(*a.shape[:-2], nx, ny, 4) for k, a in pixels.items()}
    if ray_mesh is not None and config.observation.beam_fwhm_arcsec is not None:
        outputs = {k: _beam_planes(cube, ray_mesh) for k, cube in outputs.items()}
    outputs["pixel_x_edges_m"] = jnp.asarray(camera.x_edges_m, dtype=density.dtype)
    outputs["pixel_y_edges_m"] = jnp.asarray(camera.y_edges_m, dtype=density.dtype)
    if geometry.projection is not None:
        outputs["column_density_kg_m2"] = project_column(density, geometry.projection)
    pixel_size = jnp.asarray(camera.pixel_size_m, dtype=density.dtype)
    return _apply_observation(config, outputs, pixel_size, spectra)


def render_forward(
    config: ForwardConfig, fields: Mapping[str, ArrayLike], *, line_catalogs=(), camera=None, illumination=None,
    nonlocal_geometry=None, parameters=None, ray_mesh: Mesh | None = None, angle_mesh: Mesh | None = None,
    shard_krylov_basis: bool = False, column_mesh: Mesh | None = None, column_count: int | None = None,
) -> dict[str, Array]:
    """Render finite-depth dust and molecular lines on a Cartesian cloud.

    Supply SI density (kg m⁻³) as a nonempty XYZ array. Velocity (m/s) and
    magnetic field (T) end in world XYZ components and may be uniform or
    broadcast over the density grid. A scalar or XYZ cell size in metres
    comes from config.input.cell_size_m or fields["cell_size_m"], with the
    config value taking precedence. Optional per-model dust_temperature_k
    and gas_temperature_k override a common temperature_k field, followed
    by the configured model temperatures. A dust_alignment field can
    override the configured alignment. These fields broadcast over the
    grid. Named lines optionally accept velocity_covariance_m2_s2
    (world-frame, final axes 3 by 3, symmetric positive semidefinite)
    instead of velocity_variance_m2_s2 (diagonal XYZ variances).
    The physical input arrays need finite values, nonnegative
    density, positive cell sizes and temperatures, and an alignment fraction
    compatible with the supplied opacities. The molecular LTE abundance
    uses a gas mass of 2.8 hydrogen-atom masses per H2.

    The configured los_axis points from the observer into the cloud.
    Both projected velocity and B_los are positive along this depth axis.
    Line detunings use the difference of cell and channel velocities.
    The returned line_frequency_offset_hz gives channel offsets from the
    configured rest frequency for spectral derivatives and channel averaging.
    The internal right-handed photon basis has +z directed toward the
    observer, +Q along camera +x and +U at 45 degrees from +x toward +y.
    Line channels use the radio definition ν=ν₀(1−v_los/c). The configured
    splitting coefficient is the signed C in the weak-limit relation
    V=C B_los dI/dν, using the receding-positive magnetic projection.

    Native images have channel, camera x, camera y and Stokes axes in that
    order, with a leading transition axis for independently rendered line
    groups. They give absolute specific intensity in W m⁻² Hz⁻¹ sr⁻¹.
    The beam and receiver products give contrast relative to the incident
    boundary. Enable output_contrast to also save native contrast. A line
    group with line-window dust opacities propagates line and dust in
    the same cells and always returns its native contrast.
    Multi-view results prefix individual camera outputs with view_product_prefix.
    For named lines, call prepare_line_catalogs outside JIT and pass the
    result as line_catalogs. The config and catalogs are fixed while tracing.
    An optional 1D or (data, rt) JAX ray_mesh distributes oblique transport
    tiles, including diffuse images. An optional angle_mesh distributes
    molecular excitation, dipole scattering and full Mueller sweeps.
    The camera-only Mueller solver keeps its compact placement. If using
    both meshes, pass the same mesh and replicate material along RT.
    With angle_mesh, shard_krylov_basis=True distributes Arnoldi storage
    and requires explicit krylov_restart for nonlocal lines and GMRES
    for angularly distributed scattering.

    For one oblique view with independent rays, prepare the camera with
    column_mesh and pass that same mesh here. Partition material on
    camera.axis and repeat valid edge cells up to the next multiple of
    RT size. Omit column_count. Each tile exchanges only the requested
    coefficients and uses the original complete ordered sightlines.

    For one axial view without illumination or nonlocal excitation,
    column_mesh partitions complete sightlines along the second sky axis.
    Supply full XYZ fields divisible on that axis by the RT mesh size.
    Repeat valid edge columns for padding and set column_count to the
    physical width to trim them before the beam and receiver. Uniform
    scalar fields, XYZ vectors, covariance matrices, population vectors
    and spectral boundaries remain replicated. Use scalar parameter
    leaves as in forward_parameters. Keep spatial overrides in fields.

    For nonlocal column_mesh solves, use an unpadded grid, compact
    excitation chords and explicit krylov_restart. The 1D mesh must
    divide X, Y and the camera partition dimension. The global solver
    redistributes complete columns before the camera map.

    For standalone Rayleigh illumination use column_mesh with X slabs
    and the ordinary camera and illumination plans. Both X and Y must
    divide evenly across devices. Use FP64 for stars or oblique ordinates.
    This mode supports auto or streamed volume geometry and GMRES.

    For an oblique view, pass the result of prepare_forward_camera as
    camera. This freezes geometry and allows material fields to be traced.
    Rebuild the camera when the grid spacing, shape or view changes.
    For configured illumination, pass prepare_forward_illumination as
    illumination. Rebuild it after changing source locations, the grid,
    angular quadrature or boundary sampling layout.
    For non-local line excitation, pass the result of
    prepare_nonlocal_geometry as nonlocal_geometry. Each line group shares
    its converged world-grid populations across all camera views.
    Pass the continuous PyTree from forward_parameters(config) to trace
    model and instrument parameters. Scene-field overrides still take
    precedence when both provide a value.
    """
    if column_mesh is not None and config.illumination is not None:
        if not isinstance(column_mesh, Mesh) or len(column_mesh.axis_names) != 1:
            raise ValueError("column_mesh illumination requires a 1D mesh")
        if (config.lines or config.dust or config.zeeman or config.illumination.phase_function != "rayleigh"
                or any(v is not None for v in (column_count, ray_mesh, angle_mesh)) or shard_krylov_basis
                or isinstance(camera, SlabCamera)):
            raise ValueError("column_mesh illumination requires Rayleigh alone with an ordinary camera")
        return _render(config, fields, line_catalogs=line_catalogs, camera=camera, illumination=illumination,
                       nonlocal_geometry=nonlocal_geometry, parameters=parameters, cell_mesh=column_mesh)
    if column_mesh is not None:
        if any(v is not None for v in (ray_mesh, angle_mesh, illumination)) or shard_krylov_basis:
            raise ValueError("column_mesh requires independent rays without other meshes or illumination")
        return _render_columns(config, fields, line_catalogs, parameters, column_mesh, column_count, camera, nonlocal_geometry)
    if isinstance(camera, SlabCamera):
        raise ValueError("a slab camera requires column_mesh")
    if column_count is not None:
        raise ValueError("column_count requires column_mesh")
    return _render(config, fields, line_catalogs=line_catalogs, camera=camera, illumination=illumination,
                   nonlocal_geometry=nonlocal_geometry, parameters=parameters, ray_mesh=ray_mesh,
                   angle_mesh=angle_mesh, shard_krylov_basis=shard_krylov_basis)


def _kinematics(config, fields, shape, dtype):
    velocity = variance = None
    if config.zeeman is not None or config.lines:
        velocity = _vector_field(fields, "velocity", shape, dtype)
        if "velocity_covariance_m2_s2" in fields:
            if "velocity_variance_m2_s2" in fields:
                raise ValueError("Specify only one of velocity_variance_m2_s2 and velocity_covariance_m2_s2")
            variance = covariance_field(fields["velocity_covariance_m2_s2"], shape, dtype)
        elif "velocity_variance_m2_s2" in fields:
            variance = _vector_field(fields, "velocity_variance_m2_s2", shape, dtype)

    return velocity, variance


def _validated_geometry(static, fields, shape, nonlocal_geometry):
    geometry = {} if nonlocal_geometry is None else nonlocal_geometry
    expected_geometry = {line.name for line in static.lines if line.mode in _NONLOCAL_LINE_MODES}
    if set(geometry) != expected_geometry:
        raise ValueError("supply nonlocal_geometry=prepare_nonlocal_geometry(config, fields) for the configured line models")
    if expected_geometry:
        supplied_size = _cell_size_value(static, fields)
        for line in static.lines:
            if line.name not in expected_geometry:
                continue
            entry = geometry[line.name]
            if (entry is None or entry.shape != shape or entry.settings != line.nonlocal_excitation or
                    (not isinstance(supplied_size, Tracer) and not np.array_equal(
                        np.broadcast_to(supplied_size, (3,)), entry.spacing,
                    ))):
                raise ValueError(f"lines.{line.name}: rebuild non-local geometry after changing the grid or settings")
    return geometry


def _line_inputs(line, fields, shape, dtype):
    name = line.name
    gas_temperature = fields.get("gas_temperature_k", fields.get("temperature_k", line.temperature_k))
    temperature = _scalar_field(fields, f"{name}_temperature_k", gas_temperature, shape, dtype)
    micro = _scalar_field(fields, f"{name}_micro_sigma_m_s", line.micro_sigma_m_s, shape, dtype)
    abundance = (
        None if line.mode in _PRESCRIBED_POPULATION_MODES
        else _scalar_field(fields, f"{name}_abundance_per_h2", line.abundance_per_h2, shape, dtype)
    )
    return temperature, micro, abundance


def _render_columns(config, fields, catalogs, parameters, mesh, count, camera, nonlocal_geometry):
    obs = config.observation
    if not transport_mesh(mesh) or obs.los_axes or config.illumination is not None:
        raise ValueError("column_mesh requires a 1D or (data, rt) mesh and one independent view")
    routes = geometry = None
    if obs.oblique is not None:
        if not isinstance(camera, SlabCamera) or camera.mesh != mesh or camera.geometry.settings != obs.oblique:
            raise ValueError("prepare the oblique camera with the same column_mesh and settings")
        if count is not None:
            raise ValueError("oblique column_mesh takes the physical grid shape from the prepared camera")
        geometry, routes, axis = camera.geometry, camera.routes, camera.axis
        count = geometry.grid_shape[axis]
        if routes[0][2].dtype != np.dtype(config.run.precision):
            raise ValueError("prepare the slab camera with the configured precision")
        supplied = _cell_size_value(config, fields)
        if not isinstance(supplied, Tracer) and not np.array_equal(np.broadcast_to(supplied, (3,)), geometry.cell_size_m):
            raise ValueError("rebuild the oblique camera after changing cell_size_m")
    else:
        if camera is not None:
            raise ValueError("camera applies only to oblique views")
        # The second sky axis has the same orientation for both LOS signs.
        axis = _view(None, obs.los_axis)[0][1]
    if "density" not in fields:
        raise ValueError("fields require density in kg m^-3")
    shape = jnp.shape(fields["density"])
    if len(shape) != 3 or min(shape) < 1 or shape[axis] % mesh.devices.shape[-1]:
        raise ValueError("column_mesh requires XYZ density with partitioned dimension divisible by RT size")
    if routes is not None:
        expected = list(geometry.grid_shape)
        expected[axis] += -count % mesh.devices.shape[-1]
        if tuple(expected) != shape:
            raise ValueError("material does not match the padded slab camera grid")
    if count is None:
        count = shape[axis]
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 0 < count <= shape[axis]:
        raise ValueError("column_count must be a positive integer within the padded sky width")
    rt = mesh.axis_names[-1]
    slab = P(*([None]*axis + [rt]))
    # Spatial overrides belong in fields. A replicated per-cell parameter
    # could accidentally broadcast to each local slab with the wrong extent.
    if any(jnp.ndim(x) for x in tree.leaves(parameters)):
        raise ValueError("column_mesh requires scalar parameter leaves, use fields for spatial overrides")
    # Covariance validity is a whole-cloud condition. Validate before
    # manual partitioning. Oblique rays need the full tensor.
    if "velocity_covariance_m2_s2" in fields and (config.lines or config.zeeman is not None):
        if "velocity_variance_m2_s2" in fields:
            raise ValueError("Specify only one of velocity_variance_m2_s2 and velocity_covariance_m2_s2")
        fields = dict(fields)
        covariance = covariance_field(fields.pop("velocity_covariance_m2_s2"), shape, jnp.dtype(config.run.precision))
        if routes is None:
            fields["velocity_variance_m2_s2"] = diagonal_variance(covariance)
        else:
            fields["velocity_covariance_m2_s2"] = covariance

    specs = {}
    for name, value in fields.items():
        dims = jnp.shape(value)
        uniform = name in ("velocity", "magnetic_field", "velocity_variance_m2_s2") and dims == (3,)
        uniform |= name.endswith(("_populations_m3", "_excitation_mean_intensity")) and len(dims) == 1
        if name.endswith("_boundary_iquv") or name == "cell_size_m" or not dims or uniform:
            specs[name] = P()
        elif dims[:3] == shape:
            specs[name] = slab
        else:
            raise ValueError(f"column_mesh requires full XYZ leading dimensions for {name}")

    # Solve globally before entering the manual camera map. Only the
    # resulting number densities cross into the per-slab line kernels.
    groups = _validated_geometry(config, fields, shape, nonlocal_geometry)
    populations, diagnostics = {}, {}
    if groups:
        if count != shape[axis]:
            raise ValueError("nonlocal column_mesh requires an unpadded physical grid")
        dtype = jnp.dtype(config.run.precision)
        velocity, variance = _kinematics(config, fields, shape, dtype)
        hydrogen = _real_array(fields["density"], dtype, "density") / _MASS_PER_H2_KG
        for line, catalog in zip(_bind_parameters(config, parameters).lines, catalogs, strict=True):
            if line.name not in groups:
                continue
            temperature, micro, abundance = _line_inputs(line, fields, shape, dtype)
            properties = catalog.excitation if catalog.excitation is not None else catalog.catalog
            populations[line.name], info = _nonlocal_populations(
                line, properties, hydrogen, hydrogen * abundance, temperature, micro, velocity, variance,
                dtype, groups[line.name], None, False, cell_mesh=mesh,
            )
            diagnostics.update({f"line_{line.name}_{key}": value for key, value in info.items()})

    def local(data, params, plan, solved):
        images, pixel, spectra, diagnostics = _render(
            config, data, line_catalogs=catalogs, parameters=params, columns=True,
            camera=geometry, ray_mesh=mesh if plan else None, routes=plan, solved=solved,
        )
        cells = {k: v for k, v in diagnostics.items() if v.ndim >= 3}
        metadata = {k: v for k, v in diagnostics.items() if v.ndim < 3}
        if plan is None:
            images = tree.map(lambda x: jnp.moveaxis(x, -2, 0), images)
        return images, cells, (pixel, spectra, metadata)

    # Only pixel metadata, spectra, uniform boundaries and transition IDs are
    # replicated. Keep camera outputs partitioned until after transport.
    images, cells, (pixel, spectra, metadata) = shard_map(
        local, mesh=mesh, axis_names={rt}, in_specs=(specs, P(), P(rt), slab),
        out_specs=(P(rt), slab, P()), check_vma=False,
    )(dict(fields), parameters, routes, populations)
    if routes is None:
        images = tree.map(lambda x: jnp.moveaxis(x[:count], 0, -2), images)
    else:
        cam = geometry
        nx, ny = cam.image_shape

        def restore(*parts):
            if cam.inverse is None:
                flat = parts[0][:nx*ny]
            else:
                split = cam.split
                flat = jnp.concatenate((parts[0][:split], parts[1][:nx*ny-split]))[cam.inverse]
            return jnp.moveaxis(flat, 0, -2).reshape(*flat.shape[1:-1], nx, ny, 4)

        images = tree.map(restore, *images)
        metadata["pixel_x_edges_m"] = jnp.asarray(cam.x_edges_m, pixel.dtype)
        metadata["pixel_y_edges_m"] = jnp.asarray(cam.y_edges_m, pixel.dtype)
    if obs.beam_fwhm_arcsec is not None:
        images = tree.map(lambda x: _beam_planes(x, mesh), images)
    outputs = _apply_observation(_bind_parameters(config, parameters), images, pixel, spectra)
    outputs.update(tree.map(lambda x: lax.slice_in_dim(x, 0, count, axis=axis), cells))
    outputs.update(metadata)
    outputs.update(diagnostics)
    return outputs


def _render(config, fields, *, line_catalogs, parameters, camera=None, illumination=None, nonlocal_geometry=None,
            ray_mesh=None, angle_mesh=None, shard_krylov_basis=False, columns=False, routes=None, solved=None, cell_mesh=None):
    if config.run.precision == "float64" and not jax_config.x64_enabled:
        raise ValueError("float64 requires JAX_ENABLE_X64=1 before rendering")
    dtype = jnp.dtype(config.run.precision)
    if len(line_catalogs) != len(config.lines):
        raise ValueError("supply line_catalogs=prepare_line_catalogs(config) for the named line models")
    if "density" not in fields:
        raise ValueError("fields require density in kg m^-3")
    density = _real_array(fields["density"], dtype, "density")
    if density.ndim != 3 or min(density.shape) == 0:
        raise ValueError("density must be a nonempty three-dimensional XYZ grid")
    shape = density.shape

    oblique = config.observation.oblique
    if ray_mesh is not None:
        if oblique is None or not transport_mesh(ray_mesh):
            raise ValueError("ray_mesh requires an oblique camera and a 1D mesh or a (data, rt) mesh")
    if oblique is not None:
        if camera is None or (routes is None and camera.camera.grid_shape != shape) or camera.settings != oblique:
            raise ValueError("prepare_forward_camera must match the oblique view and density grid")
        cell_size = camera.camera.cell_size_m if routes is None else camera.cell_size_m
        supplied_size = config.input.cell_size_m
        if supplied_size is None:
            supplied_size = fields.get("cell_size_m")
        if supplied_size is not None and not isinstance(supplied_size, Tracer):
            supplied_size = np.asarray(supplied_size, dtype=np.float64)
            if supplied_size.shape not in ((), (3,)) or not np.array_equal(
                np.broadcast_to(supplied_size, (3,)), cell_size,
            ):
                raise ValueError("rebuild the oblique camera after changing cell_size_m")
    else:
        if camera is not None:
            raise ValueError("camera applies to an oblique observation")
        cell_size = _cell_size_value(config, fields)
    cell_size = _real_array(cell_size, dtype, "cell_size_m")
    if cell_size.shape not in ((), (3,)):
        raise ValueError("cell_size_m must be a scalar or an XYZ vector")
    cell_size = jnp.broadcast_to(cell_size, (3,))
    static = config
    config = _bind_parameters(config, parameters)
    full_volume = static.illumination is not None and not static.illumination.mueller_camera_only
    if shard_krylov_basis and angle_mesh is None:
        raise ValueError("shard_krylov_basis requires angle_mesh")
    if angle_mesh is not None:
        if not full_volume and not any(line.mode in _NONLOCAL_LINE_MODES for line in static.lines):
            raise ValueError("angle_mesh requires nonlocal line excitation, dipole scattering or full Mueller illumination")
        if ray_mesh is not None and ray_mesh != angle_mesh:
            raise ValueError("use the same mesh for angle_mesh and ray_mesh")
    illumination_products, illuminated_views = {}, ()
    pumping = None
    if static.illumination is not None:
        if (illumination is None or illumination.model != static.illumination or illumination.shape != shape
                or illumination.observation != static.observation):
            raise ValueError("prepare_forward_illumination must match the configuration and density grid")
        supplied_size = _cell_size_value(static, fields)
        if not isinstance(supplied_size, Tracer) and not np.array_equal(
            np.broadcast_to(supplied_size, (3,)), illumination.spacing,
        ):
            raise ValueError("rebuild illumination geometry after changing cell_size_m")
        positions = fields.get("illumination_source_positions_m")
        if positions is not None and not isinstance(positions, Tracer) and not np.array_equal(
            np.atleast_2d(positions), illumination.positions,
        ):
            raise ValueError("rebuild illumination geometry after changing source positions")
        include_mean = any(line.excitation_radiation == "illumination" for line in config.lines)
        illumination_products, illuminated_views = _render_illumination(
            config.illumination, fields, density, illumination, include_mean_intensity=include_mean,
            angle_mesh=angle_mesh if full_volume else None, ray_mesh=ray_mesh, cell_mesh=cell_mesh,
            shard_krylov_basis=shard_krylov_basis,
        )
        # Traced geometry cannot raise the host errors above. Invalidate
        # both the volume and the direct image, including their tangents.
        if isinstance(supplied_size, Tracer) or isinstance(positions, Tracer):
            valid = jnp.array_equal(jnp.broadcast_to(supplied_size, (3,)), illumination.spacing)
            if positions is not None:
                valid &= jnp.array_equal(jnp.atleast_2d(positions), illumination.positions)
            factor = jnp.where(valid, 1., jnp.nan)
            for group in (illumination_products, *illuminated_views):
                for key, value in group.items():
                    if key != "illumination_frequency_hz":
                        group[key] = value & valid if value.dtype == jnp.bool_ else value * factor
        if include_mean:
            pumping = static.illumination.frequencies_hz, illumination_products["illumination_mean_intensity"]
    elif illumination is not None:
        raise ValueError("prepared illumination requires a configured illumination model")

    def add_illumination(products, index):
        if not illuminated_views:
            return
        view = illuminated_views[index].copy()
        contrast = view["illumination_contrast_iquv"]
        beam = _beam(config.observation, products["pixel_size_m"])
        if beam is not None:
            if ray_mesh is not None:
                # Keep the spatial FFT local. Auto-partitioning a singleton
                # band can otherwise leave the CPU FFT with a tiled layout.
                rt = ray_mesh.axis_names[-1]
                spec = P(rt) if contrast.shape[0] % ray_mesh.devices.shape[-1] == 0 else P()
                view["illumination_beam_iquv"] = shard_map(
                    convolve_stokes_beam, mesh=ray_mesh, axis_names={rt},
                    in_specs=(spec, P()), out_specs=spec, check_vma=False,
                )(contrast, beam)
            else:
                view["illumination_beam_iquv"] = convolve_stokes_beam(contrast, beam)
        if not config.observation.output_contrast:
            del view["illumination_contrast_iquv"]
        products.update(view)

    if _requires_magnetic_field(static, parameters):
        field = _vector_field(fields, "magnetic_field", shape, dtype)
    else:
        field = jnp.zeros(3, dtype=dtype)
    velocity, variance = _kinematics(config, fields, shape, dtype)
    geometry = {} if solved else _validated_geometry(static, fields, shape, nonlocal_geometry)

    prepared = []
    local_groups = _local_groups(config.lines, line_catalogs, fields)
    local_solutions = {}
    outputs = illumination_products
    for line, catalog in zip(config.lines, line_catalogs, strict=True):
        name = line.name
        temperature, micro, abundance = _line_inputs(line, fields, shape, dtype)
        state = prepare_cloud_line(
            line, catalog, fields, density, temperature, micro, abundance, dtype, illumination=pumping,
            nonlocal_geometry=geometry.get(name), angle_mesh=angle_mesh, shard_krylov_basis=shard_krylov_basis,
            velocity=velocity, variance=variance,
            local_solutions=local_solutions, local_group=local_groups.get(name),
            solved_populations=solved.get(name) if solved else None,
        )
        prepared.append(state)
        outputs.update({f"line_{name}_{key}": value for key, value in state.diagnostics.items()})

    spectra = _prepare_spectra(config, prepared, dtype)
    if oblique is not None:
        products = _render_oblique(config, fields, density, velocity, field, variance, prepared, spectra, camera, ray_mesh, routes)
        if routes is not None:
            return products, jnp.asarray(camera.pixel_size_m, dtype), spectra, outputs
        add_illumination(products, 0)
        outputs.update(products)
        return outputs

    views = config.observation.los_axes or (config.observation.los_axis,)
    for index, los_axis in enumerate(views):
        products, pixel = _render_view(config, fields, density, cell_size, velocity, field, variance, prepared, spectra, los_axis)
        if columns:
            return products, pixel, spectra, outputs
        products = _apply_observation(config, products, pixel, spectra)
        add_illumination(products, index)
        prefix = view_product_prefix(los_axis) if len(views) > 1 else ""
        outputs.update({prefix + key: value for key, value in products.items()})
    return outputs
