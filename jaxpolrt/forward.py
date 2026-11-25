"""Array-native forward rendering in a receding-positive observer frame."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from jax import Array, checkpoint, config as jax_config, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .config import _OBSERVER_AXES, _opposite_axis
from .dust import _LIGHT_SPEED, planck_nu, render_thermal_dust
from .molecular import gaussian_doppler_offsets, lte_line_integrated_extinction, radio_frequency_offset
from .zeeman import render_zeeman_triplet

if TYPE_CHECKING:
    from .config import ForwardConfig


_AXES = {"x": (1, 2, 0), "y": (2, 0, 1), "z": (0, 1, 2)}
_MASS_PER_H2_KG = 2.8 * 1.6735575e-27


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


def _scalar_field(fields, name, default, shape, dtype, axes, sign):
    value = fields.get(name, default)
    if value is None:
        raise ValueError(f"supply {name} in the fields or set its model value in the config")
    value = _real_array(value, dtype, name)
    if value.ndim:
        try:
            value = jnp.broadcast_to(value, shape)
        except ValueError as error:
            raise ValueError(f"{name} must broadcast to the density grid {shape}") from error
    return _in_camera(value, axes, sign)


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


def _boundary(frequency: Array, temperature) -> Array:
    intensity = planck_nu(frequency, jnp.asarray(temperature, dtype=frequency.dtype))
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, zero), axis=-1)


def _render_dust(dust, frequency, density, temperature, field, alignment, ds):
    kappa_i, kappa_p = (
        jnp.broadcast_to(jnp.asarray(value, dtype=density.dtype), frequency.shape)
        for value in (dust.kappa_i_m2_kg, dust.kappa_p_m2_kg)
    )
    boundary = _boundary(frequency, dust.background_temperature_k)

    def image(band):
        nu, opacity, dichroic_opacity, incident = band
        return render_thermal_dust(
            nu, temperature, density, opacity, dichroic_opacity, field, ds,
            alignment, stokes_in=incident,
        )

    return lax.map(checkpoint(image), (frequency, kappa_i, kappa_p, boundary)), boundary


def _render_zeeman(line, observation, run, density, temperature, velocity, field, ds):
    dtype = density.dtype
    rest = jnp.asarray(line.rest_frequency_hz, dtype=dtype)
    channel_velocity = jnp.linspace(
        observation.line_velocity_min_m_s,
        observation.line_velocity_max_m_s,
        observation.line_channels,
        dtype=dtype,
    )
    frequency_offset = radio_frequency_offset(rest, -channel_velocity)
    frequency = rest + frequency_offset
    boundary = _boundary(frequency, line.background_temperature_k)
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

    def spectrum_channel(channel):
        nu, channel_velocity_receding, incident = channel
        detuning = radio_frequency_offset(rest, velocity - channel_velocity_receding)
        return render_zeeman_triplet(
            nu, None, sigma, strength, field, coefficient, temperature, ds,
            stokes_in=incident, detuning_hz=detuning,
        )

    cube = lax.map(
        checkpoint(spectrum_channel), (frequency, channel_velocity, boundary),
        batch_size=min(run.channel_batch_size, observation.line_channels),
    )
    return {
        "zeeman_iquv": cube,
        "zeeman_boundary_iquv": boundary,
        "line_frequency_hz": frequency,
        "line_frequency_offset_hz": frequency_offset,
        "line_velocity_receding_m_s": channel_velocity,
    }


def render_forward(config: ForwardConfig, fields: Mapping[str, ArrayLike]) -> dict[str, Array]:
    """Render finite-depth dust and/or a normal Gaussian Zeeman transition.

    Supply SI density (kg m⁻³) as a nonempty XYZ array. Velocity (m/s) and
    magnetic field (T) end in world XYZ components and may be uniform or
    broadcast over the density grid. A scalar or XYZ cell size in metres
    comes from config.input.cell_size_m or fields["cell_size_m"], with the
    config value taking precedence. Optional per-model dust_temperature_k
    and gas_temperature_k override a common temperature_k field, followed
    by the configured model temperatures. A dust_alignment field can
    override the configured alignment. These fields broadcast over the
    grid. The physical input arrays need finite values, nonnegative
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

    Image arrays have shape (frequency, camera_x, camera_y, 4) with Stokes
    IQUV and absolute specific intensity in W m⁻² Hz⁻¹ sr⁻¹. The incident
    boundary is also returned for each product as (frequency, 4). Dust
    and line products are separately propagated. Pass a validated config
    as a fixed object when tracing with JAX; this function neither reads
    paths nor changes global JAX settings.
    """
    if config.run.precision == "float64" and not jax_config.x64_enabled:
        raise ValueError("float64 requires JAX_ENABLE_X64=1 before rendering")
    dtype = jnp.dtype(config.run.precision)
    axes, sign = _view(config.observation.view)
    if "density" not in fields:
        raise ValueError("fields require density in kg m^-3")
    density = _real_array(fields["density"], dtype, "density")
    if density.ndim != 3 or min(density.shape) == 0:
        raise ValueError("density must be a nonempty three-dimensional XYZ grid")
    shape = density.shape
    density = _in_camera(density, axes, sign)

    cell_size = config.input.cell_size_m
    if cell_size is None:
        cell_size = fields.get("cell_size_m")
    if cell_size is None:
        raise ValueError("supply cell_size_m through the input config or fields")
    cell_size = _real_array(cell_size, dtype, "cell_size_m")
    if cell_size.shape not in ((), (3,)):
        raise ValueError("cell_size_m must be a scalar or an XYZ vector")
    cell_size = jnp.broadcast_to(cell_size, (3,))
    ds = cell_size[axes[2]]
    outputs = {"pixel_size_m": jnp.stack((cell_size[axes[0]], cell_size[axes[1]]))}

    dust = config.dust
    line = config.zeeman
    polarized_opacity = 0.0 if dust is None else dust.kappa_p_m2_kg
    if not isinstance(polarized_opacity, tuple):
        polarized_opacity = (polarized_opacity,)
    if line is not None or any(value != 0 for value in polarized_opacity):
        field = _vector_field(fields, "magnetic_field", shape, dtype)
        field = jnp.stack((
            sign * _in_camera(field[..., axes[0]], axes, sign),
            _in_camera(field[..., axes[1]], axes, sign),
            sign * _in_camera(field[..., axes[2]], axes, sign),
        ), axis=-1)
    else:
        field = jnp.zeros(3, dtype=dtype)

    if dust is not None:
        fallback = fields.get("temperature_k", dust.temperature_k)
        temperature = _scalar_field(fields, "dust_temperature_k", fallback, shape, dtype, axes, sign)
        alignment = _scalar_field(fields, "dust_alignment", dust.alignment, shape, dtype, axes, sign)
        frequency = jnp.asarray(config.observation.dust_frequencies_hz, dtype=dtype)
        cube, boundary = _render_dust(dust, frequency, density, temperature, field, alignment, ds)
        outputs.update(dust_iquv=cube, dust_boundary_iquv=boundary, dust_frequency_hz=frequency)
    if line is not None:
        fallback = fields.get("temperature_k", line.temperature_k)
        temperature = _scalar_field(fields, "gas_temperature_k", fallback, shape, dtype, axes, sign)
        velocity = _vector_field(fields, "velocity", shape, dtype)
        velocity = _in_camera(observer_projection(velocity, config.observation.view), axes, sign)
        outputs.update(_render_zeeman(line, config.observation, config.run, density, temperature, velocity, field, ds))
    return outputs
