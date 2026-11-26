"""Catalog-backed molecular excitation and axis-camera line rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from jax import Array, checkpoint, lax
import jax.numpy as jnp
import numpy as np

from .anomalous import render_zeeman_pattern
from .catalogs import BOHR_MAGNETON_HZ_T, load_anomalous_catalog, load_lamda_catalog
from .dust import _BOLTZMANN_CONSTANT, planck_nu
from .excitation import downward_collision_rates, solve_escape_probability
from .molecular import (
    lte_line_integrated_extinction,
    population_line_coefficients,
    radio_frequency_offset,
    render_gaussian_line,
)
from .zeeman import render_zeeman_triplet

if TYPE_CHECKING:
    from .catalogs import AnomalousCatalog, LamdaCatalog
    from .config import ForwardConfig, LineConfig


_MASS_PER_H2_KG = 2.8 * 1.6735575e-27


@dataclass(frozen=True, eq=False)
class _PreparedCatalog:
    selection: tuple
    catalog: LamdaCatalog | AnomalousCatalog
    upper: tuple[int, ...]
    lower: tuple[int, ...]
    rest_hz: np.ndarray
    einstein_a_s: np.ndarray
    triplet_coefficient_hz_t: np.ndarray | None = None
    shifts_hz_t: np.ndarray | None = None
    weights: np.ndarray | None = None
    damping_hz: np.ndarray | None = None


@dataclass(frozen=True)
class _PreparedLine:
    catalog: _PreparedCatalog
    temperature: Array
    micro: Array
    extinction: tuple[Array, ...]
    emission: tuple[Array, ...] | None
    boundary: Array | None
    diagnostics: dict[str, Array]


def prepare_line_catalogs(config: ForwardConfig) -> tuple[_PreparedCatalog, ...]:
    """Read host catalogs in configured order. Call before tracing the camera."""
    return tuple(_prepare_catalog(line) for line in config.lines)


def _catalog_selection(line):
    return (
        line.mode, line.catalog, line.zeeman_catalog, line.transitions, line.levels, line.damping,
        tuple(collider for collider, _ in line.collider_fractions),
    )


def _prepare_catalog(line):
    selection = _catalog_selection(line)
    if line.mode in ("triplet", "zeeman"):
        catalog = load_anomalous_catalog(line.catalog, line.zeeman_catalog, transition_ids=line.transitions)
        transitions = catalog.transitions
        upper = tuple(t.upper for t in transitions)
        lower = tuple(t.lower for t in transitions)
        rest = np.asarray([t.frequency_hz for t in transitions], dtype=np.float64)
        einstein_a = np.asarray([t.einstein_a_s for t in transitions], dtype=np.float64)
        if line.mode == "triplet":
            if any(t.lande_upper != t.lande_lower for t in transitions):
                raise ValueError(f"lines.{line.name}: triplet mode requires equal upper and lower Landé factors")
            # The triplet kernel's signed coefficient is defined for the
            # photon-axis Bz. A positive Landé factor gives positive blue V.
            coefficient = -BOHR_MAGNETON_HZ_T * np.asarray([t.lande_upper for t in transitions])
            return _PreparedCatalog(
                selection, catalog, upper, lower, rest, einstein_a, triplet_coefficient_hz_t=coefficient,
            )
        return _PreparedCatalog(
            selection, catalog, upper, lower, rest, einstein_a,
            shifts_hz_t=np.stack([t.component_shifts_hz_t for t in transitions]),
            weights=np.stack([t.component_weights for t in transitions]),
            damping_hz=np.asarray([0.0 if line.damping == "none" else t.radiative_hwhm_hz for t in transitions]),
        )

    catalog = load_lamda_catalog(line.catalog, levels=line.levels)
    lookup = {catalog_id: i for i, catalog_id in enumerate(catalog.transition_ids)}
    try:
        indices = [lookup[catalog_id] for catalog_id in line.transitions]
    except KeyError as err:
        raise ValueError(f"lines.{line.name}: selected transition {err.args[0]} is absent from retained levels") from err
    unknown_partners = {partner_id for partner_id, _ in line.collider_fractions}.difference(
        partner.lamda_id for partner in catalog.partners
    )
    if unknown_partners:
        raise ValueError(f"lines.{line.name}: unknown LAMDA collider ID {min(unknown_partners)}")
    return _PreparedCatalog(
        selection, catalog, tuple(map(int, catalog.upper[indices])), tuple(map(int, catalog.lower[indices])),
        catalog.frequency_hz[indices], catalog.einstein_a_s[indices],
    )


def _real_field(value, dtype, name):
    array = jnp.asarray(value)
    if not (jnp.issubdtype(array.dtype, jnp.floating) or jnp.issubdtype(array.dtype, jnp.integer)):
        raise ValueError(f"{name} must be real-valued")
    return array.astype(dtype)


def _broadcast_field(value, shape, dtype, name):
    array = _real_field(value, dtype, name)
    try:
        return jnp.broadcast_to(array, shape)
    except ValueError as err:
        raise ValueError(f"{name} must broadcast to {shape}") from err


def _line_boundary(line, fields, dtype):
    name = f"{line.name}_boundary_iquv"
    if name not in fields:
        return None
    value = _real_field(fields[name], dtype, name)
    shape = (line.line_channels, 4)
    if line.mode != "zeeman":
        shape = (len(line.transitions), *shape)
    if value.ndim == 0 or value.shape[-1] != 4:
        raise ValueError(f"{name} must end in four Stokes components")
    try:
        return jnp.broadcast_to(value, shape)
    except ValueError as err:
        raise ValueError(f"{name} must broadcast to {shape}") from err


def _local_populations(line, catalog, fields, hydrogen, molecule, temperature, micro, dtype):
    shape = molecule.shape
    if "velocity_variance_m2_s2" in fields:
        variance = fields["velocity_variance_m2_s2"]
        variance = _broadcast_field(variance, (*shape, 3), dtype, "velocity_variance_m2_s2").mean(axis=-1)
    else:
        variance = 0.0
    length_key = f"{line.name}_escape_length_m"
    length = _broadcast_field(fields.get(length_key, line.escape_length_m), shape, dtype, length_key)
    temperature = jnp.broadcast_to(temperature, shape)
    sigma = jnp.sqrt((_BOLTZMANN_CONSTANT / catalog.mass_kg) * temperature + micro**2 + variance)
    fractions = dict(line.collider_fractions)
    tolerance = 2e-11 if dtype == jnp.float64 else 2e-6
    n_levels = catalog.energies_k.size

    def solve_plane(inputs):
        h2, number, kinetic, escape_length, width = inputs
        vacuum = h2 == 0
        collisions = jnp.zeros((*h2.shape, n_levels, n_levels), dtype=dtype)
        for partner in catalog.partners:
            if partner.lamda_id not in fractions or not partner.upper.size:
                continue
            collider_density = fractions[partner.lamda_id] * h2
            coefficients = jnp.asarray(partner.downward_m3_s, dtype=dtype)
            if partner.temperature_k.size == 1:
                rates = collider_density[..., None] * coefficients[:, 0]
                collisions = collisions.at[..., partner.upper, partner.lower].add(rates)
                continue
            collisions += downward_collision_rates(
                kinetic, collider_density,
                jnp.asarray(partner.temperature_k, dtype=dtype), partner.upper, partner.lower,
                coefficients, n_levels=n_levels,
            )
        # Collision-only levels can be disconnected in vacuum. Connect them
        # for the temporary masked solve so its implicit Jacobian is finite.
        # These cells contribute neither populations nor line coefficients.
        collisions = collisions.at[..., 1:, 0].add(vacuum[..., None].astype(dtype))
        solution = solve_escape_probability(
            jnp.asarray(catalog.energies_k, dtype=dtype), jnp.asarray(catalog.weights, dtype=dtype),
            catalog.upper, catalog.lower,
            jnp.asarray(catalog.frequency_hz, dtype=dtype), jnp.asarray(catalog.einstein_a_s, dtype=dtype),
            collisions, number, escape_length, width, kinetic, line.background_temperature_k,
            tolerance=tolerance,
        )
        return (
            jnp.where(vacuum[..., None], 0, solution.fractions),
            vacuum | solution.converged,
            jnp.where(vacuum, 0, solution.iterations),
            jnp.where(vacuum, 0, solution.relative_balance_error),
        )

    level_fractions, converged, iterations, balance = lax.map(
        checkpoint(solve_plane), (hydrogen, molecule, temperature, length, sigma),
    )
    diagnostics = {
        "population_fraction": level_fractions,
        "excitation_converged": converged,
        "excitation_iterations": iterations,
        "excitation_relative_balance_error": balance,
    }
    return molecule[..., None] * level_fractions, diagnostics


def prepare_cloud_line(line, catalog, fields, density, temperature, micro, abundance, dtype):
    """Evaluate world-cell coefficients once for all camera views."""
    if catalog.selection != _catalog_selection(line):
        raise ValueError(f"lines.{line.name}: prepared catalog does not match the configured selection")
    properties = catalog.catalog
    rest = jnp.asarray(catalog.rest_hz, dtype=dtype)
    einstein_a = jnp.asarray(catalog.einstein_a_s, dtype=dtype)
    weights = jnp.asarray(properties.weights, dtype=dtype)
    diagnostics = {}
    boundary = _line_boundary(line, fields, dtype)
    if line.mode == "populations":
        field = f"{line.name}_populations_m3"
        if field not in fields:
            raise ValueError(f"fields require {field} for supplied-populations mode")
        values = _real_field(fields[field], dtype, field)
        if values.shape[-1:] != weights.shape:
            raise ValueError(f"{field} must have a final axis of {weights.size} retained levels")
        populations = _broadcast_field(values, (*density.shape, weights.size), dtype, field)
    elif line.mode == "escape_probability":
        hydrogen = density / _MASS_PER_H2_KG
        populations, diagnostics = _local_populations(
            line, properties, fields, hydrogen, hydrogen * abundance, temperature, micro, dtype,
        )
    else:
        molecule_density = density * (abundance / _MASS_PER_H2_KG)
        energies = jnp.asarray(properties.energies_k, dtype=dtype)
        extinction = tuple(
            lte_line_integrated_extinction(
                molecule_density, temperature, energies, weights, upper, lower, rest[i], einstein_a[i],
            )
            for i, (upper, lower) in enumerate(zip(catalog.upper, catalog.lower, strict=True))
        )
        return _PreparedLine(catalog, temperature, micro, extinction, None, boundary, diagnostics)

    extinction, emission = zip(*(
        population_line_coefficients(
            populations[..., lower], populations[..., upper], weights[upper] / weights[lower], rest[i], einstein_a[i],
        )
        for i, (upper, lower) in enumerate(zip(catalog.upper, catalog.lower, strict=True))
    ), strict=True)
    return _PreparedLine(catalog, temperature, micro, extinction, emission, boundary, diagnostics)


def _planck_boundary(frequency, temperature):
    intensity = planck_nu(frequency, jnp.asarray(temperature, dtype=frequency.dtype))
    zero = jnp.zeros_like(intensity)
    return jnp.stack((intensity, zero, zero, zero), axis=-1)


def _render_line_windows(line, prepared, channel_velocity, velocity, field, ds, orient, temperature, sigma_v, batch):
    catalog = prepared.catalog
    dtype = channel_velocity.dtype
    rest = jnp.asarray(catalog.rest_hz, dtype=dtype)
    offsets = radio_frequency_offset(rest[:, None], -channel_velocity)
    channels = rest[:, None] + offsets
    boundary = prepared.boundary
    if boundary is None:
        boundary = _planck_boundary(channels, line.background_temperature_k)
    images = []
    for i in range(rest.size):
        sigma = radio_frequency_offset(rest[i], sigma_v)
        opacity = orient(prepared.extinction[i])
        emission = None if prepared.emission is None else orient(prepared.emission[i])
        if line.mode == "triplet":
            coefficient = jnp.asarray(catalog.triplet_coefficient_hz_t[i], dtype=dtype)

            def image(inputs):
                nu, channel_v, incident = inputs
                detuning = radio_frequency_offset(rest[i], velocity - channel_v)
                return render_zeeman_triplet(
                    nu, None, sigma, opacity, field, coefficient, temperature, ds,
                    stokes_in=incident, detuning_hz=detuning,
                )
        else:
            def image(inputs):
                nu, channel_v, incident = inputs
                detuning = radio_frequency_offset(rest[i], velocity - channel_v)
                source = opacity * planck_nu(nu, temperature) if emission is None else emission
                intensity = render_gaussian_line(detuning, 0.0, sigma, opacity, source, ds, intensity_in=incident[0])
                if prepared.boundary is None:
                    zero = jnp.zeros_like(intensity)
                    return jnp.stack((intensity, zero, zero, zero), axis=-1)
                # Polarized incident light sees the same scalar extinction,
                # with spontaneous emission entering only Stokes I.
                transmission = render_gaussian_line(detuning, 0.0, sigma, opacity, 0.0, ds, intensity_in=1.0)
                polarization = transmission[..., None] * incident[1:]
                return jnp.concatenate((intensity[..., None], polarization), axis=-1)

        images.append(lax.map(checkpoint(image), (channels[i], channel_velocity, boundary[i]), batch_size=batch))
    return jnp.stack(images), boundary, channels, offsets


def _render_overlapping(line, prepared, channel_velocity, velocity, field, ds, orient, temperature, sigma_v, batch):
    catalog = prepared.catalog
    dtype = channel_velocity.dtype
    rest = jnp.asarray(catalog.rest_hz, dtype=dtype)
    reference = rest[0]
    # Form rest-frequency separations before transferring the catalog to the
    # working dtype. The narrow Doppler profile never subtracts two carriers.
    separation = jnp.asarray(catalog.rest_hz[0] - catalog.rest_hz, dtype=dtype)
    offsets = radio_frequency_offset(reference, -channel_velocity)
    channels = reference + offsets
    boundary = prepared.boundary
    if boundary is None:
        boundary = _planck_boundary(channels, line.background_temperature_k)
    sigma = radio_frequency_offset(rest, sigma_v[..., None])
    opacity = jnp.stack([orient(value) for value in prepared.extinction], axis=-1)
    shifts = jnp.asarray(catalog.shifts_hz_t, dtype=dtype)
    weights = jnp.asarray(catalog.weights, dtype=dtype)
    damping = jnp.asarray(catalog.damping_hz, dtype=dtype)

    def image(inputs):
        nu, channel_v, incident = inputs
        detuning = (
            separation + radio_frequency_offset(separation, -channel_v)
            + radio_frequency_offset(rest, (velocity - channel_v)[..., None])
        )
        return render_zeeman_pattern(
            nu, None, sigma, opacity, field, shifts, weights, temperature, ds,
            damping_hz=damping, dispersion=line.dispersion is not False, stokes_in=incident, detuning_hz=detuning,
        )

    cube = lax.map(checkpoint(image), (channels, channel_velocity, boundary), batch_size=batch)
    return cube, boundary, channels, offsets


def render_cloud_line(
    line, prepared, channel_velocity, velocity, field, ds, *, orient, channel_batch_size, velocity_variance=None,
):
    """Render one axis camera. Input channel and gas velocities are receding-positive."""
    temperature = orient(prepared.temperature)
    micro = orient(prepared.micro)
    variance = 0.0 if velocity_variance is None else velocity_variance
    mass = prepared.catalog.catalog.mass_kg
    sigma_v = jnp.sqrt((_BOLTZMANN_CONSTANT / mass) * temperature + micro**2 + variance)
    batch = min(channel_batch_size, channel_velocity.size)
    render = _render_overlapping if line.mode == "zeeman" else _render_line_windows
    cube, boundary, frequency, offsets = render(
        line, prepared, channel_velocity, velocity, field, ds, orient, temperature, sigma_v, batch,
    )
    return {
        "iquv": cube,
        "boundary_iquv": boundary,
        "frequency_hz": frequency,
        "frequency_offset_hz": offsets,
        "velocity_receding_m_s": channel_velocity,
        "rest_frequency_hz": jnp.asarray(prepared.catalog.rest_hz, dtype=channel_velocity.dtype),
    }
