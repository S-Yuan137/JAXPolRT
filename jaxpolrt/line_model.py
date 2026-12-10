"""Catalog-backed molecular excitation and axis-camera line rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from jax import Array, checkpoint, lax
import jax.numpy as jnp
import numpy as np

from .anomalous import render_zeeman_pattern, zeeman_pattern_coefficients, zeeman_population_pattern_coefficients
from .catalogs import BOHR_MAGNETON_HZ_T, load_anomalous_catalog, load_lamda_catalog
from .config import (
    _ANOMALOUS_LINE_MODES, _EXCITATION_LINE_MODES, _LOCAL_LINE_MODES, _NONLOCAL_LINE_MODES,
    _POLARIZED_LINE_MODES, _PRESCRIBED_POPULATION_MODES,
)
from .coupled import _planck_boundary, _render_triplet_channel, render_line_pair, render_lte_pair
from .dust import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT, planck_nu, planck_nu_difference
from .excitation import _blackbody_occupation, _convergence_multiplier, downward_collision_rates, solve_escape_probability
from .molecular import (
    lte_line_integrated_extinction,
    population_line_coefficients,
    radio_frequency_offset,
    render_gaussian_line,
)
from .nonlocal_cartesian import solve_nonlocal_cartesian
from .stokes import _formal_solve_rays, _mean_transmission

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
    excitation: LamdaCatalog | None = None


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
    if line.mode in _POLARIZED_LINE_MODES:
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
        excitation = None
        if line.mode in _EXCITATION_LINE_MODES:
            excitation = _load_excitation_catalog(line)
            if not set(line.transitions).issubset(excitation.transition_ids):
                raise ValueError(f"lines.{line.name}: selected Zeeman transition is absent from retained levels")
        return _PreparedCatalog(
            selection, catalog, upper, lower, rest, einstein_a,
            shifts_hz_t=np.stack([t.component_shifts_hz_t for t in transitions]),
            weights=np.stack([t.component_weights for t in transitions]),
            damping_hz=np.asarray([0.0 if line.damping == "none" else t.radiative_hwhm_hz for t in transitions]),
            excitation=excitation,
        )

    catalog = _load_excitation_catalog(line)
    lookup = {catalog_id: i for i, catalog_id in enumerate(catalog.transition_ids)}
    try:
        indices = [lookup[catalog_id] for catalog_id in line.transitions]
    except KeyError as err:
        raise ValueError(f"lines.{line.name}: selected transition {err.args[0]} is absent from retained levels") from err
    return _PreparedCatalog(
        selection, catalog, tuple(map(int, catalog.upper[indices])), tuple(map(int, catalog.lower[indices])),
        catalog.frequency_hz[indices], catalog.einstein_a_s[indices],
    )


def _load_excitation_catalog(line):
    catalog = load_lamda_catalog(line.catalog, levels=line.levels)
    unknown_partners = {partner_id for partner_id, _ in line.collider_fractions}.difference(
        partner.lamda_id for partner in catalog.partners
    )
    if unknown_partners:
        raise ValueError(f"lines.{line.name}: unknown LAMDA collider ID {min(unknown_partners)}")
    return catalog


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
    if line.mode not in _ANOMALOUS_LINE_MODES:
        shape = (len(line.transitions), *shape)
    if value.ndim == 0 or value.shape[-1] != 4:
        raise ValueError(f"{name} must end in four Stokes components")
    try:
        return jnp.broadcast_to(value, shape)
    except ValueError as err:
        raise ValueError(f"{name} must broadcast to {shape}") from err


def _excitation_occupation(line, catalog, fields, shape, dtype, illumination):
    if line.excitation_radiation == "blackbody":
        return None
    rest = catalog.frequency_hz
    key = f"{line.name}_excitation_mean_intensity"
    if line.excitation_radiation == "prescribed":
        if key not in fields:
            raise ValueError(f"fields require {key} for prescribed excitation radiation")
        intensity = _broadcast_field(fields[key], (*shape, rest.size), dtype, key)
    else:
        if illumination is None:
            raise ValueError(f"lines.{line.name}: illumination radiation was not prepared")
        frequency, mean = illumination
        # Interpolate the smooth continuum at all retained rest frequencies.
        # Build weights from host FP64 frequencies before casting the data.
        order = np.argsort(frequency)
        bands = np.asarray(frequency)[order]
        if np.any((rest < bands[0]) | (rest > bands[-1])):
            raise ValueError(
                f"lines.{line.name}: illumination.frequencies_hz spans {bands[0]:.12g} to {bands[-1]:.12g} Hz, "
                f"but retained excitation transitions span {rest.min():.12g} to {rest.max():.12g} Hz. "
                "Extend the illumination bands or choose a smaller retained level set."
            )
        if bands.size == 1:
            intensity = jnp.broadcast_to(mean[0, ..., None], (*shape, rest.size))
        else:
            upper = np.clip(np.searchsorted(bands, rest), 1, bands.size - 1)
            lower = upper - 1
            fraction = jnp.asarray((rest - bands[lower]) / (bands[upper] - bands[lower]), dtype=dtype)
            low = jnp.moveaxis(mean[order[lower]], 0, -1)
            high = jnp.moveaxis(mean[order[upper]], 0, -1)
            intensity = (1 - fraction) * low + fraction * high
    rest = jnp.asarray(rest, dtype=dtype)
    return ((intensity / (2 * _PLANCK_CONSTANT)) / rest) * (_LIGHT_SPEED / rest)**2


def _cloud_collision_rates(catalog, fractions, hydrogen, kinetic, dtype, *, vacuum_limit=False):
    n_levels = catalog.energies_k.size
    rates = jnp.zeros((*hydrogen.shape, n_levels, n_levels), dtype=dtype)
    per_h2 = jnp.zeros_like(rates) if vacuum_limit else None
    for partner in catalog.partners:
        if partner.lamda_id not in fractions or not partner.upper.size:
            continue
        collider_fraction = jnp.asarray(fractions[partner.lamda_id], dtype=dtype)
        collider_density = collider_fraction * hydrogen
        coefficients = jnp.asarray(partner.downward_m3_s, dtype=dtype)
        if partner.temperature_k.size == 1:
            downward = coefficients[:, 0]
            rates = rates.at[..., partner.upper, partner.lower].add(collider_density[..., None] * downward)
            if vacuum_limit:
                per_h2 = per_h2.at[..., partner.upper, partner.lower].add(collider_fraction[..., None] * downward)
        else:
            temperatures = jnp.asarray(partner.temperature_k, dtype=dtype)
            rates += downward_collision_rates(
                kinetic, collider_density, temperatures, partner.upper, partner.lower, coefficients, n_levels=n_levels,
            )
            if vacuum_limit:
                per_h2 += downward_collision_rates(
                    kinetic, collider_fraction, temperatures, partner.upper, partner.lower, coefficients, n_levels=n_levels,
                )
    return rates, per_h2


def _local_populations(line, catalog, fields, hydrogen, molecule, temperature, micro, dtype, occupation):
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
    uniform_fractions = {}
    spatial_fractions = {}
    for partner, fraction in line.collider_fractions:
        if jnp.ndim(fraction) == 0:
            uniform_fractions[partner] = fraction
        else:
            name = f"lines.{line.name}.collider_fractions.{partner}"
            spatial_fractions[partner] = _broadcast_field(fraction, shape, dtype, name)
    tolerance = 2e-11 if dtype == jnp.float64 else 2e-6
    n_levels = catalog.energies_k.size
    components = [{level} for level in range(n_levels)]
    for upper, lower in zip(catalog.upper, catalog.lower, strict=True):
        joined = set().union(*(group for group in components if upper in group or lower in group))
        components = [group for group in components if not joined.intersection(group)] + [joined]
    components = [tuple(sorted(group)) for group in sorted(components, key=min)]

    def vacuum_limit(collision_per_h2, kinetic, photon, vacuum):
        # Within a radiatively disconnected component, the zero-density
        # limit is radiative balance. Between components the leading-order
        # collisional flow fixes their relative populations, independently
        # of the magnitude of the vanishing density.
        energy = jnp.asarray(catalog.energies_k, dtype=dtype)
        statistical = jnp.asarray(catalog.weights, dtype=dtype)
        gap = jnp.maximum(energy[None, :] - energy[:, None], 0)
        collision = collision_per_h2 + jnp.swapaxes(collision_per_h2, -1, -2) * (
            statistical[None, :] / statistical[:, None]
        ) * jnp.exp(-gap / kinetic[..., None, None])
        collision_generator = jnp.swapaxes(collision, -1, -2) - (
            jnp.eye(n_levels, dtype=dtype) * collision.sum(axis=-1)[..., None, :]
        )
        a = jnp.asarray(catalog.einstein_a_s, dtype=dtype)
        if photon is None:
            rest = jnp.asarray(catalog.frequency_hz, dtype=dtype)
            bath = jnp.asarray(line.background_temperature_k, dtype=dtype)
            photon = _blackbody_occupation((_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * rest, bath)
        radiative = jnp.zeros((*photon.shape[:-1], n_levels, n_levels), dtype=dtype)
        radiative = radiative.at[..., catalog.upper, catalog.lower].add(a * (1 + photon))
        radiative = radiative.at[..., catalog.lower, catalog.upper].add(
            a * statistical[catalog.upper] / statistical[catalog.lower] * photon,
        )
        matrix = radiative.swapaxes(-1, -2) - jnp.eye(n_levels, dtype=dtype) * radiative.sum(axis=-1)[..., None, :]
        matrix = jnp.broadcast_to(matrix, (*kinetic.shape, n_levels, n_levels))
        for group in components[1:]:
            flow = collision_generator[..., jnp.asarray(group), :].sum(axis=-2)
            matrix = matrix.at[..., group[0], :].set(flow)
        matrix = matrix.at[..., 0, :].set(1)
        scale = jnp.max(jnp.abs(matrix), axis=-1, keepdims=True)
        matrix = matrix / jnp.where(scale > 0, scale, 1)
        # A masked result can still cause a singular transpose solve. Use
        # an invertible system wherever the vacuum result is unused.
        matrix = jnp.where(vacuum[..., None, None], matrix, jnp.eye(n_levels, dtype=dtype))
        target = jnp.zeros((*kinetic.shape, n_levels), dtype=dtype).at[..., 0].set(1)
        candidate = jnp.linalg.solve(matrix, target[..., None])[..., 0]
        residual = jnp.max(jnp.abs(jnp.einsum("...ij,...j->...i", matrix, candidate) - target), axis=-1)
        valid = jnp.isfinite(residual) & (residual <= tolerance)
        return candidate * jnp.where(valid, 1, jnp.nan)[..., None]

    def solve_plane(inputs):
        h2, number, kinetic, escape_length, width, photon, fractions = inputs
        vacuum = h2 == 0
        collisions, collision_per_h2 = _cloud_collision_rates(
            catalog, {**uniform_fractions, **fractions}, h2, kinetic, dtype, vacuum_limit=len(components) > 1,
        )
        # Keep the masked ordinary solve nonsingular in vacuum. Its
        # populations are replaced by the exact radiative/collisional
        # zero-density limit below.
        if len(components) > 1:
            collisions = collisions.at[..., 1:, 0].add(vacuum[..., None].astype(dtype))
        solution = solve_escape_probability(
            jnp.asarray(catalog.energies_k, dtype=dtype), jnp.asarray(catalog.weights, dtype=dtype),
            catalog.upper, catalog.lower,
            jnp.asarray(catalog.frequency_hz, dtype=dtype), jnp.asarray(catalog.einstein_a_s, dtype=dtype),
            collisions, number, escape_length, width, kinetic, line.background_temperature_k,
            tolerance=tolerance, background_occupation=photon,
        )
        physical_fractions = solution.fractions
        if len(components) > 1:
            physical_fractions = lax.cond(
                jnp.any(vacuum),
                lambda: jnp.where(
                    vacuum[..., None], vacuum_limit(collision_per_h2, kinetic, photon, vacuum), solution.fractions,
                ),
                lambda: solution.fractions,
            )
        finite_limit = jnp.all(jnp.isfinite(physical_fractions) & (physical_fractions >= 0), axis=-1)
        if photon is not None:
            finite_limit &= jnp.all(jnp.isfinite(photon) & (photon >= 0), axis=-1)
        vacuum_converged = vacuum & finite_limit
        physical_fractions *= _convergence_multiplier(jnp.where(vacuum, vacuum_converged, solution.converged), dtype)[..., None]
        return (
            physical_fractions,
            jnp.where(vacuum, vacuum_converged, solution.converged),
            jnp.where(vacuum, 0, solution.iterations),
            jnp.where(vacuum, jnp.where(vacuum_converged, 0, jnp.inf), solution.relative_balance_error),
        )

    level_fractions, converged, iterations, balance = lax.map(
        checkpoint(solve_plane), (hydrogen, molecule, temperature, length, sigma, occupation, spatial_fractions),
    )
    diagnostics = {
        "population_fraction": jnp.where(hydrogen[..., None] == 0, 0, level_fractions),
        "excitation_converged": converged,
        "excitation_iterations": iterations,
        "excitation_relative_balance_error": balance,
    }
    return molecule[..., None] * level_fractions, diagnostics


def _nonlocal_populations(line, catalog, hydrogen, molecule, temperature, micro, velocity, variance, dtype, geometry):
    settings = line.nonlocal_excitation
    temperature = jnp.broadcast_to(temperature, hydrogen.shape)
    width = jnp.sqrt((_BOLTZMANN_CONSTANT / catalog.mass_kg) * temperature + micro**2)
    collisions, _ = _cloud_collision_rates(catalog, dict(line.collider_fractions), hydrogen, temperature, dtype)
    solution = solve_nonlocal_cartesian(
        jnp.asarray(catalog.energies_k, dtype=dtype), jnp.asarray(catalog.weights, dtype=dtype),
        catalog.upper, catalog.lower, jnp.asarray(catalog.frequency_hz, dtype=dtype),
        jnp.asarray(catalog.einstein_a_s, dtype=dtype), collisions, molecule, width, temperature,
        velocity_m_s=velocity, velocity_variance_m2_s2=variance,
        channel_velocity_m_s=jnp.linspace(settings.velocity_min_m_s, settings.velocity_max_m_s, settings.channels, dtype=dtype),
        directions=geometry.directions.astype(dtype), angle_weights=jnp.asarray(geometry.weights, dtype=dtype),
        cell_size_m=geometry.spacing, background_temperature_k=line.background_temperature_k,
        tolerance=settings.tolerance, max_iterations=settings.max_iterations,
        linear_tolerance=settings.linear_tolerance, linear_max_iterations=settings.linear_max_iterations,
        ray_batch_size=settings.ray_batch_size, spectral_batch_size=settings.spectral_batch_size,
        minimum_profile_coverage=settings.minimum_profile_coverage,
    )
    diagnostics = {
        "population_fraction": solution.fractions,
        "excitation_converged": solution.converged,
        "excitation_iterations": solution.iterations,
        "excitation_relative_balance_error": solution.relative_balance_error,
        "excitation_transition_ids": jnp.asarray(catalog.transition_ids),
        "excitation_rest_frequency_hz": jnp.asarray(catalog.frequency_hz, dtype=dtype),
        "excitation_mean_photon_occupation": solution.mean_photon_occupation,
        "excitation_minimum_profile_coverage": solution.minimum_profile_coverage,
        "excitation_maximum_profile_coverage": solution.maximum_profile_coverage,
    }
    return molecule[..., None] * solution.fractions, diagnostics


def prepare_cloud_line(
    line, catalog, fields, density, temperature, micro, abundance, dtype, *, illumination=None,
    nonlocal_geometry=None, velocity=None, variance=None,
):
    """Evaluate world-cell coefficients once for all camera views."""
    if catalog.selection != _catalog_selection(line):
        raise ValueError(f"lines.{line.name}: prepared catalog does not match the configured selection")
    properties = catalog.excitation if catalog.excitation is not None else catalog.catalog
    rest = jnp.asarray(catalog.rest_hz, dtype=dtype)
    einstein_a = jnp.asarray(catalog.einstein_a_s, dtype=dtype)
    weights = jnp.asarray(properties.weights, dtype=dtype)
    diagnostics = {}
    boundary = _line_boundary(line, fields, dtype)
    if line.mode in _PRESCRIBED_POPULATION_MODES:
        field = f"{line.name}_populations_m3"
        if field not in fields:
            raise ValueError(f"fields require {field} for supplied-populations mode")
        values = _real_field(fields[field], dtype, field)
        if values.shape[-1:] != weights.shape:
            raise ValueError(f"{field} must have a final axis of {weights.size} retained levels")
        populations = _broadcast_field(values, (*density.shape, weights.size), dtype, field)
    elif line.mode in _LOCAL_LINE_MODES:
        hydrogen = density / _MASS_PER_H2_KG
        occupation = _excitation_occupation(line, properties, fields, density.shape, dtype, illumination)
        populations, diagnostics = _local_populations(
            line, properties, fields, hydrogen, hydrogen * abundance, temperature, micro, dtype, occupation,
        )
        if catalog.excitation is not None or occupation is not None:
            diagnostics.update({
                "excitation_transition_ids": jnp.asarray(properties.transition_ids),
                "excitation_rest_frequency_hz": jnp.asarray(properties.frequency_hz, dtype=dtype),
            })
    elif line.mode in _NONLOCAL_LINE_MODES:
        if nonlocal_geometry is None:
            raise ValueError(f"lines.{line.name}: non-local excitation geometry is required")
        hydrogen = density / _MASS_PER_H2_KG
        populations, diagnostics = _nonlocal_populations(
            line, properties, hydrogen, hydrogen * abundance, temperature, micro, velocity, variance, dtype,
            nonlocal_geometry,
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


def _scalar_absolute(nu, detuning, sigma, opacity, emission, temperature, ds, incident, background):
    source = opacity * planck_nu(nu, temperature) if emission is None else emission
    intensity = render_gaussian_line(detuning, 0.0, sigma, opacity, source, ds, intensity_in=incident[0])
    if background is not None:
        zero = jnp.zeros_like(intensity)
        return jnp.stack((intensity, zero, zero, zero), axis=-1)
    # Polarized incident light sees the same scalar extinction, with
    # spontaneous emission entering only Stokes I.
    transmission = render_gaussian_line(detuning, 0.0, sigma, opacity, 0.0, ds, intensity_in=1.0)
    return jnp.concatenate((intensity[..., None], transmission[..., None] * incident[1:]), axis=-1)


def _scalar_pair(nu, detuning, sigma, opacity, emission, temperature, ds, incident, background, continuum):
    if continuum is not None:
        gaussian = jnp.exp(-0.5 * (detuning / sigma)**2) / (jnp.sqrt(2 * jnp.pi) * sigma)
        extinction = gaussian * opacity
        matrix = extinction[..., None, None] * jnp.eye(4, dtype=extinction.dtype)
        if emission is None:
            return render_lte_pair(
                matrix, nu, temperature, ds, incident,
                continuum=continuum, background_temperature_k=background,
            )
        spontaneous = emission[..., None] * jnp.array([1, 0, 0, 0], dtype=emission.dtype)
        source = gaussian[..., None] * (spontaneous - opacity[..., None] * incident)
        return render_line_pair(
            matrix, gaussian[..., None] * spontaneous, source, nu, ds, incident,
            continuum=continuum, background_temperature_k=background,
        )

    lte = emission is None
    if lte:
        absolute_source = planck_nu(nu, temperature)
        contrast_source = (
            absolute_source - incident[0] if background is None
            else planck_nu_difference(nu, temperature, background)
        )
    else:
        absolute_source = emission
        contrast_source = emission - opacity * incident[0]

    # Advance both origins in one ordered scan with shared opacity. Keeping
    # separate source terms preserves weak contrasts and dark absolute spectra.
    inputs = (detuning, sigma, opacity, absolute_source, contrast_source, ds, incident)
    dtype = jnp.result_type(*inputs, jnp.float32)
    detuning, sigma, opacity, absolute_source, contrast_source, ds, incident = (
        jnp.asarray(value, dtype=dtype) for value in inputs
    )
    profile_ds = jnp.exp(-0.5 * (detuning / sigma)**2) * (ds / (jnp.sqrt(2 * jnp.pi) * sigma))
    if not lte:
        absolute_source = absolute_source * profile_ds
        contrast_source = contrast_source * profile_ds
    tau, emitted, shifted = jnp.broadcast_arrays(opacity * profile_ds, absolute_source, contrast_source)
    cells = tuple(jnp.moveaxis(jnp.atleast_1d(value), -1, 0) for value in (tau, emitted, shifted))
    boundary = jnp.broadcast_to(incident[0], tau.shape[:-1])
    zero = jnp.zeros_like(boundary)
    initial = (boundary, zero)
    if background is None:
        initial += (jnp.ones_like(boundary), zero)

    def step(carry, cell):
        depth, source, contrast = cell
        transmission = jnp.exp(-depth)
        transmission_difference = jnp.expm1(-depth)
        # In LTE the source already divides out opacity. Direct absorptance
        # retains the derivative even when the transmission is very small.
        weight = -transmission_difference if lte else _mean_transmission(depth)
        updated = (carry[0] * transmission + source * weight, carry[1] * transmission + contrast * weight)
        if background is None:
            # A polarized incident beam has no local emission in Q, U or V.
            # Evolve T and T - 1 directly so the contrast retains the thin limit.
            updated += (carry[2] * transmission, carry[3] * transmission + transmission_difference)
        return updated, None

    result, _ = lax.scan(step, initial, cells)
    intensity, contrast = result[:2]
    if background is not None:
        return jnp.stack((intensity, zero, zero, zero), axis=-1), jnp.stack((contrast, zero, zero, zero), axis=-1)
    transmission, contrast_transmission = result[2:]
    return (
        jnp.concatenate((intensity[..., None], transmission[..., None] * incident[1:]), axis=-1),
        jnp.concatenate((contrast[..., None], contrast_transmission[..., None] * incident[1:]), axis=-1),
    )


def _render_line_windows(
    line, prepared, channel_velocity, velocity, field, ds, orient, temperature, sigma_v, batch, direct, continuum,
):
    catalog = prepared.catalog
    dtype = channel_velocity.dtype
    rest = jnp.asarray(catalog.rest_hz, dtype=dtype)
    offsets = radio_frequency_offset(rest[:, None], -channel_velocity)
    channels = rest[:, None] + offsets
    boundary = prepared.boundary
    background = line.background_temperature_k if boundary is None else None
    if background is not None:
        boundary = _planck_boundary(channels, line.background_temperature_k)
    images, contrasts = [], []
    for i in range(rest.size):
        sigma = radio_frequency_offset(rest[i], sigma_v)
        opacity = orient(prepared.extinction[i])
        emission = None if prepared.emission is None else orient(prepared.emission[i])
        if line.mode == "triplet":
            coefficient = jnp.asarray(catalog.triplet_coefficient_hz_t[i], dtype=dtype)

            def image(inputs):
                nu, channel_v, incident = inputs
                detuning = radio_frequency_offset(rest[i], velocity - channel_v)
                return _render_triplet_channel(
                    nu, detuning, sigma, opacity, field, coefficient, temperature, ds, incident,
                    direct=direct, continuum=continuum, background=background,
                )
        else:
            def image(inputs):
                nu, channel_v, incident = inputs
                detuning = radio_frequency_offset(rest[i], velocity - channel_v)
                if direct:
                    return _scalar_pair(
                        nu, detuning, sigma, opacity, emission, temperature, ds, incident, background, continuum,
                    )
                return _scalar_absolute(nu, detuning, sigma, opacity, emission, temperature, ds, incident, background), None

        absolute, contrast = lax.map(checkpoint(image), (channels[i], channel_velocity, boundary[i]), batch_size=batch)
        images.append(absolute)
        if direct:
            contrasts.append(contrast)
    return jnp.stack(images), jnp.stack(contrasts) if direct else None, boundary, channels, offsets


def _render_overlapping(
    line, prepared, channel_velocity, velocity, field, ds, orient, temperature, sigma_v, batch, direct, continuum,
):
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
    background = line.background_temperature_k if boundary is None else None
    if background is not None:
        boundary = _planck_boundary(channels, line.background_temperature_k)
    sigma = radio_frequency_offset(rest, sigma_v[..., None])
    opacity = jnp.stack([orient(value) for value in prepared.extinction], axis=-1)
    emission = None if prepared.emission is None else jnp.stack([orient(value) for value in prepared.emission], axis=-1)
    shifts = jnp.asarray(catalog.shifts_hz_t, dtype=dtype)
    weights = jnp.asarray(catalog.weights, dtype=dtype)
    damping = jnp.asarray(catalog.damping_hz, dtype=dtype)

    def image(inputs):
        nu, channel_v, incident = inputs
        detuning = (
            separation + radio_frequency_offset(separation, -channel_v)
            + radio_frequency_offset(rest, (velocity - channel_v)[..., None])
        )
        dispersion = line.dispersion is not False
        if emission is not None:
            matrix, spontaneous = zeeman_population_pattern_coefficients(
                nu, None, sigma, opacity, emission, field, shifts, weights,
                damping_hz=damping, dispersion=dispersion, detuning_hz=detuning,
            )
            if direct:
                source = spontaneous - matrix @ incident
                return render_line_pair(
                    matrix, spontaneous, source, nu, ds, incident,
                    continuum=continuum, background_temperature_k=background,
                )
            return _formal_solve_rays(matrix, spontaneous, ds, incident, max_squarings=20), None
        arguments = (nu, None, sigma, opacity, field, shifts, weights, temperature)
        if direct:
            matrix, _ = zeeman_pattern_coefficients(
                *arguments, damping_hz=damping, dispersion=dispersion, detuning_hz=detuning,
            )
            return render_lte_pair(
                matrix, nu, temperature, ds, incident, continuum=continuum, background_temperature_k=background,
                unpolarized_background=background is not None, dispersion=dispersion,
            )
        absolute = render_zeeman_pattern(
            *arguments, ds, damping_hz=damping, dispersion=dispersion, stokes_in=incident, detuning_hz=detuning,
        )
        return absolute, None

    absolute, contrast = lax.map(checkpoint(image), (channels, channel_velocity, boundary), batch_size=batch)
    return absolute, contrast, boundary, channels, offsets


def render_cloud_line(
    line, prepared, channel_velocity, velocity, field, ds, *, orient, channel_batch_size, velocity_variance=None,
    output_contrast=False, continuum=None,
):
    """Render receding-positive windows on ordered camera rays.

    When requested, propagate contrast relative to the incident spectrum.
    The optional continuum gives camera density, dust temperature, grain
    alignment, magnetic field and the two mass opacities at this window.
    Its coefficients enter the same cell as the molecular line.
    """
    temperature = orient(prepared.temperature)
    micro = orient(prepared.micro)
    variance = 0.0 if velocity_variance is None else velocity_variance
    mass = prepared.catalog.catalog.mass_kg
    sigma_v = jnp.sqrt((_BOLTZMANN_CONSTANT / mass) * temperature + micro**2 + variance)
    batch = min(channel_batch_size, channel_velocity.size)
    direct = output_contrast or continuum is not None
    render = _render_overlapping if line.mode in _ANOMALOUS_LINE_MODES else _render_line_windows
    cube, contrast, boundary, frequency, offsets = render(
        line, prepared, channel_velocity, velocity, field, ds, orient, temperature, sigma_v, batch, direct, continuum,
    )
    products = {
        "iquv": cube,
        "boundary_iquv": boundary,
        "frequency_hz": frequency,
        "frequency_offset_hz": offsets,
        "velocity_receding_m_s": channel_velocity,
        "rest_frequency_hz": jnp.asarray(prepared.catalog.rest_hz, dtype=channel_velocity.dtype),
    }
    if contrast is not None:
        products["contrast_iquv"] = contrast
    return products
