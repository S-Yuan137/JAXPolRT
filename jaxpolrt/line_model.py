"""Catalog-backed molecular excitation and axis-camera line rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from jax import Array, checkpoint, custom_jvp, lax, linearize, tree, vmap
import jax.numpy as jnp
import numpy as np

from ._constants import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _MASS_PER_H2_KG, _PLANCK_CONSTANT
from ._velocity import diagonal_variance
from .anomalous import (
    _lte_pattern_terms, render_zeeman_pattern, zeeman_pattern_coefficients, zeeman_population_pattern_coefficients,
)
from .catalogs import BOHR_MAGNETON_HZ_T, load_anomalous_catalog, load_lamda_catalog
from .config import (
    _ANOMALOUS_LINE_MODES, _EXCITATION_LINE_MODES, _LOCAL_LINE_MODES, _NONLOCAL_LINE_MODES,
    _POLARIZED_LINE_MODES, _PRESCRIBED_POPULATION_MODES,
)
from .coupled import _continuum_column, _planck_boundary, _render_triplet_channel, render_line_pair, render_lte_pair
from .dispersive import _formal_solve_lte_dispersive
from .dust import planck_nu, planck_nu_difference
from .excitation import (
    _blackbody_occupation, _collision_rates, _convergence_multiplier, downward_collision_rates, solve_escape_probability,
)
from .molecular import (
    _map_channels,
    lte_line_integrated_extinction,
    population_line_coefficients,
    radio_frequency_offset,
    render_gaussian_line,
)
from .nonlocal_cartesian import solve_nonlocal_cartesian
from .stokes import _formal_solve_rays, _mean_transmission

if TYPE_CHECKING:
    from .catalogs import AnomalousCatalog, LamdaCatalog
    from .config import ForwardConfig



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
    local_catalogs = {}
    return tuple(_prepare_catalog(line, local_catalogs) for line in config.lines)


def _catalog_selection(line):
    return (
        line.mode, line.catalog, line.zeeman_catalog, line.transitions, line.levels, line.damping,
        tuple(collider for collider, _ in line.collider_fractions),
    )


def _prepare_catalog(line, local_catalogs):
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
            if line.mode in _LOCAL_LINE_MODES:
                # The retained rate table is independent of the camera transitions.
                key = line.catalog, line.levels, tuple(i for i, _ in line.collider_fractions)
                if key not in local_catalogs:
                    local_catalogs[key] = _load_excitation_catalog(line)
                excitation = local_catalogs[key]
            else:
                excitation = _load_excitation_catalog(line)
            if not set(line.transitions).issubset(excitation.transition_ids):
                raise ValueError(f"lines.{line.name}: selected Zeeman transition is absent from retained levels")
        shifts = np.stack([t.component_shifts_hz_t for t in transitions])
        weights = np.stack([t.component_weights for t in transitions])
        # Equal-Landé lines can have many identical Voigt arguments per
        # helicity. Collapse only exact duplicates and zero padding. Keep
        # the maximum displacement (weak-field switch) and original catalog.
        if (all(t.lande_upper == t.lande_lower for t in transitions)
                and np.all((shifts == shifts[..., :1]) | ((weights == 0) & (shifts == 0)))):
            shifts = shifts[..., :1]
            weights = weights.sum(axis=-1, keepdims=True)
        return _PreparedCatalog(
            selection, catalog, upper, lower, rest, einstein_a,
            shifts_hz_t=shifts, weights=weights,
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


def _vacuum_fractions(radiative, collision, tolerance):
    """Stationarity as density tends to zero, including indirect collisional pumping."""
    n = radiative.shape[-1]
    eye = jnp.eye(n, dtype=radiative.dtype)

    # Radiative transitions are directed. In the dark, a Lambda system
    # has two distinct closed classes even though its upper level decays
    # to both. Warshall closure identifies one anchor per closed class.
    def extend(k, reach):
        return reach | (reach[..., :, k, None] & reach[..., None, k, :])

    reach = lax.fori_loop(0, n, extend, (radiative > 0) | (eye > 0))
    closed = jnp.all(~reach | reach.swapaxes(-2, -1), axis=-1)
    representative = jnp.argmax(reach, axis=-1)
    anchor = closed & (representative == jnp.arange(n))

    def normalize(matrix):
        scale = jnp.max(jnp.abs(matrix), axis=-1, keepdims=True)
        return matrix / jnp.where(scale > 0, scale, 1)

    # For row generator Q, H[i,a] is the probability of reaching class
    # a from i. Solve Q H = 0 on transient levels with prescribed class
    # membership on recurrent levels. This includes cascade branching.
    generator = radiative - eye * radiative.sum(axis=-1, keepdims=True)
    membership = eye[representative] * closed[..., None]
    boundary = normalize(jnp.where(closed[..., None], eye, generator))
    hitting = jnp.linalg.solve(boundary, membership)

    # Q^T p = 0 fixes each class's internal distribution, with zero mass
    # in transients. The first-order solvability equations H^T C^T p = 0
    # determine relative weights. Form outflow from off-class rates to
    # avoid cancellation when most collisions stay in the same class.
    transfer = jnp.matmul(collision, hitting, precision=lax.Precision.HIGHEST) * (1 - membership)
    transfer -= transfer.sum(axis=-1, keepdims=True) * membership
    matrix = jnp.where(closed[..., None], generator.swapaxes(-2, -1), eye)
    matrix = jnp.where(anchor[..., None], transfer.swapaxes(-2, -1), matrix)
    target = eye[jnp.argmax(anchor, axis=-1)]
    # Eliminate columns of transient states before scaling. Their decay
    # rates can be much larger than rates between the occupied levels.
    matrix = jnp.where(target[..., None] > 0, 1, matrix)
    matrix = normalize(jnp.where(closed[..., None, :], matrix, eye))
    target = jnp.broadcast_to(target, matrix.shape[:-1])

    # At first order only collisions starting in a recurrent class count.
    # A common reachable level exists iff the reduced chain has one sink.
    # Reject ambiguous mixtures even when roundoff masks a singular pivot.
    reachable = lax.fori_loop(0, n, extend, reach | (closed[..., :, None] & (collision > 0)))
    unique = jnp.any(jnp.all(reachable, axis=-2), axis=-1)
    fractions = jnp.linalg.solve(jnp.where(unique[..., None, None], matrix, eye), target[..., None])[..., 0]
    residual = jnp.einsum("...ij,...j->...i", matrix, fractions, precision=lax.Precision.HIGHEST) - target
    valid = unique & (jnp.max(jnp.abs(residual), axis=-1) <= tolerance)
    valid &= jnp.all(jnp.isfinite(collision) & (collision >= 0), axis=(-2, -1))
    valid &= jnp.all(jnp.isfinite(radiative) & (radiative >= 0), axis=(-2, -1))
    return fractions * _convergence_multiplier(valid, fractions.dtype)[..., None]


def _independent_pullbacks(function, copies):
    """Share the primal and linearization, but transpose each use separately."""
    @custom_jvp
    def repeated(*args):
        return (function(*args),) * copies

    @repeated.defjvp
    def jvp(primals, tangents):
        value, push = linearize(function, *primals)
        # Repeating a single tangent would sum cotangents *before* the
        # checked implicit solve. Each call must have its own transpose.
        return (value,) * copies, tuple(push(*tangents) for _ in range(copies))

    return repeated


def _local_populations(line, catalog, fields, hydrogen, molecule, temperature, micro, dtype, occupation, variance, copies):
    shape = molecule.shape
    variance = 0.0 if variance is None else diagonal_variance(variance).mean(axis=-1)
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
    # Every radiative sink contains a level with no downward transition.
    # A ladder with a unique ground state needs no class reduction.
    multiple_sinks = n_levels - np.unique(catalog.upper).size > 1

    def vacuum_limit(collision_per_h2, kinetic, photon, bath):
        energy = jnp.asarray(catalog.energies_k, dtype=dtype)
        statistical = jnp.asarray(catalog.weights, dtype=dtype)
        collision = _collision_rates(collision_per_h2, energy, statistical, kinetic)
        a = jnp.asarray(catalog.einstein_a_s, dtype=dtype)
        if photon is None:
            rest = jnp.asarray(catalog.frequency_hz, dtype=dtype)
            bath = jnp.asarray(bath, dtype=dtype)
            photon = _blackbody_occupation((_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * rest, bath)
        radiative = jnp.zeros((*photon.shape[:-1], n_levels, n_levels), dtype=dtype)
        radiative = radiative.at[..., catalog.upper, catalog.lower].add(a * (1 + photon))
        radiative = radiative.at[..., catalog.lower, catalog.upper].add(
            a * statistical[catalog.upper] / statistical[catalog.lower] * photon,
        )
        # At zero H2 density the molecular density is exactly zero. Only
        # the limiting fractions multiply d(n_mol), never their derivative.
        return lax.stop_gradient(_vacuum_fractions(radiative, collision, tolerance))

    def solve_plane(inputs, uniform, bath):
        h2, number, kinetic, escape_length, width, photon, fractions = inputs
        vacuum = h2 == 0
        collisions, collision_per_h2 = _cloud_collision_rates(
            catalog, {**uniform, **fractions}, h2, kinetic, dtype, vacuum_limit=multiple_sinks,
        )
        # Keep the masked ordinary solve nonsingular in vacuum. Its
        # populations are replaced by the exact radiative/collisional
        # zero-density limit below.
        if multiple_sinks:
            collisions = collisions.at[..., 1:, 0].add(vacuum[..., None].astype(dtype))
        solution = solve_escape_probability(
            jnp.asarray(catalog.energies_k, dtype=dtype), jnp.asarray(catalog.weights, dtype=dtype),
            catalog.upper, catalog.lower,
            jnp.asarray(catalog.frequency_hz, dtype=dtype), jnp.asarray(catalog.einstein_a_s, dtype=dtype),
            collisions, number, escape_length, width, kinetic, bath,
            tolerance=tolerance, background_occupation=photon,
        )
        physical_fractions = solution.fractions
        if multiple_sinks:
            physical_fractions = lax.cond(
                jnp.any(vacuum),
                lambda: jnp.where(
                    vacuum[..., None], vacuum_limit(collision_per_h2, kinetic, photon, bath), solution.fractions,
                ),
                lambda: solution.fractions,
            )
        finite_limit = jnp.all(jnp.isfinite(physical_fractions) & (physical_fractions >= 0), axis=-1)
        if photon is None:
            finite_limit &= jnp.isfinite(bath) & (bath >= 0)
        else:
            finite_limit &= jnp.all(jnp.isfinite(photon) & (photon >= 0), axis=-1)
        finite_limit &= jnp.isfinite(kinetic) & (kinetic > 0) & jnp.isfinite(width) & (width > 0)
        finite_limit &= jnp.isfinite(escape_length) & (escape_length >= 0)
        converged = jnp.where(vacuum, finite_limit, solution.converged)
        return (
            physical_fractions * _convergence_multiplier(converged, dtype)[..., None],
            converged,
            jnp.where(vacuum, 0, solution.iterations),
            jnp.where(vacuum, jnp.where(finite_limit, 0, jnp.inf), solution.relative_balance_error),
        )

    step = solve_plane if copies == 1 else _independent_pullbacks(solve_plane, copies)

    def render_plane(plane):
        return step(plane, uniform_fractions, line.background_temperature_k)

    planes = hydrogen, molecule, temperature, length, sigma, occupation, spatial_fractions
    results = lax.map(checkpoint(render_plane), planes)
    for level_fractions, converged, iterations, balance in ((results,) if copies == 1 else results):
        diagnostics = {
            "population_fraction": jnp.where(((hydrogen == 0) & converged)[..., None], 0, level_fractions),
            "excitation_converged": converged,
            "excitation_iterations": iterations,
            "excitation_relative_balance_error": balance,
        }
        yield molecule[..., None] * level_fractions, diagnostics


def _nonlocal_populations(line, catalog, hydrogen, molecule, temperature, micro, velocity, variance, dtype, geometry,
                           angle_mesh, shard_krylov_basis, cell_mesh=None):
    settings = line.nonlocal_excitation
    temperature = jnp.broadcast_to(temperature, hydrogen.shape)
    width = jnp.sqrt((_BOLTZMANN_CONSTANT / catalog.mass_kg) * temperature + micro**2)
    collisions, _ = _cloud_collision_rates(catalog, dict(line.collider_fractions), hydrogen, temperature, dtype)
    full = variance is not None and variance.ndim == 5
    solution = solve_nonlocal_cartesian(
        jnp.asarray(catalog.energies_k, dtype=dtype), jnp.asarray(catalog.weights, dtype=dtype),
        catalog.upper, catalog.lower, jnp.asarray(catalog.frequency_hz, dtype=dtype),
        jnp.asarray(catalog.einstein_a_s, dtype=dtype), collisions, molecule, width, temperature,
        velocity_m_s=velocity,
        velocity_variance_m2_s2=None if full else variance,
        velocity_covariance_m2_s2=variance if full else None,
        channel_velocity_m_s=jnp.linspace(settings.velocity_min_m_s, settings.velocity_max_m_s, settings.channels, dtype=dtype),
        directions=geometry.directions.astype(dtype), angle_weights=jnp.asarray(geometry.weights, dtype=dtype),
        paths=geometry.chord_paths, cell_size_m=geometry.spacing if geometry.chord_paths is None else None,
        background_temperature_k=line.background_temperature_k,
        tolerance=settings.tolerance, max_iterations=settings.max_iterations,
        linear_tolerance=settings.linear_tolerance, linear_max_iterations=settings.linear_max_iterations,
        krylov_restart=settings.krylov_restart,
        ray_batch_size=settings.ray_batch_size, spectral_batch_size=settings.spectral_batch_size,
        minimum_profile_coverage=settings.minimum_profile_coverage, angle_mesh=angle_mesh, cell_mesh=cell_mesh,
        shard_krylov_basis=shard_krylov_basis,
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


def _shared_local_inputs(line, fields):
    """Conservative eligibility for local Zeeman windows in one render."""
    if line.mode != "zeeman_escape_probability" or line.excitation_radiation != "blackbody":
        return None
    # Named fields take precedence over model parameters. Leave those
    # windows independent, even when the current arrays happen to agree.
    if any(f"{line.name}_{key}" in fields for key in (
        "temperature_k", "micro_sigma_m_s", "escape_length_m", "abundance_per_h2",
    )):
        return None
    return (line.temperature_k, line.micro_sigma_m_s, line.escape_length_m, line.abundance_per_h2,
            line.background_temperature_k, *(value for _, value in line.collider_fractions))


def _same_inputs(left, right):
    # Equal primal arrays may have independent tangents. Only compare
    # ordinary config scalars by value, never arrays or tracers.
    return len(left) == len(right) and all(
        a is b or (type(a) is type(b) and type(a) in (int, float) and a == b)
        for a, b in zip(left, right, strict=True)
    )


def _local_groups(lines, catalogs, fields):
    groups = []
    for line, catalog in zip(lines, catalogs, strict=True):
        inputs = _shared_local_inputs(line, fields)
        if inputs is None:
            continue
        for table, previous, names in groups:
            if table is catalog.excitation and _same_inputs(previous, inputs):
                names.append(line.name)
                break
        else:
            groups.append((catalog.excitation, inputs, [line.name]))
    return {names[0]: names for _, _, names in groups}


def prepare_cloud_line(
    line, catalog, fields, density, temperature, micro, abundance, dtype, *, illumination=None,
    nonlocal_geometry=None, angle_mesh=None, shard_krylov_basis=False,
    velocity=None, variance=None, local_solutions=None, local_group=None, solved_populations=None,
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
        occupation = _excitation_occupation(line, properties, fields, density.shape, dtype, illumination)
        if local_solutions is None:
            local_solutions = {}
        if line.name not in local_solutions:
            hydrogen = density / _MASS_PER_H2_KG
            names = local_group or (line.name,)
            results = _local_populations(
                line, properties, fields, hydrogen, hydrogen * abundance, temperature, micro, dtype, occupation, variance,
                len(names),
            )
            local_solutions.update(zip(names, results, strict=True))
        populations, diagnostics = local_solutions.pop(line.name)
        if catalog.excitation is not None or occupation is not None:
            diagnostics.update({
                "excitation_transition_ids": jnp.asarray(properties.transition_ids),
                "excitation_rest_frequency_hz": jnp.asarray(properties.frequency_hz, dtype=dtype),
            })
    elif line.mode in _NONLOCAL_LINE_MODES and solved_populations is not None:
        populations = solved_populations
    elif line.mode in _NONLOCAL_LINE_MODES:
        if nonlocal_geometry is None:
            raise ValueError(f"lines.{line.name}: non-local excitation geometry is required")
        hydrogen = density / _MASS_PER_H2_KG
        populations, diagnostics = _nonlocal_populations(
            line, properties, hydrogen, hydrogen * abundance, temperature, micro, velocity, variance, dtype,
            nonlocal_geometry, angle_mesh, shard_krylov_basis,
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
    if emission is None and opacity.dtype == jnp.float32:
        # Avoid forming a subnormal integrated LTE emissivity per metre.
        opacity = opacity * ds
        ds = 1.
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
        if emission is not None and emission.dtype == jnp.float32:
            # Form the column before either the profile or the incident
            # intensity can reduce the per-metre source below FP32 range.
            lengths = jnp.asarray(ds, dtype=emission.dtype)
            opacity = opacity * lengths
            emission = emission * lengths
            continuum = _continuum_column(continuum, lengths)
            ds = 1.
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


def _line_spectrum(line, prepared, channel_velocity):
    """Shared boundary and channels, with one carrier for overlapping transitions."""
    rest = jnp.asarray(prepared.catalog.rest_hz, dtype=channel_velocity.dtype)
    reference = rest[0] if line.mode in _ANOMALOUS_LINE_MODES else rest[:, None]
    offsets = radio_frequency_offset(reference, -channel_velocity)
    channels = reference + offsets
    boundary = prepared.boundary
    if boundary is None:
        boundary = _planck_boundary(channels, line.background_temperature_k)
    return {
        "boundary_iquv": boundary,
        "frequency_hz": channels,
        "frequency_offset_hz": offsets,
        "velocity_receding_m_s": channel_velocity,
        "rest_frequency_hz": rest,
    }


def _render_line_windows(
    line, prepared, spectrum, velocity, field, ds, orient, temperature, sigma_v, batch, direct, continuum,
):
    catalog = prepared.catalog
    rest = spectrum["rest_frequency_hz"]
    dtype = rest.dtype
    channel_velocity = spectrum["velocity_receding_m_s"]
    background = line.background_temperature_k if prepared.boundary is None else None
    triplet = line.mode == "triplet"
    coefficients = jnp.asarray(catalog.triplet_coefficient_hz_t, dtype=dtype) if triplet else None
    opacity = jnp.stack(prepared.extinction)
    emission = None if prepared.emission is None else jnp.stack(prepared.emission)

    def window(data):
        frequency, grid, boundary_i, strength, source, coefficient = data
        sigma = radio_frequency_offset(frequency, sigma_v)
        strength = orient(strength)
        source = None if source is None else orient(source)

        def image(inputs):
            nu, channel_v, incident = inputs
            detuning = radio_frequency_offset(frequency, velocity - channel_v)
            if triplet:
                return _render_triplet_channel(
                    nu, detuning, sigma, strength, field, coefficient, temperature, ds, incident,
                    direct=direct, continuum=continuum, background=background,
                )
            args = (nu, detuning, sigma, strength, source, temperature, ds, incident, background)
            if direct:
                return _scalar_pair(*args, continuum)
            return _scalar_absolute(*args), None

        return _map_channels(image, (grid, channel_velocity, boundary_i), batch)

    windows = rest, spectrum["frequency_hz"], spectrum["boundary_iquv"], opacity, emission, coefficients
    return lax.map(checkpoint(window), windows)


def _scan_depth(solve, values, ds, incident, shape, width):
    """Replay ordered chunks of an axial (x, y, depth) material tile."""
    depth = shape[2]
    width = min(width, depth)
    blocks = (depth + width - 1) // width
    padding = blocks * width - depth

    def split(x):
        x = jnp.asarray(x)
        if x.ndim < 3:  # uniform scalar, vector or per-transition width
            return jnp.broadcast_to(x, (blocks,) + x.shape)
        if padding:
            x = jnp.pad(x, [(0, 0), (0, 0), (0, padding)] + [(0, 0)] * (x.ndim - 3), mode="edge")
        return jnp.moveaxis(x.reshape(*shape[:2], blocks, width, *x.shape[3:]), 2, 0)

    # Repeat valid coefficients but give padding zero path length. Carry
    # absolute radiation and contrast against the original bath separately.
    lengths = ds * (jnp.arange(blocks * width).reshape(blocks, width) < depth)
    pair = jnp.stack((incident, jnp.zeros_like(incident)))
    initial = jnp.broadcast_to(pair, (2, incident.shape[0], *shape[:2], 4))

    def block(state, data):
        local, length = data
        return jnp.stack(solve(*local, length, state)), None

    result, _ = lax.scan(checkpoint(block), initial, (tree.map(split, values), lengths))
    return tuple(result)


def _render_overlapping(
    line, prepared, spectrum, velocity, field, ds, orient, temperature, sigma_v, batch, direct, continuum,
):
    catalog = prepared.catalog
    rest = spectrum["rest_frequency_hz"]
    dtype = rest.dtype
    # Form rest-frequency separations before transferring the catalog to the
    # working dtype. The narrow Doppler profile never subtracts two carriers.
    separation = jnp.asarray(catalog.rest_hz[0] - catalog.rest_hz, dtype=dtype)
    background = line.background_temperature_k if prepared.boundary is None else None
    sigma = radio_frequency_offset(rest, sigma_v[..., None])
    opacity = jnp.stack([orient(value) for value in prepared.extinction], axis=-1)
    emission = None if prepared.emission is None else jnp.stack([orient(value) for value in prepared.emission], axis=-1)
    if emission is not None and dtype == jnp.float32:
        # Weak polarized emissivity per metre can be subnormal at radio
        # frequencies. Work in unit segments so both j ds and K ds enter
        # the profile calculation before small polarization factors.
        lengths = jnp.asarray(ds, dtype=dtype)
        opacity = opacity * lengths[..., None]
        emission = emission * lengths[..., None]
        continuum = _continuum_column(continuum, lengths)
        ds = 1.
    shifts = jnp.asarray(catalog.shifts_hz_t, dtype=dtype)
    weights = jnp.asarray(catalog.weights, dtype=dtype)
    damping = jnp.asarray(catalog.damping_hz, dtype=dtype)

    # Keep channels explicit for both doubling and the dispersive Jones
    # series test. A vmap over their predicates would execute both branches.
    jones = background is not None and line.dispersion is not False
    width = line.axial_depth_block
    blocked = continuum is not None or (direct and (emission is not None or jones or width is not None))
    if width is not None and (not direct or line.dispersion is False
                              or jnp.ndim(ds) != 0 or opacity.ndim != 4):
        raise ValueError("axial_depth_block requires an axial dispersive Zeeman pair")

    def image(inputs):
        nu, channel_v, incident = inputs
        if blocked:
            volume = (nu.size,) + (1,) * (opacity.ndim - 1)
            nu = nu.reshape(volume)
            channel_v = channel_v.reshape(volume)
            incident = incident.reshape(volume[:-1] + (4,))

        def offsets(v):
            return (
                separation + radio_frequency_offset(separation, -channel_v[..., None])
                + radio_frequency_offset(rest, (v - channel_v)[..., None])
            )

        dispersion = line.dispersion is not False

        def solve(velocity, sigma, opacity, field, temperature, emission, continuum, ds, initial):
            if initial is not None and jones and emission is None and continuum is None:
                eta, rho, thermal = _lte_pattern_terms(
                    nu, None, sigma, opacity, field, shifts, weights, temperature, damping, offsets(velocity),
                )
                difference = planck_nu_difference(nu, temperature, background)
                return tuple(vmap(lambda source, boundary: _formal_solve_lte_dispersive(
                    eta, rho, source, ds, boundary,
                ))(jnp.stack((thermal, difference)), initial))

            detuning = offsets(velocity)
            if emission is not None:
                matrix, spontaneous = zeeman_population_pattern_coefficients(
                    nu, None, sigma, opacity, emission, field, shifts, weights,
                    damping_hz=damping, dispersion=dispersion, detuning_hz=detuning,
                )
                if direct:
                    # The boundary varies by channel and is constant along depth.
                    source = spontaneous - jnp.matvec(matrix, incident[..., None, :])
                    return render_line_pair(
                        matrix, spontaneous, source, nu, ds, incident,
                        continuum=continuum, background_temperature_k=background, initial_pair=initial,
                    )
                return _formal_solve_rays(matrix, spontaneous, ds, incident, max_squarings=20), None
            arguments = (nu, None, sigma, opacity, field, shifts, weights, temperature)
            if direct:
                matrix, _ = zeeman_pattern_coefficients(
                    *arguments, damping_hz=damping, dispersion=dispersion, detuning_hz=detuning,
                )
                return render_lte_pair(
                    matrix, nu, temperature, ds, incident, continuum=continuum,
                    background_temperature_k=background, initial_pair=initial,
                    unpolarized_background=background is not None, dispersion=dispersion,
                )
            absolute = render_zeeman_pattern(
                *arguments, ds, damping_hz=damping, dispersion=dispersion, stokes_in=incident, detuning_hz=detuning,
            )
            return absolute, None

        values = velocity, sigma, opacity, field, temperature, emission, continuum
        if width is None:
            return solve(*values, ds, None)

        return _scan_depth(solve, values, ds, incident, opacity.shape[:-1], width)

    inputs = spectrum["frequency_hz"], spectrum["velocity_receding_m_s"], spectrum["boundary_iquv"]
    return _map_channels(image, inputs, batch, batched=blocked)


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
    spectrum = _line_spectrum(line, prepared, channel_velocity)
    images = _render_line_images(
        line, prepared, spectrum, velocity, field, ds, orient=orient, channel_batch_size=channel_batch_size,
        velocity_variance=velocity_variance, output_contrast=output_contrast, continuum=continuum,
    )
    return {**spectrum, **images}


def _render_line_images(
    line, prepared, spectrum, velocity, field, ds, *, orient, channel_batch_size, velocity_variance,
    output_contrast, continuum,
):
    """Return only the products that vary with the camera rays."""
    temperature = orient(prepared.temperature)
    micro = orient(prepared.micro)
    variance = 0.0 if velocity_variance is None else velocity_variance
    mass = prepared.catalog.catalog.mass_kg
    sigma_v = jnp.sqrt((_BOLTZMANN_CONSTANT / mass) * temperature + micro**2 + variance)
    direct = output_contrast or continuum is not None
    render = _render_overlapping if line.mode in _ANOMALOUS_LINE_MODES else _render_line_windows
    cube, contrast = render(
        line, prepared, spectrum, velocity, field, ds, orient, temperature, sigma_v, channel_batch_size, direct, continuum,
    )
    products = {"iquv": cube}
    if contrast is not None:
        products["contrast_iquv"] = contrast
    return products
