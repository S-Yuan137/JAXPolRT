"""Steady scalar molecular excitation with non-local Cartesian transport."""

from math import isqrt
from operator import index
from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.typing import ArrayLike

from ._constants import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT
from ._overlap import SharedSpectrum, shared_transport
from ._velocity import covariance_field
from .cartesian_rays import RayPaths
from .dipole import _rotor_layout
from .excitation import (
    _collision_rates, _convergence_multiplier, _level_indices, _normalized_generator, _population_balance_error,
    _rate_scale, _solve_implicit_krylov, _valid_material,
)
from .nonlocal_excitation import _photon_background
from .nonlocal_transport import _TranslatedRayPaths, cartesian_excitation_transport
from .streamed_cartesian import _ChordRayTemplate, _GroupedChordRayTemplate, is_cartesian_axis_rule


class NonlocalCartesianSolution(NamedTuple):
    """XYZ populations, radiation and convergence diagnostics."""

    fractions: Array
    mean_photon_occupation: Array
    iterations: Array
    relative_balance_error: Array
    converged: Array
    minimum_profile_coverage: Array
    maximum_profile_coverage: Array


class SharedCartesianSolution(NamedTuple):
    """Shared-grid result including negative line opacity at the last iterate."""

    fractions: Array
    mean_photon_occupation: Array
    iterations: Array
    relative_balance_error: Array
    converged: Array
    minimum_profile_coverage: Array
    maximum_profile_coverage: Array
    inverted: Array


def solve_nonlocal_cartesian(
    level_energies_k: ArrayLike,
    level_weights: ArrayLike,
    upper_level: ArrayLike,
    lower_level: ArrayLike,
    frequency_hz: ArrayLike,
    einstein_a_s: ArrayLike,
    collision_down_s: ArrayLike,
    molecule_density_m3: ArrayLike,
    sigma_velocity_m_s: ArrayLike,
    temperature_k: ArrayLike,
    *,
    velocity_m_s: ArrayLike = 0.0,
    velocity_variance_m2_s2: ArrayLike | None = None,
    velocity_covariance_m2_s2: ArrayLike | None = None,
    channel_velocity_m_s: ArrayLike | None = None,
    shared_spectrum: SharedSpectrum | None = None,
    external_intensity: ArrayLike | None = None,
    lines_per_node: int | None = None,
    dipole_axis: ArrayLike | None = None,
    directions: ArrayLike,
    angle_weights: ArrayLike,
    paths: RayPaths | _TranslatedRayPaths | _ChordRayTemplate | _GroupedChordRayTemplate | None = None,
    cell_size_m: ArrayLike | None = None,
    background_temperature_k: ArrayLike = 2.725,
    tolerance: float | None = None,
    max_iterations: int = 500,
    relaxation: float = 1.0,
    linear_tolerance: float | None = None,
    linear_max_iterations: int = 16,
    krylov_restart: int | None = None,
    ray_batch_size: int = 64,
    spectral_batch_size: int = 64,
    minimum_profile_coverage: float = 0.995,
    angle_mesh: Mesh | None = None,
    cell_mesh: Mesh | None = None,
    shard_krylov_basis: bool = False,
) -> NonlocalCartesianSolution | SharedCartesianSolution:
    """Solve a multilevel steady rate balance on a piecewise-constant XYZ grid.

    With a static 1D or (data, rt) JAX angle_mesh, each device transports
    a subset of directions through the entire cloud. Their weighted sums
    are combined inside each residual evaluation and its derivatives.
    Pass replicated material arrays. Geometry validation, profile coverage
    and the population and Krylov vectors remain global. With an explicit
    krylov_restart and angle_mesh, shard_krylov_basis=True partitions
    each stored Arnoldi vector for implicit derivatives. This trades
    additional communication for lower per-device storage.

    Alternatively, cell_mesh partitions the state and row basis over X.
    Use a 1D mesh dividing X and Y, compact chords and an
    explicit krylov_restart. Axial rules use complete columns. Oblique
    directions exchange halo cells after grouping by ray intercept.

    For diagonal accelerated Lambda iteration see Rybicki & Hummer (1991),
    A&A 245, 171. The central-chord integration used here and the independent
    CO checks are described in docs/references/excitation.md.

    ``molecule_density_m3`` defines the grid shape. ``collision_down_s``
    broadcasts to the grid followed by (from_level, to_level). Its entries
    are downward rates in s^-1. Upward rates follow kinetic detailed balance
    using the level energies in K. ``sigma_velocity_m_s`` is the thermal
    plus microturbulent Gaussian standard deviation. An optional diagonal
    velocity variance, in m^2/s^2 with final XYZ axis, adds a directionally
    projected contribution to the squared width. Alternatively pass a
    symmetric positive semidefinite world XYZ tensor in m^2/s^2 as
    ``velocity_covariance_m2_s2``, ending in (3, 3). Each unit direction
    n adds n.T @ covariance @ n once. A scalar ``velocity_m_s``
    denotes a uniform +z component. Otherwise it has a final XYZ axis.

    Supply ``cell_size_m`` as a scalar or XYZ vector for streamed open paths.
    Alternatively pass explicit ``paths`` from ``cell_center_ray_paths`` in
    the unit photon direction order. The first segment of each explicit path
    is the upstream half chord of its target voxel. Angle weights are
    positive and normalized internally. For volume quadrature supply the
    directions, angle_weights and paths returned together by
    prepare_chord_quadrature, omitting cell_size_m.
    Alternatively to velocity channels, pass a SharedSpectrum with explicit
    centre paths for full line overlap and thermal dust pumping. This
    float64 mode uses ordinary Lambda iteration without batching or meshes.
    With dipole_rate_table or rotor_rate_table, specify a unit dipole_axis (3,) or (*shape, 3) to solve
    the two linear modes of an unresolved strong-field ladder.
    See docs/dipole.md and docs/rotor.md for symmetry and rate assumptions.
    Optional external_intensity adds unpolarized incident intensity in
    W m^-2 Hz^-1 sr^-1 per shared node or (direction, node). Set static lines_per_node to bound
    the candidate lines per frequency. Insufficient capacity fails the solve.
    A static relaxation factor in (0,1] damps the fixed-point step in
    either mode. Convergence tests the undamped change and final balance.
    Empty gas cells still transport dust. See docs/shared_spectrum.md.

    In independent mode the strictly increasing spectral
    samples have frequency detuning ``frequency_hz * channel_velocity_m_s/c``
    for each line. The line centre is shifted by the material velocity
    projected along the photon propagation direction. Every incoming face
    receives the same blackbody spectrum, evaluated at each rest frequency.

    The solver averages the angular intensity along each target chord and
    over the local absorption profile, with complete redistribution. The
    default open-grid geometry uses one centre chord per direction and cell.
    By default lines share the rate balance and use separate windows. The default
    radiation is scalar and the excitation omits Zeeman splitting, continuum
    coupling, line overlap and population inversion. Accuracy also depends
    on spatial, angular and spectral refinement. Both extrema of the raw
    sampled profile integral are reported over cells with molecules or
    collisions. The acceptance interval is [minimum_profile_coverage,
    2 - minimum_profile_coverage] about unity. If every cell is empty, both
    extrema are 1 by convention.

    Returned fractions and mean photon occupations have final axes for levels
    and retained radiative transitions, respectively. A cell with zero
    molecular density and zero collisional rates has zero fractions by
    convention and contributes no line opacity or emission. Its occupation diagnostic
    still uses the sampled local profile, or is zero if that profile is
    unsampled. Derivatives hold the vacuum mask and geometry fixed. The
    converged calculation uses implicit JVPs and VJPs with independent
    linear residual checks. A failed solution returns
    NaN physical values and retains its diagnostics. Tolerances, iteration
    limits and batch sizes are static when tracing. The spectral batch size
    bounds the working profiles and transport spectra. Every sample remains
    in the normalization and transfer quadrature.

    Setting a positive static ``krylov_restart`` selects row-stored GMRES
    for implicit derivatives. It limits the basis vectors per cycle.
    ``linear_max_iterations`` bounds the number of cycles. Smaller bases
    can require more cycles or fail the unchanged residual checks. Omit
    this option to retain JAX incremental GMRES with restart 32.
    """
    if (shared_spectrum is None) == (channel_velocity_m_s is None):
        raise ValueError("supply exactly one of channel_velocity_m_s or shared_spectrum")
    if dipole_axis is not None:
        dipole_axis = jnp.asarray(dipole_axis)
        axis_shapes = ((3,), (*jnp.shape(molecule_density_m3), 3))
        if shared_spectrum is None or dipole_axis.shape not in axis_shapes or jnp.iscomplexobj(dipole_axis):
            raise ValueError("dipole_axis requires a real unit vector or XYZ vector field and shared_spectrum")
    if shared_spectrum is None and (external_intensity is not None or lines_per_node is not None):
        raise ValueError("external_intensity and lines_per_node require shared_spectrum")
    if shared_spectrum is not None:
        if lines_per_node is not None:
            if isinstance(lines_per_node, bool) or index(lines_per_node) < 1:
                raise ValueError("lines_per_node must be a positive integer")
            lines_per_node = index(lines_per_node)
        external = jnp.asarray(0 if external_intensity is None else external_intensity)
        if not isinstance(paths, RayPaths) or cell_mesh is not None or angle_mesh is not None:
            raise ValueError("shared_spectrum requires explicit RayPaths without meshes")
        shared_spectrum = SharedSpectrum(*map(jnp.asarray, shared_spectrum))
        if shared_spectrum.nodes_hz.dtype != jnp.float64 or jnp.asarray(frequency_hz).dtype != jnp.float64:
            raise ValueError("shared_spectrum requires float64 nodes and rest frequencies with JAX x64 enabled")
        if shared_spectrum.weights_hz.shape != shared_spectrum.nodes_hz.shape:
            raise ValueError("expected matching shared frequency nodes and weights")
        channel_velocity_m_s = shared_spectrum.nodes_hz
    if not 0 < relaxation <= 1:
        raise ValueError("relaxation must be in (0, 1]")
    translated = isinstance(paths, _TranslatedRayPaths)
    grouped = isinstance(paths, _GroupedChordRayTemplate)
    chord_template = isinstance(paths, (_ChordRayTemplate, _GroupedChordRayTemplate))
    axis_rule = paths is None and is_cartesian_axis_rule(directions)
    energies, weights, upper, lower, frequency, einstein_a, down = map(jnp.asarray, (
        level_energies_k, level_weights, upper_level, lower_level, frequency_hz, einstein_a_s, collision_down_s,
    ))
    density, width, kinetic, velocity, channels, angles, angular, bath = map(jnp.asarray, (
        molecule_density_m3, sigma_velocity_m_s, temperature_k, velocity_m_s, channel_velocity_m_s,
        directions, angle_weights, background_temperature_k,
    ))
    if (paths is None) == (cell_size_m is None):
        raise ValueError("supply either explicit paths or cell_size_m for open Cartesian rays")
    if paths is None:
        spacing = jnp.asarray(cell_size_m)
        if spacing.shape not in ((), (3,)):
            raise ValueError("cell_size_m must be a scalar or XYZ vector")
        geometry_values = (spacing,)
    elif chord_template:
        chord_paths = _ChordRayTemplate(*map(jnp.asarray, paths.chords if grouped else paths))
        if grouped:
            paths = _GroupedChordRayTemplate(chord_paths, jnp.asarray(paths.probabilities))
            geometry_values = (*chord_paths[1:-1], paths.probabilities)
        else:
            paths = chord_paths
            geometry_values = chord_paths[1:-1]
    else:
        indices, lengths = map(jnp.asarray, (paths.cell_index, paths.length))
        geometry_values = (lengths,)
    if energies.ndim != 1 or energies.size < 2 or weights.shape != energies.shape:
        raise ValueError("expected matching vectors of level energies and weights")
    if upper.ndim != 1 or not upper.size or any(x.shape != upper.shape for x in (lower, frequency, einstein_a)):
        raise ValueError("expected matching nonempty radiative transition tables")
    n_levels = energies.size
    upper, lower, valid_indices = _level_indices(upper, lower, n_levels)
    if down.ndim < 2 or down.shape[-2:] != (n_levels, n_levels):
        raise ValueError("collision_down_s must end in the two level axes")
    if density.ndim != 3 or not density.size:
        raise ValueError("molecule_density_m3 must be a nonempty XYZ grid")
    if channels.ndim != 1 or channels.size < 2:
        raise ValueError("channel_velocity_m_s must be a vector with at least two samples")
    if angles.ndim != 2 or not angles.size or angles.shape[1] != 3 or angular.shape != (angles.shape[0],):
        raise ValueError("expected one vector with three components and one weight per angle")
    if chord_template:
        prefix = chord_paths.offsets.shape[:-2]
        if (len(prefix) != 1 + grouped or prefix[0] != angles.shape[0]
                or (grouped and (prefix[-1] < 1 or paths.probabilities.shape != prefix))
                or chord_paths.offsets.shape[-1] != 3 or not chord_paths.offsets.shape[-2]
                or not jnp.issubdtype(chord_paths.offsets.dtype, jnp.integer)
                or chord_paths.near.shape != chord_paths.offsets.shape[:-1] or chord_paths.far.shape != chord_paths.near.shape
                or chord_paths.entry.shape != (*prefix, 3) or chord_paths.advance.shape != chord_paths.entry.shape
                or chord_paths.scale.shape != prefix or chord_paths.half_length.shape != prefix
                or chord_paths.forward.shape != chord_paths.entry.shape or chord_paths.forward.dtype != jnp.bool_):
            raise ValueError("invalid within-cell chord template shapes or index dtype")
    elif paths is not None:
        if not jnp.issubdtype(indices.dtype, jnp.integer):
            raise ValueError("level and ray cell indices must be integers")
        if translated and (indices.ndim != 3 or not indices.shape[1] or density.size % indices.shape[1]):
            raise ValueError("translated paths must tile the grid")
        rows = indices.shape[1] if translated else density.size
        if indices.ndim != 3 or indices.shape[:2] != (angles.shape[0], rows) or not indices.shape[2]:
            raise ValueError("paths must have axes (angle, flattened XYZ cell, segment)")
        if lengths.shape != indices.shape:
            raise ValueError("path indices and lengths must have identical shapes")
    if bath.ndim != 0:
        raise ValueError("background_temperature_k must be scalar")
    try:
        ray_batch_size, spectral_batch_size, max_iterations, linear_max_iterations = map(
            index, (ray_batch_size, spectral_batch_size, max_iterations, linear_max_iterations),
        )
    except TypeError as error:
        raise ValueError("batch sizes and iteration limits must be positive integers") from error
    if min(ray_batch_size, spectral_batch_size, max_iterations, linear_max_iterations) < 1:
        raise ValueError("batch sizes and iteration limits must be positive integers")
    if cell_mesh is not None:
        if not isinstance(cell_mesh, Mesh) or len(cell_mesh.axis_names) != 1 or angle_mesh is not None:
            raise ValueError("cell_mesh requires a 1D mesh without angle_mesh")
        if (paths is not None and not chord_template) or krylov_restart is None:
            raise ValueError("cell_mesh requires compact chords and krylov_restart")
        if chord_template and min(density.shape[:2]) < 2 * cell_mesh.size:
            raise ValueError("cell_mesh off-centre chords require two X and Y cells per device")
        if any(n % cell_mesh.size for n in density.shape[:2]):
            raise ValueError("cell_mesh must divide the X and Y dimensions")
    if shard_krylov_basis and (angle_mesh is None or krylov_restart is None):
        raise ValueError("shard_krylov_basis requires angle_mesh and an explicit krylov_restart")
    if krylov_restart is not None:
        try:
            restart = index(krylov_restart)
        except TypeError as error:
            raise ValueError("krylov_restart must be a positive integer") from error
        if isinstance(krylov_restart, bool) or restart < 1:
            raise ValueError("krylov_restart must be a positive integer")
        krylov_restart = restart
    if not 0 <= minimum_profile_coverage <= 1:
        raise ValueError("minimum_profile_coverage must be between zero and one")

    # Prepared geometry is commonly stored in host FP64. Material precision
    # controls the calculation, so cast the path lengths after choosing it.
    shape = density.shape
    full = velocity_covariance_m2_s2 is not None
    if full and velocity_variance_m2_s2 is not None:
        raise ValueError("Specify only one of velocity_variance_m2_s2 and velocity_covariance_m2_s2")
    variance = velocity_covariance_m2_s2 if full else velocity_variance_m2_s2
    variance = None if variance is None else jnp.asarray(variance)
    inputs = (energies, weights, down, density, width, kinetic, velocity, channels, angles, angular, bath, frequency,
              einstein_a, *((variance,) if variance is not None else ()))
    if shared_spectrum is not None:
        inputs += (*shared_spectrum, external)
    if any(not (jnp.issubdtype(x.dtype, jnp.floating) or jnp.issubdtype(x.dtype, jnp.integer))
           for x in (*inputs, *geometry_values)):
        raise ValueError("physical inputs must be real-valued")
    dtype = jnp.promote_types(jnp.result_type(*inputs, 0.0), jnp.float32)
    eps, tiny = jnp.finfo(dtype).eps, jnp.finfo(dtype).tiny
    tolerance = (2e-10 if dtype == jnp.float64 else 2e-5) if tolerance is None else tolerance
    linear_tolerance = tolerance if linear_tolerance is None else linear_tolerance
    if not (0 < tolerance < float("inf") and 0 < linear_tolerance < float("inf")):
        raise ValueError("tolerances must be positive and finite")
    energies, weights, frequency, einstein_a, channels, angles, angular, bath = (
        x.astype(dtype) for x in (energies, weights, frequency, einstein_a, channels, angles, angular, bath)
    )
    density, width, kinetic = (jnp.broadcast_to(x.astype(dtype), shape).reshape(-1) for x in (density, width, kinetic))
    if velocity.ndim == 0:
        velocity = velocity * jnp.array([0, 0, 1], dtype=dtype)
    elif velocity.shape[-1] != 3:
        raise ValueError("velocity_m_s must be scalar or end in an XYZ axis")
    velocity = jnp.broadcast_to(velocity.astype(dtype), (*shape, 3)).reshape(-1, 3)
    if full:
        variance = covariance_field(variance, shape, dtype).reshape(-1, 3, 3)
    elif variance is not None:
        if variance.ndim and variance.shape[-1] != 3:
            raise ValueError("velocity_variance_m2_s2 must be scalar or end in an XYZ axis")
        variance = jnp.broadcast_to(variance.astype(dtype), (*shape, 3)).reshape(-1, 3)
    down = jnp.broadcast_to(down.astype(dtype), (*shape, n_levels, n_levels)).reshape(-1, n_levels, n_levels)

    def nonnegative(array):
        return jnp.all(jnp.isfinite(array) & (array >= 0))

    material_valid = valid_indices & _valid_material(
        energies, weights, upper, lower, frequency, einstein_a, down, density, width, kinetic, bath,
    )
    material_valid &= jnp.all(jnp.isfinite(velocity))
    if variance is not None:
        material_valid &= jnp.all(jnp.isfinite(variance)) if full else nonnegative(variance)
    geometry_valid = jnp.all(jnp.abs(jnp.sum(angles**2, axis=-1) - 1) <= max(1e-10, 32 * eps))
    geometry_valid &= jnp.all(jnp.isfinite(angular) & (angular > 0)) & jnp.isfinite(angular.sum())
    if paths is None:
        geometry_valid &= nonnegative(spacing) & jnp.all(spacing > 0)
    elif chord_template:
        unit_entry = jnp.all((chord_paths.entry >= 0) & (chord_paths.entry <= 1))
        unit_advance = jnp.all(chord_paths.advance >= 0) & jnp.all(chord_paths.advance.max(axis=-1) == 1)
        half = chord_paths.half_length.astype(dtype)
        geometry_valid &= nonnegative(half) & jnp.all(half > 0) & unit_entry & unit_advance
        geometry_valid &= nonnegative(chord_paths.scale) & jnp.all(chord_paths.scale > 0)
        geometry_valid &= nonnegative(chord_paths.near) & jnp.all(chord_paths.far >= chord_paths.near)
        geometry_valid &= jnp.all(jnp.isfinite((chord_paths.far * chord_paths.scale[..., None]).astype(dtype)))
        geometry_valid &= jnp.all((chord_paths.offsets >= 0) & (chord_paths.offsets < jnp.asarray(shape)))
        if grouped:
            probabilities = paths.probabilities.astype(dtype)
            geometry_valid &= nonnegative(probabilities)
            geometry_valid &= jnp.all(jnp.abs(probabilities.sum(axis=-1) - 1) <= max(1e-10, 32 * eps))
            paths = paths._replace(probabilities=probabilities)
    else:
        lengths = lengths.astype(dtype)
        geometry_valid &= nonnegative(lengths) & jnp.all(lengths[..., 0] > 0)
        geometry_valid &= jnp.all((lengths == 0) | ((indices >= 0) & (indices < density.size)))
        if translated:
            paths = _TranslatedRayPaths(indices, lengths, jnp.asarray(paths.stride))
            geometry_valid &= paths.valid(shape, angles)
        else:
            geometry_valid &= jnp.all(indices[..., 0] == jnp.arange(density.size))
            paths = RayPaths(indices, lengths)
    channels_valid = jnp.all(jnp.isfinite(channels)) & jnp.all(jnp.diff(channels) > 0)

    empty = (density == 0) & jnp.all(down == 0, axis=(-2, -1))
    ratios = weights[upper] / weights[lower]
    collision = _collision_rates(down, energies, weights, kinetic)
    background = _photon_background(frequency, bath)
    scale = _rate_scale(collision, einstein_a * (1 + background))
    collision = collision / scale[:, None, None]
    a_rate = einstein_a / scale[:, None]
    line_density = density[:, None] * (einstein_a * (_LIGHT_SPEED / frequency)**3 / (8 * jnp.pi))
    polarization = None
    if dipole_axis is not None:
        count = (isqrt(8*n_levels+1)-3)//2
        j, m, g, u, l, strength, _, polarization = _rotor_layout(count)
        if n_levels != len(j) or frequency.size != len(u):
            raise ValueError("dipole_axis requires dipole_rate_table or rotor_rate_table")
        material_valid &= jnp.all(weights == g) & jnp.all(upper == u) & jnp.all(lower == l)
        gap = frequency*(_PLANCK_CONSTANT/_BOLTZMANN_CONSTANT)
        material_valid &= jnp.all(jnp.abs((energies[u]-energies[l])-gap) <= 1e-10*gap)
        # Within each J, every upper |m| group must have the same total A.
        total = jnp.zeros(n_levels, dtype=dtype).at[u].add(einstein_a)
        expected = total[u-m[u]]*strength
        material_valid &= jnp.all((expected > 0) & (jnp.abs(einstein_a-expected) <= 1e-10*expected))
        first = j*(j+1)//2
        material_valid &= jnp.all(energies == energies[first])
        # Interlevel collisions populate each signed target equally.
        by_state = down/g
        reference = down[:, first[:, None], first]
        material_valid &= jnp.all((j[:, None] <= j) | (by_state == reference))
        if count > 1:
            # For each J the (|m|=1 -> 0) rate is the per-pair mixing rate.
            mix = down[:, first+1, first]
            same = j[:, None] == j
            expected_mix = jnp.where(m[:, None] > m, mix[:, :, None], 0)
            material_valid &= jnp.all(~same | (by_state == expected_mix))
    if shared_spectrum is not None:
        exchange, coverage_min, coverage_max, resolved_geometry = shared_transport(
            SharedSpectrum(*(x.astype(dtype) for x in shared_spectrum)), shape, paths, angles, angular,
            width, velocity, variance, frequency, line_density, bath, ~empty, external.astype(dtype), lines_per_node,
            dipole_axis, polarization,
        )
    else:
        exchange, coverage_min, coverage_max, resolved_geometry = cartesian_excitation_transport(
            channels, angles, angular, paths, width, velocity, variance, line_density, background,
            active_profiles=~empty, ray_batch_size=ray_batch_size, spectral_batch_size=spectral_batch_size,
            grid_shape=shape, cell_size_m=cell_size_m, axis_rule=axis_rule, angle_mesh=angle_mesh, cell_mesh=cell_mesh,
        )
    coverage_valid = (coverage_min > 0) & (coverage_min >= minimum_profile_coverage)
    coverage_valid &= jnp.isfinite(coverage_max) & (coverage_max <= 2 - minimum_profile_coverage)
    valid_inputs = material_valid & geometry_valid & resolved_geometry & channels_valid & coverage_valid

    def populations(fractions):
        upper_fraction = fractions[:, upper]
        difference = ratios * fractions[:, lower] - upper_fraction
        return upper_fraction, difference

    def transitions(escape, photons):
        rates = collision.at[:, upper, lower].add(a_rate * (escape + photons))
        return rates.at[:, lower, upper].add(a_rate * ratios * photons)

    def balance_matrix(fractions):
        escape, remote = exchange(*populations(fractions))
        return _normalized_generator(transitions(escape, remote), empty)

    target = jnp.zeros((density.size, n_levels), dtype=dtype).at[:, 0].set(~empty)

    def residual(fractions):
        return jnp.einsum("cij,cj->ci", balance_matrix(fractions), fractions) - target

    def solve(_residual, initial):
        def iterate(state):
            iteration, fractions, _ = state
            updated = jnp.linalg.solve(balance_matrix(fractions), target[..., None])[..., 0]
            floor = eps * jnp.abs(updated).max(axis=-1, keepdims=True) + tiny
            change = jnp.max(jnp.abs(updated - fractions) / jnp.maximum(jnp.abs(updated), floor))
            # Test the full step even when damping oscillatory fixed points.
            if relaxation < 1:
                updated = (1 - relaxation) * fractions + relaxation * updated
            return iteration + 1, updated, change

        iteration, solution, error = lax.while_loop(
            lambda state: valid_inputs & (state[0] < max_iterations) & (state[2] > tolerance),
            iterate, (0, initial, jnp.asarray(jnp.inf, dtype=dtype)),
        )
        return solution, (iteration.astype(dtype), error)

    def tangent_solve(linear, rhs):
        # Use the local collision + background rate matrix as a cheap
        # approximation to each diagonal Jacobian block. The full exchange
        # derivative remains in both the operator and the residual check.
        return _solve_implicit_krylov(
            linear, rhs, linear_tolerance, linear_max_iterations,
            rate_blocks=_normalized_generator(transitions(1, background), empty),
            restart=32 if krylov_restart is None else krylov_restart, row_basis=krylov_restart is not None,
            basis_mesh=cell_mesh if cell_mesh is not None else (angle_mesh if shard_krylov_basis else None),
        )

    initial = weights * jnp.exp(-(energies - energies.min()) / kinetic[:, None])
    initial = jnp.where(empty[:, None], 0, initial / initial.sum(axis=-1, keepdims=True))
    if cell_mesh is not None:
        initial = lax.with_sharding_constraint(initial, NamedSharding(cell_mesh, P(cell_mesh.axis_names[0])))
    fractions, (iterations, error) = lax.custom_root(residual, initial, solve, tangent_solve, has_aux=True)
    upper_fraction, difference = populations(fractions)
    occupation = exchange(upper_fraction, difference, total_occupation=True)
    rates = transitions(1, occupation)
    balance = _population_balance_error(rates, fractions)
    converged = valid_inputs & (error <= tolerance) & jnp.all(balance <= 5 * tolerance)
    converged &= jnp.all((difference >= 0) | (density[:, None] == 0)) & jnp.all(fractions >= 0)
    converged &= nonnegative(occupation) & jnp.all(jnp.abs(fractions.sum(axis=-1) - (~empty)) <= 5 * tolerance)
    valid = _convergence_multiplier(converged, dtype)
    result = NonlocalCartesianSolution(
        (fractions * valid).reshape(*shape, n_levels),
        (occupation * valid).reshape(*shape, frequency.size),
        iterations.astype(jnp.int32),
        lax.stop_gradient(jnp.where(jnp.isfinite(balance), balance, jnp.inf)).reshape(shape),
        lax.stop_gradient(converged),
        lax.stop_gradient(coverage_min),
        lax.stop_gradient(coverage_max),
    )
    if shared_spectrum is not None:
        inverted = (difference < 0) & (density[:, None] > 0)
        return SharedCartesianSolution(*result, lax.stop_gradient(inverted.reshape(*shape, frequency.size)))
    return result
