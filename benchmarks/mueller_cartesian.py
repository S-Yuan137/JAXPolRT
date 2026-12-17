"""Independent finite-depth reference for tabulated Cartesian Mueller scattering."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve

from jaxpolrt import (
    cell_center_ray_paths,
    point_source_flux,
    prepare_point_source_paths,
    rayleigh_point_source_moments,
    render_mueller_cartesian,
    render_mueller_emissivity,
    render_rayleigh_cartesian,
    solve_mueller_camera,
    solve_mueller_cartesian,
    solve_rayleigh_cartesian,
    trace_cartesian_rays,
    validate_mueller_table,
)


# The Stokes convention is V = -2 Im(C_xy). The four 2x2 matrices
# expand an arbitrary Stokes state into an electric-field coherency.
_COHERENCY = np.array((
    ((1, 0), (0, 1)),
    ((1, 0), (0, -1)),
    ((0, 1), (1, 0)),
    ((0, -1j), (1j, 0)),
), dtype=np.complex128)
_PARAMETER_NAMES = (
    "voxel_absorption", "scattering_scale", "thermal_intensity_scale", "stellar_luminosity_scale", "phase_mixture",
)


def _stokes(coherencies, basis=_COHERENCY):
    return np.einsum("iab,...ba->...i", basis, coherencies).real


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _sky_basis(direction, x=None):
    if x is None:
        x = np.array([0., 1., 0.]) if abs(direction[0]) == 1 else np.array([1., 0., 0.])
    sky_x = _unit(x - direction * np.dot(x, direction))
    return np.column_stack((sky_x, np.cross(direction, sky_x)))


def _jones_nodes(cosine, *, asymmetric=True):
    # Two physically admissible Jones maps. Each has the same intensity
    # phase function, with differing conversion between linear and
    # circular polarization. Their incoherent mixture is a Mueller map.
    phase = np.array([0., 1.4])[:, None] * (1 - cosine**2)
    asymmetry = (1 + 0.27 * cosine) if asymmetric else np.ones_like(cosine)
    normalization = 0.5 * np.trapezoid((1 + cosine**2) * asymmetry / 2, x=cosine)
    gain = np.sqrt(asymmetry / normalization)
    matrices = np.zeros((2, cosine.size, 2, 2), dtype=np.complex128)
    matrices[..., 0, 0] = gain
    matrices[..., 1, 1] = gain * cosine * np.exp(1j * phase)
    return matrices


def _table_from_jones(jones):
    coherent = jones[..., None, :, :] @ (_COHERENCY / 2) @ jones[..., None, :, :].conj().swapaxes(-1, -2)
    return _stokes(coherent).swapaxes(-1, -2)


def _phase_reference(incident, outgoing, cosine, jones, mixture, *, sky_x=None):
    # Project the incoming and outgoing electric fields independently of
    # the Stokes rotation formulas used in the production implementation.
    incident_basis = _sky_basis(incident)
    outgoing_basis = _sky_basis(outgoing, sky_x)
    normal = np.cross(incident, outgoing)
    normal = incident_basis[:, 0] if np.linalg.norm(normal) < 1e-14 else _unit(normal)
    incident_plane = np.column_stack((normal, np.cross(incident, normal)))
    outgoing_plane = np.column_stack((normal, np.cross(outgoing, normal)))
    in_projection = incident_plane.T @ incident_basis
    out_projection = outgoing_basis.T @ outgoing_plane
    angle = np.clip(np.dot(incident, outgoing), -1, 1)
    upper = np.clip(np.searchsorted(cosine, angle, side="right"), 1, cosine.size - 1)
    lower = upper - 1
    fraction = (angle - cosine[lower]) / (cosine[upper] - cosine[lower])
    density = np.zeros((4, 2, 2), dtype=np.complex128)
    for particle, particle_weight in enumerate((1 - mixture, mixture)):
        for sample, sample_weight in ((lower, 1 - fraction), (upper, fraction)):
            transfer = out_projection @ jones[particle, sample] @ in_projection
            density += particle_weight * sample_weight * (transfer @ (_COHERENCY / 2) @ transfer.conj().T)
    return _stokes(density).T


@dataclass(frozen=True)
class Fixture:
    shape: tuple
    spacing: np.ndarray
    centres: np.ndarray
    lower: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    camera_direction: np.ndarray
    camera_sky_x: np.ndarray
    camera_origins: np.ndarray
    stars: np.ndarray
    cosine: np.ndarray
    jones: np.ndarray
    table: np.ndarray
    restricted: bool = False
    angular_rank: int | None = None

    def solver_options(self):
        options = {}
        if self.restricted:
            options.update(mueller_active_cells=4, mueller_preconditioner="isotropic")
        if self.angular_rank is not None:
            options["mueller_angular_rank"] = self.angular_rank
        return options


def _fixture(restricted=False, angular_rank=None):
    shape = (2, 2, 2)
    spacing = np.array([0.8, 1.1, 0.65])
    lower = np.indices(shape).reshape(3, -1).T * spacing
    centres = lower + spacing / 2
    azimuth = 0.23 + np.arange(4) * np.pi / 2
    mu = 1 / np.sqrt(3)
    directions = np.column_stack((
        np.tile(np.cos(azimuth), 2) * np.sqrt(1 - mu**2),
        np.tile(np.sin(azimuth), 2) * np.sqrt(1 - mu**2),
        np.repeat([mu, -mu], 4),
    ))
    camera_direction = _unit(np.array([0.42, -0.36, 1.]))
    camera_sky_x = np.array([-0.19, 1., 0.13])
    camera_origins = np.array([[0.54, 0.22, 1.3], [1.27, 0.41, 1.3], [1.45, 1.25, 1.3], [0.29, 1.52, 1.3]])
    stars = np.array([[0.26, 0.95, 0.11], [1.21, 2.47, 0.31]])
    # A user file tabulates the phase at coarse angles. Interpolation is
    # part of the verification, including spatially varying stellar angles.
    cosine = np.linspace(-1, 1, 13)
    jones = _jones_nodes(cosine)
    return Fixture(shape, spacing, centres, lower, directions, np.full(len(directions), 4 * np.pi / len(directions)),
                   camera_direction, camera_sky_x, camera_origins, stars, cosine, jones, _table_from_jones(jones),
                   restricted, angular_rank)


def _material(fixture, parameters, array):
    absorption, scattering, planck, luminosity, mixture, *activation = parameters
    x, y, z = array.indices(fixture.shape, dtype=float)
    alpha = 0.17 + 0.19 * x + 0.08 * z + 0.36 * absorption * ((x == 0) & (y == 1) & (z == 1))
    sigma = (0.88 + 0.12 * y + 0.26 * z) * (1 + scattering * (0.08 + 0.13 * x))
    if fixture.restricted:
        # Four of eight voxels scatter. All eight emit and absorb.
        sigma = sigma * (x == z)
        if activation:
            # Differentiate at zero scattering in a cell outside the selected
            # support. Only the independent dense reference evaluates h > 0.
            sigma = sigma + activation[0] * ((x == 0) & (y == 0) & (z == 1))
    temperature_intensity = (0.92 + 0.53 * z + 0.27 * y) * (1 + 0.41 * planck)
    power = array.array([4.6, 15.]) * (1 + luminosity * array.array([0.31, -0.13]))
    incident_i = (0.43 + 0.16 * array.asarray(fixture.directions[:, 0]))[:, None]
    incident_i = incident_i * (0.9 + 0.09 * array.arange(fixture.centres.shape[0]))
    incident = incident_i[..., None] * array.array([1., 0.29, -0.23, 0.])
    camera_boundary = (0.16 + 0.09 * array.arange(fixture.camera_origins.shape[0]))[:, None]
    camera_boundary = camera_boundary * array.array([1., -0.11, 0.38, 0.])
    return alpha, sigma, temperature_intensity, power, incident, camera_boundary, 0.68 + 0.16 * mixture


def _intersections(origin, direction, lower, spacing, limit=np.inf):
    # Brute independent ray--box overlap, with no shared voxel traversal or
    # path-integral code. The ray is traced upstream from the target.
    parallel = direction == 0
    coordinate = np.where(parallel, 1., direction)
    first = (origin - lower) / coordinate
    second = (origin - lower - spacing) / coordinate
    valid = np.all((~parallel) | ((origin >= lower) & (origin <= lower + spacing)), axis=-1)
    near = np.maximum(0, np.where(parallel, -np.inf, np.minimum(first, second)).max(axis=-1))
    far = np.minimum(limit, np.where(parallel, np.inf, np.maximum(first, second)).min(axis=-1))
    return sorted((near[k], k, far[k] - near[k]) for k in np.flatnonzero(valid & (far > near)))


def _transport(origins, directions, fixture, extinction):
    response = np.zeros((len(directions), len(origins), extinction.size))
    transmission = np.ones(response.shape[:2])
    for d, direction in enumerate(directions):
        for i, origin in enumerate(origins):
            for _, cell, length in _intersections(origin, direction, fixture.lower, fixture.spacing):
                depth = extinction[cell] * length
                integral = -np.expm1(-depth) / extinction[cell] if extinction[cell] > 0 else length
                response[d, i, cell] += transmission[d, i] * integral
                transmission[d, i] *= np.exp(-depth)
    return response, transmission


def _beam_reference(fixture, extinction, power):
    points = fixture.centres[None, :, :] - fixture.stars[:, None, :]
    distances = np.linalg.norm(points, axis=-1)
    directions = points / distances[..., None]
    flux = power[:, None] / (4 * np.pi * distances**2)
    for s, _ in enumerate(fixture.stars):
        for i, cell in enumerate(fixture.centres):
            depth = sum(extinction[k] * path for _, k, path in _intersections(
                cell, directions[s, i], fixture.lower, fixture.spacing, limit=distances[s, i],
            ))
            flux[s, i] *= np.exp(-depth)
    return directions, flux


def _reference(fixture, parameters):
    alpha, sigma, thermal, power, incident, camera_boundary, mixture = _material(fixture, parameters, np)
    alpha, sigma, thermal = (field.ravel() for field in (alpha, sigma, thermal))
    extinction = alpha + sigma
    beam_directions, beam_flux = _beam_reference(fixture, extinction, power)

    def phase(incoming, outgoing, sky_x=None):
        return _phase_reference(incoming, outgoing, fixture.cosine, fixture.jones, mixture, sky_x=sky_x)

    def emissivity(outgoing, sky_x=None):
        source = np.zeros((sigma.size, 4))
        source[:, 0] = alpha * thermal
        for s in range(beam_flux.shape[0]):
            for i in range(beam_flux.shape[1]):
                source[i] += (sigma[i] * beam_flux[s, i] / (4 * np.pi)) * phase(
                    beam_directions[s, i], outgoing, sky_x,
                )[:, 0]
        return source

    directions = fixture.directions
    weights = fixture.weights / (4 * np.pi)
    phases = np.array([[phase(incoming, outgoing) for incoming in directions] for outgoing in directions])
    response, boundary = _transport(fixture.centres, directions, fixture, extinction)
    source = np.array([emissivity(outgoing) for outgoing in directions])
    rhs = boundary[..., None] * incident + np.einsum("dtj,djc->dtc", response, source)
    feedback = np.einsum("dtj,j,dick,i->dtcijk", response, sigma, phases, weights)
    diffuse = solve(np.eye(rhs.size) - feedback.reshape(rhs.size, rhs.size), rhs.ravel()).reshape(rhs.shape)
    camera_phase = np.array([phase(incoming, fixture.camera_direction, fixture.camera_sky_x) for incoming in directions])
    camera_source = emissivity(fixture.camera_direction, fixture.camera_sky_x)
    camera_source += sigma[:, None] * np.einsum("i,ick,ijk->jc", weights, camera_phase, diffuse)
    propagation, transmission = _transport(fixture.camera_origins, [fixture.camera_direction], fixture, extinction)
    image = transmission[0, :, None] * camera_boundary + propagation[0] @ camera_source
    angular_error = np.max(abs(np.einsum("d,dik->ik", weights, phases[:, :, 0, :]) - [1., 0., 0., 0.]))
    maximum_depth = -np.log(transmission.min())
    return diffuse.reshape((len(directions), *fixture.shape, 4)), image, image - camera_boundary, angular_error, maximum_depth


def _model(fixture, linear_solver, oblique_sweep, *, camera_only=False):
    paths = None if oblique_sweep else cell_center_ray_paths(fixture.shape, fixture.spacing, fixture.directions)
    camera_paths = trace_cartesian_rays(fixture.shape, fixture.spacing, fixture.camera_origins, fixture.camera_direction)
    star_paths = prepare_point_source_paths(fixture.shape, fixture.spacing, fixture.stars)
    solve = solve_mueller_camera if camera_only else solve_mueller_cartesian
    options = fixture.solver_options()
    if camera_only:
        options.update(direction=fixture.camera_direction, sky_x=fixture.camera_sky_x)

    @jax.jit
    def model(parameters):
        alpha, sigma, thermal, power, incident, camera_boundary, mixture = _material(fixture, parameters, jnp)
        table = (1 - mixture) * fixture.table[0] + mixture * fixture.table[1]
        direct_flux = point_source_flux(power[None], alpha + sigma, star_paths)[0]
        solution = solve(
            alpha, sigma, thermal, fixture.directions, fixture.weights, paths, fixture.cosine, table,
            incident_stokes=incident, direct_flux=direct_flux, direct_directions=star_paths.directions,
            cell_size_m=fixture.spacing if oblique_sweep else None, oblique_sweep=oblique_sweep,
            linear_solver=linear_solver, **options,
        )
        if camera_only:
            radiation = None
            image, contrast = render_mueller_emissivity(
                alpha + sigma, solution.emissivity, camera_paths,
                incident_stokes=camera_boundary, return_contrast=True,
            )
        else:
            radiation = solution.intensity
            image, contrast = render_mueller_cartesian(
                alpha, sigma, thermal, radiation, fixture.directions, fixture.weights, fixture.camera_direction,
                camera_paths, fixture.cosine, table, incident_stokes=camera_boundary, direct_flux=direct_flux,
                direct_directions=star_paths.directions, sky_x=fixture.camera_sky_x, return_contrast=True,
            )
        return (radiation, image, contrast), (
            solution.converged, solution.relative_residual, solution.angular_conservation_error,
        )

    geometry_bytes = sum(
        array.nbytes for rays in (paths, camera_paths, star_paths) if rays is not None
        for array in (rays.length, rays.cell_index)
    )
    return model, geometry_bytes


def _relative(actual, reference):
    return float(np.max(abs(actual - reference)) / np.max(abs(reference)))


def _rayleigh_and_conservative(fixture, linear_solver):
    # Include every sampled cosine so interpolation does not approximate
    # the analytic Rayleigh matrix in this matched-ordinate comparison.
    axes = np.concatenate((np.eye(3), -np.eye(3)), axis=0)
    weights = np.full(len(axes), 4 * np.pi / len(axes))
    star_paths = prepare_point_source_paths(fixture.shape, fixture.spacing, fixture.stars)
    direct = star_paths.directions.reshape(-1, 3)
    input_angles = np.concatenate((axes, direct))
    output_angles = np.concatenate((axes, fixture.camera_direction[None]))
    sampled_cosine = np.clip((input_angles @ output_angles.T).ravel(), -1, 1)
    cosine = np.unique(np.concatenate((np.linspace(-1, 1, 401), sampled_cosine)))
    amplitude = np.zeros((cosine.size, 2, 2))
    amplitude[:, 0, 0] = np.sqrt(3 / 2)
    amplitude[:, 1, 1] = np.sqrt(3 / 2) * cosine
    table = _table_from_jones(amplitude)
    paths = cell_center_ray_paths(fixture.shape, fixture.spacing, axes)
    camera_paths = trace_cartesian_rays(fixture.shape, fixture.spacing, fixture.camera_origins, fixture.camera_direction)
    alpha, sigma, thermal, power, incident, camera_boundary, _ = _material(fixture, np.zeros(len(_PARAMETER_NAMES)), np)
    incident = incident[:len(axes), :, 0]
    camera_boundary = camera_boundary[:, 0]
    direct_flux = point_source_flux(power[None], alpha + sigma, star_paths)[0]
    moments = rayleigh_point_source_moments(direct_flux, star_paths.directions)
    legacy = solve_rayleigh_cartesian(
        alpha, sigma, thermal, axes, weights, paths, incident_intensity=incident, direct_moments=moments,
    )
    tabulated = solve_mueller_cartesian(
        alpha, sigma, thermal, axes, weights, paths, cosine, table, linear_solver=linear_solver,
        incident_stokes=incident[..., None] * np.array([1., 0., 0., 0.]),
        direct_flux=direct_flux, direct_directions=star_paths.directions, **fixture.solver_options(),
    )
    legacy_image = render_rayleigh_cartesian(
        alpha, sigma, thermal, legacy.moments, fixture.camera_direction, camera_paths,
        incident_intensity=camera_boundary, sky_x=fixture.camera_sky_x,
    )
    table_image = render_mueller_cartesian(
        alpha, sigma, thermal, tabulated.intensity, axes, weights, fixture.camera_direction, camera_paths, cosine, table,
        incident_stokes=camera_boundary[:, None] * np.array([1., 0., 0., 0.]),
        direct_flux=direct_flux, direct_directions=star_paths.directions, sky_x=fixture.camera_sky_x,
    )
    # Uniform isotropic irradiation is a fixed point of the conservative
    # transport at this angular rule, even with heterogeneous scattering.
    unit = np.array([1., 0., 0., 0.])
    equilibrium = solve_mueller_cartesian(
        np.zeros(fixture.shape), sigma, 0., axes, weights, paths, cosine, table, linear_solver=linear_solver,
        incident_stokes=unit, **fixture.solver_options(),
    )
    return {
        "legacy_and_tabulated_converged": bool(legacy.converged & tabulated.converged),
        "matched_rayleigh_stokes_relative_errors": [
            _relative(a, b) for a, b in zip(table_image.T[:3], legacy_image.T[:3], strict=True)
        ],
        "matched_rayleigh_circular_peak": float(np.max(abs(table_image[:, 3]))),
        "conservative_equilibrium_converged": bool(equilibrium.converged),
        "conservative_equilibrium_absolute_error": float(np.max(abs(equilibrium.intensity - unit))),
        "conservative_angular_conservation_error": float(equilibrium.angular_conservation_error),
    }


def benchmark(*, linear_solver="gmres", oblique_sweep=False, restricted=False, angular_rank=None, camera_only=False):
    if camera_only and (not restricted or linear_solver != "gmres" or angular_rank is not None):
        raise ValueError("camera-only comparison requires restricted GMRES without angular projection")
    fixture = _fixture(restricted, angular_rank)
    validate_mueller_table(fixture.cosine, fixture.table)
    model, geometry_bytes = _model(fixture, linear_solver, oblique_sweep, camera_only=camera_only)
    names = (*_PARAMETER_NAMES, "additive_scattering_001") if camera_only else _PARAMETER_NAMES
    parameters = np.zeros(len(names))
    expected = _reference(fixture, parameters)
    start = perf_counter()
    lowered = model.lower(parameters)
    lowering_seconds = perf_counter() - start
    start = perf_counter()
    executable = lowered.compile()
    compilation_seconds = perf_counter() - start
    start = perf_counter()
    (radiation, image, contrast), diagnostics = jax.block_until_ready(executable(parameters))
    first_execution_seconds = perf_counter() - start
    warm = []
    for _ in range(5):
        start = perf_counter()
        jax.block_until_ready(executable(parameters))
        warm.append(perf_counter() - start)
    memory = executable.memory_analysis()
    converged, residual, angular_error = diagnostics
    # Central five-point formula using independent exact ray integrals
    # and a dense radiation-field solve at every parameter sample.
    step = 2e-3
    direction = np.array([1., -0.8, 0.65, 1.1, -0.7])
    diffuse_derivatives = []
    camera_derivatives = []
    controls = np.eye(parameters.size)
    for control in controls[:len(_PARAMETER_NAMES)]:
        minus_two, minus_one, plus_one, plus_two = [_reference(fixture, multiple * step * control)
                                                  for multiple in (-2, -1, 1, 2)]
        for output, derivatives in enumerate((diffuse_derivatives, camera_derivatives)):
            if camera_only and output == 0:
                continue
            derivative = (minus_two[output] - plus_two[output] + 8 * (plus_one[output] - minus_one[output])) / (12 * step)
            derivatives.append(derivative)
    if camera_only:
        # Fourth-order forward difference at sigma[0,0,1] = 0. The positive
        # samples activate a fifth scatterer in the unrestricted reference.
        samples = [_reference(fixture, h * step * controls[-1])[1] for h in range(1, 5)]
        additive = (-25 * expected[1] + 48 * samples[0] - 36 * samples[1]
                    + 16 * samples[2] - 3 * samples[3]) / (12 * step)
        camera_derivatives.append(additive)
        direction = np.append(direction, 1.)
    else:
        diffuse_tangent = np.tensordot(direction, diffuse_derivatives, axes=1)
    camera_tangent = np.tensordot(direction, camera_derivatives, axes=1)

    def fields(parameters):
        return model(parameters)[0][:2]

    tangent = jax.jvp(fields, (parameters,), (direction,))[1]
    camera_cotangent = np.linspace(-0.73, 1.1, image.size).reshape(image.shape)
    cotangent = (None if camera_only else np.zeros_like(radiation), camera_cotangent)
    reverse = np.asarray(jax.vjp(fields, parameters)[1](cotangent)[0])
    reference_reverse = [np.vdot(camera_cotangent, derivative) for derivative in camera_derivatives]
    forward = {
        "converged": bool(converged),
        "relative_residual": float(residual),
        "peak_camera_optical_depth": float(expected[4]),
        "angular_conservation_error": float(angular_error),
        "angular_conservation_reference_error": float(abs(angular_error - expected[3])),
        "camera_peak_iquv": np.max(abs(image), axis=0).tolist(),
        "camera_relative_errors_iquv": [_relative(image[:, s], expected[1][:, s]) for s in range(4)],
        "contrast_relative_errors_iquv": [_relative(contrast[:, s], expected[2][:, s]) for s in range(4)],
        "camera_jvp_relative_errors_iquv": [_relative(tangent[1][:, s], camera_tangent[:, s]) for s in range(4)],
        "camera_projected_vjp_relative_errors": {
            name: _relative(a, b) for name, a, b in zip(names, reverse, reference_reverse, strict=True)
        },
    }
    forward_errors = forward["camera_relative_errors_iquv"] + forward["contrast_relative_errors_iquv"]
    derivative_errors = forward["camera_jvp_relative_errors_iquv"] + list(
        forward["camera_projected_vjp_relative_errors"].values()
    )
    if camera_only:
        response = jax.jvp(fields, (parameters,), (controls[-1],))[1][1]
        forward["additive_scattering_001_forward_difference_step"] = step
        forward["additive_scattering_001_reference_jvp_iquv"] = additive.tolist()
        forward["additive_scattering_001_jvp_relative_errors_iquv"] = [
            _relative(response[:, s], additive[:, s]) for s in range(4)
        ]
        # Only the first camera ray intersects (0,0,1). The other rays
        # test coupling through the volume, away from its direct image.
        forward["off_ray_jvp_relative_errors_iquv"] = [
            _relative(response[1:, s], additive[1:, s]) for s in range(4)
        ]
        derivative_errors += forward["additive_scattering_001_jvp_relative_errors_iquv"]
        derivative_errors += forward["off_ray_jvp_relative_errors_iquv"]
    else:
        forward["radiation_relative_errors_iquv"] = [
            _relative(radiation[..., s], expected[0][..., s]) for s in range(4)
        ]
        forward["radiation_jvp_relative_errors_iquv"] = [
            _relative(tangent[0][..., s], diffuse_tangent[..., s]) for s in range(4)
        ]
        forward_errors += forward["radiation_relative_errors_iquv"]
        derivative_errors += forward["radiation_jvp_relative_errors_iquv"]
    checks = {
        "finite_depth_converges_and_generates_circular_polarization": (
            forward["converged"] and forward["relative_residual"] < 1e-10
            and forward["peak_camera_optical_depth"] > 1 and forward["camera_peak_iquv"][3] > 1e-4
        ),
        ("independent_camera_agrees" if camera_only else "independent_radiation_and_camera_agree"): (
            all(0 <= error < 2e-8 for error in forward_errors)
            and forward["angular_conservation_reference_error"] < 1e-13
        ),
        "implicit_derivatives_agree": all(0 <= error < 2e-7 for error in derivative_errors),
    }
    if not camera_only:
        rayleigh = _rayleigh_and_conservative(fixture, linear_solver)
        checks["recovers_legacy_rayleigh"] = (
            rayleigh["legacy_and_tabulated_converged"] and rayleigh["matched_rayleigh_circular_peak"] < 1e-13
            and all(0 <= error < 2e-9 for error in rayleigh["matched_rayleigh_stokes_relative_errors"])
        )
        checks["conservative_quadrature_and_equilibrium"] = (
            rayleigh["conservative_equilibrium_converged"] and rayleigh["conservative_angular_conservation_error"] < 1e-14
            and rayleigh["conservative_equilibrium_absolute_error"] < 2e-10
        )
    process_peak_bytes = None
    if sys.platform.startswith("linux"):
        import resource

        process_peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    resources = {
        "tracing_and_lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "first_execution_seconds": first_execution_seconds,
        "warm_execution_median_seconds": float(np.median(warm)),
        "measured_path_array_bytes": geometry_bytes,
        "compiler_estimated_forward_temporary_bytes": memory.temp_size_in_bytes if memory else None,
        "linux_process_peak_rss_bytes": process_peak_bytes,
        "rss_scope": "process high-water mark including references, compiler and forward/derivative checks",
    }
    return {"jax_version": jax.__version__, "backend": jax.default_backend(), "dtype": str(image.dtype),
            "grid_shape": list(fixture.shape), "angles": len(fixture.directions),
            "linear_solver": linear_solver, "finite_depth_oblique_sweep": oblique_sweep, **fixture.solver_options(),
            **({"mueller_camera_only": True} if camera_only else {"rayleigh": rayleigh}),
            "finite_depth": forward, "resources": resources, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write the numerical report as JSON")
    parser.add_argument("--linear-solver", choices=("gmres", "bicgstab", "source_iteration"), default="gmres")
    parser.add_argument(
        "--oblique-sweep", action="store_true",
        help="use the oblique volume sweep for the full-Stokes case and retain explicit axis reference checks",
    )
    parser.add_argument("--restricted", action="store_true",
                        help="scatter in four voxels, with restricted GMRES and isotropic preconditioning")
    parser.add_argument("--angular-rank", type=int, help="Restrict the GMRES basis to this many angular modes per cell")
    parser.add_argument("--camera-only", action="store_true",
                        help="compare the sparse camera and its derivatives, including activation of a passive cell")
    args = parser.parse_args()
    if args.camera_only and (not args.restricted or args.angular_rank is not None):
        parser.error("--camera-only requires --restricted and does not accept --angular-rank")
    if (args.restricted or args.angular_rank is not None) and args.linear_solver != "gmres":
        parser.error("--restricted and --angular-rank require gmres")
    if args.angular_rank is not None and not 1 <= args.angular_rank <= 24:
        parser.error("use 1 to 24 modes to cover both the six- and eight-direction fixtures")
    jax.config.update("jax_enable_x64", True)
    report = benchmark(
        linear_solver=args.linear_solver, oblique_sweep=args.oblique_sweep,
        restricted=args.restricted, angular_rank=args.angular_rank, camera_only=args.camera_only,
    )
    encoded = json.dumps(report, indent=2, allow_nan=False)
    print(encoded)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded + "\n", encoding="utf-8")
    if not all(report["checks"].values()):
        raise SystemExit("Mueller Cartesian benchmark failed")


if __name__ == "__main__":
    main()
