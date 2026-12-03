"""Dense, full-angle reference for aligned dust in a finite Cartesian cloud."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm, solve

from benchmarks.mueller_cartesian import _COHERENCY, _intersections, _sky_basis, _stokes, _unit
from jaxpolrt import trace_cartesian_rays
from jaxpolrt.aligned_cartesian import (
    aligned_cartesian_sources,
    aligned_point_sources,
    render_aligned_rays,
    solve_aligned_cartesian,
)
from jaxpolrt.aligned_optics import prepare_aligned_material


_CONTROLS = ("voxel_density", "absorption", "scattering_amplitude", "retardance", "grain_rotation", "thermal", "luminosity")
_UNIT_I = np.array([1., 0., 0., 0.])


@dataclass(frozen=True)
class Scene:
    shape: tuple[int, int, int]
    spacing: np.ndarray
    low: np.ndarray
    centres: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    camera_direction: np.ndarray
    camera_x: np.ndarray
    camera_origins: np.ndarray
    star: np.ndarray


def _scene():
    shape = (2, 2, 2)
    spacing = np.array([0.8, 1.1, 0.65])
    low = np.indices(shape).reshape(3, -1).T * spacing
    mu = 1 / np.sqrt(3)
    azimuth = 0.23 + np.arange(4) * np.pi / 2
    directions = np.column_stack((
        np.tile(np.cos(azimuth), 2) * np.sqrt(1 - mu**2),
        np.tile(np.sin(azimuth), 2) * np.sqrt(1 - mu**2),
        np.repeat([mu, -mu], 4),
    ))
    return Scene(
        shape, spacing, low, low + spacing / 2, directions, np.full(len(directions), 4 * np.pi / len(directions)),
        _unit(np.array([0.42, -0.36, 1.])), np.array([-0.19, 1., 0.13]),
        np.array([[0.54, 0.22, 1.3], [1.27, 0.41, 1.3], [1.45, 1.25, 1.3], [0.29, 1.52, 1.3]]),
        np.array([[1.21, 2.47, 0.31]]),
    )


def _physical_fields(scene, parameters, array):
    density_shift, absorption_shift, scatter_scale, retardance_shift, rotation, thermal_scale, stellar_scale = parameters
    x, y, z = array.indices(scene.shape, dtype=float)
    voxel = (x == 0) & (y == 1) & (z == 1)
    density = array.where(voxel, 0.3 * density_shift, 0.83 + 0.23 * x + 0.13 * y + 0.19 * z)
    absorption = array.diag(array.array([0.39, 0.13, 0.28]) + absorption_shift * array.array([0.1, -0.03, 0.04]))
    retardance = array.diag(array.array([0.48, -0.33, 0.12]) + retardance_shift * array.array([-0.22, 0.31, 0.09]))
    principal = array.array([[0.91, 0.29 + 0.44j, -0.01 + 0.55j], [0.17 - 0.08j, 0.39, 0.06 + 0.19j]])
    jones = principal[..., :, None] * array.eye(3) * (1 + 0.24 * scatter_scale)
    roll = 0.17 + 0.39 * y - 0.23 * x
    yaw = 0.36 * z - 0.42 * x + 0.2 * rotation
    zero, one = array.zeros_like(roll), array.ones_like(roll)
    cos, sin = array.cos(roll), array.sin(roll)
    rotate_x = array.stack((one, zero, zero, zero, cos, -sin, zero, sin, cos), axis=-1).reshape(*scene.shape, 3, 3)
    cos, sin = array.cos(yaw), array.sin(yaw)
    rotate_z = array.stack((cos, -sin, zero, sin, cos, zero, zero, zero, one), axis=-1).reshape(*scene.shape, 3, 3)
    frame = rotate_z @ rotate_x
    thermal = (0.58 + 0.53 * z + 0.27 * y) * (1 + 0.41 * thermal_scale)
    luminosity = array.array([18.]) * (1 + 0.28 * stellar_scale)
    incident_i = (0.71 + 0.18 * array.asarray(scene.directions[:, 0]))[:, None]
    incident_i = incident_i * (0.91 + 0.09 * array.arange(len(scene.centres)))
    incident = incident_i[..., None] * array.array([1., 0.38, -0.31, 0.])
    camera_i = (0.24 + 0.09 * array.arange(len(scene.camera_origins)))[:, None]
    camera_boundary = camera_i * array.array([1., -0.15, 0.38, 0.])
    return density, absorption, retardance, jones, frame, thermal, luminosity, incident, camera_boundary


def _reference(scene, parameters):
    density, absorption, retardance, jones, frame, thermal, luminosity, incident, camera_boundary = _physical_fields(
        scene, parameters, np,
    )
    frame = frame.reshape(-1, 3, 3)
    rho = density.ravel()
    absorptive = rho[:, None, None] * (frame @ absorption @ frame.transpose(0, 2, 1))
    phase_shift = rho[:, None, None] * (frame @ retardance @ frame.transpose(0, 2, 1))
    channels = frame[:, None] @ jones @ frame[:, None].transpose(0, 1, 3, 2)
    scatter_loss = rho[:, None, None] * np.sum(channels.conj().swapaxes(-1, -2) @ channels, axis=1)
    generator = -0.5 * (absorptive + scatter_loss) + 1j * phase_shift

    def propagation(sky):
        projected = sky.T @ generator @ sky
        differential = projected[:, None] @ (_COHERENCY / 2) + (_COHERENCY / 2) @ projected[:, None].conj().swapaxes(-1, -2)
        return -_stokes(differential).swapaxes(-1, -2)

    def scatter(in_sky, out_sky):
        amplitude = out_sky.T @ channels @ in_sky
        coherent = amplitude[:, :, None] @ (_COHERENCY / 2) @ amplitude[:, :, None].conj().swapaxes(-1, -2)
        return (1.5 * rho[:, None, None]) * _stokes(coherent.sum(axis=1)).swapaxes(-1, -2)

    def response(direction, origins, rates):
        n_cells = len(scene.centres)
        emissivity = np.zeros((len(origins), n_cells, 4, 4))
        boundary = np.empty((len(origins), 4, 4))
        block = np.zeros((8, 8))
        block[:4, 4:] = np.eye(4)
        for ray, origin in enumerate(origins):
            transfer = np.eye(4)
            for _, cell, length in _intersections(origin, direction, scene.low, scene.spacing):
                block[:4, :4] = -rates[cell]
                affine = expm(block * length)
                emissivity[ray, cell] += transfer @ affine[:4, 4:]
                transfer = transfer @ affine[:4, :4]
            boundary[ray] = transfer
        return emissivity, boundary

    def projected_stokes(stokes, sky):
        return sky @ np.einsum("s,sab->ab", stokes, _COHERENCY / 2) @ sky.T

    # Direct radiance is coherent along each star ray. Advance its Stokes
    # state in upstream-to-downstream order before injecting scattering.
    direct_moments = np.zeros((len(scene.centres), 3, 3), dtype=complex)
    for power, position in zip(luminosity, scene.star, strict=True):
        for cell, target in enumerate(scene.centres):
            distance = np.linalg.norm(target - position)
            photon = (target - position) / distance
            sky = _sky_basis(photon)
            rates = propagation(sky)
            ray = _intersections(target, photon, scene.low, scene.spacing, limit=distance)
            state = (power / (4 * np.pi * distance**2)) * _UNIT_I
            for _, k, length in reversed(ray):
                state = expm(-rates[k] * length) @ state
            direct_moments[cell] += projected_stokes(state, sky) / (4 * np.pi)

    def emission(sky):
        inplane_abs = sky.T @ absorptive @ sky
        thermal_coherency = inplane_abs * (0.5 * thermal.ravel()[:, None, None])
        scattered = np.sum(channels @ direct_moments[:, None] @ channels.conj().swapaxes(-1, -2), axis=1)
        return _stokes(thermal_coherency + sky.T @ scattered @ sky * (1.5 * rho[:, None, None]))

    sky_bases = [_sky_basis(k) for k in scene.directions]
    weights = scene.weights / (4 * np.pi)
    local_maps, incoming = map(np.asarray, zip(*(
        response(photon, scene.centres, propagation(sky)) for photon, sky in zip(scene.directions, sky_bases, strict=True)
    ), strict=True))
    phase = np.array([[scatter(sky_in, sky_out) for sky_in in sky_bases] for sky_out in sky_bases])
    rhs = np.einsum("dtsr,dtr->dts", incoming, incident)
    rhs += np.einsum("dtvsr,dvr->dts", local_maps, np.array([emission(sky) for sky in sky_bases]))
    feedback = np.einsum("dtvsr,dbvrq,b->dtsbvq", local_maps, phase, weights)
    diffuse = solve(np.eye(rhs.size) - feedback.reshape(rhs.size, rhs.size), rhs.ravel()).reshape(rhs.shape)
    mean = direct_moments.copy()
    for w, sky, states in zip(weights, sky_bases, diffuse, strict=True):
        mean += w * np.array([projected_stokes(state, sky) for state in states])

    sky = _sky_basis(scene.camera_direction, scene.camera_x)
    rate = propagation(sky)
    local, boundary = response(scene.camera_direction, scene.camera_origins, rate)
    camera_source = emission(sky) + np.einsum(
        "bvrs,bvs,b->vr", np.array([scatter(entering, sky) for entering in sky_bases]), diffuse, weights,
    )
    camera = np.einsum("tsr,tr->ts", boundary, camera_boundary) + np.einsum("tvsr,vr->ts", local, camera_source)
    direct_mean = np.trace(direct_moments, axis1=-1, axis2=-2).real.reshape(scene.shape)
    optical_depth = float(np.max(-np.log(boundary[:, 0, 0])))
    return (mean.reshape(*scene.shape, 3, 3), direct_mean, camera, camera - camera_boundary), optical_depth


def _model(scene, *, batch=3):
    camera_paths = trace_cartesian_rays(scene.shape, scene.spacing, scene.camera_origins, scene.camera_direction)

    @jax.jit
    def model(parameters):
        density, absorption, retardance, jones, frame, thermal, power, incident, boundary = _physical_fields(
            scene, parameters, jnp,
        )
        material = prepare_aligned_material(density, absorption, retardance, jones, frame)
        direct, direct_mean = aligned_point_sources(material, power, scene.star, scene.spacing, ray_batch_size=batch)
        result = solve_aligned_cartesian(
            material, thermal, scene.directions, scene.weights, scene.spacing, incident_stokes=incident,
            direct_moments=direct, ray_batch_size=batch,
        )
        rates, emissivity = aligned_cartesian_sources(
            material, thermal, result.moments, scene.camera_direction, sky_x=scene.camera_x,
        )
        camera, contrast = render_aligned_rays(
            rates, emissivity, camera_paths, incident_stokes=boundary, return_contrast=True,
        )
        return (result.moments, direct_mean, camera, contrast), (
            result.converged, result.relative_residual, result.angular_conservation_error,
        )

    return model


def _conservative_limit(scene):
    density, absorption, retardance, jones, frame, *_ = _physical_fields(scene, np.zeros(len(_CONTROLS)), np)
    material = prepare_aligned_material(density, 0 * absorption, retardance, jones, frame)
    result = solve_aligned_cartesian(
        material, 0., scene.directions, scene.weights, scene.spacing, incident_stokes=_UNIT_I, ray_batch_size=3,
    )
    paths = trace_cartesian_rays(scene.shape, scene.spacing, scene.camera_origins, scene.camera_direction)
    rate, emission = aligned_cartesian_sources(material, 0., result.moments, scene.camera_direction, sky_x=scene.camera_x)
    camera = render_aligned_rays(rate, emission, paths, incident_stokes=_UNIT_I)
    return {
        "converged": bool(result.converged),
        "angular_conservation_error": float(result.angular_conservation_error),
        "absolute_moment_error": float(np.max(np.abs(result.moments - np.eye(3) / 3))),
        "absolute_camera_error": float(np.max(np.abs(camera - _UNIT_I))),
    }


def _relative(actual, expected):
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def _dichroic_slab():
    length = 2.2
    shape = (1, 1, 1)
    alpha_x, alpha_y = 0.2, 0.7
    phase_x, phase_y = 0.31, -0.19
    absorption = np.diag([alpha_x, alpha_y, 0.43])
    retardance = np.diag([phase_x, phase_y, 0.17])
    material = prepare_aligned_material(np.ones(shape), absorption, retardance, np.zeros((1, 3, 3)))
    direction = np.array([0., 0., 1.])
    path = trace_cartesian_rays(shape, length, [length / 2, length / 2, length], direction)
    rate, emission = aligned_cartesian_sources(material, 0., np.zeros((*shape, 3, 3)), direction)
    initial = np.array([1., 0., 1., 0.])
    output = render_aligned_rays(rate, emission, path, incident_stokes=initial)
    x, y = np.exp(-length * np.array([alpha_x, alpha_y]))
    decay = np.sqrt(x * y)
    phase = (phase_x - phase_y) * length
    expected = np.array([(x + y) / 2, (x - y) / 2, decay * np.cos(phase), -decay * np.sin(phase)])
    return {"absolute_error": float(np.max(np.abs(output - expected))), "expected_iquv": expected.tolist()}


def _failed_transport():
    shape = (1, 1, 1)
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.full(6, 4 * np.pi / 6)
    direction = directions[2]
    path = trace_cartesian_rays(shape, 1.0, [0.5, 0.5, 1.0], direction)

    @jax.jit
    def camera(absorption):
        material = prepare_aligned_material(np.ones(shape), absorption * np.eye(3), np.zeros((3, 3)), np.eye(3)[None])
        solution = solve_aligned_cartesian(material, 1.0, directions, weights, 1.0, maxiter=0)
        propagation, emission = aligned_cartesian_sources(material, 1.0, solution.moments, direction)
        return render_aligned_rays(propagation, emission, path)[0], (solution.converged, solution.relative_residual)

    value, (converged, residual) = camera(0.2)
    scalar = lambda absorption: camera(absorption)[0]
    _, tangent = jax.jvp(scalar, (0.2,), (1.0,))
    adjoint = jax.grad(scalar)(0.2)
    return {
        "converged": bool(converged), "relative_residual": float(residual), "invalid_camera": bool(jnp.isnan(value)),
        "invalid_jvp": bool(jnp.isnan(tangent)), "invalid_vjp": bool(jnp.isnan(adjoint)),
    }


def benchmark():
    scene = _scene()
    parameters = np.zeros(len(_CONTROLS))
    expected, optical_depth = _reference(scene, parameters)
    model = _model(scene)
    start = perf_counter()
    lowered = model.lower(parameters)
    lower_seconds = perf_counter() - start
    start = perf_counter()
    compiled = lowered.compile()
    compile_seconds = perf_counter() - start
    start = perf_counter()
    actual, diagnostics = jax.block_until_ready(compiled(parameters))
    first_seconds = perf_counter() - start
    warm = []
    for _ in range(3):
        start = perf_counter()
        jax.block_until_ready(compiled(parameters))
        warm.append(perf_counter() - start)
    memory = compiled.memory_analysis()

    step = 2e-3
    reference_derivatives = []
    voxel, *other_controls = np.eye(parameters.size)
    one_sided = [_reference(scene, multiple * step * voxel)[0][2] for multiple in (1, 2, 3, 4)]
    first, second, third, fourth = one_sided
    # Create material in a vacuum voxel using only physically admissible
    # densities. The other reference derivatives use centred differences.
    reference_derivatives.append((48 * first - 36 * second + 16 * third - 3 * fourth - 25 * expected[2]) / (12 * step))
    for control in other_controls:
        minus_two, minus_one, plus_one, plus_two = [
            _reference(scene, multiple * step * control)[0][2] for multiple in (-2, -1, 1, 2)
        ]
        reference_derivatives.append((minus_two - plus_two + 8 * (plus_one - minus_one)) / (12 * step))
    direction = np.array([0.79, -0.65, 1.1, -0.7, 0.31, -0.21, 0.51])
    expected_tangent = np.tensordot(direction, reference_derivatives, axes=1)

    def camera(controls):
        return model(controls)[0][2]

    _, tangent = jax.jvp(camera, (parameters,), (direction,))
    cotangent = np.linspace(-0.73, 1.1, actual[2].size).reshape(actual[2].shape)
    actual_reverse = jax.vjp(camera, parameters)[1](cotangent)[0]
    expected_reverse = [np.vdot(cotangent, response) for response in reference_derivatives]
    converged, residual, angular = diagnostics
    finite_depth = {
        "converged": bool(converged), "relative_residual": float(residual), "angular_conservation_error": float(angular),
        "peak_unpolarized_camera_optical_depth": optical_depth,
        "voxel_density_reference_is_one_sided_at_vacuum": True,
        "direct_mean_error_relative_to_peak": _relative(actual[1], expected[1]),
        "mean_coherency_error_relative_to_peak": _relative(actual[0], expected[0]),
        "camera_peak_abs_iquv": np.max(np.abs(expected[2]), axis=0).tolist(),
        "camera_errors_relative_to_component_peaks": [_relative(a, b) for a, b in zip(actual[2].T, expected[2].T, strict=True)],
        "contrast_errors_relative_to_component_peaks": [_relative(a, b) for a, b in zip(actual[3].T, expected[3].T, strict=True)],
        "camera_jvp_errors_relative_to_component_peaks": [_relative(a, b) for a, b in zip(tangent.T, expected_tangent.T, strict=True)],
        "camera_projected_vjp_relative_errors": dict(zip(_CONTROLS, [
            _relative(a, b) for a, b in zip(actual_reverse, expected_reverse, strict=True)
        ], strict=True)),
    }
    conservative = _conservative_limit(scene)
    dichroic = _dichroic_slab()
    failure = _failed_transport()
    checks = {
        "finite_depth_and_nonzero_polarization": bool(converged) and optical_depth > 1 and np.min(finite_depth["camera_peak_abs_iquv"][1:]) > 1e-4,
        "full_angle_reference": np.max([
            finite_depth["direct_mean_error_relative_to_peak"], finite_depth["mean_coherency_error_relative_to_peak"],
            *finite_depth["camera_errors_relative_to_component_peaks"], *finite_depth["contrast_errors_relative_to_component_peaks"],
        ]) < 2e-8,
        "camera_jvp_vjp": np.max([
            *finite_depth["camera_jvp_errors_relative_to_component_peaks"], *finite_depth["camera_projected_vjp_relative_errors"].values(),
        ]) < 2e-7,
        "conservative_equilibrium": conservative["converged"] and conservative["angular_conservation_error"] < 1e-13
        and 0 <= conservative["absolute_moment_error"] < 2e-9 and 0 <= conservative["absolute_camera_error"] < 2e-9,
        "closed_form_dichroic_slab": dichroic["absolute_error"] < 2e-13,
        "unconverged_solve_invalidates_camera_and_derivatives": not failure["converged"]
        and all(failure[key] for key in ("invalid_camera", "invalid_jvp", "invalid_vjp")),
    }
    rss = None
    if sys.platform.startswith("linux"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {
        "jax_version": jax.__version__, "backend": jax.default_backend(), "dtype": str(actual[2].dtype),
        "grid_shape": list(scene.shape), "angular_ordinates": len(scene.directions),
        "finite_depth": finite_depth, "conservative_limit": conservative, "dichroic_slab": dichroic,
        "forced_unconverged_transport": failure,
        "resources": {
            "lowering_seconds": lower_seconds, "compile_seconds": compile_seconds,
            "first_execution_seconds": first_seconds, "warm_median_seconds": float(np.median(warm)),
            "compiler_estimated_temporary_bytes": memory.temp_size_in_bytes if memory else None,
            "linux_process_peak_rss_bytes": rss,
            "rss_scope": "process high-water mark including independent references, compilation and JAX derivatives",
        },
        "checks": {name: bool(passed) for name, passed in checks.items()},
    }


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_json_finite(entry) for entry in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write the benchmark report as JSON")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark()
    encoded = json.dumps(_json_finite(report), indent=2, allow_nan=False)
    print(encoded)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded + "\n", encoding="utf-8")
    if not all(report["checks"].values()):
        raise SystemExit("Aligned Cartesian benchmark failed")


if __name__ == "__main__":
    main()
