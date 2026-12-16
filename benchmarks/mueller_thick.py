"""High-depth Mueller iteration audit against dense forward, tangent and adjoint solves."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import solve_mueller_cartesian, validate_mueller_table


_SHAPE = (4, 4, 4)
_AXES = np.concatenate((np.eye(3), -np.eye(3)))
_SLOPE = 0.45
_RESTART = 24
_TOL = 1e-12


def _reference(depth, epsilon, thermal, incident, perturbation, cotangent):
    """Integrate unit source functions directly, then solve the coupled I equations.

    The anisotropic, depolarizing P11 = 1 + 0.45*cos(theta) integrates to
    unity under both the normalized angular rule and the continuous mean.
    Q, U and V propagate from the polarized boundary by pure transmission.
    """
    n = depth.size
    response = np.zeros((6, n, n))
    transmission = np.ones((6, n))
    for a, direction in enumerate(_AXES.astype(int)):
        for i, target in enumerate(np.ndindex(_SHAPE)):
            position = np.array(target)
            while np.all((position >= 0) & (position < _SHAPE)):
                j = np.ravel_multi_index(tuple(position), _SHAPE)
                tau = depth[j] * (0.5 if i == j else 1)
                response[a, i, j] = -np.expm1(-tau) * transmission[a, i]
                transmission[a, i] *= np.exp(-tau)
                position -= direction

    phase = (1 + _SLOPE * (_AXES @ _AXES.T)) / 6
    feedback = np.einsum("aij,j,ab->aibj", response, 1 - epsilon, phase)
    matrix = np.eye(6 * n) - feedback.reshape(6 * n, 6 * n)
    field = transmission[..., None] * incident
    rhs = (field[..., 0] + response @ (epsilon * thermal)).ravel()
    field[..., 0] = np.linalg.solve(matrix, rhs).reshape(6, n)
    # At fixed extinction, dS/d(epsilon) at fixed radiation is B - P I.
    contrast = thermal - phase @ field[..., 0]
    tangent_rhs = np.einsum("aij,aj,j->ai", response, contrast, perturbation).ravel()
    tangent = np.linalg.solve(matrix, tangent_rhs)
    adjoint = np.linalg.solve(matrix.T, cotangent.ravel())
    gradient = np.einsum("aij,ai,aj->j", response, adjoint.reshape(6, n), contrast)
    return field, tangent, adjoint, gradient, matrix, rhs, tangent_rhs, transmission


def _measure(solver, preconditioner, cycles, depth, epsilon, thermal, incident, perturbation, cotangent, reference,
             *, restart=_RESTART, rank=None):
    field, tangent, adjoint, gradient, matrix, rhs, tangent_rhs, transmission = reference
    table = np.zeros((2, 4, 4))
    table[:, 0, 0] = [1 - _SLOPE, 1 + _SLOPE]
    cosine, table = validate_mueller_table([-1., 1.], table)

    def model(fraction, boundary):
        solution = solve_mueller_cartesian(
            (fraction * depth).reshape(_SHAPE), ((1 - fraction) * depth).reshape(_SHAPE),
            thermal.reshape(_SHAPE), _AXES, np.full(6, 4 * np.pi / 6), cell_size_m=1.,
            scattering_cosine=cosine, mueller_matrix=table, incident_stokes=boundary,
            krylov_restart=restart, maxiter=cycles, tol=_TOL, linear_solver=solver,
            mueller_preconditioner=preconditioner, mueller_angular_rank=rank,
        )
        return solution.intensity.reshape(incident.shape), solution.relative_residual

    @jax.jit
    def evaluate(fraction, boundary):
        radiation, push, residual = jax.linearize(model, fraction, boundary, has_aux=True)
        delta = push(perturbation, jnp.zeros_like(boundary))
        seed = jnp.zeros_like(radiation).at[..., 0].set(cotangent)
        reverse, bath = jax.linear_transpose(push, fraction, boundary)(seed)
        return radiation, delta[..., 0].ravel(), reverse, bath[..., 0], residual

    inputs = jax.device_put((epsilon, incident))
    start = perf_counter()
    lowered = evaluate.lower(*inputs)
    traced = perf_counter()
    program = lowered.compile()
    compiled = perf_counter()
    result = jax.block_until_ready(program(*inputs))
    first = perf_counter()
    times = []
    for _ in range(5):
        start_run = perf_counter()
        jax.block_until_ready(program(*inputs))
        times.append(perf_counter() - start_run)
    actual, delta, reverse, bath, residual = map(np.asarray, result)
    memory = program.memory_analysis()
    report = {
        "linear_solver": solver, "restart": restart, "maxiter": cycles, "mueller_preconditioner": preconditioner,
        "mueller_angular_rank": rank,
        "lowering_seconds": traced - start, "compilation_seconds": compiled - traced,
        "first_execution_seconds": first - compiled, "warm_median_seconds": float(np.median(times)),
        "compiler_estimated_temporary_bytes": memory.temp_size_in_bytes if memory else None,
        "solver_relative_residual": float(residual) if np.isfinite(residual) else None,
    }
    # The per-target bath enters the RHS by multiplication only, so its VJP
    # equals exp(-tau) times the full adjoint. No finite differences or
    # subtraction of bright fields. Transmission stays well within FP64.
    dual = (bath / transmission).ravel()

    outputs = {"radiation": actual, "jvp": delta, "adjoint": dual, "voxel_vjp": reverse}
    if any(not (np.isfinite(value).all() or np.isnan(value).all()) for value in outputs.values()):
        raise RuntimeError("Expected each solution or derivative to be wholly finite or wholly invalidated")
    report["invalidated"] = [name for name, value in outputs.items() if np.isnan(value).all()]

    def relative(x, y):
        return float(np.linalg.norm(x - y) / np.linalg.norm(y))

    report["relative_errors"] = errors = {}
    report["dense_relative_residuals"] = residuals = {}
    if "radiation" not in report["invalidated"]:
        errors["radiation"] = relative(actual, field)
        residuals["forward"] = relative(matrix @ actual[..., 0].ravel(), rhs)
    if "jvp" not in report["invalidated"]:
        errors["jvp"] = relative(delta, tangent)
        residuals["tangent"] = relative(matrix @ delta, tangent_rhs)
    if "adjoint" not in report["invalidated"]:
        errors["adjoint"] = relative(dual, adjoint)
        residuals["adjoint"] = relative(matrix.T @ dual, cotangent.ravel())
    if "voxel_vjp" not in report["invalidated"]:
        errors["voxel_vjp"] = relative(reverse, gradient)
    return report


def benchmark():
    i = np.arange(np.prod(_SHAPE))
    depth = 8 + 16 * (37 * i % i.size) / (i.size - 1)
    epsilon = 1e-4 * (1 + 0.4 * np.cos(0.7 * i))
    thermal = 1 + 0.4 * np.sin(1.3 * i)
    incident = np.empty((6, i.size, 4))
    incident[..., 0] = np.linspace(0.4, 1.5, 6)[:, None]
    incident[..., 1:] = [0.07, -0.03, 0.01]
    perturbation = epsilon * np.sin(1.7 * i + 0.5)
    cotangent = np.sin(1.1 * np.arange(6 * i.size).reshape(6, i.size))
    inputs = depth, epsilon, thermal, incident, perturbation, cotangent
    reference = _reference(*inputs)
    runs = {
        f"{solver}_{name}_{cycles}": _measure(solver, name, cycles, *inputs, reference)
        for solver, cycles in (("gmres", 1), ("gmres", 48), ("source_iteration", 48))
        for name in ("diagonal", "isotropic")
    }
    runs["gmres_isotropic_48_restart4"] = _measure("gmres", "isotropic", 48, *inputs, reference, restart=4)
    runs["gmres_diffusion_48_restart4"] = _measure("gmres", "diffusion", 48, *inputs, reference, restart=4)
    runs["gmres_diffusion_48_rank4"] = _measure("gmres", "diffusion", 48, *inputs, reference, rank=4)
    runs["source_iteration_isotropic_512"] = _measure("source_iteration", "isotropic", 512, *inputs, reference)
    checks = {}
    for key, run in runs.items():
        rejected = run["invalidated"]
        residual = run["solver_relative_residual"]
        # Source iteration can reach a roundoff floor independently in
        # each solve. Test every finite result and require hard rejection
        # of both derivatives if the forward solve itself failed.
        diagnostic = key == "gmres_diagonal_1" or key.startswith("source_iteration")
        if "radiation" in rejected:
            passed = diagnostic and len(rejected) == 4 and residual is not None and residual > _TOL
        else:
            errors = run["relative_errors"]
            passed = (
                (diagnostic or not rejected) and residual is not None and residual <= _TOL
                and ("adjoint" in rejected) == ("voxel_vjp" in rejected)
                and errors["radiation"] < 2e-8 and all(v < 2e-7 for v in errors.values())
                and all(v < 1e-10 for v in run["dense_relative_residuals"].values())
            )
        checks[key + ("_accurate_or_rejected" if diagnostic else "_accurate")] = passed
    return {
        "jax_version": jax.__version__, "backend": jax.default_backend(), "dtype": str(epsilon.dtype),
        "grid_shape": _SHAPE, "angular_rule": "six signed axes, equal solid angles",
        "cell_tau_range": [float(depth.min()), float(depth.max())],
        "albedo_range": [float(1 - epsilon.max()), float(1 - epsilon.min())],
        "phase_p11_linear_slope": _SLOPE, "tol": _TOL,
        "timing_scope": "radiation + fixed-extinction JVP + VJP, five warm runs",
        "runs": runs, "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    if args.strict and not all(report["checks"].values()):
        raise SystemExit("High-depth Mueller iteration audit failed")


if __name__ == "__main__":
    main()
