"""High-precision oracle for a weak derivative in nearly conservative scattering."""

import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path

import jax
import numpy as np

from jaxpolrt import solve_rayleigh_slab


def _dense_decimal(matrix, rhs):
    """Pivoted elimination without rounding the supplied Decimal coefficients."""
    augmented = [row[:] + [target] for row, target in zip(matrix, rhs, strict=True)]
    size = len(augmented)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(size):
            if row != column:
                scale = augmented[row][column]
                augmented[row] = [left - scale * right for left, right in zip(
                    augmented[row], augmented[column], strict=True,
                )]
    return [row[-1] for row in augmented]


def extreme_slab_inputs():
    # Preserve the exact binary ordinates from the original leggauss(8)
    # fixture. Quadrature roundoff measurably affects this weak response.
    positive_mu = np.array([0.18343464249564978, 0.525532409916329, 0.7966664774136267, 0.9602898564975362])
    positive_weights = np.array([0.36268378337836166, 0.3137066458778869, 0.22238103445337443, 0.10122853629037706])
    mu = np.concatenate((-positive_mu[::-1], positive_mu))
    weights = np.concatenate((positive_weights[::-1], positive_weights))
    lengths = np.linspace(0.08, 0.19, 9)
    thermal = np.linspace(0.7, 2.1, lengths.size)
    low = np.column_stack((0.4 + 0.15 * mu, 0.02 * (1 - mu**2)))
    high = np.column_stack((0.11 - 0.025 * mu, -0.008 * (1 - mu**2)))
    variation = np.linspace(0.5, 1.6, lengths.size)
    extinction = 1e5 * variation / (lengths @ variation)
    albedo = 1 - 1e-10
    absorption = extinction * (1 - albedo)
    scattering = extinction * albedo
    direction = np.eye(lengths.size)[lengths.size // 2] * extinction
    return mu, weights, lengths, absorption, scattering, thermal, low, high, direction


def benchmark(*, fp64_reference_tangent=None):
    mu, weights, lengths, absorption, scattering, thermal, low, high, direction = extreme_slab_inputs()
    incident = np.where(mu[:, None] > 0, low, high)

    def decimal_solve(perturbation):
        # Decimal(float) preserves each exact binary input. Thus the oracle
        # solves the same supplied quadrature and material field as JAX.
        convert = lambda values: [Decimal(float(value)) for value in values]
        angles, angular_weights, ds, source, alpha, sigma, tangent = map(convert, (
            mu, weights, lengths, thermal, absorption, scattering, direction,
        ))
        sigma = [value + perturbation * change for value, change in zip(sigma, tangent, strict=True)]
        incoming = [
            ((Decimal(float(i)) + Decimal(float(q))) / 2, (Decimal(float(i)) - Decimal(float(q))) / 2)
            for i, q in incident
        ]
        zero, one = Decimal(0), Decimal(1)
        size = len(lengths)
        coefficients = []
        for a, s, depth in zip(alpha, sigma, ds, strict=True):
            kappa = a + s
            layer = []
            for angle in angles:
                tau = kappa * depth / abs(angle)
                transmission = (-tau).exp()
                mean = (one - transmission) / tau
                layer.append((transmission, mean, (one - transmission) / kappa, (one - mean) / kappa))
            coefficients.append(layer)

        def sweep(moments, boundary, emission):
            result = [zero] * (2 * size)
            exiting = []
            for angular_index, angle in enumerate(angles):
                cosine_squared = angle * angle
                order = range(size) if angle > 0 else range(size - 1, -1, -1)
                first, second = incoming[angular_index] if boundary else (zero, zero)
                for layer in order:
                    horizontal, vertical = moments[2 * layer:2 * layer + 2]
                    theta_source = Decimal("1.5") * sigma[layer] * (
                        cosine_squared * horizontal + (one - cosine_squared) * vertical
                    )
                    phi_source = Decimal("1.5") * sigma[layer] * horizontal
                    if emission:
                        theta_source += alpha[layer] * source[layer] / 2
                        phi_source += alpha[layer] * source[layer] / 2
                    transmission, beta, exit_path, mean_path = coefficients[layer][angular_index]
                    theta_mean = beta * first + mean_path * theta_source
                    phi_mean = beta * second + mean_path * phi_source
                    result[2 * layer] += (cosine_squared * theta_mean + phi_mean) * angular_weights[angular_index] / 4
                    result[2 * layer + 1] += (one - cosine_squared) * theta_mean * angular_weights[angular_index] / 2
                    first = transmission * first + exit_path * theta_source
                    second = transmission * second + exit_path * phi_source
                exiting.extend((first + second, first - second))
            return result, exiting

        rhs = sweep([zero] * (2 * size), True, True)[0]
        columns = []
        for column in range(2 * size):
            unit = [zero] * (2 * size)
            unit[column] = one
            response = sweep(unit, False, False)[0]
            columns.append([left - right for left, right in zip(unit, response, strict=True)])
        matrix = list(map(list, zip(*columns, strict=True)))
        moments = _dense_decimal(matrix, rhs)
        return np.asarray(matrix, dtype=float), sweep(moments, True, True)[1]

    with localcontext() as context:
        context.prec = 76
        matrix, baseline = decimal_solve(Decimal(0))
        step = Decimal("1e-30")
        _, plus = decimal_solve(step)
        _, minus = decimal_solve(-step)
        exact_response = np.asarray([(left - right) / (2 * step) for left, right in zip(plus, minus, strict=True)], dtype=float)
    truth = np.asarray(baseline, dtype=float).reshape(8, 2)
    exact_response = exact_response.reshape(8, 2)

    @jax.jit
    def solve(parameter):
        return solve_rayleigh_slab(
            mu, weights, lengths, absorption, scattering + parameter * direction, thermal,
            incident_low=low, incident_high=high,
        )

    forward = lambda parameter: solve(parameter).emergent
    result = solve(0.0)
    observed, tangent = jax.jvp(forward, (0.0,), (1.0,))
    norm = np.linalg.norm(exact_response)
    seed = exact_response / norm
    adjoint = jax.vjp(forward, 0.0)[1](seed)[0]
    forward_error = float(np.linalg.norm(observed - truth) / np.linalg.norm(truth))
    tangent_error = float(np.linalg.norm(tangent - exact_response) / norm)
    adjoint_error = float(abs(adjoint - norm) / norm)
    report = {
        "jax": jax.__version__, "backend": jax.default_backend(), "decimal_digits": 76,
        "nominal_total_tau": 1e5, "scattering_albedo": 1 - 1e-10,
        "moment_operator_condition_2": float(np.linalg.cond(matrix)),
        "physical_linear_residual": float(result.relative_residual),
        "forward_relative_error": forward_error,
        "exact_tangent_norm": float(norm), "computed_tangent_norm": float(np.linalg.norm(tangent)),
        "tangent_absolute_error": float(np.linalg.norm(tangent - exact_response)),
        "tangent_relative_error": tangent_error, "adjoint_relative_error": adjoint_error,
        "exact_adjoint_projection": float(norm), "computed_adjoint_projection": float(adjoint),
        "pass": (
            0 <= forward_error < 1e-6 and 0 <= float(result.relative_residual) < 1e-10
            and 0 <= tangent_error < 3e-5 and 0 <= adjoint_error < 3e-5
        ),
    }
    if fp64_reference_tangent is not None:
        report["fp64_reference_error_relative_to_decimal"] = float(
            np.linalg.norm(fp64_reference_tangent - exact_response) / norm
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = benchmark()
    results = {
        key: str(value) if isinstance(value, float) and not np.isfinite(value) else value
        for key, value in report.items()
    }
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    if args.strict and not report["pass"]:
        raise SystemExit("The nearly conservative scattering derivative failed its declared audit gate")


if __name__ == "__main__":
    main()
