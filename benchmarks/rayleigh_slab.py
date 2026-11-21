"""Validate polarized Rayleigh transfer against a continuous slab solution."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm

from jaxpolrt import solve_rayleigh_slab


def scattering_matrix(mu, weights):
    """Integrate squared dipole projections over incident azimuth."""
    transverse = np.sqrt(1.0 - mu**2)
    zeros = np.zeros_like(mu)
    outgoing = np.stack(
        (np.stack((mu, zeros, -transverse), axis=-1),
         np.stack((zeros, np.ones_like(mu), zeros), axis=-1)),
        axis=1,
    )
    azimuth = 2.0 * np.pi * np.arange(32) / 32
    cos_phi = np.cos(azimuth)
    sin_phi = np.sin(azimuth)
    incoming_theta = np.stack(
        (mu[:, None] * cos_phi, mu[:, None] * sin_phi,
         np.broadcast_to(-transverse[:, None], (mu.size, azimuth.size))),
        axis=-1,
    )
    incoming_phi = np.broadcast_to(
        np.stack((-sin_phi, cos_phi, np.zeros_like(azimuth)), axis=-1),
        incoming_theta.shape,
    )
    incoming = np.stack((incoming_theta, incoming_phi), axis=1)
    projection = np.einsum("oad,ibpd->oaibp", outgoing, incoming)
    # The differential cross section for one incident polarization is
    # 3/(8 pi) times its squared projection onto each outgoing polarization.
    azimuth_integral = 0.75 * np.mean(projection**2, axis=-1)
    return (azimuth_integral * weights[None, None, :, None]).reshape(2 * mu.size, 2 * mu.size)


def mode_intensities(stokes):
    intensity, linear = stokes.T
    return (0.5 * np.stack((intensity + linear, intensity - linear), axis=-1)).ravel()


def exact_emergent(mu, phase, thickness, absorption, scattering, blackbody, low, high):
    """Solve the continuous discrete-ordinate boundary value problem."""
    size = 2 * mu.size
    inverse_mu = 1.0 / np.repeat(mu, 2)
    step = np.eye(size + 1)
    identity = np.eye(size)
    for ds, alpha, sigma, source in zip(thickness, absorption, scattering, blackbody):
        generator = np.zeros_like(step)
        generator[:-1, :-1] = inverse_mu[:, None] * (sigma * phase - (alpha + sigma) * identity)
        generator[:-1, -1] = 0.5 * alpha * source * inverse_mu
        step = expm(ds * generator) @ step

    propagator, emission = step[:-1, :-1], step[:-1, -1]
    positive = np.flatnonzero(inverse_mu > 0)
    negative = np.flatnonzero(inverse_mu < 0)
    bottom = mode_intensities(low)
    top_incident = mode_intensities(high)
    bottom[negative] = np.linalg.solve(
        propagator[np.ix_(negative, negative)],
        top_incident[negative] - emission[negative]
        - propagator[np.ix_(negative, positive)] @ bottom[positive],
    )
    top = propagator @ bottom + emission
    outgoing = np.where(inverse_mu > 0, top, bottom).reshape(mu.size, 2)
    return np.stack((outgoing.sum(axis=-1), outgoing[:, 0] - outgoing[:, 1]), axis=-1)


def peak_errors(candidate, reference):
    return np.max(np.abs(candidate - reference), axis=0) / np.max(np.abs(reference), axis=0)


def benchmark():
    mu, weights = leggauss(8)
    thickness = np.array([0.78, 0.66])
    base = np.array([[0.33, 0.28], [0.87, 0.54], [1.35, 0.48]])
    low = np.stack((0.18 + 0.08 * mu + 0.07 * mu**2, 0.04 * (1.0 - mu**2)), axis=-1)
    high = np.stack((0.06 + 0.12 * mu**2, -0.025 * (1.0 - mu**2)), axis=-1)
    phase = scattering_matrix(mu, weights)
    mode_weights = np.repeat(weights, 2)
    isotropic_error = np.max(np.abs(phase @ np.ones(2 * mu.size) - 1))
    conservation_error = np.max(np.abs(mode_weights @ phase - mode_weights))

    def independent(log_scales):
        return exact_emergent(mu, phase, thickness, *(base * np.exp(log_scales)), low, high)

    def approximate(log_scales, cells_per_layer):
        alpha, sigma, source = jnp.repeat(base * jnp.exp(log_scales), cells_per_layer, axis=1)
        ds = jnp.repeat(thickness / cells_per_layer, cells_per_layer)
        return solve_rayleigh_slab(
            mu, weights, ds, alpha, sigma, source, incident_low=low, incident_high=high, tol=1e-11,
        )

    solve = jax.jit(approximate, static_argnames="cells_per_layer")
    point = np.zeros_like(base)
    direction = np.array([[0.23, -0.16], [-0.13, 0.24], [0.30, -0.25]])
    reference = independent(point)
    levels = np.array([8, 16, 32, 64])
    errors = []
    residuals = []
    for level in levels:
        numerical = solve(point, int(level))
        model = np.asarray(numerical.emergent)
        errors.append(peak_errors(model, reference))
        residuals.append(float(numerical.relative_residual))
    errors = np.asarray(errors)
    orders = np.log2(errors[:-1] / errors[1:])

    def finest(parameters):
        return solve(parameters, int(levels[-1])).emergent

    _, jacobian_product = jax.jvp(finest, (point,), (direction,))
    step = 1e-4
    above, below = point + step * direction, point - step * direction
    tangent_reference = (independent(above) - independent(below)) / (2 * step)
    tangent_discretized = (finest(above) - finest(below)) / (2 * step)
    tangent_error = peak_errors(jacobian_product, tangent_reference)
    tangent_discretized_error = peak_errors(jacobian_product, tangent_discretized)
    # Weight both outgoing faces by quadrature flux. This checks the adjoint
    # of an integrated observable through absorption, scattering and emission.
    flux_weights = (weights * np.abs(mu))[:, None] * np.array([1.0, 0.4])
    _, pullback = jax.vjp(finest, point)
    adjoint_direction = float(jnp.vdot(pullback(flux_weights)[0], direction))
    tangent_flux = float(jnp.vdot(jacobian_product, flux_weights))
    reference_flux = float(np.vdot(tangent_reference, flux_weights))
    adjoint_consistency = abs(adjoint_direction - tangent_flux) / abs(tangent_flux)
    adjoint_reference_error = abs(adjoint_direction - reference_flux) / abs(reference_flux)
    checks = {
        "reference_rayleigh_intensity_conserved": bool(max(isotropic_error, conservation_error) < 1e-14),
        "source_solve_residual_below_1e-10": bool(max(residuals) < 1e-10),
        "near_second_order_depth_convergence": bool(np.all(orders > 1.8)),
        "finest_errors_below_5e-4": bool(np.all(errors[-1] < 5e-4)),
        "directional_ad_agrees_with_exact_slab_derivative": bool(np.all(tangent_error < 1e-3)),
        "directional_ad_agrees_with_discretized_finite_difference": bool(np.all(tangent_discretized_error < 1e-7)),
        "flux_adjoint_matches_tangent_and_exact_reference": (
            adjoint_consistency < 1e-8 and adjoint_reference_error < 1e-3
        ),
    }
    layers = thickness.size * levels
    report = {
        "jax": jax.__version__,
        "angular_nodes": mu.size,
        "stokes_order": ["I", "Q"],
        "optical_depth": float((thickness * (base[0] + base[1])).sum()),
        "layer_albedos": (base[1] / (base[0] + base[1])).tolist(),
        "depth_cells": layers.tolist(),
        "peak_normalized_errors": errors.tolist(),
        "observed_depth_refinement_orders": orders.tolist(),
        "relative_source_residuals": residuals,
        "log_parameter_direction_absorption_scattering_blackbody": direction.tolist(),
        "peak_normalized_tangent_errors": tangent_error.tolist(),
        "peak_normalized_discretized_tangent_errors": tangent_discretized_error.tolist(),
        "flux_adjoint_tangent_relative_difference": adjoint_consistency,
        "flux_adjoint_exact_reference_relative_error": adjoint_reference_error,
        "checks": checks,
    }
    arrays = {
        "mu": mu, "model": model, "reference": reference, "layers": layers, "errors": errors,
        "tangent": np.asarray(jacobian_product), "tangent_reference": tangent_reference,
    }
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Directory for numerical arrays and metrics")
    parser.add_argument("--plot", type=Path, help="Save a figure with angular spectra and convergence")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report, arrays = benchmark()
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "rayleigh_slab.json").write_text(encoded + "\n", encoding="utf-8")
        np.savez_compressed(args.output_dir / "rayleigh_slab.npz", **arrays)
    if args.plot is not None:
        from plot_rayleigh_slab import save_rayleigh_slab_figure

        save_rayleigh_slab_figure(args.plot, *(arrays[name] for name in ("mu", "model", "reference", "layers", "errors")))
    failures = [label for label, passed in report["checks"].items() if not passed]
    if failures:
        raise SystemExit("Rayleigh slab checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
