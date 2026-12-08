"""Residual audits for implicit polarized scattering."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import cell_center_ray_paths, render_rayleigh_cartesian, solve_rayleigh_cartesian, solve_rayleigh_slab
from jaxpolrt.rayleigh_slab import _solve_scattering_linear


def test_scattering_linear_primal_tangent_and_adjoint_equations():
    rng = np.random.default_rng(97)
    matrix = np.diag(np.linspace(1.0, 3.0, 6)) + 0.06 * rng.normal(size=(6, 6))
    matrix_direction = rng.normal(size=(6, 6))
    rhs, rhs_direction, cotangent = rng.normal(size=(3, 3, 2))
    inverse = np.broadcast_to(np.eye(2), (3, 2, 2))

    @jax.jit
    def solve(a, b):
        return _solve_scattering_linear(lambda x: (a @ x.ravel()).reshape(3, 2), b, inverse, 1e-11, 4)

    value, residual = solve(matrix, rhs)
    _, tangent = jax.jvp(lambda a, b: solve(a, b)[0], (matrix, rhs), (matrix_direction, rhs_direction))
    adjoint = jax.vjp(lambda b: solve(matrix, b)[0], rhs)[1](cotangent)[0]
    np.testing.assert_allclose(matrix @ value.ravel(), rhs.ravel(), rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(
        matrix @ tangent.ravel(), rhs_direction.ravel() - matrix_direction @ value.ravel(),
        rtol=2e-13, atol=2e-13,
    )
    np.testing.assert_allclose(matrix.T @ adjoint.ravel(), cotangent.ravel(), rtol=2e-13, atol=2e-13)
    assert residual < 1e-11


@pytest.mark.parametrize("linear_solver", ("gmres", "bicgstab"))
def test_scattering_rejects_failed_tangent_and_adjoint_even_for_a_valid_primal(linear_solver):
    eigenvalues = jnp.geomspace(1.0, 1e4, 48).reshape(24, 2)
    inverse = jnp.broadcast_to(jnp.eye(2), (24, 2, 2))
    easy = jnp.zeros_like(eigenvalues).at[0, 0].set(1)
    hard = jnp.ones_like(eigenvalues)

    @jax.jit
    def solve(rhs):
        return _solve_scattering_linear(
            lambda x: eigenvalues * x, rhs, inverse, 1e-10, 1, linear_solver=linear_solver,
        )

    primal, primal_residual = solve(easy)
    np.testing.assert_allclose(primal, easy)
    assert primal_residual < 1e-10
    _, tangent = jax.jvp(lambda x: solve(x)[0], (easy,), (hard,))
    adjoint = jax.vjp(lambda x: solve(x)[0], easy)[1](hard)[0]
    assert np.isnan(tangent).all()
    assert np.isnan(adjoint).all()
    primal, primal_residual = solve(hard)
    assert primal_residual > 1e-10
    assert np.isnan(primal).all()
    _, tangent_to_invalid_state = jax.jvp(lambda x: solve(x)[0], (hard,), (easy,))
    assert np.isnan(tangent_to_invalid_state).all()


def test_scattering_invalid_moments_cannot_make_a_camera_image():
    mu, weights = np.polynomial.legendre.leggauss(4)
    slab = solve_rayleigh_slab(mu, weights, jnp.ones(4), 0.1, 0.7, 1.0, maxiter=0)
    assert not slab.converged
    assert slab.relative_residual == 1
    assert np.isnan(slab.emergent).all()

    shape = (2, 2, 2)
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    angles = np.full(6, 4 * np.pi / 6)
    paths = cell_center_ray_paths(shape, 1.0, directions)
    camera_paths = cell_center_ray_paths(shape, 1.0, directions[2])
    absorption = jnp.full(shape, 0.1)

    def observe(thermal):
        result = solve_rayleigh_cartesian(absorption, 0.7, thermal, directions, angles, paths, maxiter=0)
        image = render_rayleigh_cartesian(absorption, 0.7, thermal, result.moments, directions[2], camera_paths)
        return image, result

    thermal = jnp.ones(shape)
    image, result = jax.jit(observe)(thermal)
    assert not result.converged
    assert result.relative_residual == 1
    assert not np.isfinite(image[..., 0]).any()
    assert np.isnan(jax.grad(lambda t: observe(t)[0][..., 0].sum())(thermal)).all()


def test_thick_high_albedo_slab_preserves_thermal_equilibrium_and_derivatives():
    mu, weights = np.polynomial.legendre.leggauss(8)
    n = 48
    alpha = np.full(n, 1e-3)
    sigma = 1 - alpha
    depth = 180.0
    order = np.arange(n)

    @jax.jit
    def scatter(planck, perturbation):
        boundary = jnp.stack((planck, jnp.zeros_like(planck)))
        return solve_rayleigh_slab(
            mu, weights, np.full(n, depth / n),
            alpha, sigma + perturbation * (order == n // 2), planck,
            incident_low=boundary, incident_high=boundary,
        )

    result = scatter(2.0, 0.0)
    assert result.converged
    np.testing.assert_allclose(result.emergent[:, 0], 2.0, rtol=1e-8)
    np.testing.assert_allclose(result.emergent[:, 1], 0, atol=1e-8)
    _, tangent = jax.jvp(lambda t: scatter(t, 0.0).emergent, (2.0,), (1.0,))
    np.testing.assert_allclose(tangent[:, 0], 1.0, rtol=1e-8)
    np.testing.assert_allclose(tangent[:, 1], 0, atol=1e-8)
    additive_voxel = jax.grad(lambda s: scatter(2.0, s).emergent[:, 0].mean())(0.0)
    np.testing.assert_allclose(additive_voxel, 0, atol=1e-8)
