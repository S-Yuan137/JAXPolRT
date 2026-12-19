"""Residual audits for implicit polarized scattering."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import (
    cell_center_ray_paths, mueller_cartesian_emissivity, render_rayleigh_cartesian,
    solve_mueller_camera, solve_mueller_cartesian, solve_rayleigh_cartesian,
    solve_rayleigh_slab, validate_mueller_table,
)
from jaxpolrt.rayleigh_slab import _solve_scattering_linear


@pytest.mark.smoke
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


def test_restarted_scattering_with_nonsymmetric_blocks_and_small_rhs():
    """Exercise multiple cycles and check each equation in physical variables."""
    rng = np.random.default_rng(209)
    matrix = np.diag(np.linspace(0.9, 2.1, 12)) + 0.08 * rng.normal(size=(12, 12))
    inverse = np.broadcast_to(np.array([[0.91, -0.2], [0.12, 0.72]]), (6, 2, 2))
    b, db, weight = rng.normal(size=(3, 6, 2))
    scale = 1e-180  # Squaring the unscaled RHS underflows in FP64.
    tol = 1e-11

    def solve(rhs, cycles=32):
        return _solve_scattering_linear(
            lambda x: (matrix @ x.ravel()).reshape(rhs.shape), rhs, inverse, tol, cycles, krylov_restart=3,
        )

    value, error = solve(scale * b, cycles=1)
    assert error > tol and np.isnan(value).all()

    forward = jax.jit(solve)
    (x, error), (dx, _) = jax.jvp(forward, (scale * b,), (scale * db,))
    adjoint = jax.vjp(lambda rhs: forward(rhs)[0], scale * b)[1](scale * weight)[0]

    def relative_residual(a, solution, rhs):
        return np.linalg.norm(a @ (np.asarray(solution).ravel() / scale) - rhs.ravel()) / np.linalg.norm(rhs)

    actual = relative_residual(matrix, x, b)
    assert actual <= tol
    np.testing.assert_allclose(actual, error, rtol=0, atol=1e-15)
    assert relative_residual(matrix, dx, db) <= tol
    assert relative_residual(matrix.T, adjoint, weight) <= tol


@pytest.mark.parametrize("linear_solver", ("gmres", "bicgstab", "source_iteration"))
@pytest.mark.smoke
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


@pytest.mark.parametrize("linear_solver", ("gmres", "bicgstab", "source_iteration"))
def test_scattering_rejects_overflow_after_rescaling(linear_solver):
    # The unit-scale equation is exact but 2 * 1e308 is outside FP64.
    def solve(b):
        return _solve_scattering_linear(
            lambda x: 0.5 * x, b, jnp.ones_like(b), 1e-10, 2, linear_solver=linear_solver,
        )

    large = jnp.full((2, 1), 1e308)
    small = jnp.ones_like(large)
    (value, residual), (tangent, _) = jax.jvp(solve, (large,), (small,))
    assert np.isinf(residual) and np.isnan(value).all()
    assert np.isnan(tangent).all()
    assert np.isnan(jax.vjp(lambda b: solve(b)[0], large)[1](small)[0]).all()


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


def test_mueller_active_cells_preserve_vacuum_response_and_passive_adjoint():
    shape = (2, 2, 2)
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.full(6, 4 * np.pi / 6)
    paths = cell_center_ray_paths(shape, [0.7, 1.1, 1.3], directions)
    table = np.stack([np.diag([1., 1., -1., -1.]), np.eye(4), np.eye(4)])
    table[1, 0, 1] = table[1, 1, 0] = 0.4
    table[1, 2:, 2:] = [[0.5, 0.3], [-0.3, 0.5]]
    cosine, table = validate_mueller_table([-1., 0., 1.], table)
    boundary = np.linspace(0.2, 1.2, 6)[:, None] * np.array([1., 0.1, 0.2, -0.1])
    vacuum = (1, 1, 1)
    absorption = jnp.full(shape, 0.2).at[vacuum].set(0.)
    sigma = jnp.zeros(shape).at[:, 1, 0].set(jnp.array([0.7, 1.4]))
    perturbation = jnp.zeros_like(sigma).at[vacuum].set(1.)
    # Observe only an absorbing, emitting cell off the perturbed ray.
    # The vacuum voxel can affect it only via redistribution in (1, 1, 0).
    cotangent = jnp.zeros((6, *shape, 4)).at[4, 1, 0, 0].set(jnp.array([1., 0.3, -0.5, 0.4]))
    tol = 1e-13

    def field(scattering, **options):
        result = solve_mueller_cartesian(
            absorption, scattering, 1.6, directions, weights, paths, cosine, table,
            incident_stokes=boundary, tol=tol, **options,
        )
        return result.intensity, result.relative_residual

    def audit(solve, scattering):
        value, tangent, residual = jax.jvp(solve, (scattering,), (perturbation,), has_aux=True)
        _, pullback, _ = jax.vjp(solve, scattering, has_aux=True)
        return value, tangent, pullback(cotangent)[0], residual

    full = jax.jit(field)
    reduced = jax.jit(lambda s: field(s, mueller_active_cells=2, mueller_preconditioner="isotropic"))
    for scene in (sigma, sigma.at[0, 1, 0].set(0.)):  # Exact capacity, then one unused slot.
        reference = audit(full, scene)
        value, tangent, adjoint, residual = audit(reduced, scene)
        assert residual <= tol and reference[-1] <= tol
        for actual, expected in zip((value, tangent, adjoint), reference[:3]):
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12, equal_nan=False)
        assert abs(adjoint[vacuum]) > 1e-5
        np.testing.assert_allclose(jnp.vdot(cotangent, tangent), adjoint[vacuum], atol=2e-13, rtol=0)
        # Positive steps activate a new cell. Use the unrestricted forward
        # model for a one-sided third-order check at the vacuum boundary.
        h = 1e-4
        y1, y2, y3 = (full(scene + i * h * perturbation)[0] for i in (1, 2, 3))
        derivative = (-11 * reference[0] + 18 * y1 - 9 * y2 + 2 * y3) / (6 * h)
        np.testing.assert_allclose(tangent, derivative, atol=1e-8, rtol=0)

    # Even a tiny third scattering coefficient exceeds the requested budget.
    value, tangent, adjoint, residual = audit(reduced, sigma + 1e-30 * perturbation)
    assert residual > tol
    assert all(np.isnan(x).all() for x in (value, tangent, adjoint))


def test_sparse_camera_preserves_vacuum_gradients_and_rejects_missing_scatterers():
    # Ten ordinates exercise a partially filled final block in the implicit
    # derivative. The target receives light scattered outside its camera ray.
    tetra = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.)
    directions = np.concatenate((np.eye(3), -np.eye(3), tetra))
    incoming = np.linspace(.1, 1.3, 10)[:, None] * np.array([1., .1, -.2, .04])
    weights = np.full(10, 4 * np.pi / 10)
    table = np.stack([np.diag([1., 1., -1., -1.]), np.eye(4), np.eye(4)])
    table[1, 0, 1] = table[1, 1, 0] = 0.4
    table[1, 2:, 2:] = [[0.5, 0.3], [-0.3, 0.5]]
    cosine, table = validate_mueller_table([-1., 0., 1.], table)
    vacuum = (1, 1, 1)
    alpha = jnp.full((2, 2, 2), .2).at[vacuum].set(0.)
    sigma = jnp.zeros_like(alpha).at[:, 1, 0].set(jnp.array([0.7, 1.4]))
    rays = cell_center_ray_paths(alpha.shape, 1., directions)

    def signal(scattering, compact, cycles=32):
        args = (alpha, scattering, 1.6, directions, weights, rays, cosine, table)
        opts = dict(incident_stokes=incoming, tol=1e-12, maxiter=cycles)
        if compact:
            result = solve_mueller_camera(*args, **opts, direction=directions[1], mueller_active_cells=2)
            emissivity = result.emissivity
        else:
            result = solve_mueller_cartesian(*args, **opts)
            emissivity = mueller_cartesian_emissivity(
                alpha, scattering, 1.6, result.intensity, directions, weights, directions[1], cosine, table,
            )
        return emissivity[1, 1, 0] @ jnp.array([1., .3, -.5, .4]), result.converged

    evaluate = jax.jit(jax.value_and_grad(signal, has_aux=True), static_argnums=(1, 2))
    for cloud in (sigma, sigma.at[0, 1, 0].set(0.), jnp.zeros_like(sigma)):
        (value, ok), grad = evaluate(cloud, True, 32)
        (reference, full_ok), expected = evaluate(cloud, False, 32)
        assert ok and full_ok
        np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(grad, expected, rtol=1e-10, atol=1e-12, equal_nan=False)
        if cloud[1, 1, 0] > 0:
            assert abs(grad[vacuum]) > 1e-5
    for cloud, budget in ((sigma, 0), (sigma.at[vacuum].set(1e-30), 32)):
        (value, ok), grad = evaluate(cloud, True, budget)
        assert not ok and np.isnan(value) and np.isnan(grad).all()


def test_mueller_angular_rank_keeps_polarization_and_its_phase_derivative():
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    q = np.tile([1., 2., 3.], 2) / 12
    sigma = np.array([0.7, 0.9]).reshape(2, 1, 1)
    paths = cell_center_ray_paths(sigma.shape, 1., directions)
    boundary = np.tile([1., 0.1, 0., 0.], (6, 1))
    boundary[0, 2] = 0.6  # Only the +x beam carries U.
    base = np.zeros((3, 4, 4))
    base[:, 0, 0] = 1.
    conversion = np.zeros_like(base)
    conversion[1, 2, 3], conversion[1, 3, 2] = 1., -1.
    cosine, _ = validate_mueller_table([-1., 0., 1.], base + 0.4 * conversion)
    target = (2, 0, 0, 0, 3)  # +z, first voxel, Stokes V
    tol = 1e-12

    def audit(strength, rank, cycles=32):
        def field(s):
            result = solve_mueller_cartesian(
                1 - sigma, sigma, 1., directions, 4 * np.pi * q, paths, cosine, base + s * conversion,
                incident_stokes=boundary, tol=tol, maxiter=cycles, mueller_angular_rank=rank,
            )
            return result.intensity, result.relative_residual

        value, push, residual = jax.linearize(field, strength, has_aux=True)
        seed = jnp.zeros_like(value).at[target].set(1.)
        adjoint, = jax.linear_transpose(push, strength)(seed)
        return value, push(jnp.ones_like(strength)), adjoint, residual

    solve = jax.jit(audit, static_argnames=("rank", "cycles"))
    # The unperturbed phase has rank one. At zero conversion only the
    # transmitted incident U enters dV/ds, entirely outside that subspace.
    field, tangent, adjoint, residual = solve(0., 1)
    transmission = np.exp(-0.5)
    expected = -sigma[0, 0, 0] * (1 - transmission) * q[0] * transmission * boundary[0, 2]
    assert residual <= tol and abs(field[target]) < tol
    np.testing.assert_allclose([tangent[target], adjoint], expected, rtol=0, atol=tol)

    full, reduced = solve(0.4, None), solve(0.4, 1)
    assert full[-1] <= tol and reduced[-1] <= tol and abs(full[0][target]) > 1e-3
    for actual, reference in zip(reduced[:3], full[:3]):
        np.testing.assert_allclose(actual, reference, atol=3e-12, rtol=3e-12, equal_nan=False)
    # One rank-one solve cannot recover the missing polarization modes.
    failed = solve(0.4, 1, cycles=1)
    assert failed[-1] > tol and all(np.isnan(x).all() for x in failed[:3])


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
