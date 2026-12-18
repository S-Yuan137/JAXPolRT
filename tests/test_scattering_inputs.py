"""Invalid physics must not look like a converged dark field, even under jit."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    mueller_phase_matrix,
    prepare_aligned_material,
    solve_aligned_cartesian,
    solve_rayleigh_cartesian,
    solve_rayleigh_slab,
)
from jaxpolrt.cartesian_rays import RayPaths


def _check_rejected(solution):
    assert not solution.converged
    assert np.isposinf(solution.relative_residual)
    assert np.isnan(solution[0]).all()


def test_cartesian_scattering_rejects_invalid_geometry_and_material_but_allows_padding():
    axes = np.concatenate([np.eye(3), -np.eye(3)])
    weights = np.full(6, 4 * np.pi / 6)

    @jax.jit
    def solve(index, distance, directions, solid_angles, absorption, incident):
        indices = jnp.broadcast_to(jnp.array([index, -22]), (6, 1, 2))
        lengths = jnp.broadcast_to(jnp.array([distance, 0.]), (6, 1, 2))
        return solve_rayleigh_cartesian(
            absorption, jnp.zeros((1, 1, 1)), 0., directions, solid_angles,
            RayPaths(indices, lengths), incident_intensity=incident,
        )

    valid = dict(index=0, distance=.5, directions=axes, solid_angles=weights, absorption=.2, incident=0.)
    assert solve(**valid).converged
    for change in (
        dict(index=-1), dict(index=1), dict(distance=-1.), dict(directions=axes * 2),
        dict(solid_angles=weights * 2), dict(absorption=-.1), dict(incident=-.1),
    ):
        _check_rejected(solve(**(valid | change)))


def test_slab_rejects_invalid_inputs_and_derivatives():
    @jax.jit
    def solve(mu, weight, sigma, source):
        return solve_rayleigh_slab(jnp.array([-mu, mu]), jnp.array([weight, weight]), 1., .1, sigma, source)

    assert solve(.5, 1., .1, 1.).converged
    for args in ((0., 1., .1), (1.1, 1., .1), (.5, .7, .1), (.5, 1., -.01)):
        _check_rejected(solve(*args, 1.))
    slope = jax.grad(lambda source: solve(.5, 1., -.01, source).emergent.sum())(1.)
    assert np.isnan(slope)


def test_aligned_invalid_input_has_no_valid_solve_residual():
    directions = np.concatenate([np.eye(3), -np.eye(3)])
    weights = np.full(6, 4 * np.pi / 6)
    material = prepare_aligned_material(
        jnp.ones((1, 1, 1)), jnp.eye(3), jnp.zeros((3, 3)), jnp.eye(3)[None],
    )
    result = jax.jit(lambda t: solve_aligned_cartesian(material, t, directions, weights, 1.))(-1.)
    _check_rejected(result)


def test_mueller_table_never_extrapolates_or_accepts_duplicate_nodes():
    phase = jax.jit(lambda nodes: mueller_phase_matrix(
        jnp.array([0., 0., 1.]), jnp.array([0., 0., 1.]), nodes, jnp.broadcast_to(jnp.eye(4), (3, 4, 4)),
    ))
    np.testing.assert_allclose(phase(jnp.array([-1., 0., 1.])), np.eye(4))
    for nodes in ([-1., 0., .5], [-1., -1., 1.]):
        assert np.isnan(phase(jnp.array(nodes))).all()
