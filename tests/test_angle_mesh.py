"""Nonlocal residual and transpose with unequal angular weights and padding."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("double", [False, True])
def test_distributed_balance(double):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_angle_mesh.py', run_name='__main__')"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64=str(int(double))),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxpolrt import solve_nonlocal_cartesian

    double = os.environ["JAX_ENABLE_X64"] == "1"
    assert jax.config.x64_enabled == double and jax.default_backend() == "cpu"
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("angle",))
    assert mesh.size == 4
    temperature = jnp.array([8., 12.]).reshape(2, 1, 1)
    warm_first = jnp.array([1., 0.]).reshape(temperature.shape)

    def solve(t, devices, cells=None, oblique=False):
        axes = np.eye(3)
        if oblique:
            axes = np.array([[1., .3, -.2], [.4, -1., .6], [-1., 1., 1.]])
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        return solve_nonlocal_cartesian(
            [0., 5.53], [1., 3.], [1], [0], [115.271e9], [7.2e-8],
            np.array([[0., 0.], [1e-7, 0.]]), np.linspace(1e3, 1e4, t.size).reshape(t.shape), 90., t,
            channel_velocity_m_s=np.linspace(-800., 800., 31), cell_size_m=2e14,
            directions=np.concatenate([axes, -axes]), angle_weights=[1., 2., 3.] * 2,
            angle_mesh=devices, cell_mesh=cells, krylov_restart=8 if cells is not None else None,
            linear_tolerance=1e-6 if cells is not None and not double else None,
            spectral_batch_size=12 if devices is not None or cells is not None else 64,
        )

    single = jax.jit(lambda t: solve(t, None))
    distributed = jax.jit(lambda t: solve(t, mesh))
    ref, got = single(temperature), distributed(temperature)
    assert ref.converged and got.converged
    for key in ("fractions", "mean_photon_occupation"):
        np.testing.assert_allclose(getattr(got, key), getattr(ref, key), rtol=1e-9 if double else 2e-5)
    # Only the other cell is heated. Independent subclouds would give zero.
    def remote(t):
        return distributed(t).fractions[1, 0, 0, 1]

    tangent = jax.jvp(remote, (temperature,), (warm_first,))[1]
    reverse = jax.grad(remote)(temperature)[0, 0, 0]
    assert tangent > 0
    np.testing.assert_allclose(reverse, tangent, rtol=1e-7 if double else .002)
    h = .001 if double else .25
    plus = single(temperature + h * warm_first)
    minus = single(temperature - h * warm_first)
    fd = (plus.fractions - minus.fractions)[1, 0, 0, 1] / (2*h)
    np.testing.assert_allclose(tangent, fd, rtol=2e-5 if double else .04)
    bad = distributed(-temperature)
    assert not bad.converged and jnp.isnan(bad.fractions).all()
    with pytest.raises(ValueError, match="angle_mesh"):
        solve(temperature, "angle")

    # An uneven state dimension must keep the physical residual, including
    # the last unknown. A single short cycle must still report failure.
    from jaxpolrt._krylov import row_gmres

    matrix = np.diag(np.arange(4., 11.)) + np.eye(7, k=1)
    rhs = jnp.arange(1., 8.)
    tol = 1e-11 if double else 2e-6

    def cycle(b, limit):
        return row_gmres(lambda x: jnp.asarray(matrix) @ x, b, lambda x: x, tol, 4, limit, mesh)

    solve_rows = jax.jit(cycle)
    assert solve_rows(rhs, 1)[1] > tol
    solution, residual = solve_rows(rhs, 10)
    assert residual <= tol
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs), atol=3*tol)

    # Distinct clouds, one shared temperature increment in the remote cell.
    hybrid = jax.sharding.Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "rt"))
    layout = jax.sharding.NamedSharding(hybrid, jax.sharding.PartitionSpec("data"))
    batch = jax.device_put(jnp.stack([temperature, temperature + 2]), layout)

    def pooled(delta, temps):
        def observe(t):
            return solve(t + delta * warm_first, hybrid).fractions[1, 0, 0, 1]

        values = jax.vmap(observe)(temps)
        return jnp.average(values, weights=jnp.array([1., 3.])), values

    (_, values), derivative = jax.jit(jax.value_and_grad(pooled, has_aux=True))(0., batch)
    second = temperature + 2
    expected = [ref.fractions[1, 0, 0, 1], single(second).fractions[1, 0, 0, 1]]
    np.testing.assert_allclose(values, expected, rtol=1e-9 if double else 2e-5)
    fd2 = (single(second+h*warm_first).fractions - single(second-h*warm_first).fractions)[1, 0, 0, 1]/(2*h)
    np.testing.assert_allclose(derivative, (fd + 3*fd2)/4, rtol=2e-5 if double else .04)

    for oblique in (False, True):
        single = jax.jit(lambda t: solve(t, None, oblique=oblique))
        # Resolve a small off-diagonal response with a tighter FP32 linear solve.
        # Heat across an X cut. Slab-local incident backgrounds erase this derivative.
        layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("angle"))
        depth = 2 if oblique else 1
        grid = jnp.linspace(8., 12., 16 * depth).reshape(4, 4, depth)
        sharded = jax.device_put(grid, layout)
        spatial = jax.jit(lambda t: solve(t, None, mesh, oblique))
        result = spatial(sharded)
        reference = single(grid)
        assert result.converged and reference.converged
        assert result.fractions.addressable_shards[0].data.shape == (1, 4, depth, 2)
        for key in ("fractions", "mean_photon_occupation"):
            np.testing.assert_allclose(getattr(result, key), getattr(reference, key), rtol=1e-9 if double else 2e-5)

        def across(t):
            return spatial(t).fractions[1, 0, 0, 1]

        heat = jnp.zeros_like(grid).at[0, 0, 0].set(1.)
        slope = jax.jvp(across, (sharded,), (jax.device_put(heat, layout),))[1]
        gradient = jax.grad(across)(sharded)
        assert slope > 0
        np.testing.assert_allclose(gradient[0, 0, 0], slope, rtol=1e-7 if double else .002)
        diff = (single(grid+h*heat).fractions - single(grid-h*heat).fractions)[1, 0, 0, 1]/(2*h)
        np.testing.assert_allclose(slope, diff, rtol=2e-5 if double else .04)
        bad = spatial(sharded.at[0].set(-1.))
        assert not bad.converged and jnp.isnan(bad.fractions).all()
    with pytest.raises(ValueError, match="divide"):
        solve(temperature, None, mesh)

    # Unequal slab widths between orientations, partial tiles, anisotropic
    # spacing and a corner crossing. Check every active segment in order.
    from jaxpolrt.streamed_cartesian import (
        map_sharded_chords, volume_ray_block_from_template, volume_ray_template,
    )

    shape = (8, 12, 3)
    ids = jnp.arange(np.prod(shape))
    spacing = jnp.array([1., 2., 3.])

    def routes(direction, labels):
        template = volume_ray_template(shape, spacing, direction)

        def trace(rays, target, field):
            cells = jnp.where(rays.length > 0, field[rays.cell_index, 0], -1)
            return jnp.stack((cells, rays.length), axis=-1)

        direct = volume_ray_block_from_template(shape, template, ids, ids.size, labels.dtype)
        return trace(direct, ids, labels), map_sharded_chords(shape, template, 17, (labels,), trace, mesh)

    compare = jax.jit(routes)
    for vector in ([1., 2., 3.], [-.63, 2., -.4], [-1., -.93, .9], [0., 0., -1.]):
        expected, actual = compare(jnp.asarray(vector), jax.device_put(ids[:, None] * 1., layout))
        np.testing.assert_array_equal(actual[..., 0], expected[..., 0])
        np.testing.assert_allclose(actual[..., 1], expected[..., 1], atol=1e-12 if double else 2e-6)
