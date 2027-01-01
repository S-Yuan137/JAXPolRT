"""Distributed non-grey balance, including implicit derivatives."""
import os
from pathlib import Path
import subprocess
import sys


def test_thermal_mesh():
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_thermal_mesh.py', run_name='__main__')"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64="1"),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from examples.thermal_mesh import scene
    from jaxpolrt import cell_center_ray_paths, planck_nu, solve_dust_equilibrium

    assert jax.device_count() == 4 and jax.default_backend() == "cpu" and jax.config.x64_enabled
    rt = Mesh(np.array(jax.devices()), ("rt",))
    paths = cell_center_ray_paths((1, 1, 1), 1., np.eye(3))

    def cell(bath, density, opacity, heat):
        return solve_dust_equilibrium(
            [230e9], [1e9], jnp.array([opacity]), jnp.full((1, 1, 1), density),
            [1., 2., 3.], paths, planck_nu(230e9, bath), heating_w_kg=heat,
            angle_mesh=rt, tolerance=2e-10,
        )

    check = jax.jit(cell)
    for density in (0., 72.):
        solution = check(30., density, 1., 0.)
        assert solution.converged
        np.testing.assert_allclose(solution.temperature_k, 30., rtol=1e-9)
        np.testing.assert_allclose(solution.mean_intensity, planck_nu(230e9, 30.), rtol=1e-9)
    assert not check(30., 1600., 1., 0.).converged
    assert not check(30., 1., 0., 0.).converged
    assert check(0., 1., 1., 0.).temperature_k.item() == 0.
    temperatures = jax.vmap(lambda heat: cell(0., 1., 1., heat).temperature_k.sum())
    slopes = jax.jit(jax.grad(lambda h: temperatures(h).sum()))(jnp.array([0., 1e-7]))
    assert np.isnan(slopes[0]) and np.isfinite(slopes[1]) and slopes[1] > 0

    observe = scene(2)
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "rt"))
    offsets = jax.device_put(jnp.array([-.1, .2]), NamedSharding(mesh, P("data")))

    def loss(p, offsets, layout):
        values = jax.vmap(lambda d: observe(p.at[0].add(d), layout)[0])(offsets)
        return values @ jnp.array([.2, .8])

    p = jnp.array([.05, -.03, .07])
    dp = jnp.array([.2, -.4, .1])

    def parallel(p, d):
        return loss(p, d, mesh)

    value, grad = jax.jit(jax.value_and_grad(parallel))(p, offsets)
    tangent = jax.jit(lambda x, d: jax.jvp(lambda y: parallel(y, d), (x,), (dp,))[1])(p, offsets)
    serial = jax.jit(lambda x: loss(x, np.array([-.1, .2]), None))
    np.testing.assert_allclose(value, serial(p), rtol=1e-8)
    h = 1e-4
    fd = np.array([(serial(p+h*e)-serial(p-h*e))/(2*h) for e in np.eye(3)])
    np.testing.assert_allclose(grad, fd, rtol=2e-5)
    np.testing.assert_allclose(tangent, grad @ dp, rtol=1e-7)
