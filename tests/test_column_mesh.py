"""Axial XYZ sharding in an isolated backend."""
import os
from pathlib import Path
import subprocess
import sys


def test_column_mesh(tmp_path):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_column_mesh.py', run_name='__main__')",
         str(tmp_path)], cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64="1"),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import pytest

    from examples.column_mesh import model, synthetic
    from examples.oh_nonlocal_scene import make_scene
    from jaxpolrt import config_from_mapping, render_forward

    assert jax.default_backend() == "cpu" and jax.device_count() == 4 and jax.config.x64_enabled
    directory = Path(sys.argv[-1])
    make_scene(directory)
    rt = Mesh(np.array(jax.devices()), ("rt",))
    # The last device gets only padding. Keep the polarized incident beam
    # replicated even when its shape resembles spatial data.
    cloud = synthetic(3, "+x", rt)
    assert cloud["density"].addressable_shards[0].data.shape == (3, 3, 1)
    rho = cloud["density"]*1e18
    cloud["oh_populations_m3"] = jnp.stack([200*rho, 145*rho], -1)
    physical = jax.tree.map(lambda x: np.asarray(x)[:, :, :3], cloud)
    for data in (cloud, physical):
        data["oh_boundary_iquv"] = np.array([1., .1, -.05, .03])*1e-21
    # Three sky rows and two rows per tile exercise both padding axes.
    distributed = model(directory, "+x", 3, rt, prescribed=True, tile_rows=2)
    serial = jax.jit(model(directory, "+x", 3, prescribed=True))
    p, dp = jnp.array([.03, -.07]), jnp.array([.8, -.3])

    def check(x, data):
        return jax.jvp(lambda v: distributed(v, data), (x,), (dp,))

    images, slopes = jax.jit(check)(p, cloud)
    h = 1e-4
    for image, slope, reference, plus, minus in zip(
        images, slopes, serial(p, physical), serial(p+h*dp, physical), serial(p-h*dp, physical), strict=True,
    ):
        scale = np.max(np.abs(reference), axis=(0, 1, 2))
        np.testing.assert_allclose(image, reference, rtol=1e-8, atol=1e-15)
        np.testing.assert_allclose(slope/(scale+1e-30), (plus-minus)/(2*h)/(scale+1e-30), atol=1e-6)

    # A non-uniform receiver cotangent crosses the tile boundary through
    # the beam. The repeated final row must receive no extra gradient.
    weights = jnp.linspace(-1., 2., images[1].size).reshape(images[1].shape)
    gradient = jax.jit(jax.grad(lambda v: jnp.vdot(distributed(v, cloud)[1], weights)))(p)
    np.testing.assert_allclose(gradient @ dp, jnp.vdot(slopes[1], weights), rtol=1e-8, atol=1e-13)

    # Reverse the other axis and sightline with two independent data shards.
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "rt"))
    cfg = config_from_mapping({
        "input": {"cell_size_m": 1.},
        "dust": {"kappa_i_m2_kg": 2., "kappa_p_m2_kg": .3, "temperature_k": 15.},
        "observation": {"los_axis": "-y", "dust_frequencies_hz": [230e9]},
    })
    density = np.linspace(.01, 4., 48).reshape(2, 4, 3, 2)
    batch = jax.device_put(density, NamedSharding(mesh, P("data", "rt")))

    def objective(x, layout):
        def scene(rho):
            fields = {"density": rho, "magnetic_field": jnp.array([1., 2., -1.])}
            return jnp.mean((render_forward(cfg, fields, column_mesh=layout)["dust_iquv"]*1e16)**2)
        return jax.vmap(scene)(x) @ jnp.array([.3, .7])

    grad = jax.jit(jax.grad(lambda x: objective(x, mesh)), out_shardings=batch.sharding)(batch)
    assert grad.addressable_shards[0].data.shape == (1, 2, 3, 2)
    np.testing.assert_allclose(grad, jax.grad(lambda x: objective(x, None))(density), rtol=1e-7, atol=1e-12)
    with pytest.raises(ValueError, match="divisible"):
        render_forward(cfg, {"density": density[0, :3]}, column_mesh=rt)
    with pytest.raises(ValueError, match="column_count"):
        render_forward(cfg, {"density": density[0]}, column_mesh=rt, column_count=5)
    with pytest.raises(ValueError, match="scalar parameter"):
        render_forward(cfg, {"density": density[0]}, column_mesh=rt,
                       parameters={"dust": {"alignment": jnp.ones((1, 3, 2))}})
    with pytest.raises(ValueError, match="full XYZ"):
        render_forward(cfg, {"density": density[0], "dust_temperature_k": density[0, :1]}, column_mesh=rt)
