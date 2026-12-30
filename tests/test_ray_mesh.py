"""Run outside pytest's existing JAX backend and x64 configuration."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("double", [False, True])
def test_cpu_mesh(double):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_ray_mesh.py', run_name='__main__')"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64=str(int(double))),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from examples.ray_mesh import scene

    assert jax.default_backend() == "cpu" and jax.device_count() == 4
    double = os.environ["JAX_ENABLE_X64"] == "1"
    assert jax.config.x64_enabled == double
    mesh = Mesh(np.array(jax.devices()), ("ray",))
    observe = scene((7, 5), grouped=True)
    p = jnp.array([.01, .8])
    dp = jnp.array([.17, -.4])

    def images(x, devices):
        outputs = observe({"field": x[1], "log_density": x[0]}, devices)
        return tuple(outputs[k] * (1e16 if k.startswith("dust") else 1e20) for k in (
            "dust_iquv", "dust_beam_iquv", "zeeman_iquv", "zeeman_contrast_iquv",
            "zeeman_beam_iquv", "zeeman_receiver_iquv",
        ))

    def check(x):
        # Unequal pixel weights expose wrong order and per-shard reductions.
        def loss(y):
            weights = jnp.linspace(.3, 2., y.size).reshape(y.shape)
            return jnp.mean(weights * y**2)
        values, tangent = jax.jvp(x, (p,), (dp,))
        grad = jax.grad(lambda z: loss(x(z)[-1]))(p)
        slope = jax.jvp(loss, (values[-1],), (tangent[-1],))[1]
        np.testing.assert_allclose(grad @ dp, slope, rtol=2e-5 if not double else 2e-12)
        return (*values, *tangent, grad)

    single = jax.jit(lambda x: images(x, None))
    expected = check(single)
    h = 1e-5 if double else .01
    fd = (single(p + h * dp)[-1] - single(p - h * dp)[-1]) / (2 * h)
    scale = np.max(np.abs(fd), axis=(0, 1, 2))
    assert np.all(scale > 0)
    assert np.all(np.max(np.abs(expected[-2] - fd), axis=(0, 1, 2)) < scale * (1e-6 if double else .01))
    p = jax.device_put(p, NamedSharding(mesh, P()))
    dp = jax.device_put(dp, p.sharding)
    actual = check(jax.jit(lambda x: images(x, mesh), out_shardings=p.sharding))
    for ref, got in zip(expected, actual, strict=True):
        assert len(got.addressable_shards) == 4
        peak = np.max(np.abs(ref), axis=tuple(range(ref.ndim-1)))
        error = np.max(np.abs(ref - got), axis=tuple(range(ref.ndim-1)))
        assert np.all(error <= peak * (2e-10 if double else 2e-4)), (error, peak)

    # Fewer pixels than devices. Return different layouts for the two products.
    tiny = scene((2, 1))
    def native(x, devices):
        result = tiny({"log_density": x[0], "field": x[1]}, devices)
        return result["zeeman_iquv"], result["dust_beam_iquv"]

    layouts = NamedSharding(mesh, P(None, None, None, "ray")), NamedSharding(mesh, P("ray"))
    out = jax.jit(lambda x: native(x, mesh), out_shardings=layouts)(p)
    ref = jax.jit(lambda x: native(x, None))(jnp.array([.01, .8]))
    for value, expected, shape in zip(out, ref, [(7, 2, 1, 1), (1, 2, 1, 4)], strict=True):
        assert len(value.addressable_shards) == 4
        assert all(shard.data.shape == shape for shard in value.addressable_shards)
        np.testing.assert_allclose(value, expected, rtol=2e-9 if double else 2e-3, atol=1e-34 if double else 1e-28)
    with pytest.raises(ValueError, match="ray_mesh"):
        native(p, Mesh(np.array(jax.devices()).reshape(2, 2), ("x", "y")))
