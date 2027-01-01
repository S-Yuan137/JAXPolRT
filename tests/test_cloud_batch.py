"""Uneven global weighting and a hybrid batch/sky mesh against serial updates."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("double", [False, True])
def test_batch_update(double):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_cloud_batch.py', run_name='__main__')"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64=str(int(double))),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from examples.cloud_batch import place, predict, samples, update

    double = os.environ["JAX_ENABLE_X64"] == "1"
    assert jax.default_backend() == "cpu" and jax.device_count() == 4 and jax.config.x64_enabled == double
    params = {"bias": 0., "slope": 0.}
    clouds, target, weights = samples()

    def single(p, cloud, data, w):
        return jnp.sum(w * (predict(p, cloud) - data)**2)

    one = jax.jit(jax.value_and_grad(single))
    results = [one(params, {k: v[i] for k, v in clouds.items()}, target[i], weights[i]) for i in range(len(weights))]
    value, grad = jax.tree.map(lambda *xs: np.sum(xs) / weights.sum(), *results)
    expected = jax.tree.map(lambda p, g: p - .5*g, params, grad)
    for sky in (1, 2):
        mesh = Mesh(np.array(jax.devices()).reshape(-1, sky), ("data", "sky"))
        rep = NamedSharding(mesh, P())
        batch = place((clouds, target, weights), mesh)
        shards = batch[0]["density"].addressable_shards
        assert len(shards) == 4
        assert all(s.data.shape == (2 if sky == 1 else 3, 8//sky, 6, 7) for s in shards)
        count = 1 if sky == 1 else 3
        step = jax.jit(lambda p, b: update(p, b, microsteps=count), out_shardings=rep)
        result = step(jax.device_put(params, rep), batch)
        for got, ref in zip(jax.tree.leaves(result), jax.tree.leaves((expected, value, grad)), strict=True):
            assert got.is_fully_replicated
            np.testing.assert_allclose(got, ref, rtol=2e-12 if double else 2e-5)
        assert step(result[0], batch)[1] < value
