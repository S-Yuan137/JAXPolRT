"""M23 camera tests on unequal axes with incomplete ray and frequency tiles."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import render_gaussian_spectrum


def test_integrated_camera_tiling_and_derivatives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_tiled_camera import tiled_integral

    v = jnp.linspace(-3., 3., 33)
    center = jnp.linspace(-.3, .5, 60).reshape(3, 5, 4)
    width = .85 + center**2
    lengths = jnp.array([.2, .3, .05, .45])
    opacity = jnp.array([.7, 40.])[:, None, None, None] * width
    emission = opacity * (1 + center)
    bath = (.1 + .01 * v[:, None] * jnp.array([1., -1.]))[:, :, None, None]
    inputs = (center, width, opacity, emission, lengths, bath)
    tangent = tuple(jnp.cos(x) for x in inputs)
    probe = jnp.linspace(-1.2, .7, 30).reshape(2, 3, 5)

    def reference(*args):
        spectrum = render_gaussian_spectrum(-v, *args[:-1], intensity_in=args[-1])
        return jnp.trapezoid(spectrum - args[-1], v, axis=0)

    def tiled(*args):
        return tiled_integral(v, *args, ray_batch_size=4)

    def derivatives(fn):
        value, response = jax.jvp(fn, inputs, tangent)
        return value, response, *jax.vjp(fn, *inputs)[1](probe)

    for result, expected in zip(derivatives(tiled), derivatives(reference), strict=True):
        np.testing.assert_allclose(result, expected, rtol=2e-12, atol=2e-14)
