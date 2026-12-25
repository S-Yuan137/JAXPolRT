"""Independent device and interval checks for the constant-source groups."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import render_gaussian_spectrum


def test_velocity_groups_primal_jvp_vjp_against_ordered_cells(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_velocity_groups import render_velocity_groups

    channels = jnp.linspace(-4., 4., 17)
    center = jnp.array([[.1, .9], [-.1, .4], [0., 0.]])
    width = jnp.array([[.22, .7], [.6, .5], [1., 1.]])
    bath = .2 + .01 * channels
    area = jnp.array([[.5, .6], [1., 30.], [0., 0.]])
    source = jnp.array([2., .5, 5.])

    def exact(s, a, b):
        return render_gaussian_spectrum(channels, center.ravel(), width.ravel(),
                                        (s * a).ravel(), (s * a * b[:, None]).ravel(),
                                        jnp.ones(center.size), intensity_in=bath) - bath

    def grouped(s, a, b):
        return render_velocity_groups(channels, center, width, a, b, bath, s, channel_batch_size=5)

    directions = (.2, jnp.ones_like(area) * .1, jnp.cos(source))
    probe = jnp.sin(channels)
    for s in (0., 1.):
        args = (s, area, source)
        for actual, expected in zip(jax.jvp(jax.jit(grouped), args, directions),
                                    jax.jvp(jax.jit(exact), args, directions), strict=True):
            np.testing.assert_allclose(actual, expected, atol=3e-14, rtol=2e-12)
        for actual, expected in zip(jax.vjp(jax.jit(grouped), *args)[1](probe),
                                    jax.vjp(jax.jit(exact), *args)[1](probe), strict=True):
            np.testing.assert_allclose(actual, expected, atol=3e-14, rtol=2e-12)
    assert np.isnan(jax.jit(grouped)(1., area.at[0, 0].set(-1.), source)).all()


def test_abundance_interval_bounds_for_distinct_layer_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_velocity_groups import attenuation_bounds, spectrum_bounds

    thin = np.array([0., .1, .5, 1., 9., 100., 300.])
    thick = thin + [0., .7, .9, 1., 4., 10., 1e-9]
    interval = (.3, 2.8)
    bound = np.stack(attenuation_bounds(thin, thick, interval))
    t = np.linspace(*interval, 201)[:, None]
    difference = np.stack([
        np.exp(-t * thin) - np.exp(-t * thick),
        thin * np.exp(-t * thin) - thick * np.exp(-t * thick),
    ])
    np.testing.assert_array_less(np.max(np.abs(difference), axis=1), bound + 1e-15)

    # Exactly the same total depth with different foreground depth. Both the
    # value and tangent bounds must detect the changed attenuation of hot gas.
    depth = np.array([[2., 1., .1], [.1, 1., 2.]])
    reverse = depth[::-1]
    source = np.array([10., 2.])
    bath = np.ones(3)
    bound = np.stack(spectrum_bounds(depth, reverse, source, bath, interval))

    # Changing the opacity-to-source association with the same total depth
    # changes the near layer's transmission. Use direct formal solutions.
    q, r = (np.exp(-t * d[1]) for d in (depth, reverse))
    value = (source[0] - source[1]) * (q - r)
    slope = (source[0] - source[1]) * (-depth[1] * q + reverse[1] * r)
    expected = np.stack([np.max(np.abs(x), axis=0) for x in (value, slope)])
    np.testing.assert_array_less(expected, bound + 1e-14)
