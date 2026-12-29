import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import ndtr

from jaxpolrt import weak_zeeman_fit


@pytest.mark.parametrize("double", [False, True])
def test_bin_fit(double):
    with jax.enable_x64(double):
        edges = np.array([1700.0, 640.0, 200.0, -80.0, -520.0, -1100.0, -2200.0])
        centers = jnp.asarray((edges[1:] + edges[:-1]) / 2)
        z = (edges[:, None] - [200.0, -300.0]) / 150
        i = jnp.asarray(150 * np.sqrt(2 * np.pi) * np.diff(ndtr(z), axis=0) / np.diff(edges)[:, None])
        d = jnp.asarray(np.diff(np.exp(-z * z / 2), axis=0) / np.diff(edges)[:, None])
        w = jnp.array([1.0, 4.0, 2.0, 0.0, 3.0, 1.0])

        def fit(x):
            v = 0.003 * i + d * jnp.array([3.0, -4.0])
            y = 1e-22 * jnp.stack([i * jnp.exp(x), 0 * i, 0 * i, v], -1)
            return weak_zeeman_fit(
                centers, y, 1e10, weights=w, derivative_template=d * 1e-22 * jnp.exp(2 * x)
            )

        x = jnp.array(0.0)
        result = jax.jit(fit)(x)
        assert result.valid.all()
        np.testing.assert_allclose(result.b_los_t, [3e-10, -4e-10], rtol=2e-5)
        np.testing.assert_allclose(result.leakage, 0.003, rtol=2e-5)

        def objective(x):
            y = fit(x)
            return y.b_los_t[0] * 1e10 + 100 * y.leakage[1]

        h = 0.001
        for slope in [
            jax.grad(objective)(x),
            jax.jvp(objective, (x,), (x + 1,))[1],
            (objective(x + h) - objective(x - h)) / (2 * h),
        ]:
            np.testing.assert_allclose(slope, -6.3, rtol=0.001)


def test_invalid_template():
    f = jnp.arange(5.0)
    y = jnp.ones((5, 4))
    for d in [f * 0, f * 0 + 1, f.at[2].set(jnp.nan)]:
        fit = weak_zeeman_fit(f, y, 1.0, weights=jnp.array([1, 1, 0, 1, 1]), derivative_template=d)
        assert not fit.valid and np.isnan(fit[:3]).all()
    for d in [1.0, f[:, None], 1j * f]:
        with pytest.raises(ValueError, match="derivative_template"):
            weak_zeeman_fit(f, y, 1.0, derivative_template=d)


def test_noisy_weighted_template_matches_lstsq():
    f = np.array([-900.0, -480.0, -100.0, 80.0, 440.0, 900.0])
    d = np.array([0.0, 0.1, 1.0, -0.6, -0.5, -0.02]) / 300
    y = np.zeros((6, 4))
    y[:, 0] = [0.01, 0.2, 0.9, 0.8, 0.4, 0.03]
    y[:, 3] = -0.002 * y[:, 0] - 3 * d + np.random.default_rng(17).normal(size=6) * 1e-4
    w = np.array([1.0, 3.0, 4.0, 0.0, 2.0, 1.0])
    design = np.column_stack((d, y[:, 0]))
    expected = np.linalg.lstsq(design * np.sqrt(w[:, None]), y[:, 3] * np.sqrt(w), rcond=None)[0]
    rms = np.sqrt(np.average((design @ expected - y[:, 3]) ** 2, weights=w))
    for step in [1, -1]:
        sl = slice(None, None, step)
        fit = weak_zeeman_fit(f[sl], y[sl], 1e10, weights=w[sl], derivative_template=d[sl])
        np.testing.assert_allclose(
            [fit.b_los_t * 1e10, fit.leakage, fit.residual_rms], [*expected, rms], rtol=1e-10
        )


def test_zero_residual_does_not_validate_channel_template():
    edges = np.array([-3000., -600., 600., 3000.])
    z = edges / 400
    mean = np.sqrt(2*np.pi) * np.diff(ndtr(z)) / np.diff(z)
    derivative = np.diff(np.exp(-z*z/2)) / np.diff(edges)
    y = np.zeros((3, 4))
    y[:, 0] = mean
    y[:, 3] = 8 * derivative + .003 * mean
    centers = (edges[:-1] + edges[1:]) / 2
    point = weak_zeeman_fit(centers, y, 1e10)
    channel = weak_zeeman_fit(centers, y, 1e10, derivative_template=derivative)
    for fit in (point, channel):
        assert fit.valid and fit.residual_rms < 1e-15
    np.testing.assert_allclose(point.b_los_t * 1e10, 2.798760, atol=1e-6)
    np.testing.assert_allclose(channel.b_los_t * 1e10, 8., rtol=1e-12)
