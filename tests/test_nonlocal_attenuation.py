"""Passive upstream propagation from vacuum through opaque cells."""

from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt.nonlocal_transport import _attenuation


def _reference(depth):
    with localcontext() as context:
        context.prec = 100
        x = Decimal(float(depth))
        if not x:
            return 1., 1., -1., -.5
        beam = (-x).exp()
        return beam, (1 - beam) / x, -beam, ((1 + x) * beam - 1) / x**2


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_upstream_transmission_and_mean(dtype):
    # Include representable neighbours of the change of formula. At small
    # positive depths direct differentiation of -expm1(-x)/x loses the slope.
    switch = dtype(.25)
    depths = np.array([0., 1e-30, 1e-14, 1e-7, .01, .125,
                       np.nextafter(switch, dtype(0)), switch, np.nextafter(switch, dtype(1)),
                       1., 10., 40., 80., 500., 1000.], dtype=dtype)
    expected = np.array([_reference(t) for t in depths], dtype=dtype).T

    @jax.jit
    def evaluate(x):
        values, slopes = jax.jvp(_attenuation, (x,), (jnp.ones_like(x),))
        adjoint = jax.grad(lambda y: _attenuation(y)[1].sum())(x)
        return jnp.stack((*values, *slopes, adjoint))

    actual = np.asarray(evaluate(depths))
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual[:, 0], [1., 1., -1., -.5, -.5])
    # Relative only, including the exponentially small beam at depth 40.
    np.testing.assert_allclose(actual, expected[[0, 1, 2, 3, 3]], rtol=32 * np.finfo(dtype).eps, atol=0)
