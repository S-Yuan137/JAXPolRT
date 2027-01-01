"""Direct beam budgets, including vacuum and rays missing the cloud."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import prepare_stellar_deposition


@pytest.mark.parametrize("position", [[.5]*3, [1., 1., .5], [0., 1., 1.], [-.4, .7, .5]])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_spectral_budget(position, dtype):
    dx = 1e14
    rho = np.arange(8, dtype=dtype).reshape(2, 2, 2) * dtype(1e-16)
    kappa = np.array([0, 2, 8, 40], dtype)
    power = np.array([3, 0, 1, 2], dtype) * dtype(1e14)
    deposit = prepare_stellar_deposition(rho.shape, dx, np.array(position) * dx, rays=1024)
    flux, absorbed, escaped = jax.jit(deposit)(rho, kappa, power)
    assert flux.dtype == dtype
    tol = 2e-5 if dtype == np.float32 else 2e-13
    integrated = (rho.astype(float)[..., None] * kappa * np.asarray(flux)).sum((0, 1, 2)) * dx**3
    np.testing.assert_allclose(integrated, absorbed, rtol=tol)
    np.testing.assert_allclose(absorbed + escaped, power, rtol=tol)
    assert np.all(np.asarray(flux)[..., 0] > 0)
    assert np.all(np.asarray(flux)[..., 1] == 0)
    assert 0 < absorbed[2] < power[2]


def test_vacuum_derivative():
    deposit = prepare_stellar_deposition((1, 1, 1), 1., [.5]*3, rays=64)
    def powers(x):
        return jnp.stack(deposit(x.reshape(1, 1, 1), [2.], [3.])[1:])
    values, slope = jax.jvp(powers, (jnp.array(0.),), (jnp.array(1.),))
    np.testing.assert_array_equal(values, [[0.], [3.]])
    assert slope[0, 0] > 0
    np.testing.assert_allclose(slope.sum(), 0., atol=1e-14)


def test_invalid_deposition():
    with pytest.raises(ValueError, match="coverage"):
        prepare_stellar_deposition((2, 2, 2), 1., [1.]*3, rays=2)
    with pytest.raises(ValueError, match="position"):
        prepare_stellar_deposition((2, 2, 2), 1., [[1.]*3]*2, rays=64)
    deposit = jax.jit(prepare_stellar_deposition((2, 2, 2), 1., [1.]*3, rays=64))
    rho = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="band vectors"):
        deposit(rho, rho, [1.])
    for args in ((-rho, [1.], [1.]), (rho, [np.nan], [1.]), (rho, [1.], [np.inf])):
        assert all(np.isnan(x).all() for x in deposit(*args))
