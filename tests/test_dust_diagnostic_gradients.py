"""Temperature-response and masked-polarimetry regressions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import cell_center_ray_paths, linear_polarization, solve_dust_equilibrium, weak_zeeman_fit


@pytest.mark.smoke
def test_nonuniform_heated_sheet_implicit_response_across_wien_tail():
    # A one-cell-thick sheet with normal ordinates has no lateral exchange.
    # Each centre loses 4π Δν κ exp(-τ/2) Bν(T) to its two dark boundaries.
    temperature = np.geomspace(5.0, 500.0, 32)
    shape = (temperature.size, 1, 1)
    paths = cell_center_ray_paths(shape, 1.0, np.array([[0, 1, 0], [0, -1, 0]]))
    frequency, bandwidth = 4e12, 1e12
    x = 6.62607015e-34 * frequency / (1.380649e-23 * temperature)
    source = 2 * 6.62607015e-34 * frequency**3 / (299792458.0**2 * np.expm1(x))
    heating = 4 * np.pi * bandwidth * np.exp(-0.5) * source
    # Invert the Planck slope to obtain dT/d ln(heating) in every cell.
    response = temperature * -np.expm1(-x) / x

    @jax.jit
    def solve(log_heating):
        return solve_dust_equilibrium(
            [frequency], [bandwidth], [1.0], np.ones(shape), [1, 1], paths, 0.0,
            heating_w_kg=(heating * jnp.exp(log_heating)).reshape(shape), tolerance=2e-11,
        ).temperature_k.ravel()

    params = jnp.zeros(temperature.shape)
    actual, tangent = jax.jvp(solve, (params,), (jnp.ones_like(params),))
    adjoint = jax.grad(lambda p: solve(p).sum())(params)
    np.testing.assert_allclose(actual, temperature, rtol=2e-11)
    np.testing.assert_allclose(tangent, response, rtol=1e-8)
    np.testing.assert_allclose(adjoint, response, rtol=1e-8)


@pytest.mark.smoke
def test_masked_polarization_and_exact_fit_pullbacks():
    stokes = jnp.array([[5., 3., 4., 0.], [1., 0., 0., 0.], [0., 0., 0., 0.], [2., jnp.nan, 1., 0.]])
    fraction, angle = linear_polarization(stokes)
    np.testing.assert_allclose(fraction, [1, 0, np.nan, np.nan])
    assert np.all(np.isnan(angle[1:]))

    def objective(data):
        fraction, angle = linear_polarization(data)
        return jnp.nansum(fraction) + jnp.nansum(angle)

    gradient = jax.grad(objective)(stokes)
    np.testing.assert_allclose(gradient[0], [-0.2, 0.04, 0.22, 0.0])
    np.testing.assert_array_equal(gradient[1:], 0.0)

    # An identifiable line with V = 0 has zero residual, with the zero
    # subgradient convention for the RMS. The field retains its response.
    line = jnp.zeros((3, 4)).at[:, 0].set(jnp.array([1., 3., 1.]))

    def fit(data):
        result = weak_zeeman_fit(jnp.arange(3.), data, 1.)
        return result.residual_rms, result.b_los_t

    rms, field = jax.jacrev(fit)(line)
    np.testing.assert_array_equal(rms, 0.0)
    np.testing.assert_allclose(field[:, 3], [0.25, 0.0, -0.25])
