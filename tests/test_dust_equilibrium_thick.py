"""Analytic thermal equilibrium when self-absorption suppresses the flux."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import cell_center_ray_paths, planck_nu, solve_dust_equilibrium


@pytest.mark.smoke
def test_opaque_cell_equilibrates_to_its_blackbody_bath():
    frequency = np.array([230e9])
    spacing = 1e15
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    shape = (1, 1, 1)
    paths = cell_center_ray_paths(shape, spacing, directions)

    @jax.jit
    def solve(bath, optical_depth, initial):
        density = jnp.full(shape, 2 * optical_depth / spacing)
        return solve_dust_equilibrium(
            frequency, [1e9], [1.0], density, np.ones(6), paths, planck_nu(frequency, bath),
            initial_temperature_k=initial, tolerance=2e-10,
        )

    def temperature(bath, optical_depth, initial):
        return solve(bath, optical_depth, initial).temperature_k.reshape(())

    bath = jnp.asarray(30.0)
    for optical_depth in (24.0, 36.0, 600.0):
        for initial in (10.0, 50.0):
            # The discrete energy equation is proportional to exp(-tau)
            # times [B(T) - B(bath)], with no exchange between distinct cells.
            result = solve(bath, optical_depth, initial)
            assert result.converged
            assert result.iterations > 0
            np.testing.assert_allclose(result.temperature_k, bath, rtol=2e-10)
            np.testing.assert_allclose(result.mean_intensity.reshape(-1), planck_nu(frequency, bath), rtol=3e-10)
            _, tangent = jax.jvp(temperature, (bath, optical_depth, initial), (1.0, 0.0, 0.0))
            adjoint = jax.grad(temperature)(bath, optical_depth, initial)
            np.testing.assert_allclose(tangent, 1.0, rtol=3e-10)
            np.testing.assert_allclose(adjoint, 1.0, rtol=3e-10)

    underflow = solve(bath, 800.0, 10.0)
    assert not underflow.converged
    assert np.isnan(underflow.temperature_k).all()
