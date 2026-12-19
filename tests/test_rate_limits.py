"""Physical limits and failure modes for the rate solvers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import downward_collision_rates, solve_escape_probability, solve_nonlocal_slab


@pytest.mark.smoke
def test_collision_table_refuses_wrapped_or_dropped_levels():
    def rates(upper, lower, count=2):
        return downward_collision_rates(15., 2., [10., 20.], upper, lower, [[1., 2.]], n_levels=count)

    with pytest.raises(ValueError, match="positive integer"):
        rates([1], [0], 0)
    traced = jax.jit(rates)
    np.testing.assert_array_equal(traced([1], [0]), [[0., 0.], [3., 0.]])
    for upper, lower in (([1], [-1]), ([2], [0])):
        with pytest.raises(ValueError, match="level indices"):
            rates(upper, lower)
        assert jnp.all(jnp.isnan(traced(upper, lower)))


def test_dark_local_sink_and_underdetermined_cell():
    # No collisions or incident photons. A spontaneous channel empties
    # the upper level exactly. With no rates there is no unique solution.
    solution = solve_escape_probability(
        [0., 5.53], [1., 3.], [1], [0], [115.271e9], [7.2e-8], np.zeros((2, 2)),
        1e3, 1e14, 60., 10., background_temperature_k=0.,
    )
    assert solution.converged
    np.testing.assert_array_equal(solution.fractions, [1., 0.])
    assert solution.relative_balance_error == 0
    singular = solve_escape_probability(
        [0., 5.53], [1., 3.], [1], [0], [115.271e9], [0.], np.zeros((2, 2)),
        1e3, 1e14, 60., 10., background_temperature_k=0.,
    )
    assert not singular.converged
    assert jnp.isnan(singular.fractions).all()


def test_invalid_slab_rejects_physical_outputs_under_jit():
    @jax.jit
    def solve(material):
        density, length, width, kinetic, rate, bath = material
        down = jnp.zeros((2, 2)).at[1, 0].set(rate)
        return solve_nonlocal_slab(
            [0., 5.53], [1., 3.], [1], [0], [115.271e9], [7.2e-8], down,
            density, length, width, kinetic, background_temperature_k=bath,
            channel_velocity_m_s=jnp.linspace(-450., 450., 31), mu=[.5], angle_weights=[1.],
        )

    nominal = jnp.array([1e3, 1e14, 60., 10., 1e-7, 2.725])
    valid = solve(nominal)
    assert valid.converged
    np.testing.assert_allclose(valid.fractions.sum(), 1., atol=1e-14, rtol=0)
    for i, invalid in enumerate((-1., 0., 0., 0., -1e-10, -1.)):
        failed = solve(nominal.at[i].set(invalid))
        assert not failed.converged
        assert jnp.isinf(failed.relative_balance_error).all()
        assert jnp.isnan(failed.fractions).all() and jnp.isnan(failed.emergent_intensity).all()


@pytest.mark.smoke
def test_slab_optical_depth_slope_at_zero_population_difference():
    # Synthetic infinite-temperature limit. With equal weights, collision
    # rates C=1 in both directions and A/C below roundoff, f0=f1=1/2.
    # Detailed balance gives d(f0-f1)/dA=1/(2C) to working precision.
    # Choose the column so the optical depth per unit f0-f1 is one.
    frequency, width, length, a = 1e11, 60., 2e14, 1e-18
    density = 8 * np.pi * np.sqrt(2 * np.pi) * width / (length * a * (299792458. / frequency)**3)

    @jax.jit
    def depth(rate):
        result = solve_nonlocal_slab(
            [0., 4.79924], [1., 1.], [1], [0], [frequency], rate[None], [[0., 0.], [1., 0.]],
            density, length, width, 1e20, background_temperature_k=0.,
            channel_velocity_m_s=jnp.linspace(-480., 480., 33), mu=[1.], angle_weights=[1.],
        )
        return result.optical_depth[0, 16]

    rate = jnp.asarray(a)
    tau, slope = jax.jvp(depth, (rate,), (jnp.ones_like(rate),))
    assert tau == 0
    np.testing.assert_allclose([slope, jax.grad(depth)(rate)], .5, rtol=1e-12)
