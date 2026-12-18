"""Direct Zeeman tables must describe the same line in both field regimes."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import zeeman_pattern_coefficients, zeeman_population_pattern_coefficients


def test_zeeman_pattern_checks_apply_on_both_sides_of_weak_field_switch():
    # Degenerate, permuted and zero-padded components are legal. At each
    # sigma displacement the strengths (summed over degeneracies) are 1/2.
    shifts = jnp.array([[[-1., 1., 0.], [2., 2., 1.], [-1., -2., 0.]]]) * 1e9
    weights = jnp.array([[[.5, .5, 0.], [.125, .375, .5], [.5, .5, 0.]]])
    width = 1e3
    detuning = 500.
    bz = np.array([0., .9999, 1.0001, 100.]) * (np.sqrt(2e-5) * width / 2e9)

    @jax.jit
    def profiles(table, strengths, sigma, damping):
        field = jnp.asarray(bz[:, None]) * jnp.array([0., 0., 1.])
        args = (1e11, None, sigma, 1.)
        k_lte, _ = zeeman_pattern_coefficients(
            *args, field, table, strengths, 12., detuning_hz=detuning, damping_hz=damping,
        )
        k_pop, source = zeeman_population_pattern_coefficients(
            *args, 1., field, table, strengths, detuning_hz=detuning, damping_hz=damping,
        )
        return k_lte[..., 0, :], k_pop[..., 0, :], source

    # The two longitudinal eigenmodes independently sample shifted Gaussian
    # profiles. A malformed table must also fail where the series ignores it.
    for profile in profiles(shifts, weights, width, 0.):
        for sign in (-1, 1):
            offset = detuning - sign * bz[:, None] * np.array([1e9, 2e9])
            expected = np.exp(-.5 * (offset / width)**2).mean(axis=1) / (np.sqrt(2 * np.pi) * width)
            np.testing.assert_allclose(profile[:, 0] + sign * profile[:, 3], expected, rtol=1e-12)
    for invalid in (
        (shifts, 2 * weights, width, 0.),
        (shifts, weights.at[0, 0].set(jnp.array([.6, .4, 0.])), width, 0.),
        (shifts, weights.at[0, 1].set(jnp.array([-.1, .6, .5])), width, 0.),
        (shifts.at[0, 2, 0].set(-1.1e9), weights, width, 0.),
        (shifts, weights.at[0, 2, 1].set(jnp.nan), width, 0.),
        (shifts, weights, 0., 0.),
        (shifts, weights, width, -1.),
    ):
        for profile in profiles(*invalid):
            assert np.isnan(profile).all()
