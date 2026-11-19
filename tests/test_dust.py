import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt.dust import (
    integrate_optically_thin,
    planck_nu,
    thermal_dust_emissivity,
)


def test_planck_intensity_and_rayleigh_jeans_limit():
    h = 6.62607015e-34
    c = 299792458.0
    k = 1.380649e-23
    frequency = 353e9
    temperature = 18.0

    expected = (2 * h * frequency**3 / c**2) / np.expm1(
        h * frequency / (k * temperature)
    )
    np.testing.assert_allclose(
        jax.jit(planck_nu)(frequency, temperature), expected, rtol=1e-13
    )

    low_frequency = 1000.0
    rayleigh_jeans = 2 * k * temperature * low_frequency**2 / c**2
    np.testing.assert_allclose(
        planck_nu(low_frequency, temperature), rayleigh_jeans, rtol=2e-9
    )

    np.testing.assert_array_equal(
        planck_nu(jnp.array([0.0, 353e9, 1e18]), jnp.array([18.0, 0.0, 18.0])),
        jnp.zeros(3),
    )


def test_planck_temperature_gradient():
    frequency = 353e9
    temperature = 18.0
    step = 1e-3
    exact_gradient = jax.grad(planck_nu, argnums=1)(frequency, temperature)
    finite_difference = (
        planck_nu(frequency, temperature + step)
        - planck_nu(frequency, temperature - step)
    ) / (2 * step)
    assert exact_gradient > 0
    np.testing.assert_allclose(exact_gradient, finite_difference, rtol=2e-9)


def test_planck_preserves_double_precision_and_promotes_half_precision():
    frequency = jnp.array(353e9, dtype=jnp.float32)
    temperature = jnp.array(18.0, dtype=jnp.float16)
    single = planck_nu(frequency, temperature)
    double = planck_nu(frequency.astype(jnp.float64), 18)
    assert single.dtype == jnp.float32
    assert double.dtype == jnp.float64
    np.testing.assert_allclose(single, double, rtol=5e-7)

    half_frequency = jnp.array(60e3, dtype=jnp.float16)
    promoted = planck_nu(half_frequency, temperature)
    assert promoted.dtype == jnp.float32
    assert promoted > 0
    np.testing.assert_allclose(promoted, planck_nu(60e3, 18.0), rtol=5e-7)


def test_grid_intensity_matches_analytic_ray_integrals():
    frequencies = jnp.array([230e9, 353e9])
    temperature = 18.0
    density = jnp.array([[[1.0, 2.0, 3.0]], [[2.0, 1.0, 1.0]]])
    field = jnp.array(
        [
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 4.0]]],
            [[[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, -1.0]]],
        ]
    )
    path_lengths = jnp.array([1.0, 3.0, 2.0])
    emissivity = jax.jit(thermal_dust_emissivity)(
        frequencies[:, None, None, None], temperature, density, 2.0, 0.5, field, 0.4
    )
    result = jax.jit(integrate_optically_thin)(emissivity, path_lengths)
    expected = np.array([[[26.0, 1.0, 0.0, 0.0]], [[14.0, 0.0, 0.2, 0.0]]])
    normalized = result / planck_nu(frequencies, temperature)[:, None, None, None]
    np.testing.assert_allclose(
        normalized, np.broadcast_to(expected, result.shape), rtol=1e-13, atol=1e-13
    )
    assert np.all(normalized[..., 0] >= np.linalg.norm(normalized[..., 1:], axis=-1))

    depth_first = jnp.moveaxis(emissivity, -2, 0)
    alternate = integrate_optically_thin(
        depth_first, path_lengths[:, None, None, None], axis=0
    )
    np.testing.assert_allclose(alternate, result, rtol=1e-13)
    with pytest.raises(ValueError, match="Stokes axis"):
        integrate_optically_thin(emissivity, path_lengths, axis=-1)
    with pytest.raises(ValueError, match="sample axis"):
        integrate_optically_thin(emissivity[0, 0, 0, 0], 1.0)
    with pytest.raises(TypeError):
        integrate_optically_thin(emissivity, path_lengths, axis=(-2, -1))


def test_field_rotation_reversal_scaling_and_zero():
    frequency = 353e9
    temperature = 18.0
    normalization = planck_nu(frequency, temperature)

    def stokes(field):
        return thermal_dust_emissivity(
            frequency, temperature, 1.0, 2.0, 0.5, field
        ) / normalization

    field = jnp.array([2.0, 1.0, 1.0])
    original = stokes(field)
    np.testing.assert_allclose(original, [2.0, -0.25, -1 / 3, 0.0], rtol=1e-13)
    for factor in (-1.0, 1e-170, 1e170):
        np.testing.assert_allclose(stokes(factor * field), original, rtol=1e-13)

    angle = 0.37
    cosine, sine = np.cos(angle), np.sin(angle)
    x, y, z = field
    rotated_field = jnp.array([cosine * x - sine * y, sine * x + cosine * y, z])
    i, q, u, v = original
    rotated_stokes = [
        i,
        q * np.cos(2 * angle) - u * np.sin(2 * angle),
        q * np.sin(2 * angle) + u * np.cos(2 * angle),
        v,
    ]
    np.testing.assert_allclose(stokes(rotated_field), rotated_stokes, rtol=1e-13)

    zero_field = jnp.zeros(3)
    np.testing.assert_array_equal(stokes(zero_field), [2.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(jax.jacrev(stokes)(zero_field), jnp.zeros((4, 3)))


def test_dust_gradient_matches_finite_differences():
    frequency = 353e9
    normalization = planck_nu(frequency, 18.0)

    def observation(parameters):
        temperature, density, alignment = parameters[:3]
        field = parameters[3:]
        emissivity = thermal_dust_emissivity(
            frequency, temperature, density, 2.0, 0.5, field, alignment
        )
        return integrate_optically_thin(emissivity[None, :], 2.0) / normalization

    parameters = jnp.array([18.0, 1.2, 0.6, 1.4, -0.7, 0.5])
    perturbations = 1e-5 * jnp.eye(parameters.size)
    finite_difference = jax.vmap(
        lambda delta: observation(parameters + delta) - observation(parameters - delta)
    )(perturbations).T / 2e-5
    np.testing.assert_allclose(
        jax.jit(jax.jacrev(observation))(parameters),
        finite_difference,
        rtol=1e-7,
        atol=1e-10,
    )
