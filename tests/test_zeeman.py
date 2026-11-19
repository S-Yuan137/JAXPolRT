import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt.dust import integrate_optically_thin
from jaxpolrt.zeeman import weak_zeeman_emissivity


def test_normalized_gaussian_and_weak_field_spectral_derivative():
    center = 1.665e9
    sigma = 10000.0
    emission = 2.3
    field = 45.0
    coefficient = 3.0
    frequencies = center + sigma * jnp.linspace(-7, 7, 1401)

    result = weak_zeeman_emissivity(frequencies, center, sigma, emission, field, coefficient)
    intensity, q, u, circular = np.asarray(result).T
    offset = (np.asarray(frequencies) - center) / sigma
    expected_intensity = emission * np.exp(-0.5 * offset**2) / (np.sqrt(2 * np.pi) * sigma)
    expected_circular = -coefficient * field * offset * expected_intensity / sigma

    np.testing.assert_allclose(intensity, expected_intensity, rtol=1e-13)
    np.testing.assert_allclose(circular, expected_circular, rtol=1e-13)
    np.testing.assert_array_equal(q, 0.0)
    np.testing.assert_array_equal(u, 0.0)
    np.testing.assert_allclose(
        intensity.sum() * (frequencies[1] - frequencies[0]), emission, rtol=1e-11
    )
    np.testing.assert_allclose(circular, -circular[::-1], rtol=1e-13, atol=1e-20)
    assert np.all(intensity >= np.abs(circular))

    sample = center + sigma * jnp.array([-2.0, -0.25, 0.25, 2.0])
    plus = sample + 2.0
    minus = sample - 2.0

    def intensity_at(frequency):
        return weak_zeeman_emissivity(frequency, center, sigma, emission, 0.0, coefficient)[..., 0]

    derivative = (intensity_at(plus) - intensity_at(minus)) / (plus - minus)
    actual_v = weak_zeeman_emissivity(sample, center, sigma, emission, field, coefficient)[..., 3]
    np.testing.assert_allclose(actual_v, coefficient * field * derivative, rtol=2e-8)


def test_field_reversal_and_derivative_at_zero_field():
    coefficient = 2.8
    center = 1.665e9
    sigma = 12000.0
    frequency = center - sigma
    emission = 3.4

    def stokes(field):
        return weak_zeeman_emissivity(frequency, center, sigma, emission, field, coefficient)

    forward = stokes(30.0)
    backward = stokes(-30.0)
    np.testing.assert_array_equal(forward[:3], backward[:3])
    np.testing.assert_array_equal(forward[3], -backward[3])
    assert forward[3] > 0.0
    assert stokes(0.0)[3] == 0.0

    expected_dv_db = coefficient * np.exp(-0.5) * emission / (sigma**2 * np.sqrt(2 * np.pi))
    gradient = jax.jit(jax.jacrev(stokes))(0.0)
    np.testing.assert_allclose(gradient, [0.0, 0.0, 0.0, expected_dv_db], rtol=1e-13)


def test_velocity_components_mix_with_frequency_dependent_field_weights():
    sigma = 8000.0
    centers = jnp.array([1.665e9, 1.665e9 + 4 * sigma])
    frequencies = centers + sigma * jnp.array([-1.0, 1.0])
    emission = jnp.array([1.6, 2.9])
    lengths = jnp.array([0.8, 0.4])
    fields = jnp.array([20.0, -35.0])
    coefficient = 2.8

    @jax.jit
    def spectrum(b_los):
        local = weak_zeeman_emissivity(
            frequencies[:, None], centers, sigma, emission, b_los, coefficient
        )
        return integrate_optically_thin(local, lengths)

    result = spectrum(fields)
    offset = (np.asarray(frequencies)[:, None] - np.asarray(centers)) / sigma
    profile = np.exp(-0.5 * offset**2) / (np.sqrt(2 * np.pi) * sigma)
    contributions = np.asarray(emission * lengths) * profile
    derivative = -offset * contributions / sigma
    expected_i = contributions.sum(axis=-1)
    expected_v = coefficient * (derivative @ np.asarray(fields))

    np.testing.assert_allclose(result[:, 0], expected_i, rtol=1e-13)
    np.testing.assert_allclose(result[:, 3], expected_v, rtol=1e-13)
    np.testing.assert_allclose(
        jax.jacrev(spectrum)(fields)[:, 3, :], coefficient * derivative, rtol=1e-13
    )
    effective_fields = result[:, 3] / (coefficient * derivative.sum(axis=-1))
    np.testing.assert_allclose(effective_fields, fields, atol=0.01)
