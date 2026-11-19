import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt.scattering import rayleigh_scattering_emissivity


def test_rayleigh_scattering_angles_and_stokes_signs():
    diagonal = 1.0 / np.sqrt(2.0)
    directions = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [diagonal, diagonal, 0.0],
    ])[:, None, :]
    intensity, weight, coefficient = 2.0, 0.5, 0.4
    expected = (3.0 * intensity * weight * coefficient / (16.0 * np.pi)) * np.array([
        [2.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, -1.0, 0.0],
    ])
    actual = jax.jit(rayleigh_scattering_emissivity)(directions, intensity, weight, coefficient)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-16)


def test_isotropic_illumination_normalizes_and_broadcasts():
    mu, polar_weights = np.polynomial.legendre.leggauss(4)
    azimuth = np.arange(8) * (2.0 * np.pi / 8)
    sky_component = np.sqrt(1 - mu[:, None] ** 2)
    directions = np.stack((
        sky_component * np.cos(azimuth),
        sky_component * np.sin(azimuth),
        np.broadcast_to(mu[:, None], (mu.size, azimuth.size)),
    ), axis=-1).reshape(-1, 3)
    weights = np.repeat(polar_weights, azimuth.size) * (2.0 * np.pi / azimuth.size)
    intensity = jnp.array([1.2, 4.0])[:, None, None]
    coefficient = jnp.array([0.0, 0.7, 1.4])

    def emissivity(scattering_coefficient):
        return rayleigh_scattering_emissivity(
            directions, intensity, weights, scattering_coefficient
        )

    actual = jax.jit(emissivity)(coefficient)
    expected = np.zeros((2, 3, 4))
    expected[..., 0] = np.asarray(intensity[:, 0, 0])[:, None] * np.asarray(coefficient)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-15)
    gradient = jax.grad(lambda sigma: emissivity(sigma)[..., 0].sum())(coefficient)
    np.testing.assert_allclose(gradient, np.full(3, 5.2), rtol=2e-14)
