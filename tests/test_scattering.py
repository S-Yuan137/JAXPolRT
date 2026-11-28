import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    cell_center_ray_paths,
    point_source_flux,
    prepare_point_source_paths,
    rayleigh_point_source_moments,
    render_rayleigh_cartesian,
    solve_rayleigh_cartesian,
    trace_cartesian_rays,
)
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


def test_cartesian_rayleigh_with_an_oblique_star_and_diffuse_boundary():
    shape = (1, 1, 1)
    spacing = np.array([2., 3., 4.])
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    angular_weights = np.full(6, 4 * np.pi / 6)
    incident = np.array([0.3, 0.08, 0.1, 0.03, 0.15, 0.05])
    paths = cell_center_ray_paths(shape, spacing, directions)
    source_offset = np.array([4., 2., 0.])
    stars = prepare_point_source_paths(shape, spacing, spacing / 2 - source_offset)
    camera = trace_cartesian_rays(shape, spacing, [1., 1.5, 4.], directions[2])

    @jax.jit
    def observation(p):
        absorption = jnp.full(shape, 0.30)
        scattering = 0.55 + 0.28 * p
        luminosity = jnp.reshape(480 + 44 * p, (1, 1))
        flux = point_source_flux(luminosity, absorption + scattering, stars)[0]
        direct_moments = rayleigh_point_source_moments(flux, stars.directions)
        solved = solve_rayleigh_cartesian(
            absorption, scattering, 0., directions, angular_weights, paths,
            incident_intensity=incident, direct_moments=direct_moments,
        )
        return render_rayleigh_cartesian(
            absorption, scattering, 0., solved.moments, directions[2], camera,
            incident_intensity=incident[2],
        )

    def reference(p):
        scattering = 0.55 + 0.28 * p
        extinction = 0.30 + scattering
        projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
        half_widths = np.tile(spacing / 2, 2)
        incoming = np.einsum("a,aij->ij", np.exp(-extinction * half_widths) * incident, projectors) / 12
        distance = np.linalg.norm(source_offset)
        photon = source_offset / distance
        path_to_star = spacing[0] / (2 * photon[0])
        flux = (480 + 44 * p) / (4 * np.pi * distance**2) * np.exp(-extinction * path_to_star)
        incoming += flux * (np.eye(3) - np.outer(photon, photon)) / (8 * np.pi)

        cell_integrals = -np.expm1(-extinction * half_widths) / extinction
        feedback = (scattering / 4 * np.einsum("a,aij,akl->ikjl", cell_integrals, projectors, projectors))
        mean = np.linalg.solve(np.eye(9) - feedback.reshape(9, 9), incoming.ravel()).reshape(3, 3)
        escape = -np.expm1(-extinction * spacing[2]) / extinction
        camera_coherency = 1.5 * scattering * escape * mean[:2, :2]
        direct = incident[2] * np.exp(-extinction * spacing[2])
        return np.array([direct + np.trace(camera_coherency),
                         camera_coherency[0, 0] - camera_coherency[1, 1],
                         2 * camera_coherency[0, 1], 0.])

    actual, tangent = jax.jvp(observation, (0.,), (1.,))
    exact = reference(0.)
    step = 1e-4
    derivative = (reference(step) - reference(-step)) / (2 * step)
    cotangent = np.array([0.7, 0.2, 0.6, 0.])
    adjoint = jax.vjp(observation, 0.)[1](cotangent)[0]
    assert exact[2] < 0
    np.testing.assert_allclose(actual, exact, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(tangent, derivative, rtol=2e-8, atol=2e-10)
    np.testing.assert_allclose(adjoint, derivative @ cotangent, rtol=2e-8, atol=2e-10)
