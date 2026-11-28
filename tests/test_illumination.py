"""Finite-depth illumination checks with independent geometric and thermal references."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    blackbody_spectral_luminosity,
    cell_center_ray_paths,
    point_source_flux,
    point_source_mean_intensity,
    prepare_point_source_paths,
    solve_dust_equilibrium,
)


_C = 299792458.0
_H = 6.62607015e-34
_K = 1.380649e-23


def _segment_box_lengths(sources, centres, lower_faces, spacing):
    """Clip each finite source-to-target segment to each voxel independently."""
    start = sources[:, None, None, :]
    delta = centres[None, :, None, :] - start
    lower = lower_faces[None, None, :, :]
    upper = lower + spacing
    # A parallel coordinate imposes no constraint on the segment if it
    # lies inside the cell. Otherwise give its interval zero overlap.
    parallel = delta == 0
    inside = (start >= lower) & (start <= upper)
    safe_delta = np.where(parallel, 1, delta)
    a, b = (lower - start) / safe_delta, (upper - start) / safe_delta
    enter = np.where(parallel, np.where(inside, 0, 1), np.minimum(a, b))
    leave = np.where(parallel, np.where(inside, 1, 0), np.maximum(a, b))
    overlap = np.clip(np.minimum(leave.min(axis=-1), 1) - np.maximum(enter.max(axis=-1), 0), 0, 1)
    return overlap * np.linalg.norm(delta[..., 0, :], axis=-1)[..., None]


def test_internal_and_external_stars_in_a_nonuniform_cloud():
    shape = (3, 2, 1)
    spacing = np.array([3e13, 4e13, 5e13])
    origin = np.array([-1e14, 2e13, -4e13])
    lower_faces = origin + np.indices(shape).reshape(3, -1).T * spacing
    centres = lower_faces + spacing / 2
    # A small cluster contains one embedded star and two external stars
    # on opposite sides of the cloud. Two spectra use different opacities.
    sources = origin + np.array([[-1.2, 0.7, 2], [1.3, 0.2, 0.6], [4, 1.7, -0.9]]) * spacing
    paths = prepare_point_source_paths(shape, spacing, sources, grid_origin_m=origin)
    # The first two stars specify temperatures and radii. The third has
    # a tabulated spectrum on the same spectral channels.
    frequency = np.array([[1.7e14], [4.8e14]])
    radius = np.array([5.4e8, 2.1e9])
    temperature = np.array([4600., 5700.])
    tabulated = 1e10 * np.array([[1.6], [0.9]])
    blackbody = (8 * np.pi**2 * _H / _C**2) * frequency**3 * radius**2 / np.expm1(
        _H * frequency / (_K * temperature)
    )
    luminosity = np.concatenate((blackbody, tabulated), axis=1)
    modeled_luminosity = jnp.concatenate((
        blackbody_spectral_luminosity(frequency[:, 0], temperature, radius), tabulated,
    ), axis=1)
    extinction = 1e-14 * np.array([[0.3, 0.8, 2.1, 1.4, 0.1, 0.7], [1.1, 0.7, 3.2, 0.6, 0.2, 1.5]])
    extinction = extinction.reshape((2, *shape))
    direction_to_cell = centres[None] - sources[:, None]
    distance = np.linalg.norm(direction_to_cell, axis=-1)
    geometry = _segment_box_lengths(sources, centres, lower_faces, spacing)
    optical_depth = np.einsum("sij,fj->fsi", geometry, extinction.reshape(2, -1))
    flux = luminosity[..., None] * np.exp(-optical_depth) / (4 * np.pi * distance**2)
    mean = flux.sum(axis=1) / (4 * np.pi)
    assert optical_depth.max() > 1.5
    np.testing.assert_allclose(paths.distance_m.reshape(distance.shape), distance, rtol=2e-15)
    np.testing.assert_allclose(
        paths.directions.reshape(direction_to_cell.shape), direction_to_cell / distance[..., None], atol=2e-15,
    )

    @jax.jit
    def illuminate(source_luminosity, extinction_m_inv):
        return point_source_mean_intensity(source_luminosity, extinction_m_inv, paths)

    actual_flux = point_source_flux(modeled_luminosity, extinction, paths)
    np.testing.assert_allclose(actual_flux.reshape(flux.shape), flux, rtol=8e-14)
    np.testing.assert_allclose(illuminate(luminosity, extinction).reshape(mean.shape), mean, rtol=8e-14)

    d_luminosity = 0.1 * luminosity * np.array([[2.1, -0.5, 0.34], [-1.0, 0.4, 0.3]])
    d_extinction = 0.17 * extinction * np.cos(np.arange(12).reshape(extinction.shape))
    d_tau = np.einsum("sij,fj->fsi", geometry, d_extinction.reshape(2, -1))
    d_flux = flux * (d_luminosity[..., None] / luminosity[..., None] - d_tau)
    expected = d_flux.sum(axis=1) / (4 * np.pi)
    _, tangent = jax.jvp(illuminate, (luminosity, extinction), (d_luminosity, d_extinction))
    np.testing.assert_allclose(tangent.reshape(expected.shape), expected, rtol=2e-12)
    probe = jnp.linspace(-0.7, 1.9, expected.size).reshape((2, *shape))
    _, transpose = jax.vjp(illuminate, luminosity, extinction)
    adjoint_luminosity, adjoint_extinction = transpose(probe)
    response = jnp.vdot(adjoint_luminosity, d_luminosity) + jnp.vdot(adjoint_extinction, d_extinction)
    np.testing.assert_allclose(response, np.vdot(probe, expected.reshape(probe.shape)), rtol=2e-12)


def test_anisotropic_boundary_in_a_finite_depth_rectangular_cell():
    frequency = 1.4e12
    opacity, density = 8., 1.6e-14
    spacing = np.array([1.2e13, 2e13, 0.8e13])
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.array([0.19, 0.16, 0.15, 0.19, 0.16, 0.15])
    paths = cell_center_ray_paths((1, 1, 1), spacing, directions)
    tau = opacity * density * np.tile(spacing / 2, 2)
    escaping_weights = weights * np.exp(-tau)
    escaping_weights /= escaping_weights.sum()
    prefactor = 2 * _H * frequency**3 / _C**2
    photon_temperature = _H * frequency / _K
    scale = prefactor / np.expm1(photon_temperature / 30.)
    incident = scale * np.array([1.73, 0.04, 0., 0.18, 0.21, 0.11])
    direction = scale * np.array([0.17, -0.03, 0.12, 0.12, -0.09, 0.08])
    # The only voxel has a constant LTE source B. Along each quadrature
    # ray J_i = B(1-exp(-tau_i)) + I_i exp(-tau_i). Summing J_i and
    # setting J=B gives a weighted mean of the incident intensities.
    mean = escaping_weights @ incident
    temperature = photon_temperature / np.log1p(prefactor / mean)
    mean_slope = escaping_weights @ direction
    d_planck_d_temperature = photon_temperature / temperature**2 * mean * (1 + mean / prefactor)
    temperature_slope = mean_slope / d_planck_d_temperature

    @jax.jit
    def equilibrium(parameter):
        return solve_dust_equilibrium(
            [frequency], [0.4e12], [opacity], jnp.full((1, 1, 1), density),
            weights, paths, (incident + parameter * direction)[None, :],
            initial_temperature_k=20., tolerance=2e-11,
        )

    solution, tangent = jax.jvp(equilibrium, (0.,), (1.,))
    assert bool(solution.converged)
    np.testing.assert_allclose(solution.temperature_k, temperature, rtol=3e-10)
    np.testing.assert_allclose(solution.mean_intensity, mean, rtol=3e-10)
    np.testing.assert_allclose(tangent.temperature_k, temperature_slope, rtol=3e-9)
    np.testing.assert_allclose(tangent.mean_intensity, mean_slope, rtol=3e-9)
    adjoint = jax.grad(lambda p: equilibrium(p).temperature_k.sum())(0.)
    np.testing.assert_allclose(adjoint, temperature_slope, rtol=3e-9)
