"""End-to-end thermal and molecular equilibrium limits."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    cell_center_ray_paths,
    config_from_mapping,
    planck_nu,
    population_line_coefficients,
    radio_frequency_offset,
    render_forward,
    render_gaussian_spectrum,
    solve_dust_equilibrium,
    solve_nonlocal_slab,
)


def test_cartesian_dust_equilibrium_feeds_forward_camera():
    spacing = 4e14
    density = (1 + np.arange(12).reshape(3, 2, 2) / 10) * 1e-17
    frequencies = np.array([1e12, 2e12, 3e12, 4e12])
    widths = np.array([0.5e12, 1e12, 1e12, 0.5e12])
    kappa = np.array([20.0, 35.0, 60.0, 90.0])
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    paths = cell_center_ray_paths(density.shape, spacing, directions)
    solid_angles = np.full(6, 4 * np.pi / 6)
    config = config_from_mapping({
        "input": {"cell_size_m": spacing},
        "dust": {"kappa_i_m2_kg": kappa[0]},
        "observation": {"los_axis": "-z", "dust_frequencies_hz": [frequencies[0]]},
    })

    @jax.jit
    def observe(bath):
        equilibrium = solve_dust_equilibrium(
            frequencies, widths, kappa, density, solid_angles, paths, planck_nu(frequencies, bath),
            initial_temperature_k=16.0, tolerance=2e-10,
        )
        image = render_forward(config, {
            "density": density, "dust_temperature_k": equilibrium.temperature_k,
        })["dust_iquv"][0, ..., 0]
        return equilibrium, image

    bath = jnp.asarray(24.0)
    equilibrium, image = observe(bath)
    assert np.all(equilibrium.converged)
    np.testing.assert_allclose(equilibrium.temperature_k, bath, rtol=1e-9)
    emissivity_factor = -np.expm1(-kappa[0] * density.sum(axis=-1) * spacing)
    np.testing.assert_allclose(image, planck_nu(frequencies[0], bath) * emissivity_factor, rtol=2e-9)
    _, slope = jax.jvp(lambda t: observe(t)[1], (bath,), (jnp.ones_like(bath),))
    expected = jax.grad(lambda t: planck_nu(frequencies[0], t))(bath) * emissivity_factor
    np.testing.assert_allclose(slope, expected, rtol=2e-7)


def test_nonlocal_equilibrium_populations_feed_finite_depth_spectra():
    c, h, k = 299792458.0, 6.62607015e-34, 1.380649e-23
    frequencies = np.array([115.271e9, 230.538e9])
    energies = np.concatenate(([0.0], np.cumsum(h * frequencies / k)))
    weights = np.array([1.0, 3.0, 5.0])
    upper, lower = np.array([1, 2]), np.array([0, 1])
    einstein_a = np.array([7.2e-8, 6.9e-7])
    collision = np.array([[0.0, 0.0, 0.0], [3e-7, 0.0, 0.0], [0.0, 2e-7, 0.0]])
    molecule_density = np.array([2200.0, 4000.0, 3200.0])
    lengths = np.array([3e14, 4e14, 2e14])
    velocities = np.linspace(-540.0, 540.0, 37)
    x, w = np.polynomial.legendre.leggauss(4)

    @jax.jit
    def equilibrium(bath):
        return solve_nonlocal_slab(
            energies, weights, upper, lower, frequencies, einstein_a, collision,
            molecule_density, lengths, 60.0, bath, channel_velocity_m_s=velocities,
            mu=(x + 1) / 2, angle_weights=w / 2, background_temperature_k=bath, tolerance=2e-10,
        )

    bath = jnp.asarray(14.0)
    solution = equilibrium(bath)
    population = weights * np.exp(-energies / float(bath))
    population /= population.sum()
    assert np.all(solution.converged)
    np.testing.assert_allclose(solution.fractions, np.broadcast_to(population, (3, 3)), rtol=2e-8)
    _, sensitivity = jax.jvp(lambda t: equilibrium(t).fractions, (bath,), (jnp.ones_like(bath),))
    expected = population * (energies - population @ energies) / float(bath)**2
    np.testing.assert_allclose(sensitivity, np.broadcast_to(expected, (3, 3)), rtol=2e-6)

    actual_populations = solution.fractions * molecule_density[:, None]
    for i, rest in enumerate(frequencies):
        extinction, emissivity = population_line_coefficients(
            actual_populations[:, lower[i]], actual_populations[:, upper[i]], weights[upper[i]] / weights[lower[i]],
            rest, einstein_a[i],
        )
        channels = radio_frequency_offset(rest, velocities)
        background = planck_nu(rest, bath)
        outgoing = render_gaussian_spectrum(
            channels, 0.0, rest * 60.0 / c, extinction, emissivity, lengths, intensity_in=background,
        )
        assert np.max(solution.optical_depth[i]) > 0.1
        np.testing.assert_allclose(outgoing, background, rtol=2e-8)
