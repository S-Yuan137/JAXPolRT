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


def test_dark_temperature_and_native_camera_have_no_regular_linearization():
    from jaxpolrt import config_from_mapping, render_forward

    shape = (1, 1, 1)
    paths = cell_center_ray_paths(shape, 1., [[1, 0, 0], [-1, 0, 0]])
    config = config_from_mapping({
        "input": {"cell_size_m": 1.},
        "dust": {"kappa_i_m2_kg": 1.},
        "observation": {"los_axis": "-z", "dust_frequencies_hz": [1e12], "output_contrast": True},
    })

    def observe(heat, bath, opacity, density):
        rho = jnp.full(shape, density)
        eq = solve_dust_equilibrium(
            [1e12], [1e12], jnp.atleast_1d(opacity), rho, [1., 1.], paths, bath,
            heating_w_kg=heat, tolerance=1e-11,
        )
        image = render_forward(config, {"density": rho, "dust_temperature_k": eq.temperature_k})
        return jnp.stack((eq.temperature_k.sum(), image["dust_iquv"][0, 0, 0, 0],
                          image["dust_contrast_iquv"][0, 0, 0, 0])), eq.converged

    @jax.jit
    def check(heat, bath):
        values, tangent, ok = jax.jvp(lambda h: observe(h, bath, 1., 1.), (heat,), (1.,), has_aux=True)
        reverse = jax.grad(lambda *p: observe(*p)[0][1], argnums=(0, 1, 2, 3))
        return values, tangent, reverse(heat, bath, 1., 1.), ok

    values, tangent, gradient, ok = check(0., 0.)
    assert ok and np.all(values == 0.)
    assert np.isnan(tangent).all() and np.isnan(gradient[:2]).all()
    np.testing.assert_array_equal(gradient[2:], [0., 0.])

    # B(T) = H / (4 pi delta_nu kappa exp(-tau_half)). The full cell
    # emits a finite intensity per unit heat even as dT/dH diverges.
    slope = -np.expm1(-1.) / (4 * np.pi * 1e12 * np.exp(-.5))
    previous = 0.
    for heat in (1e-4, 1e-6, 1e-8):
        values, tangent, gradient, ok = check(heat, 0.)
        assert ok and tangent[0] > 10 * previous
        previous = tangent[0]
        np.testing.assert_allclose(values[1:] / heat, slope, rtol=2e-10)
        np.testing.assert_allclose(tangent[1:], slope, rtol=2e-10)
        np.testing.assert_allclose(gradient[0], slope, rtol=2e-10)

    # A finite bath regularizes the zero-deposited-heat boundary.
    _, tangent, gradient, ok = check(0., 1e-16)
    assert ok and np.isfinite(tangent).all() and np.isfinite(gradient).all()
    np.testing.assert_allclose(tangent[1:], slope, rtol=2e-10)
    np.testing.assert_allclose(gradient[0], slope, rtol=2e-10)


def test_dark_boundary_selects_heating_inputs():
    paths = cell_center_ray_paths((1, 1, 1), 1., [[1, 0, 0], [-1, 0, 0]])

    def temperature(incident, opacity, angular):
        result = solve_dust_equilibrium(
            [1e12, 2e12], [1e12, 1e12], opacity, jnp.ones((1, 1, 1)),
            angular, paths, incident * 1e-16,
        )
        return result.temperature_k.sum()

    # First band illuminated only along a zero-weight direction. Second
    # band illuminated from both faces but transparent.
    args = (jnp.array([[0., 1.], [1., 1.]]), jnp.array([1., 0.]), jnp.array([1., 0.]))
    value, (light, opacity, angular) = jax.jit(jax.value_and_grad(temperature, argnums=(0, 1, 2)))(*args)
    assert value == 0
    np.testing.assert_array_equal(light, [[np.nan, 0.], [0., 0.]])
    np.testing.assert_array_equal(opacity, [0., np.nan])
    np.testing.assert_array_equal(angular, [0., np.nan])


def test_two_band_trapping_and_zero_heat_in_a_finite_bath():
    # Choose fixed integration weights giving each band half the cooling
    # at 30 K. Centre-to-face attenuation makes both density and opacity
    # increase the equilibrium temperature in this discrete example.
    frequency = np.array([300e9, 900e9])
    opacity = np.array([.4, 4.])
    tau = opacity / 2
    photon = (6.62607015e-34 / 1.380649e-23) * frequency

    def source(t):
        return 2 * 6.62607015e-34 * frequency**3 / (299792458.0**2 * np.expm1(photon / t))

    weights = 1 / (8 * np.pi * opacity * np.exp(-tau) * (source(30.) - source(10.)))
    paths = cell_center_ray_paths((1, 1, 1), 1., [[1, 0, 0], [-1, 0, 0]])

    def log_temperature(p):
        heat, k, rho = p
        result = solve_dust_equilibrium(
            frequency, weights, k * opacity, rho.reshape(1, 1, 1), [1., 1.], paths,
            source(10.), heating_w_kg=heat, tolerance=2e-12,
        )
        return jnp.log(result.temperature_k.reshape(()))

    evaluate = jax.jit(jax.value_and_grad(log_temperature))
    for heat, t in ((1., 30.), (0., 10.)):
        value, gradient = evaluate(jnp.array([heat, 1., 1.]))
        np.testing.assert_allclose(np.exp(value), t, rtol=2e-11)
        x = photon / t
        slope = 4 * np.pi * weights * opacity * np.exp(-tau) @ (source(t) * x / -np.expm1(-x))
        # d(cooling)/d ln k has factors 1-tau, versus -tau for ln rho.
        expected = np.array([1., heat * (tau.mean() - 1), heat * tau.mean()]) / slope
        np.testing.assert_allclose(gradient, expected, rtol=2e-10, atol=2e-11)
