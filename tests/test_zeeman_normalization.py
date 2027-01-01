"""Einstein-A area and dipole sum rules, see benchmarks/polaris_normalization.md."""

import jax
import numpy as np
import pytest

from jaxpolrt import population_line_coefficients, zeeman_population_pattern_coefficients


@pytest.mark.smoke
def test_anomalous_line_conserves_einstein_area_at_every_inclination():
    # Synthetic 2S_1/2 -> 2P_3/2 absorption with statistical sublevel
    # populations. Landé factors 2 and 4/3 give the shifts below. Squared
    # Clebsch-Gordan coefficients give equal pi strengths and 1:3 in sigma
    # (Lankhaar & Teague 2023, Appendix A, doi:10.1051/0004-6361/202345840).
    bohr_hz_t = 1.39962449e10
    shifts = bohr_hz_t / 3 * np.array([[[-1, 1], [5, 3], [-5, -3]]])
    weights = np.array([[[.5, .5], [.25, .75], [.25, .75]]])
    field = np.array([[0., 0., 0.], [0., 0., 1.], [1., 0., 0.], [2., 1., -2.]])
    field[-1] /= 3

    # Same lower and upper densities in every case. The scalar reference
    # uses Einstein B for mean intensity and includes stimulated emission.
    nu, sigma, a_ul = 112e9, 42e3, 2e-6
    lower, upper = 350., 120.
    h, c = 6.62607015e-34, 299792458.
    b_ul = a_ul * c**2 / (2 * h * nu**3)
    k0 = (h * nu / (4 * np.pi)) * (2 * lower - upper) * b_ul
    j0 = (h * nu / (4 * np.pi)) * upper * a_ul
    extinction, emission = population_line_coefficients(lower, upper, 2., nu, a_ul)

    # Pure Doppler profiles. The integration window extends ten standard
    # deviations beyond the outermost component on both sides.
    x = np.linspace(-15., 15., 121)
    offset = sigma * x
    matrix, emissivity = jax.jit(zeeman_population_pattern_coefficients)(
        (nu + offset)[:, None], None, sigma, extinction, emission,
        field * (3 * sigma / bohr_hz_t), shifts, weights, detuning_hz=offset[:, None, None],
    )
    for profile in (np.asarray(matrix)[..., 0, :] / k0, np.asarray(emissivity) / j0):
        area = np.trapezoid(profile, offset, axis=0)
        np.testing.assert_allclose(area, np.tile([1., 0., 0., 0.], (4, 1)), atol=2e-13, rtol=0)

        # Area alone also passes if all splitting is lost. In units of sigma,
        # the sigma+ centroid is 3.5 and the pi and sigma second moments
        # (including unit Doppler variance) are 2 and 14 at unit field.
        bx, by, bz = field.T
        first_v = np.trapezoid(x[:, None] * profile[..., 3], offset, axis=0)
        second_qu = np.trapezoid(x[:, None, None]**2 * profile[..., 1:3], offset, axis=0)
        np.testing.assert_allclose(first_v, 3.5 * bz, atol=2e-13, rtol=0)
        expected_qu = -6 * np.column_stack((bx**2 - by**2, 2 * bx * by))
        np.testing.assert_allclose(second_qu, expected_qu, atol=2e-13, rtol=0)
