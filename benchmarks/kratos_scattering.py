"""Validate Rayleigh sources against Kratos-polrad Eq. (13) and an analytic slab.

Yang & Wang, MNRAS 553, stag2002 (2026), https://doi.org/10.1093/mnras/stag2002.
Section 3.1 tests the polarization of unpolarized rays incident from a disk.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import propagate_cell
from jaxpolrt.scattering import rayleigh_scattering_emissivity


def _disk_source(inclination_rad, scattering_coefficient):
    """Integrate incident directions in a disk tilted about the sky's +x axis."""
    n_azimuth = 128
    azimuth_rad = jnp.arange(n_azimuth) * (2.0 * jnp.pi / n_azimuth)
    azimuth_sine = jnp.sin(azimuth_rad)
    directions = jnp.stack((
        jnp.cos(azimuth_rad),
        jnp.cos(inclination_rad) * azimuth_sine,
        jnp.sin(inclination_rad) * azimuth_sine,
    ), axis=-1)
    # Normalized angular weights model a prescribed incident field concentrated
    # in the disk plane, with an effective integration measure of one sr.
    weights = jnp.full(n_azimuth, 1.0 / n_azimuth)
    return rayleigh_scattering_emissivity(directions, 1.0, weights, scattering_coefficient)


def _disk_check():
    inclinations_rad = np.linspace(0.0, np.pi / 2.0, 19)

    def normalized(inclination_rad):
        stokes = _disk_source(inclination_rad, 1.0)
        return stokes[1:] / stokes[0]

    actual = np.asarray(jax.jit(jax.vmap(normalized))(inclinations_rad))
    # Eq. (13) gives |Q|/I. The projected disk major axis is x and the
    # electric vector is along y, giving Q < 0 for nonzero inclination.
    sine_squared = np.sin(inclinations_rad) ** 2
    expected_q = -sine_squared / (2.0 + sine_squared)
    expected = np.column_stack((expected_q, np.zeros_like(expected_q), np.zeros_like(expected_q)))
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)

    def signed_polarization_fraction(inclination_rad):
        return -normalized(inclination_rad)[0]

    derivative = np.asarray(
        jax.jit(jax.vmap(jax.grad(signed_polarization_fraction)))(inclinations_rad)
    )
    expected_derivative = 2 * np.sin(2 * inclinations_rad) / (2 + sine_squared) ** 2
    np.testing.assert_allclose(derivative, expected_derivative, rtol=2e-13, atol=2e-14)
    return {
        "max_abs_q_over_i_error": float(np.max(np.abs(actual[:, 0] - expected_q))),
        "max_abs_u_over_i": float(np.max(np.abs(actual[:, 1]))),
        "max_abs_v_over_i": float(np.max(np.abs(actual[:, 2]))),
        "max_abs_inclination_gradient_error_per_rad": float(
            np.max(np.abs(derivative - expected_derivative))
        ),
    }


def _slab_check():
    inclination_rad = np.deg2rad(57.0)
    scattering_coefficient, extinction = 0.21, 0.7
    depths_m = np.concatenate(([0.0], np.geomspace(1e-5, 20.0, 28)))
    incident = np.array([0.14, 0.0, 0.0, 0.0])
    other_emissivity = np.array([0.07, 0.005, 0.002, 0.0])
    emissivity = other_emissivity + _disk_source(inclination_rad, scattering_coefficient)
    solve = jax.jit(jax.vmap(propagate_cell, in_axes=(None, None, 0, None)))
    actual = np.asarray(solve(extinction * np.eye(4), emissivity, depths_m, incident))

    mean_los_squared = 0.5 * np.sin(inclination_rad) ** 2
    analytic_scattering = (3.0 / (16.0 * np.pi)) * scattering_coefficient * np.array(
        [1.0 + mean_los_squared, -mean_los_squared, 0.0, 0.0]
    )
    analytic_emissivity = other_emissivity + analytic_scattering
    tau = extinction * depths_m[:, None]
    expected = np.exp(-tau) * incident - np.expm1(-tau) * analytic_emissivity / extinction
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
    return float(np.max(np.abs(actual - expected)))


def main():
    jax.config.update("jax_enable_x64", True)
    print(json.dumps({
        "kratos_polrad_eq13_rayleigh_disk": _disk_check(),
        "prescribed_source_slab_max_abs_iquv_error": _slab_check(),
    }, indent=2))


if __name__ == "__main__":
    main()
