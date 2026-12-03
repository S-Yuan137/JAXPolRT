"""Synthesize thermal dust and weak Zeeman observables for one 3D grid."""

import jax
import jax.numpy as jnp

from jaxpolrt import (
    integrate_optically_thin,
    thermal_dust_emissivity,
    weak_zeeman_emissivity,
)


def main():
    # Grid axes are sky x, sky y, and depth z. The ray direction is +z.
    density = 1.0e-17 * jnp.array(
        [
            [[1.0, 1.0, 1.0], [1.0, 1.5, 2.0]],
            [[2.0, 1.0, 1.0], [2.0, 2.0, 1.0]],
        ]
    )
    magnetic_field = 1.0e-9 * jnp.array(
        [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, -0.5]]
    )
    ds = jnp.array([1.0e14, 2.0e14, 1.0e14])

    def mean_dust_i(density_scale):
        emissivity = thermal_dust_emissivity(
            frequency_hz=353.0e9,
            temperature_k=18.0,
            density=density_scale * density,
            kappa_i=1.0e-2,
            kappa_p=1.5e-3,
            magnetic_field=magnetic_field,
            alignment=0.8,
        )
        stokes_map = integrate_optically_thin(emissivity, ds)
        return stokes_map[..., 0].mean(), stokes_map

    rest_frequency_hz = 1.665e9
    frequency_hz = rest_frequency_hz + jnp.linspace(-4_000.0, 4_000.0, 33)
    v_receding_m_s = jnp.array([120.0, -80.0, 200.0])
    center_hz = rest_frequency_hz * (1.0 - v_receding_m_s / 299_792_458.0)
    line_emissivity = 2.0e-14 * density  # W m^-3 sr^-1 integrated over the line
    center_channel = frequency_hz.size // 2

    def mean_line_v(field_scale):
        emissivity = weak_zeeman_emissivity(
            frequency_hz=frequency_hz[:, None, None, None],
            center_hz=center_hz,
            sigma_hz=550.0,
            line_emissivity=line_emissivity,
            b_los=-field_scale * magnetic_field[..., 2],
            zeeman_coefficient=-2.0e10,  # Synthetic signed coefficient for receding B_los, Hz/T.
        )
        stokes_cube = integrate_optically_thin(emissivity, ds)
        return stokes_cube[center_channel, ..., 3].mean(), stokes_cube

    evaluate_dust = jax.jit(jax.value_and_grad(mean_dust_i, has_aux=True))
    (dust_i, dust_map), density_gradient = evaluate_dust(1.0)
    evaluate_line = jax.jit(jax.value_and_grad(mean_line_v, has_aux=True))
    (line_v, line_cube), field_gradient = evaluate_line(1.0)

    print("Dust Stokes IQUV map (W m^-2 Hz^-1 sr^-1)")
    print(dust_map)
    print(f"Mean dust I = {dust_i:.6e}")
    print(f"d(mean dust I)/d(density scale) = {density_gradient:.6e}")
    print(f"Zeeman cube shape (frequency, x, y, Stokes) = {line_cube.shape}")
    print(f"Mean line I at the rest frequency = {line_cube[center_channel, ..., 0].mean():.6e}")
    print(f"Mean line V at the rest frequency = {line_v:.6e}")
    print(f"d(mean line V)/d(LOS field scale) = {field_gradient:.6e}")


if __name__ == "__main__":
    main()
