"""An exact finite-aperture mass integral and a finite-depth ray through the same cell."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, prepare_forward_camera, render_forward


@pytest.mark.smoke
@pytest.mark.parametrize("width", [3, 1])
def test_oblique_pixel_mass_and_dust_chords_have_distinct_responses(width):
    # Looking along (1,0,1), sky x is (z-x)/sqrt(2). A uniform cube
    # projects to a triangular column. Integrating over thirds of its
    # width gives 2/9, 5/9, 2/9. A single central ray would give 6/9.
    side, rho = 1.e14, 2.e-14
    pixel = [np.sqrt(2.) * side / 3, side]
    frequency, temperature = 353.e9, 12.
    cfg = config_from_mapping({
        "input": {"cell_size_m": side},
        "dust": {"kappa_i_m2_kg": 1., "temperature_k": temperature, "background_temperature_k": 0.},
        "observation": {"dust_frequencies_hz": [frequency], "oblique": {
            "los_direction": [1, 0, 1], "sky_up": [0, 1, 0], "subpixels": 1,
            "pixel_size_m": pixel, "image_shape": [width, 1], "column_density": True,
        }},
    })
    density = jnp.full((1, 1, 1), rho)
    camera = prepare_forward_camera(cfg, {"density": density})
    h, k, c = 6.62607015e-34, 1.380649e-23, 299792458.
    source = 2 * h * frequency**3 / (c**2 * np.expm1(h * frequency / (k * temperature)))

    @jax.jit
    def observable(scale):
        result = render_forward(cfg, {"density": scale * density}, camera=camera)
        mass = result["column_density_kg_m2"][:, 0] * np.prod(pixel)
        return mass / (rho * side**3), result["dust_iquv"][0, :, 0, 0] / source

    # Cropping keeps exactly the central pixel. Neither the forward map
    # nor its transpose may redistribute mass lost outside the aperture.
    fraction = np.array([2., 5., 2.] if width == 3 else [5.]) / 9
    chord = np.sqrt(2.) * side * np.array([1/3, 1., 1/3] if width == 3 else [1.])
    tau = rho * chord
    (mass, intensity), pullback = jax.vjp(observable, 1.)
    np.testing.assert_allclose(mass, fraction, rtol=3e-14)
    np.testing.assert_allclose(intensity, -np.expm1(-tau), rtol=3e-14)
    dmass, = pullback((jnp.ones_like(mass), jnp.zeros_like(intensity)))
    dlight, = pullback((jnp.zeros_like(mass), jnp.ones_like(intensity)))
    np.testing.assert_allclose(dmass, fraction.sum(), rtol=3e-14)
    np.testing.assert_allclose(dlight, np.sum(tau * np.exp(-tau)), rtol=3e-14)
