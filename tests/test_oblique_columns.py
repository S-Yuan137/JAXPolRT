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


def test_grouped_axis_camera_misses_and_material_pullback():
    from jaxpolrt import config_to_mapping

    def config(group, image, pixel=1e14):
        return config_from_mapping({
            "input": {"cell_size_m": 1e14},
            "dust": {"kappa_i_m2_kg": .7, "kappa_p_m2_kg": .14, "background_temperature_k": 3.},
            "observation": {"dust_frequencies_hz": [353e9], "output_contrast": True,
                            "beam_fwhm_arcsec": 9., "beam_half_width": 2, "distance_m": 4e18,
                            "oblique": {"los_direction": [0, 0, 1], "image_shape": image,
                                        "subpixels": 1, "pixel_size_m": pixel, "column_density": True,
                                        "ray_batch_size": 4, "group_by_depth": group}},
        })

    shape = (3, 3, 5)
    i = np.arange(np.prod(shape)).reshape(shape)
    density = 1e-14*(.01+i/10)
    fields = {"density": density, "dust_temperature_k": 9.+i/3,
              "magnetic_field": np.stack((i+1., 10.-i, i*.3), axis=-1)}
    with pytest.raises(ValueError, match="group_by_depth"):
        config(1, [5, 5])
    assert prepare_forward_camera(config(True, [3, 3]), fields).depth_groups is None

    empty_cfg = config(True, [4, 4], pixel=1e16)
    empty = prepare_forward_camera(empty_cfg, fields)
    assert not empty.camera.paths.length.any() and empty.depth_groups is None
    missed = render_forward(empty_cfg, fields, camera=empty)
    np.testing.assert_array_equal(missed["dust_contrast_iquv"], 0.)
    np.testing.assert_array_equal(missed["dust_iquv"], np.broadcast_to(
        missed["dust_boundary_iquv"][:, None, None], missed["dust_iquv"].shape,
    ))

    def evaluate(group):
        cfg = config(group, [5, 5])
        assert config_from_mapping(config_to_mapping(cfg)) == cfg
        camera = prepare_forward_camera(cfg, fields)
        if group:
            short, long, _ = camera.depth_groups
            assert short.length.shape == (16, 1, 1)
            assert not short.length.any()
            assert long.length.shape == (9, 1, 5)
            with pytest.raises(ValueError, match="must match"):
                render_forward(config(False, [5, 5]), fields, camera=camera)

        def objective(scale):
            out = render_forward(cfg, {**fields, "density": density*scale}, camera=camera)
            weights = jnp.arange(100).reshape(1, 5, 5, 4)
            return (weights*out["dust_beam_iquv"]).sum()*1e16, out

        return jax.jit(jax.value_and_grad(objective, has_aux=True))(jnp.ones(shape))

    (_, reference), pullback = evaluate(False)
    (_, grouped), grad = evaluate(True)
    for key in reference:
        np.testing.assert_allclose(grouped[key], reference[key], rtol=1e-12, atol=0.)
    np.testing.assert_allclose(grad, pullback, rtol=2e-12, atol=1e-13)
    np.testing.assert_array_equal(grouped["dust_contrast_iquv"][:, 0], 0.)
