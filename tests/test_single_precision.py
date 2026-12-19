"""FP32 integration check, also run directly to bypass the FP64 pytest fixture."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    RayPaths, config_from_mapping, point_source_flux, prepare_forward_camera, prepare_point_source_paths,
    render_forward, solve_mueller_cartesian, solve_rayleigh_cartesian, solve_rayleigh_slab,
)
from jaxpolrt.illumination import point_source_flux_blocked
from jaxpolrt.illumination_camera import prepare_stellar_camera, render_stellar_camera


def test_single_precision_geometry_and_radiance():
    # One cell, unit full optical depth. The source is one cell length
    # behind its centre, so the centre and observer see tau=1/2 and 1.
    length = 2e14
    shape = (1, 1, 1)
    position = length * np.array([.5, .5, 1.5])
    cfg = config_from_mapping({
        "input": {"cell_size_m": length},
        "dust": {"temperature_k": 12., "kappa_i_m2_kg": 1.},
        "observation": {"dust_frequencies_hz": [350e9], "oblique": {
            "los_direction": [0, 0, 1], "column_density": True, "image_shape": [1, 1],
            "pixel_size_m": [length, length], "subpixels": 1,
        }},
        "run": {"precision": "float32"},
    })
    geometry = prepare_forward_camera(cfg, {"density": np.ones(shape)})
    paths = prepare_point_source_paths(shape, length, position)
    stars = prepare_stellar_camera(geometry.camera, position)
    luminosity = jnp.array([[1e15]], dtype=jnp.float32)
    unit = 1e15 / (4 * np.pi * length**2)

    def scene(scale):
        density = jnp.full(shape, scale / length)
        images = render_forward(cfg, {"density": density}, camera=geometry)
        flux = point_source_flux(luminosity, density, paths)
        direct = render_stellar_camera(luminosity, density, stars)
        return (flux.sum() + direct.sum()) / unit, (images, flux, direct)

    (_, (images, flux, direct)), gradient = jax.jit(jax.value_and_grad(scene, has_aux=True))(jnp.float32(1))
    for key, value in {**images, "flux": flux, "direct": direct}.items():
        assert value.dtype == jnp.float32, (key, value.dtype)
        assert np.isfinite(value).all()
    np.testing.assert_allclose(images["column_density_kg_m2"], 1., rtol=1e-6)
    np.testing.assert_allclose(flux, unit * np.exp(-.5), rtol=1e-6)
    np.testing.assert_allclose(direct[..., 0], unit * np.exp(-1), rtol=1e-6)
    np.testing.assert_allclose(gradient, -.5 * np.exp(-.5) - np.exp(-1), rtol=1e-6)

    # Even low-precision inputs need at least FP32 to represent SI paths.
    flux, directions = point_source_flux_blocked(
        jnp.ones(1, jnp.float16), jnp.zeros(shape, jnp.float16), position[None], length,
    )
    assert flux.dtype == directions.dtype == jnp.float32
    np.testing.assert_allclose(flux, 1 / (4 * np.pi * length**2), rtol=1e-6)


def test_single_precision_isotropic_scattering_equilibrium():
    # At the bath temperature, a single cell preserves unpolarized intensity.
    # These angular rules integrate the isotropic second moment exactly.
    directions = np.concatenate((np.eye(3), -np.eye(3))).astype(np.float32)
    weights = np.full(6, 4 * np.pi / 6, np.float32)
    paths = RayPaths(np.zeros((6, 1, 1), np.int32), np.full((6, 1, 1), .5, np.float32))
    mu, quadrature = (a.astype(np.float32) for a in np.polynomial.legendre.leggauss(4))
    nodes = np.array([-1, 1], np.float32)
    table = np.zeros((2, 4, 4), np.float32)
    table[:, 0, 0] = 1

    @jax.jit
    def solve(alpha, bath):
        stokes = jnp.array([bath, 0., 0., 0.], dtype=jnp.float32)
        slab = solve_rayleigh_slab(
            mu, quadrature, 1., alpha.ravel(), .7, bath, incident_low=stokes[:2], incident_high=stokes[:2],
        )
        args = (alpha, .7, bath, directions, weights, paths)
        ray = solve_rayleigh_cartesian(*args, incident_intensity=bath)
        mueller = solve_mueller_cartesian(*args, nodes, table, incident_stokes=stokes)
        return slab, ray, mueller

    bath = np.float32(.734217)
    slab, ray, mueller = solve(jnp.full((1, 1, 1), .3, jnp.float32), bath)
    for result in (slab, ray, mueller):
        assert result.converged and result[0].dtype == jnp.float32
    np.testing.assert_allclose(slab.emergent, np.tile([bath, 0], (4, 1)), atol=1e-6, rtol=0)
    np.testing.assert_allclose(ray.moments.ravel(), [bath / 3] * 3 + [0.] * 3, atol=1e-6, rtol=0)
    np.testing.assert_allclose(mueller.intensity.reshape(6, 4), np.tile([bath, 0, 0, 0], (6, 1)), atol=1e-6, rtol=0)


if __name__ == "__main__":
    assert not jax.config.x64_enabled
    test_single_precision_geometry_and_radiance()
    test_single_precision_isotropic_scattering_equilibrium()
