"""Analytic polarized boundary response through a tiled, finite-depth line."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_line_catalogs, render_forward


@pytest.mark.parametrize("tensor,grouped", [(False, False), (True, False), (True, True)])
def test_oblique_line_boundary_and_adjoint_across_partial_tiles(tmp_path, tensor, grouped):
    catalog = tmp_path / "line.dat"
    catalog.write_text("Test molecule\n28\n2\n1 0 1\n2 4 3\n1\n1 2 1 7e-8 119.9169832\n0\n", encoding="utf-8")
    config = config_from_mapping({
        "input": {"cell_size_m": 1e14},
        "lines": {"test": {"mode": "populations", "catalog": str(catalog), "transitions": [1], "temperature_k": 12.}},
        "observation": {
            "line_velocity_min_m_s": -150., "line_velocity_max_m_s": 150., "line_channels": 5,
            "oblique": {"los_direction": [1, 0, 2], "image_shape": [7, 5] if grouped else [3, 3],
                        "subpixels": 2, "ray_batch_size": 4, "group_by_depth": grouped},
            "output_contrast": True,
        },
        "run": {"channel_batch_size": 3},
    })
    fields = {"density": np.full((3, 3, 2), 1.e-17), "velocity": np.zeros(3), "test_populations_m3": [1.e4, 0.]}
    variance = 0.
    if tensor:
        fields["velocity_covariance_m2_s2"] = np.array([[3600., 0., -900.], [0., 2500., 0.], [-900., 0., 6400.]])
        variance = (3600. - 4 * 900. + 4 * 6400.) / 5
    camera = prepare_forward_camera(config, fields)
    if grouped:
        short, long, inverse = camera.depth_groups
        assert short.length.shape[-1] < long.length.shape[-1]
        assert not inverse.flags.writeable
        # Reconstruct every pixel and subray, including the all-miss corners.
        for a, b, original in zip(short, long, camera.camera.paths, strict=True):
            assert not a.flags.writeable and not b.flags.writeable
            padded = np.pad(a, ((0, 0), (0, 0), (0, b.shape[-1]-a.shape[-1])))
            restored = np.concatenate((padded, b))[inverse].reshape(original.shape)
            np.testing.assert_array_equal(restored, original)
        assert np.any(~camera.camera.paths.length.any(axis=(-2, -1)))
    catalogs = prepare_line_catalogs(config)

    def objective(q):
        incident = jnp.stack((jnp.ones_like(q), q, jnp.zeros_like(q), jnp.zeros_like(q)), axis=-1)
        images = render_forward(config, {**fields, "test_boundary_iquv": incident}, camera=camera, line_catalogs=catalogs)
        # Each pixel contributes to the pullback, but the common boundary contributes only once.
        return images["line_test_iquv"][..., 1].sum() + images["line_test_boundary_iquv"][..., 1].sum(), images

    q = np.linspace(-.3, .5, 5)
    (_, images), derivative = jax.jit(jax.value_and_grad(objective, has_aux=True))(q)
    velocity = np.linspace(-150., 150., 5)
    rest, c = 119.9169832e9, 299792458.
    offsets = -rest * velocity / c
    np.testing.assert_allclose(images["line_test_frequency_offset_hz"], offsets[None], rtol=2e-14)
    np.testing.assert_array_equal(images["line_test_boundary_iquv"][..., 1], q[None])

    # Pure absorption with all molecules in the ground level. Average the
    # transmission of the subrays, since their path lengths differ.
    sigma = rest / c * np.sqrt(variance + 1.380649e-23 * 12 / (28 * 1.66053906892e-27))
    opacity = 7e-8 * (c / rest)**2 * 3.e4 / (8 * np.pi)
    alpha = opacity * np.exp(-.5 * (offsets / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
    length = camera.camera.paths.length.sum(axis=-1)
    transmission = np.exp(-alpha[:, None, None, None] * length).mean(axis=-1)
    assert transmission.min() < .5
    np.testing.assert_allclose(images["line_test_iquv"][0, ..., 1], q[:, None, None] * transmission, rtol=3e-14)
    np.testing.assert_allclose(
        images["line_test_contrast_iquv"][0, ..., 1], q[:, None, None] * (transmission - 1), atol=3e-15,
    )
    np.testing.assert_allclose(derivative, 1 + transmission.sum(axis=(1, 2)), rtol=3e-14)
