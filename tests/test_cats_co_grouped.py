"""Exact ordered Gaussian groups in the CATS CO camera benchmark."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import render_gaussian_spectrum


@pytest.fixture
def grouped_spectrum(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_grouped import render_grouped_gaussian_spectrum

    return render_grouped_gaussian_spectrum


@pytest.mark.parametrize("group", (1, 2, 3, 7, 9))
def test_grouped_spectrum_and_derivatives(grouped_spectrum, group):
    """Compare the values and both derivative modes on a padded, mixed-depth grid."""
    frequency = jnp.linspace(-4.0, 4.0, 11)
    center = jnp.linspace(-2.0, 1.0, 21).reshape(1, 3, 7)
    width = 0.8 + center**2 / 2
    opacity = jnp.array([
        [0.1, 0.0, 12.0, 0.02, 0.8, -0.16, 0.3],
        [450.0, 22.0, 0.0, 3.0, 1.0, 0.006, 9.0],
    ])[:, None, :]
    emission = jnp.sqrt(1.0 + opacity**2) * (1.0 + center**2)
    lengths = jnp.array([0.4, 2.0, 0.5, 0.0, 0.07, 0.8, 1.5])
    bath = 0.25 + 0.03 * frequency[:, None, None] * jnp.array([1.0, -1.0])[None, :, None]
    inputs = (frequency, center, width, opacity, emission, lengths, bath)
    tangent = tuple(jnp.cos(value) for value in inputs)
    probe = jnp.linspace(-1.0, 0.8, 66).reshape(11, 2, 3)
    width_hz, path_m, radiance = 2e3, 8e13, 1e-17
    extinction_hz_m = np.sqrt(2 * np.pi) * width_hz / path_m

    def derivatives(renderer, **kwargs):
        @jax.jit
        def render(nu, offset, sigma, extinction, emissivity, depth, boundary):
            return renderer(
                nu * width_hz, offset * width_hz, sigma * width_hz,
                extinction * extinction_hz_m, emissivity * (radiance * extinction_hz_m),
                depth * path_m, intensity_in=boundary * radiance, channel_batch_size=4, **kwargs,
            ) / radiance

        value, jvp = jax.jvp(render, inputs, tangent)
        return value, jvp, *jax.vjp(render, *inputs)[1](probe)

    expected = derivatives(render_gaussian_spectrum)
    actual = derivatives(grouped_spectrum, depth_group=group)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=2e-12, atol=3e-14)


def test_grouped_thick_order_and_transparent_emission(grouped_spectrum):
    """A huge far-cell depth leaves the foreground attenuation intact."""
    frequencies = jnp.array([0.0])
    path = jnp.ones(3)
    opacity = np.sqrt(2 * np.pi) * jnp.array([1e17, 0.97, 0.0])
    emission = np.sqrt(2 * np.pi) * jnp.array([2e17, 0.0, 0.25])
    ordered = grouped_spectrum(
        frequencies, 0.0, 1.0, opacity, emission, path, intensity_in=0.04, depth_group=3,
    )
    reversed_order = grouped_spectrum(
        frequencies, 0.0, 1.0, opacity[::-1], emission[::-1], path,
        intensity_in=0.04, depth_group=3,
    )
    np.testing.assert_allclose(ordered, [2.0 * np.exp(-0.97) + 0.25], rtol=2e-15, atol=0)
    np.testing.assert_allclose(reversed_order, [2.0], rtol=2e-15, atol=0)


def test_grouped_wings_and_vacuum(grouped_spectrum):
    offsets = np.array([-20.0, 0.0, 20.0], dtype=np.float32)
    incident = jnp.array([0.0, 0.03, 0.0], dtype=jnp.float64)
    width = np.float32(1.0)
    lengths = jnp.array([0.0, 1e3, 0.0])
    opacity = np.float64(2.0)
    actual = grouped_spectrum(
        offsets, np.float32(0.0), width, opacity, 1.0, lengths, intensity_in=incident, depth_group=2,
    )
    profile = np.exp(-0.5 * offsets.astype(np.float64)**2) / np.sqrt(2 * np.pi)
    tau = 2e3 * profile
    np.testing.assert_allclose(
        actual, incident * np.exp(-tau) - 0.5 * np.expm1(-tau), rtol=5e-14, atol=0,
    )
    vacuum = grouped_spectrum(
        offsets, 0.0, width, 0.0, 0.0, lengths, intensity_in=incident, depth_group=2,
    )
    np.testing.assert_array_equal(vacuum, incident)


def test_grouped_invalid_profile_is_visible_under_jit(grouped_spectrum):
    @jax.jit
    def render(center, width, lengths):
        return grouped_spectrum(jnp.array([0.0]), center, width, 0.0, 0.0, lengths, depth_group=2)

    center = jnp.array([[0.0], [0.0], [jnp.inf], [0.0]])
    width = jnp.array([[0.0], [1.0], [1.0], [1.0]])
    lengths = jnp.array([[1.0], [-1.0], [1.0], [1.0]])
    np.testing.assert_array_equal(render(center, width, lengths), [[np.nan, np.nan, np.nan, 0.0]])

    with pytest.raises(ValueError, match="must be positive"):
        grouped_spectrum(jnp.array([0.0]), 0.0, 1.0, 0.0, 0.0, 1.0, depth_group=0)
