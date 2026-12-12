"""Finite-depth longitudinal eigenmodes, see docs/references/zeeman.md."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import render_zeeman_pattern


def test_mixed_zeeman_blocks_against_circular_modes():
    """Resolve both helicities independently, including each cell's field derivative."""
    wofz = pytest.importorskip("scipy.special").wofz
    # 66 voxel/line pairs leave padding. Reverse field polarity and straddle
    # the weak-field switch in the first line. The second splits differently.
    ray, layer = np.indices((3, 11))
    shape = ray.shape
    sigma = np.array([42e3, 53e3])
    shifts = np.array([1e10, 0.65e10])
    unit = np.sqrt(2e-5) * sigma[0] / shifts[0]
    amplitude = np.array([0, 1 - 1e-4, -1 - 1e-4, -0.3, 8, -14, 0.5, 73, -51, 0.2, 2])
    field = amplitude[(layer + 3 * ray) % shape[1]]
    pattern = shifts[:, None, None] * np.array([0., 1., -1.])[None, :, None]
    offset = np.linspace(-95e3, 95e3, 9)
    detuning = offset[:, None, None, None] - (1.4e3 * layer - 500 * ray)[..., None] - np.array([-20e3, 28e3])
    damping = np.array([0., 460.])
    length = (0.9 + 0.06 * layer) * 1e13
    strength = np.array([2.2e-9, 1.5e-9])
    nu = (110e9 + offset)[:, None, None]
    temperature = 13.
    h, c, k = 6.62607015e-34, 299792458., 1.380649e-23
    source = (2 * h * nu**3 / c**2) / np.expm1(h * nu / (k * temperature))
    incident = np.array([0.4, 0.1, -0.05, 0.02])
    weights = np.array([0.6, -0.35, 0.84, 0.73])

    def camera(b):
        result = render_zeeman_pattern(
            nu, None, sigma, strength, (unit * b[..., None]) * jnp.array([0., 0., 1.]),
            pattern, np.ones_like(pattern), temperature, length, damping_hz=damping,
            detuning_hz=detuning, stokes_in=source * incident,
        ) / source
        return jnp.sum(result @ weights), result

    # For an isothermal longitudinal field the normal modes I ± V and
    # Q + iU propagate independently. Optical depths add across layers.
    def mode(b, sign):
        scale = np.sqrt(2) * sigma
        z = (detuning - sign * unit * shifts * b[..., None] + 1j * damping) / scale
        factor = length[..., None] * strength / (np.sqrt(np.pi) * scale)
        w = wofz(z)
        tau = np.sum(factor * w, axis=(-1, -2))
        dtau = np.sum(factor * (2j / np.sqrt(np.pi) - 2 * z * w) * (-sign * unit * shifts / scale), axis=-1)
        residual = (incident[0] + sign * incident[3] - 1) * np.exp(-tau.real)
        return 1 + residual, -residual[..., None] * dtau.real, tau, dtau

    render = jax.jit(jax.value_and_grad(camera, has_aux=True))
    for b in (field, np.zeros(shape), np.full(shape, -23.)):
        (_, spectrum), gradient = render(b)
        plus, dp, tp, dtp = mode(b, 1)
        minus, dm, tm, dtm = mode(b, -1)
        linear = (incident[1] + 1j * incident[2]) * np.exp(-0.5 * (tp.conj() + tm))
        dl = -0.5 * linear[..., None] * (dtp.conj() + dtm)
        expected = np.stack([(plus + minus) / 2, linear.real, linear.imag, (plus - minus) / 2], axis=-1)
        derivative = np.stack([(dp + dm) / 2, dl.real, dl.imag, (dp - dm) / 2], axis=-1)
        np.testing.assert_allclose(spectrum, expected, rtol=1e-11, atol=2e-13)
        np.testing.assert_allclose(gradient, (derivative @ weights).sum(axis=0), rtol=2e-8, atol=5e-13)
