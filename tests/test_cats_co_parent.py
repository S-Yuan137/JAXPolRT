"""Single-parent reference with exact transfer through two distinct gas layers."""

from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from scipy.constants import c, h, k
from scipy.optimize import brentq
from scipy.special import exprel


@pytest.mark.parametrize("two_phase", [False, True])
def test_parent_slab(monkeypatch, two_phase):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_grid import paths_for
    from benchmarks.cats_co_parent import HYDROGEN_MASS, material, solve, validate

    nu, a, mass = 115e9, 7e-8, 4.65e-26
    gap = h * nu / k
    up, low = np.array([1]), np.array([0])
    partners = [SimpleNamespace(lamda_id=i, upper=up, lower=low, temperature_k=np.array([5., 25.]),
                                downward_m3_s=np.array([[rate, 2 * rate]]))
                for i, rate in ((2, 1e-16), (3, 3e-16))]
    cat = SimpleNamespace(frequency_hz=np.array([nu]), einstein_a_s=np.array([a]),
                          energies_k=np.array([0., gap]), weights=np.array([1., 3.]),
                          upper=up, lower=low, partners=partners, mass_kg=mass)
    density = np.array([2e8, 1.1e9 if two_phase else 2e8])
    temperature = np.array([10., 21. if two_phase else 10.])
    speed = np.array([0., 165. if two_phase else 0.])
    dx = 4e14
    velocity = np.zeros((2, 2, 2, 3))
    velocity[..., 2] = speed
    gas = dict(density=np.broadcast_to(density, (2, 2, 2)) * (2.8 * HYDROGEN_MASS),
               gas_temperature_k=np.broadcast_to(temperature, (2, 2, 2)), velocity=velocity,
               velocity_variance_m2_s2=np.zeros_like(velocity), cell_size_m=dx)
    rays = paths_for((2,) * 3, (dx,) * 3, np.array([[0., 0., 1.], [0., 0., -1.]]), [.5, .5], 1)
    with jax.enable_x64():
        f, diag = jax.jit(lambda gas, rays, data: solve(cat, 1., gas, rays, data))(gas, rays, material(cat, gas)[:5])
    validate(diag)

    # Integrate over both layers at once. Common source and identical
    # intrinsic emission/absorption profiles allow exact telescoping.
    down = density * 1.1e-16 * (1 + (temperature - 5) / 20)
    upward = 3 * down * np.exp(-gap / temperature)
    bath = 1 / np.expm1(gap / 2.725)
    channels = np.linspace(-2100., 2100., 65)
    width = np.sqrt(k * temperature / mass + 85.**2)
    profiles = np.exp(-.5 * ((channels[:, None] - speed) / width)**2) / (np.sqrt(2 * np.pi) * width)
    profile = profiles @ density / density.sum()
    assert abs(np.trapezoid(profile, channels) - 1) < 1e-10
    column = 1e-4 * density.sum() * dx
    depth = column * a * (c / nu)**3 / (8 * np.pi) * profile

    def balance(x):
        escape = np.trapezoid(profile * exprel(-depth * (3 - 4 * x)), channels)
        collisions = density @ ((1 - x) * upward - x * down) / density.sum()
        return collisions + a * escape * ((3 - 4 * x) * bath - x)

    expected = brentq(balance, 0, .75)
    np.testing.assert_allclose(f[0, 0, 0], [1 - expected, expected], rtol=2e-9)
