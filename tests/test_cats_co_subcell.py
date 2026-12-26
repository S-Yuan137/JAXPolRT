"""Ordered child camera and matched column controls."""

from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from scipy.constants import atomic_mass


@pytest.fixture
def subcell(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import cats_co_subcell
    return cats_co_subcell


def test_child_pair_matches_ordered_replay_and_tangent(subcell):
    catalog = SimpleNamespace(mass_kg=28 * atomic_mass, weights=np.array([1., 3., 5.]),
                              einstein_a_s=np.array([7e-8, 7e-7]), frequency_hz=np.array([115e9, 230e9]))
    gas = subcell.scene_fields(4)
    f = np.broadcast_to([.55, .35, .10], (2, 2, 2, 3)).copy()
    f[1, :, 0] += [-.03, .01, .02]
    df = np.broadcast_to([-.01, .015, -.005], f.shape)
    expected = subcell.unpack(subcell.replay(catalog, gas, subcell.subdivide(f), subcell.subdivide(df)), pixels=2)
    with jax.enable_x64():
        def camera(s):
            return subcell.paired_camera(catalog, gas, f + (s - 1) * df, s)

        actual = np.stack(jax.jvp(camera, (1.,), (1.,)))
    np.testing.assert_array_less(subcell.peak_error(expected, actual), 1e-11)
    with pytest.raises(ValueError, match="twice"):
        subcell.paired_camera(catalog, gas, f[:1], 1.)


def test_column_and_shape_factorial(subcell):
    rho = np.arange(1., 9.).reshape(2, 2, 2)
    lines = np.eye(8).reshape(2, 2, 2, 8)
    values = subcell.profiles(rho[..., None] * lines, rho)
    for name in ("mass_only", "pair", "equal_weights"):
        np.testing.assert_allclose(values[name].sum(axis=(0, 3)), rho.sum(axis=0))
    for name in ("shape_only", "voxel"):
        np.testing.assert_allclose(values[name].sum(axis=-1), rho.mean())
    np.testing.assert_allclose(values["equal_weights"][0, 0, 0, [0, 4]], [1.5, 1.5])
    np.testing.assert_allclose(values["pair"][0, 0, 0, [0, 4]], [.5, 2.5])
    with pytest.raises(ValueError, match="positive"):
        subcell.profiles(lines, rho - 1)


def test_oblique_projection_has_cross_terms(subcell):
    assert subcell.projection() > 0


def test_voxel_mixture_preserves_parent_moments(subcell):
    gas = subcell.scene_fields(8)
    parent = subcell.split_fields()
    rho = gas["density"][..., None]
    v = gas["velocity"]
    moments = [rho, rho * v, rho * (gas["velocity_variance_m2_s2"] + v**2)]
    mean = parent["velocity"]
    mass = parent["density"][..., None]
    expected = [mass, mass * mean, mass * (parent["velocity_variance_m2_s2"] + mean**2)]
    for values, target in zip(moments, expected, strict=True):
        averaged = subcell.average_profiles(values, 2, 2)
        np.testing.assert_allclose(averaged, target, rtol=1e-12, atol=1e-14 * np.max(np.abs(target)))
