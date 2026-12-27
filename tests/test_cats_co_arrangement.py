"""Which within-parent permutations preserve line response?"""

from pathlib import Path

import jax
import numpy as np

from jaxpolrt import render_gaussian_spectrum


def test_equal_mean_opacity_different_thick_response():
    # Same density and source. Offset the second Gaussian until its
    # full-path depth at the reference frequency drops from 4 to 0.04.
    offset = np.sqrt(2 * np.log(100.))
    mixed = np.array([[0., offset], [offset, 0.]])
    segregated = np.array([[0., 0.], [offset, offset]])
    channels = np.array([-1., 0., 1., offset])
    opacity = 4 * np.sqrt(2 * np.pi)

    def camera(centres, scale):
        return render_gaussian_spectrum(
            channels, centres, 1., opacity * scale, opacity * scale, np.full(2, .5),
        )

    depths = []
    for layout in (mixed, segregated):
        depth = 4 * np.exp(-.5 * (channels[:, None, None] - layout)**2).mean(axis=-1)
        depths.append(depth)
    np.testing.assert_allclose(depths[0].mean(axis=1), depths[1].mean(axis=1))
    for scale, ratio in ((1., 4.7981757317814555), (.001, 1.0019425995230273)):
        responses = []
        for layout, depth in zip((mixed, segregated), depths, strict=True):
            value, derivative = jax.jvp(lambda a: camera(layout, a), (scale,), (1.,))
            np.testing.assert_allclose(value, -np.expm1(-scale * depth), rtol=1e-13)
            np.testing.assert_allclose(derivative, depth * np.exp(-scale * depth), rtol=1e-13)
            responses.append(derivative[1].mean())
        np.testing.assert_allclose(responses[0] / responses[1], ratio, rtol=1e-13)


def test_paired_shuffle_preserves_full_parent_moments(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_arrangement import permutation, scene_fields, shuffle

    gas = scene_fields(16)
    density = gas["density"]
    cells = np.arange(density.size).reshape(density.shape)

    def blocks(values):
        return values.reshape((8, 2) * 3).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)

    for stratified in (True, False):
        indices = permutation(density, 0, stratified=stratified)
        assert np.any(indices != cells)
        np.testing.assert_array_equal(np.sort(blocks(indices)), blocks(cells))
        if stratified:
            ranks = blocks(density).argsort(axis=1).argsort(axis=1)
            strata = np.empty(density.size, dtype=int)
            strata[blocks(cells)] = ranks // 2
            np.testing.assert_array_equal(strata[indices], strata.reshape(density.shape))
        trial = shuffle(gas, indices, paired=True)

        def moments(data):
            v = data["velocity"]
            basis = [np.ones_like(density), *np.moveaxis(v, -1, 0)]
            return [blocks(data["density"] * a * b).mean(axis=1)
                    for i, a in enumerate(basis) for b in basis[:i + 1]]

        np.testing.assert_allclose(moments(trial), moments(gas), rtol=1e-12, atol=1e-28)


def test_aperture_averages_spectra_before_comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_arrangement import VELOCITY, metrics

    # Interchanging two ray spectra changes the image but leaves the
    # aperture spectrum unchanged in every channel for both observables.
    base = np.ones((2, 1, 1, 2, 1, VELOCITY.size))
    base[:, 0, 0, 0, 0] *= np.array([2., 3.])[:, None]
    result = metrics(base, base[:, :, :, ::-1])
    np.testing.assert_array_equal(result["aperture"], np.zeros((2, 1, 1)))
    for key in ("native", "integrated_map"):
        np.testing.assert_allclose(np.ravel(result[key]), 100 * np.sqrt([2/5, 8/10]))


def test_selective_gas_keeps_parent_columns_and_second_moments(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_arrangement import retain, scene_fields

    fine, parent = scene_fields(16), scene_fields(8)
    priority = parent["velocity_variance_m2_s2"].sum(axis=-1)
    selected = retain(fine, parent, priority, 128)
    rho = selected["density"]
    mass = rho.reshape((8, 2) * 3).mean(axis=(1, 3, 5))
    np.testing.assert_allclose(mass, parent["density"])
    kept = selected["velocity_variance_m2_s2"].sum(axis=-1) == 0
    assert kept.sum() == 8 * 128
    np.testing.assert_array_equal(selected["velocity"][kept], fine["velocity"][kept])
    np.testing.assert_array_equal(kept[::2, ::2, ::2], priority >= np.quantile(priority, .75))

    def moments(scene):
        v = scene["velocity"]
        return v, v**2 + scene["velocity_variance_m2_s2"]

    for values, target in zip(moments(selected), moments(parent), strict=True):
        total = (rho[..., None] * values).reshape(*(8, 2) * 3, 3).mean(axis=(1, 3, 5))
        np.testing.assert_allclose(total / mass[..., None], target, rtol=1e-12, atol=1e-11)


def test_depth_swap_is_null_only_with_matched_profile_weights(monkeypatch):
    from types import SimpleNamespace

    from scipy.constants import atomic_mass

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_arrangement import STEP, replay, shuffle

    catalog = SimpleNamespace(mass_kg=28 * atomic_mass, weights=np.array([1., 3., 5.]),
                              einstein_a_s=np.array([7e-8, 7e-7]), frequency_hz=np.array([115e9, 230e9]))
    v = np.zeros((2, 2, 2, 3))
    v[..., 2] = [-150., 150.]
    fields = dict(velocity=v, density=np.broadcast_to([1e-18, 4e-18], v.shape[:3]), cell_size_m=1e14,
                  gas_temperature_k=np.full(v.shape[:3], 10.), velocity_variance_m2_s2=np.zeros_like(v))
    fractions = np.broadcast_to([.55, .35, .1], v.shape)
    reverse = np.arange(8).reshape(v.shape[:3])[..., ::-1]

    def camera(scene):
        cube = replay(catalog, scene, fractions, np.zeros_like(fractions), axes=(2,), integrate=False)
        return np.stack((cube.real, cube.imag / STEP))

    original = camera(fields)
    scale = np.max(abs(original), axis=(2, 3, 4, 5), keepdims=True)
    assert np.all(scale > 0)
    paired = camera(shuffle(fields, reverse, paired=True))
    np.testing.assert_allclose(original / scale, paired / scale, atol=1e-14, rtol=1e-14)
    changed = camera(shuffle(fields, reverse, paired=False))
    assert np.all(np.max(abs(original - changed) / scale, axis=(1, 2, 3, 4, 5)) > .1)
