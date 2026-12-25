"""Independent integration checks for arbitrary-direction target chords."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from jaxpolrt import trace_cartesian_rays
from jaxpolrt.nonlocal_transport import cartesian_excitation_transport


def test_face_chords_recover_unit_volume_and_distance_law(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_angular_control import directional_volume
    from benchmarks.cats_co_oblique_grid import chord_rule, paths_for
    from benchmarks.cats_co_p0_control import ray_average

    spacing = np.array([.07, .7, 1.9])
    directions = np.array([[0., -1., 0.], [.6, 0., -.8], [2., -3., 5.], [-1., 1., 1.],
                           [1e-12, -1., 2.]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for direction in directions:
        points, chords, weights = chord_rule(spacing, direction, 2)
        assert np.all(np.isfinite(points))
        assert np.all(chords > 0) and np.all(weights > 0)
        np.testing.assert_allclose(weights.sum(), 1., rtol=0, atol=1e-13)
        rate = direction / spacing
        bound = 1. / np.abs(rate).max()
        distance = quad(lambda t: np.prod(1 - np.abs(rate) * t), 0., bound)[0]
        np.testing.assert_allclose(weights @ chords / 2, distance, rtol=2e-13, atol=0)
        _, angular, path = paths_for((1, 1, 1), spacing, direction[None], [1.], 16)
        for tau in (1., 9., 18.):
            weights_mean = ray_average(tau, path.length, angular, np.ones(1))
            expected = directional_volume(rate, tau / np.linalg.norm(rate))
            np.testing.assert_allclose(weights_mean, expected, rtol=2e-12, atol=0)


@pytest.mark.parametrize("shape, order, x_scale, dtype", [
    ((2, 3, 4), 1, 1., np.float64),
    ((2, 3, 4), 3, 1., np.float64),
    ((1, 1, 1), 3, 1., np.float64),
    ((2, 3, 4), 1, 1e-47, np.float32),
])
def test_oblique_template_preserves_ordered_paths(monkeypatch, shape, order, x_scale, dtype):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_grid import paths_for
    from jaxpolrt.streamed_cartesian import chord_ray_block_from_template

    count = int(np.prod(shape))
    spacing = np.array([.07, .7, 1.9])
    corner = spacing * [-1., 1., -1.]
    almost_corner = corner * [1., 1. + 4 * np.finfo(float).eps, 1.]
    directions = np.array([[0., -1., 0.], [.6, 0., -.8], [2., -3., 5.],
                           [1e-12, -1., 2.], corner, almost_corner])
    # Narrowing an extremely small cosine to FP32 can drop the sign even
    # when the ray still crosses that axis in thin cells.
    spacing[0] *= x_scale
    directions[:, 0] *= x_scale
    angular_weights = np.arange(1, len(directions) + 1, dtype=float)
    angles, weights, explicit = paths_for(shape, spacing, directions, angular_weights, order)
    compact_angles, compact_weights, template = paths_for(
        shape, spacing, directions, angular_weights, order, compact=True,
    )
    np.testing.assert_array_equal(compact_angles, angles)
    np.testing.assert_array_equal(compact_weights, weights)

    batch = 7
    starts = jnp.arange(0, count, batch, dtype=jnp.int32)

    def expand(data):
        def one_angle(chord):
            return jax.vmap(lambda start: chord_ray_block_from_template(
                shape, chord, start, batch, dtype,
            ))(starts)

        return jax.vmap(one_angle)(data)

    streamed = jax.jit(expand)(template)
    indexes = np.asarray(streamed.cell_index).reshape(len(angles), -1, streamed.length.shape[-1])
    lengths = np.asarray(streamed.length).reshape(indexes.shape)
    segments = explicit.length.shape[-1]
    # Coalesced corner hits can require the last segment to end at a
    # different face of a translated chord. Check every segment in order.
    np.testing.assert_array_equal(indexes[:, :count, :segments], explicit.cell_index)
    np.testing.assert_array_equal(lengths[:, :count, :segments] > 0, explicit.length > 0)
    np.testing.assert_allclose(lengths[:, :count, :segments], explicit.length.astype(dtype),
                               rtol=2 * np.finfo(dtype).eps, atol=8e-15)
    np.testing.assert_array_equal(indexes[:, :, segments:], 0)
    np.testing.assert_array_equal(lengths[:, :, segments:], 0)
    np.testing.assert_array_equal(indexes[:, count:], 0)
    np.testing.assert_array_equal(lengths[:, count:], 0)


@pytest.mark.parametrize("compact", [False, True], ids=["explicit", "streamed"])
def test_oblique_volume_transport_matches_resolved_chord_integrals(monkeypatch, compact):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_grid import chord_rule, paths_for
    from benchmarks.cats_co_p0_control import ray_average

    shape = (2, 3, 4)
    count = int(np.prod(shape))
    direction = np.array([2., -3., 5.]) / np.sqrt(38.)
    spacing = np.array([1/2, 1/3, 1/4])
    angles, weights, rays = paths_for(shape, spacing, direction[None], [1.], 3)
    entries, chords, _ = chord_rule(spacing, direction, 3)
    targets = np.indices(shape).reshape(3, -1).T
    midpoint = ((targets + entries[:, None, :]) * spacing
                + .5 * chords[:, None, None] * direction)
    direct = trace_cartesian_rays(shape, spacing, midpoint, direction)
    # Check the complete cell ordering as well as lengths. A uniform
    # absorber on its own cannot detect a permutation of upstream cells.
    for q, cell in np.ndindex(len(angles), count):
        first = rays.length[q, cell] > 0
        second = direct.length[q, cell] > 64 * np.finfo(float).eps
        np.testing.assert_array_equal(rays.cell_index[q, cell, first], direct.cell_index[q, cell, second])
        np.testing.assert_allclose(rays.length[q, cell, first], direct.length[q, cell, second],
                                   rtol=0, atol=8e-15)
    transport_paths = paths_for(shape, spacing, direction[None], [1.], 3, compact=True)[2] if compact else rays
    offsets = np.linspace(-6., 6., 25)
    profile = np.exp(-.5 * offsets**2)
    spectral_weights = profile.copy()
    spectral_weights[[0, -1]] *= .5
    spectral_weights /= spectral_weights.sum()
    absorption = 17.0

    def forward(s):
        density = jnp.full((count, 1), s * absorption * np.sqrt(2 * np.pi))
        exchange, lo, hi, valid = cartesian_excitation_transport(
            jnp.asarray(offsets), jnp.asarray(angles), jnp.asarray(weights),
            jax.tree.map(jnp.asarray, transport_paths), jnp.ones(count), jnp.zeros((count, 3)),
            None, density, jnp.ones(1), active_profiles=jnp.ones(count, dtype=bool),
            ray_batch_size=7, spectral_batch_size=13, grid_shape=shape,
        )
        value = exchange(jnp.zeros_like(density), jnp.ones_like(density), total_occupation=True)
        return jnp.where(valid & (lo > .99999) & (hi < 1.00001), value.mean(), jnp.nan)

    result = jax.jvp(jax.jit(forward), (1.,), (1.,))
    reference = spectral_weights @ np.stack([
        ray_average(tau, rays.length, weights, np.full(count, 1 / count))
        for tau in absorption * profile
    ])
    np.testing.assert_allclose(result, reference, rtol=3e-12, atol=0)
    np.testing.assert_allclose(jax.jit(jax.grad(forward))(1.), reference[1], rtol=3e-12, atol=0)
