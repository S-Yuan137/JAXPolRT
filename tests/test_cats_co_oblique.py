"""Independent integration checks for arbitrary-direction target chords."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import exprel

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


@pytest.mark.parametrize(("layout", "limit"), [
    ("explicit", 7), ("streamed", 7), ("grouped", 21), ("grouped", 3),
])
def test_oblique_volume_transport_matches_resolved_chord_integrals(monkeypatch, layout, limit):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_grid import chord_rule, paths_for

    shape = (2, 3, 4)
    count = int(np.prod(shape))
    # The mixed rule has 1, 9, and 63 real chords per direction. This
    # exercises direction padding as well as a partial parallel chord tile.
    directions = np.array([[0., -1., 0.], [.6, 0., -.8], [2., -3., 5.]])
    angular_weights = np.array([.18, .29, .53])
    spacing = np.array([1/2, 1/3, 1/4])
    angles, weights, rays = paths_for(shape, spacing, directions, angular_weights, 3)
    rules = [chord_rule(spacing, direction, 3) for direction in directions]
    entries, chords, _ = [np.concatenate(part) for part in zip(*rules, strict=True)]
    cells = np.indices(shape).reshape(3, -1).T
    midpoint = (cells + entries[:, None, :]) * spacing + .5 * chords[:, None, None] * angles[:, None, :]
    direct = trace_cartesian_rays(shape, spacing, midpoint, angles[:, None, :])
    # Check the complete cell ordering as well as lengths. A uniform
    # absorber on its own cannot detect a permutation of upstream cells.
    for q, cell in np.ndindex(len(angles), count):
        first = rays.length[q, cell] > 0
        second = direct.length[q, cell] > 64 * np.finfo(float).eps
        np.testing.assert_array_equal(rays.cell_index[q, cell, first], direct.cell_index[q, cell, second])
        np.testing.assert_allclose(rays.length[q, cell, first], direct.length[q, cell, second],
                                   rtol=0, atol=8e-15)
    transport = ((angles, weights, rays) if layout == "explicit" else
                 paths_for(shape, spacing, directions, angular_weights, 3, compact=True, grouped=layout == "grouped"))
    offsets = np.linspace(-8., 8., 25)
    width = np.linspace(.9, 1.2, count)
    velocity = (cells - np.asarray(shape) / 2) * [.45, -.25, .6]
    dispersion = np.array([.04, .01, .09])
    density = np.linspace(0., 17., count) * np.sqrt(2 * np.pi)
    source = .64
    spectral_weights = np.full(offsets.shape, offsets[1] - offsets[0])
    spectral_weights[[0, -1]] *= .5

    # A spatially constant source function and nonuniform opacity have
    # an exact occupation in terms of transmission along the whole chord.
    shifted = offsets - (angles @ velocity.T)[..., None]
    sigma = np.sqrt(width[None, :]**2 + angles**2 @ dispersion[:, None])[..., None]
    profile = np.exp(-.5 * (shifted / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
    integrated_profile = profile * spectral_weights
    exact_coverage = integrated_profile.sum(axis=-1)
    sample_weights = integrated_profile / exact_coverage[..., None]
    opacity = density[None, :, None] * profile
    segment_tau = direct.length[..., None] * opacity[np.arange(len(angles))[:, None, None], direct.cell_index]
    upstream = segment_tau[:, :, 1:].sum(axis=2)
    target_tau = 2 * segment_tau[:, :, 0]
    attenuation = np.exp(-upstream) * exprel(-target_tau)
    derivative = np.exp(-upstream - target_tau) - (1 + upstream) * attenuation
    transmission, slope = [weights @ (sample_weights * value).sum(axis=-1).mean(axis=-1)
                           for value in (attenuation, derivative)]
    reference = (source + (1 - source) * transmission, (1 - source) * slope)

    def forward(s):
        angles, weights, paths = jax.tree.map(jnp.asarray, transport)
        concentration = jnp.asarray(density)[:, None] * s
        exchange, lo, hi, valid = cartesian_excitation_transport(
            jnp.asarray(offsets), angles, weights, paths, jnp.asarray(width), jnp.asarray(velocity),
            jnp.asarray(dispersion), concentration, jnp.ones(1), active_profiles=jnp.ones(count, dtype=bool),
            ray_batch_size=limit, spectral_batch_size=13, grid_shape=shape,
        )
        value = exchange(jnp.full_like(concentration, source), jnp.ones_like(concentration), total_occupation=True)
        coverage_valid = (jnp.abs(lo - exact_coverage.min()) < 1e-12) & (jnp.abs(hi - exact_coverage.max()) < 1e-12)
        return jnp.where(valid & coverage_valid, value.mean(), jnp.nan)

    result = jax.jvp(jax.jit(forward), (1.,), (1.,))
    np.testing.assert_allclose(result, reference, rtol=3e-12, atol=0)
    np.testing.assert_allclose(jax.jit(jax.grad(forward))(1.), reference[1], rtol=3e-12, atol=0)


def test_compact_target_order_preserves_cellwise_exchange_and_ad(monkeypatch):
    """Partial tiles, narrow offsets and nonuniform populations reveal misplaced targets."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_grid import paths_for
    from jaxpolrt.nonlocal_transport import _upstream_order

    shape = (5, 6, 7)
    n = int(np.prod(shape))
    batch = 13
    directions = np.array([[1., -2., 0.], [-2., 1., 3.]])
    rule = (shape, (.3, .2, .4), directions, np.array([.4, .6]), 2)
    geometry = paths_for(*rule, compact=True)
    angles, weights, paths = jax.tree.map(jnp.asarray, geometry)
    paths = paths._replace(offsets=paths.offsets.astype(jnp.int8))
    grouped = jax.tree.map(jnp.asarray, paths_for(*rule, compact=True, grouped=True))
    assert np.any(np.asarray(grouped[2].probabilities) == 0)  # mixed chord counts

    # Count steps with any live lane. Grouped blocks scan up to four chords
    # together. Match the repeated valid geometry at zero probability.
    _, _, explicit = paths_for(*rule)
    live = explicit.length[..., 1:] > 0

    def work(mask):
        padded = np.pad(mask, ((0, 0), (0, -n % batch), (0, 0)), mode="edge")
        return padded.reshape(-1, batch, mask.shape[-1]).any(axis=1).sum()

    def check_order(templates, mask):
        order = np.asarray(jax.vmap(lambda chord: _upstream_order(shape, chord))(templates))
        np.testing.assert_array_equal(np.sort(order), np.broadcast_to(np.arange(n), order.shape))
        assert work(np.take_along_axis(mask, order[..., None], axis=1)) < work(mask)

    check_order(paths, live)
    # Union the four-chord masks before counting the steps in each tile.
    probability = np.asarray(grouped[2].probabilities)
    counts = np.count_nonzero(probability, axis=1)
    starts = np.cumsum(counts) - counts
    rank = np.arange(probability.shape[1])
    rows = starts[:, None] + np.where(probability > 0, rank, 0)
    blocks = live[rows].reshape(len(directions), -1, 4, n, live.shape[-1]).any(axis=2)
    # Put the chord block axis next to the segment axis for a common sort.
    check_order(grouped[2], blocks.swapaxes(1, 2).reshape(len(directions), n, -1))

    cells = jnp.arange(n, dtype=jnp.float64)
    upper = (.1 + .03 * jnp.cos(cells))[:, None]
    gas = (cells % 7 != 0) & (cells != n - 1)
    density = jnp.stack((cells / n, 1 + 10 * cells / n), axis=1) * gas[:, None]
    probe = jnp.sin(cells[:, None] + jnp.arange(2))

    def evaluate(rays, tile):
        def transfer(alpha):
            exchange, lo, hi, valid = cartesian_excitation_transport(
                jnp.linspace(-5., 5., 11), *rays,
                1 + cells / n, jnp.sin(cells[:, None] + jnp.arange(3)), None,
                alpha, jnp.array([.05, .12]), active_profiles=gas,
                ray_batch_size=tile, spectral_batch_size=6, grid_shape=shape,
            )
            return exchange(upper, 1 - 2 * upper), (lo, hi, valid)

        @jax.jit
        def derivatives(alpha):
            value, tangent, coverage = jax.jvp(transfer, (alpha,), (probe * gas[:, None],), has_aux=True)
            adjoint = jax.grad(lambda a: sum((x * probe).sum() for x in transfer(a)[0]))(alpha)
            return value, tangent, adjoint, coverage

        return jax.tree.leaves(derivatives(density))

    # One ungrouped tile retains natural XYZ order with no inverse scatter.
    compact = (angles, weights, paths)
    natural = evaluate(compact, n)
    # A non-divisible limit still packs 13 targets per four-chord tile.
    for rays, limit in ((compact, batch), (grouped, 4 * batch + 1)):
        for tiled, expected in zip(evaluate(rays, limit), natural, strict=True):
            np.testing.assert_allclose(tiled, expected, rtol=3e-12, atol=2e-14, equal_nan=False)


def test_chord_tiles_respect_ray_budget():
    from jaxpolrt.nonlocal_transport import _ray_tile_shape

    for cells in (1, 7, 512):
        for count in (1, 2, 3, 28, 63):
            for limit in (1, 2, 3, 4, 7, 53, 64):
                targets, chords = _ray_tile_shape(cells, count, limit)
                assert 1 <= targets <= cells
                assert 1 <= chords <= min(4, count)
                assert targets * chords <= limit
                if count == 1:
                    assert targets == min(cells, limit)
    assert _ray_tile_shape(512, 28, 64) == (16, 4)
