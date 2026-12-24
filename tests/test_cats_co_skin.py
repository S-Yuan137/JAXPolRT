"""M23 surface resolution and opacity response through the scalar line solver."""

from pathlib import Path

import jax
import numpy as np

from jaxpolrt import render_gaussian_line


def test_nonuniform_source_and_jvp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_depth import SLAB
    from benchmarks.cats_co_skin_control import INCIDENT, control, grids, layers

    rows = control(extra_grids=SLAB)["parent_depths"]
    rays = []
    expected = []
    for depth, entry in rows.items():
        for name, edges in grids(int(depth), extra_grids=SLAB):
            rays.append(layers(edges))
            expected.append(entry[name]["values"])
        # Isolate spatial convergence from agreement on a given discrete mesh.
        trial = entry["adaptive"]
        assert trial["cells"] == entry["tau6"]["cells"] == entry["deep16"]["cells"]
        np.testing.assert_array_less(trial["error_percent"], [1., 3.])
        for name in ("log2", "log4"):
            np.testing.assert_allclose(entry[name]["values"], entry["exact"], rtol=0.01, atol=0)

    # Freeze all cuts before taking the derivative. Batch the rays far to near
    # with zero path length in unused cells. A 1 Hz Gaussian at line centre
    # with integrated opacity s sqrt(2 pi) gives optical depth s * width.
    size = max(len(width) for width, _ in rays)
    widths, source = np.stack([
        np.pad(ray, ((0, 0), (0, size - len(ray[0]))))[:, ::-1] for ray in rays
    ], axis=1)

    def solve(scale):
        opacity = scale * np.sqrt(2 * np.pi)
        return render_gaussian_line(
            0., 0., 1., opacity, opacity * source, widths, intensity_in=INCIDENT,
        )

    intensity, response = jax.jvp(solve, (1.,), (1.,))
    np.testing.assert_allclose(np.stack([intensity, response], axis=1), expected, rtol=2e-12, atol=0)


def test_translated_rays_preserve_oblique_transport_and_ad(monkeypatch):
    """Unequal cell sizes and independent material per plane, including partial tiles."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import jax.numpy as jnp

    from benchmarks.cats_co_p0_grid import paths_for
    from jaxpolrt.nonlocal_transport import cartesian_excitation_transport

    edges = ([0, .03, .6, 1], [0, .1, .85, 1], [0, .08, 1])
    shape = (3, 3, 2)
    cells = np.prod(shape)
    directions, weights, full = paths_for(edges, 4)
    _, _, packed = paths_for(edges, 4, compact=True)
    packed = jax.tree.map(jnp.asarray, packed)
    assert packed.valid(shape, jnp.asarray(directions))
    assert not packed._replace(stride=-packed.stride).valid(shape, jnp.asarray(directions))
    repeated = packed.cell_index.at[0, 0, 0].set(packed.cell_index[0, 1, 0])
    assert not packed._replace(cell_index=repeated).valid(shape, jnp.asarray(directions))

    velocity = jnp.linspace(-1., 1., cells * 3).reshape(cells, 3)
    population = jnp.linspace(.02, .1, cells)[:, None]
    alpha = jnp.linspace(.1, 32., cells)[:, None]
    probe = jnp.cos(jnp.arange(cells))[:, None]

    def evaluate(paths, opacity):
        exchange, *_ = cartesian_excitation_transport(
            jnp.linspace(-6., 6., 17), jnp.asarray(directions), jnp.asarray(weights), paths,
            jnp.ones(cells), velocity, None, opacity, jnp.array([.2]),
            active_profiles=jnp.ones(cells, dtype=bool), ray_batch_size=7, spectral_batch_size=9,
        )
        return exchange(population, 1 - population, total_occupation=True)

    def responses(paths):
        def radiation(a):
            return evaluate(paths, a)

        value, tangent = jax.jvp(radiation, (alpha,), (probe,))
        adjoint = jax.grad(lambda a: (radiation(a) * probe).sum())(alpha)
        return value, tangent, adjoint

    run = jax.jit(responses)
    reference = run(jax.tree.map(jnp.asarray, full))
    for result, expected in zip(run(packed), reference, strict=True):
        np.testing.assert_allclose(result, expected, rtol=2e-12, atol=1e-14)


def test_ordering_and_mean_source_error_in_optical_depth():
    """Equal column can preserve attenuation while changing emission and its JVP."""
    a = np.array([.002, .6, .6, .6, 5.])
    b = np.array([.006, 1.4, 1.4, 1.4, 2.])
    foreground = np.array([0., .3, 1., 3., 6.])
    sa, sb = .2, 1.
    mean = (a * sa + b * sb) / (a + b)
    widths = np.stack([np.stack([b, a, foreground]), np.stack([a, b, foreground]),
                       np.stack([a + b, np.zeros_like(a), foreground])], axis=0).swapaxes(-2, -1)
    source = np.stack([np.stack([np.full_like(a, sb), np.full_like(a, sa), mean]),
                       np.stack([np.full_like(a, sa), np.full_like(a, sb), mean]),
                       np.stack([mean, np.zeros_like(a), mean])], axis=0).swapaxes(-2, -1)

    def solve(scale):
        alpha = scale * np.sqrt(2 * np.pi)
        return render_gaussian_line(0., 0., 1., alpha, alpha * source, widths, intensity_in=.1)

    w, dw = map(np.asarray, jax.jvp(solve, (1.,), (1.,)))
    ta, tb, tf = np.exp(-a), np.exp(-b), np.exp(-foreground)
    ea, eb = -np.expm1(-a), -np.expm1(-b)
    signed = (sa - sb) * tf
    np.testing.assert_allclose(w[0] - w[1], signed * ea * eb, atol=5e-16, rtol=1e-10)
    swap_derivative = signed * (a * ta * eb + b * tb * ea - foreground * ea * eb)
    np.testing.assert_allclose(dw[0] - dw[1], swap_derivative, atol=5e-16, rtol=1e-10)

    # Apply the covariance bound to the observer-facing low source followed
    # by the high source. The shared foreground attenuates the local defect.
    h = a + b
    amplitude = sb - sa
    value_bound = tf * h * amplitude * -np.expm1(-h) / 4
    locations = np.stack([np.zeros_like(h), h, np.clip(2 - foreground, 0, h)])
    kernel = np.exp(-locations) * (1 - foreground - locations)
    tangent_bound = tf * h * amplitude * np.ptp(kernel, axis=0) / 4
    np.testing.assert_array_less(np.abs(w[0] - w[2]), value_bound)
    np.testing.assert_array_less(np.abs(dw[0] - dw[2]), tangent_bound)
    assert np.all(w[0] < w[2])
    assert dw[0, 0] < dw[2, 0] and dw[0, -1] > dw[2, -1]
