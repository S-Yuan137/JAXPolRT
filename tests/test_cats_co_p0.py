"""M23 uniform-cube reference and JVP through the actual excitation transport."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt.nonlocal_transport import cartesian_excitation_transport


def test_co_cell_quadrature_transmission_and_jvp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_p0_control import cube_edges, ray_average, volume_reference
    from benchmarks.cats_co_p0_grid import paths_for

    tau = 40.
    edges = cube_edges(tau, surface=True)
    widths = np.diff(edges)
    volume = np.einsum("i,j,k->ijk", widths, widths, widths).ravel()
    directions, weights, paths = paths_for((edges,) * 3, 4)
    # Profile-average a unit-width absorbing line in an isotropic unit bath.
    x = np.linspace(-6., 6., 25)
    phi = np.exp(-x**2 / 2)
    mass = phi.copy()
    mass[[0, -1]] /= 2
    mass /= mass.sum()
    nc = volume.size

    def mean(scale):
        alpha = jnp.full((nc, 1), scale * tau * np.sqrt(2 * np.pi))
        exchange, _, _, _ = cartesian_excitation_transport(
            jnp.asarray(x), jnp.asarray(directions), jnp.asarray(weights), jax.tree.map(jnp.asarray, paths),
            jnp.ones(nc), jnp.zeros((nc, 3)), None, alpha, jnp.ones(1),
            active_profiles=jnp.ones(nc, dtype=bool), ray_batch_size=32, spectral_batch_size=32,
        )
        photons = exchange(jnp.zeros_like(alpha), jnp.ones_like(alpha), total_occupation=True)
        return jnp.sum(photons[:, 0] * jnp.asarray(volume))

    value, response = jax.jvp(mean, (1.,), (1.,))
    discrete = mass @ np.stack([ray_average(t, paths.length, weights, volume) for t in tau * phi])
    np.testing.assert_allclose([value, response], discrete, rtol=2e-12, atol=0)
    np.testing.assert_allclose(jax.grad(mean)(1.), discrete[1], rtol=2e-12, atol=0)

    # Separately check spatial integration against the continuous volume law.
    # Apply the M23 1% relative target to a refined monochromatic rule.
    _, w, rays = paths_for((edges,) * 3, 32)
    refined = ray_average(tau, rays.length, w, volume)
    np.testing.assert_allclose(refined, volume_reference(tau), rtol=0.01, atol=0)


def test_oblique_paths_on_unequal_cells(monkeypatch):
    """Check every upstream crossing against the defining face intersections.

    In particular, an offset chord need not pass through the target centre.
    Its upstream half as stored by the solver is half of the *whole chord*.
    """
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_p0_grid import paths_for

    edges = (np.array([0., .09, 1.]), np.array([0., .15, .7, 1.]), np.array([0., .32, 1.]))
    shape = tuple(x.size - 1 for x in edges)
    cells = np.indices(shape).reshape(3, -1)
    lower = np.stack([e[c] for c, e in zip(cells, edges)], axis=1)
    upper = np.stack([e[c + 1] for c, e in zip(cells, edges)], axis=1)
    angles, weights, paths = paths_for(edges, 4)
    np.testing.assert_allclose(weights.sum(), 1., rtol=1e-14)
    # Recover each offset independently from the quantile of the projection
    # of the four corners. Invert its CDF by bisection, not the path routine.
    for ix, d in enumerate(angles):
        normal = np.array([-d[2], 0., d[0]]) if d[0] else np.array([0., -d[2], d[1]])
        active = d != 0
        side = abs(normal[active]) * (upper - lower)[:, active]
        z = (1 + (-1)**(ix + 1) / np.sqrt(3)) / 2
        p = z**2 / 2 if ix % 4 < 2 else 1 - z**2 / 2
        a = np.zeros(len(side))
        b = side.sum(axis=1)
        for _ in range(50):
            q = (a + b) / 2
            cdf = (q**2 - (np.maximum(q[:, None] - side, 0)**2).sum(axis=1)) / (2 * side.prod(axis=1))
            a, b = np.where(cdf < p, q, a), np.where(cdf < p, b, q)
        start = (upper + lower) / 2 + ((a + b - side.sum(axis=1)) / 2)[:, None] * normal
        # Intersect the ray with every voxel in this small mesh.
        t0 = (lower[None, :, active] - start[:, None, active]) / d[active]
        t1 = (upper[None, :, active] - start[:, None, active]) / d[active]
        enter = np.minimum(t0, t1).max(axis=2)
        leave = np.maximum(t0, t1).min(axis=2)
        same_plane = cells[~active][0, :, None] == cells[~active][0, None, :]
        for target in range(len(side)):
            ids = np.flatnonzero(same_plane[target] & (leave[target] > enter[target]) & (enter[target] <= enter[target, target]))
            ids = ids[np.argsort(enter[target, ids])[::-1]]
            chord = (leave - enter)[target, ids]
            chord[0] /= 2
            valid = paths.length[ix, target] > 0
            np.testing.assert_array_equal(paths.cell_index[ix, target, valid], ids)
            np.testing.assert_allclose(paths.length[ix, target, valid], chord, atol=1e-12, rtol=0)
