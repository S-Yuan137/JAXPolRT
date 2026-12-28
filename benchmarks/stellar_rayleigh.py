"""Audit the first and subsequent interactions of one embedded star in a unit cube."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from benchmarks.aligned_deposition import directions
from benchmarks.cats_camera_cost import measure
from benchmarks.gaussian_cylinder import CAMERA_DIRECTION, angular_rule, camera_paths
from benchmarks.stellar_heating import material
from jaxpolrt import (
    cell_center_ray_paths,
    render_rayleigh_cartesian,
    solve_rayleigh_cartesian,
    trace_cartesian_rays,
)
from jaxpolrt.nonlocal_transport import _attenuation

PACK = (np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2]))
PI4 = 4 * np.pi


def projector(d):
    return np.eye(3) - d[..., :, None] * d[..., None, :]


def geometry(n, star, count):
    if star.shape != (3,) or not np.all((star > 0) & (star < 1)):
        raise ValueError("expected one strictly interior source")
    if count <= 0 or count % 2:
        raise ValueError("positive even launch count required")
    d = directions(count)
    ids, ds = trace_cartesian_rays((n,) * 3, 1 / n, star, -d)
    if np.unique(ids[ds > 0]).size != n**3:
        raise ValueError("incomplete stellar coverage")
    packed = projector(d)[:, PACK[0], PACK[1]] / (2 * PI4 * count)
    pads = ((0, 0), (0, 3 * n - ids.shape[1]))
    return np.pad(ids, pads), np.pad(ds, pads), packed


def forward(n, angular, paths, camera, rho, rays, p):
    power, ka, ks = jnp.exp(p)
    a, s = rho * ka, rho * ks
    ids, ds, packed = rays
    tau = (a + s).ravel()[ids] * ds
    upstream = jnp.pad(jnp.cumsum(tau[:, :-1], 1), ((0, 0), (1, 0)))
    length = ds * jnp.exp(-upstream) * _attenuation(tau)[1]
    cells = jnp.zeros((n**3, 6)).at[ids].add(length[..., None] * packed[:, None])
    direct = cells.reshape((n, n, n, 6)) * power * n**3
    flux = PI4 * direct[..., :3].sum(-1)
    budget = jnp.stack(((a * flux).mean(), (s * flux).mean(), power * jnp.exp(-tau.sum(1)).mean()))
    solution = solve_rayleigh_cartesian(a, s, 0.0, *angular, paths, direct_moments=direct, tol=1e-11)

    def image(m):
        return render_rayleigh_cartesian(a, s, 0.0, m, CAMERA_DIRECTION, camera)

    valid = (
        jnp.all(jnp.isfinite(p)) & jnp.all(jnp.isfinite(jnp.exp(p))) & jnp.all(jnp.isfinite(rho) & (rho >= 0))
    )
    return tuple(
        jnp.where(valid, x, jnp.nan)
        for x in (
            image(solution.moments),
            image(direct),
            budget,
            solution.moments,
            direct,
            solution.relative_residual,
        )
    )


def segments(n, origin, d, extinction):
    """Independent plane crossings, midpoint voxel indices and transmission losses."""
    planes = np.arange(n + 1)[:, None, None] / n - origin
    with np.errstate(divide="ignore", invalid="ignore"):
        times = np.where(d == 0, np.inf, planes / d)
    end = np.where(times[0] > 0, times[0], times[-1]).min(-1)
    edges = np.sort(np.clip(times.transpose(1, 0, 2).reshape(len(d), -1), 0, end[:, None]), axis=1)
    edges = np.pad(edges, ((0, 0), (1, 0)))
    mid = (edges[:, 1:] + edges[:, :-1]) / 2
    ijk = np.clip(((origin.reshape(-1, 1, 3) + mid[..., None] * d[:, None]) * n).astype(int), 0, n - 1)
    ids = np.ravel_multi_index(ijk.transpose(2, 0, 1), (n,) * 3)
    tau = extinction.ravel()[ids] * np.diff(edges)
    transmission = np.exp(-np.pad(tau.cumsum(1), ((0, 0), (1, 0)), constant_values=0))
    return ids, -np.diff(transmission), transmission[:, -1]


def reference_direct(n, star, count, extinction, phase=0.0):
    result = np.zeros((n**3, 3, 3))
    escape = 0.0
    for d in np.array_split(directions(count, phase), max(1, count // 4096)):
        ids, loss, through = segments(n, star, d, extinction)
        live = loss > 0
        np.add.at(result, ids[live], loss[live, None, None] * projector(d)[np.where(live)[0]])
        escape += through.sum()
    return result * n**3 / (2 * PI4 * count * extinction.reshape(-1, 1, 1)), escape / count


def reference(n, angular, extinction, albedo, direct):
    centres = (np.indices((n,) * 3).reshape(3, -1).T + 0.5) / n
    d = angular[0]
    ids, loss, _ = segments(n, np.tile(centres, (len(d), 1)), np.repeat(-d, n**3, axis=0), extinction)
    rows = np.broadcast_to(np.arange(len(ids))[:, None], ids.shape)
    live = loss > 0
    transport = csr_matrix((loss[live], (rows[live], ids[live])), shape=(len(ids), n**3))
    return iterate(n, angular, extinction, albedo, direct, transport)


def iterate(n, angular, extinction, albedo, direct, transport):
    """Apply a directional source-function response and render the converged field."""
    d, w = angular
    proj = projector(d)[:, None]
    m = direct
    for _ in range(120):
        incoming = (transport @ m.reshape(-1, 9)).reshape(len(d), -1, 3, 3)
        updated = direct + 1.5 * albedo * np.einsum("a,acij->cij", w / PI4, proj @ incoming @ proj)
        if np.max(abs(updated - m)) < 1e-13:
            break
        m = updated
    else:
        raise RuntimeError("reference iteration failed")
    sky = np.zeros((n, n, 2, 2))
    for k in range(n):
        t = np.exp(-extinction[:, :, k] / n)
        local = updated.reshape(n, n, n, 3, 3)[:, :, k, :2, :2]
        sky = t[..., None, None] * sky + 1.5 * albedo * (1 - t[..., None, None]) * local
    return np.stack(
        (
            sky.trace(axis1=-1, axis2=-2),
            sky[..., 0, 0] - sky[..., 1, 1],
            2 * sky[..., 0, 1],
            np.zeros((n, n)),
        ),
        -1,
    )


def escape(n, angular, extinction, scattering, m, order):
    """Integrate the attenuated diffuse emissivity over subcell launch positions."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    xyz = np.array(np.meshgrid(*([np.arange(order)] * 3))).reshape(3, -1).T
    origin = (np.indices((n,) * 3).reshape(3, -1).T[:, None] + (nodes[xyz] + 1) / 2) / n
    volume = weights[xyz].prod(1) / (8 * n**3)
    total = 0.0
    # Both grids resolve exactly the same eight homogeneous octants.
    coarse = extinction[:: n // 2, :: n // 2, :: n // 2]
    np.testing.assert_array_equal(extinction, np.kron(coarse, np.ones((n // 2,) * 3)))
    start = origin.reshape(-1, 3)
    for d, w in zip(*angular, strict=True):
        _, _, out = segments(2, start, np.broadcast_to(d, start.shape), coarse)
        intensity = 1.5 * scattering.ravel() * np.einsum("cij,ij->c", m, projector(d))
        total += w * intensity @ (out.reshape(n**3, -1) @ volume)
    return total


def peak(x):
    return np.max(abs(x), axis=(0, 1))[:3]


def gradients(solve, rays, p, n):
    def image(r, q):
        return solve(r, q)[0]

    v = jnp.ones(3)
    jvp, _ = measure("jvp", lambda r, q, v: jax.jvp(lambda x: image(r, x), (q,), (v,))[1], (rays, p, v), 4)
    weights = jnp.asarray(np.random.default_rng(44).normal(size=(n, n, 4)))
    vjp, _ = measure("vjp", lambda r, q, w: jax.vjp(lambda x: image(r, x), q)[1](w)[0], (rays, p, weights), 4)
    return jvp, vjp, weights


def check_gradients(ops, exe, rays, p):
    jvp, vjp, weights = ops
    reverse = np.asarray(vjp(rays, p, weights))
    for i, d in enumerate(np.eye(3)):
        tangent = np.asarray(jvp(rays, p, d))
        step = 1e-4
        plus, minus = (np.asarray(exe(rays, p + h * d)[0]) for h in (step, -step))
        fd = (plus - minus) / (2 * step)
        error = peak(fd - tangent) / peak(fd)
        assert np.all(tangent[..., 3] == 0) and np.all(fd[..., 3] == 0)
        products = tangent * np.asarray(weights)
        gap = abs(products.sum() - reverse[i]) / abs(products).sum()
        print(("log L", "log absorption", "log scattering")[i], error, gap)
        assert error.max() < 2e-5 and gap < 1e-7


def run(n):
    start = perf_counter()
    angular = angular_rule(4, 8)
    d, w = angular
    np.testing.assert_allclose(d.T @ (w[:, None] * d), PI4 * np.eye(3) / 3, atol=2e-14)
    paths = cell_center_ray_paths((n,) * 3, 1 / n, angular[0])
    camera = camera_paths((n,) * 3, 1 / n)
    rho = material(n, np.zeros(3))[0] * 1e16 / 3
    count = 8192 if n == 4 else 32768
    star = np.array([0.385, 0.375, 0.375])
    rays = geometry(n, star, count)
    print(n, "prep_s MiB", perf_counter() - start, sum(x.nbytes for x in (*paths, *rays)) / 2**20)

    def solve(rays, p):
        return forward(n, angular, paths, camera, rho, rays, p)

    p = jnp.log(jnp.array([1.0, 2.0, 6.0]))
    exe, _ = measure("forward", solve, (rays, p), 4)
    assert np.isnan(exe(rays, p.at[0].set(jnp.nan))[0]).all()
    ops = gradients(solve, rays, p, n)
    for pos, depth in [(star, 8.0), (np.array([0.96, 0.32, 0.54]), 0.25)]:
        rays = geometry(n, pos, count)
        p = np.log([1.0, depth / 4, 3 * depth / 4])
        image, first, budget, m, direct, res = map(np.asarray, exe(rays, p))
        print("depth", depth, "budget", budget, "res", res)
        np.testing.assert_allclose(budget.sum(), 1, atol=2e-12, rtol=0)
        extinction = rho * depth
        ref, through = reference_direct(n, pos, count, extinction)
        np.testing.assert_allclose(ref[:, PACK[0], PACK[1]], direct.reshape(-1, 6), atol=2e-13, rtol=0)
        np.testing.assert_allclose(through, budget[-1], atol=1e-13, rtol=0)
        exact = reference(n, angular, extinction, 0.75, ref)
        check_gradients(ops, exe, rays, p)
        assert np.all(image[..., 3] == 0)
        print("same", peak(image - exact) / peak(exact), "higher orders", peak(image - first) / peak(image))
        np.testing.assert_allclose(image, exact, atol=2e-10, rtol=0)
        # A scalar deposit cannot distinguish the directions inside the source voxel.
        displacement = (np.indices((n,) * 3).reshape(3, -1).T + 0.5) / n - pos
        unit = displacement / np.linalg.norm(displacement, axis=1, keepdims=True)
        radial = projector(unit) * ref.trace(axis1=1, axis2=2)[:, None, None] / 2
        shortcut = reference(n, angular, extinction, 0.75, radial)
        print("same power radial shortcut", peak(shortcut - exact) / peak(exact))
        fine, _ = reference_direct(n, pos, 4 * count, extinction, 0.47)
        finer = reference(n, angular, extinction, 0.75, fine)
        high = reference(n, angular_rule(6, 12), extinction, 0.75, fine)
        print("launch", peak(image - finer) / peak(high), "angle", peak(finer - high) / peak(high))
        if depth > 1:
            highest = reference(n, angular_rule(8, 16), extinction, 0.75, fine)
            print("72 to 128 angles", peak(high - highest) / peak(highest))
        diffuse_abs = PI4 * np.mean(extinction / 4 * (m - direct)[..., :3].sum(-1))
        full = m.reshape(-1, 6)[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        for order in (4, 6):
            out = escape(n, angular, extinction, 0.75 * extinction, full, order)
            print(order, "diffuse_abs escape defect", diffuse_abs, out, diffuse_abs + out - budget[1])


if __name__ == "__main__":
    if not jax.config.x64_enabled:
        raise RuntimeError("Use JAX_ENABLE_X64=1 for this reference check")
    for pos, count in (([0.0, 0.3, 0.5], 64), ([0.5] * 3, 2), ([0.5] * 3, 3)):
        with np.testing.assert_raises(ValueError):
            geometry(4, np.asarray(pos), count)
    for n in (4, 8):
        run(n)
