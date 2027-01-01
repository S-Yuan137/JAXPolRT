"""Shared through-rays for both signs of each Rayleigh ordinate."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import lsmr

from benchmarks import rayleigh_chords as old
from benchmarks import stellar_rayleigh as base
from jaxpolrt import render_rayleigh_cartesian, trace_cartesian_rays
from jaxpolrt._krylov import _solve_scattering_linear
from jaxpolrt.rayleigh_slab import _exponential_integrals

PI4 = base.PI4


def bundle(n, d, q):
    u = (np.indices((n * q, n * q)).reshape(2, -1).T + 0.5) / (n * q)
    start = np.concatenate([np.insert(u, i, float(d[i] < 0), axis=1) for i in range(3)])
    ids, ds = trace_cartesian_rays((n,) * 3, 1 / n, start, -d)
    area = np.repeat(abs(d), len(u)) / (n * q) ** 2
    i, j = np.nonzero(ds)
    # Closest relative correction constrained by volume and projected box area.
    A = csr_matrix((ds[i, j] * area[i] * n**3, (ids[i, j], i)), shape=(n**3, len(area)))
    raw = A @ np.ones(len(area))

    B = vstack((A, csr_matrix(area[None] * n)))
    change = lsmr(B, np.r_[1 - raw, 0], atol=1e-14, btol=1e-14, maxiter=3000)[0]
    volume = A @ (1 + change)
    print("coverage", n, q, abs(raw - 1).max(), abs(volume - 1).max(), change.min(), change.max())
    if (
        not np.all(np.isfinite(change))
        or abs(area @ change) > 1e-10
        or change.min() <= -1
        or abs(volume - 1).max() > 1e-10
    ):
        raise ValueError("insufficient positive coverage")
    return ids, ds, area * (1 + change)


def prepare(n, angular, _order):
    d, w = angular
    h = len(w) // 2
    if len(w) != 2 * h or not np.all(w > 0) or not np.allclose(np.linalg.norm(d, axis=1), 1):
        raise ValueError("expected positive antipodal unit rule")
    opposite = np.argmin(d[:h] @ d.T, axis=1)
    np.testing.assert_array_equal(np.sort(opposite), np.arange(h, 2 * h))
    np.testing.assert_allclose(d[opposite], -d[:h], atol=1e-14)
    np.testing.assert_allclose(w[opposite], w[:h])
    np.testing.assert_allclose(d.T @ (w[:, None] * d), PI4 * np.eye(3) / 3, atol=1e-13)
    paths = [bundle(n, v, 5 if n == 8 else 4) for v in d[:h]]
    width = max(x.shape[1] for x, _, _ in paths)

    def stack(i):
        return np.stack([np.pad(x[i], ((0, 0), (0, width - x[i].shape[1]))) for x in paths])

    return stack(0), stack(1), np.stack([p[2] for p in paths])


def solve(n, angular, camera, rho, rays, geom, p):
    power, ka, ks = p
    a, s = rho * ka, rho * ks
    k = (a + s).ravel()
    direct, through = old.stellar(n, rays, k, power)
    ids, ds, area = geom
    h = len(ids)
    d, w = angular
    proj = jnp.asarray(base.projector(d[:h]))
    tau = k[ids] * ds
    mean, local = _exponential_integrals(tau)
    factors = (
        area,
        ids,
        jnp.exp(-tau),
        ds * mean,
        ds * local,
        ds * area[..., None] * n**3,
        proj,
        jnp.asarray(w[:h]),
    )

    def sweep(m):
        tensor = m[:, jnp.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])]

        def pair(state, data):
            ar, idx, trans, integral, response, volume, P, weight = data
            source = 1.5 * s.ravel()[:, None, None] * (P @ tensor @ P)
            packed = source[:, base.PACK[0], base.PACK[1]]

            def step(beam, segment):
                cell, t, b = segment
                return beam * t[:, None] + packed[cell] * b[:, None], beam

            def launch(reverse):
                return jax.lax.scan(
                    step, jnp.zeros((len(idx), 6)), (idx.T, trans.T, integral.T), reverse=reverse
                )

            left, l = launch(False)
            right, r = launch(True)
            total = (l + r).transpose(1, 0, 2) * (integral * ar[:, None] * n**3)[..., None]
            # Exact length-integrated incoming and in-cell terms.
            total = total + 2 * (response * volume)[..., None] * packed[idx]
            acc, out = state
            return (
                acc.at[idx].add(total * (weight / PI4)),
                out + weight * jnp.sum((left + right)[:, :3] * ar[:, None]),
            ), None

        return jax.lax.scan(jax.checkpoint(pair), (jnp.zeros_like(m), jnp.array(0.0)), factors)[0]

    rhs = jnp.where(jnp.all(jnp.isfinite(p) & (p >= 0)), direct, jnp.nan)
    m, res = _solve_scattering_linear(
        lambda x: x - sweep(x)[0], rhs, None, 1e-11 if jax.config.x64_enabled else 1e-6, 32
    )
    image = render_rayleigh_cartesian(a, s, 0.0, m.reshape(n, n, n, 6), base.CAMERA_DIRECTION, camera)
    return image, through + PI4 * jnp.mean(a.ravel() * m[:, :3].sum(1)) + sweep(m)[1] - power, m, res


def audit(d, geom, k):
    ids, ds, area = geom
    errors = []
    columns = []
    for ix, length, ar in zip(ids, ds, area, strict=True):
        tau = k.ravel()[ix] * length
        for sign in (1, -1):
            t = tau[:, ::sign]
            beam = np.ones(len(ar))
            sums = np.zeros(k.size)
            for cell, x, b in zip(ix[:, ::sign].T, t.T, length[:, ::sign].T, strict=True):
                e = -np.expm1(-x) / np.where(x > 0, x, 1)
                np.add.at(sums, cell, ar * b * (beam * e + 1 - e) * k.size)
                beam = beam * np.exp(-x) - np.expm1(-x)
            errors.append(abs(sums - 1).max())
            # Work upstream. A unit launched inside this segment loses
            # 1-E locally and sends E through the remaining bundle.
            lost = np.zeros(len(ar))
            escaped = np.ones(len(ar))
            ledger = np.zeros(k.size)
            for cell, x, b in zip(ix[:, ::-sign].T, t[:, ::-1].T, length[:, ::-sign].T, strict=True):
                e = -np.expm1(-x) / np.where(x > 0, x, 1)
                np.add.at(ledger, cell, ar * b * k.size * ((1 - e) + e * lost + e * escaped))
                lost = -np.expm1(-x) + np.exp(-x) * lost
                escaped *= np.exp(-x)
            columns.append(abs(ledger - 1).max())
    print("paired row/column maxima", np.stack((errors, columns), axis=-1).reshape(-1, 4))
    assert max(errors + columns) < 1e-10
    return max(errors)


def angular_check():
    """Hold the spatial rule fixed when the bundle remains admissible."""
    n = 4
    d, w = base.angular_rule(4, 8)
    rotated = d @ old.Rotation.from_rotvec([0.31, -0.13, 0.25]).as_matrix()
    with np.testing.assert_raises_regex(ValueError, "insufficient positive coverage"):
        prepare(n, (rotated, w), 2)
    angular = base.angular_rule(6, 12)
    geom = prepare(n, angular, 2)
    rho = base.material(n, np.zeros(3))[0] * 1e16 / 3
    camera = base.camera_paths((n,) * 3, 1 / n)
    star = np.array([0.385, 0.375, 0.375])
    rays = base.geometry(n, star, 8192)
    p = jnp.array([1.0, 2.0, 6.0])
    image, defect, _, _ = jax.jit(lambda g: solve(n, angular, camera, rho, rays, g, p))(geom)
    direct, _ = base.reference_direct(n, star, 8192, 8 * rho)
    ref = old.independent(n, angular, 8 * rho, 0.75, direct, 4)
    print("72 matched error", base.peak(np.asarray(image) - ref) / base.peak(ref), defect)
    assert abs(defect) < 1e-9


if __name__ == "__main__":
    old.slab()
    if jax.config.x64_enabled:
        angular_check()
    for n in (4, 8):
        old.run(n, prepare=prepare, solver=solve, audit=audit)
