"""Source-cell chords for the diffuse Rayleigh equation, vacuum boundaries."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.spatial.transform import Rotation

from benchmarks import stellar_rayleigh as base
from jaxpolrt import render_rayleigh_cartesian, trace_cartesian_rays
from jaxpolrt._krylov import _solve_scattering_linear
from jaxpolrt.chord_quadrature import chord_rule
from jaxpolrt.rayleigh_slab import _exponential_integrals

PI4 = base.PI4


def chords(n, d, order):
    entry, length, prob = chord_rule(1 / n, d, order)
    centres = np.indices((n,) * 3).reshape(3, -1).T
    start = (centres[:, None] + entry) / n + length[:, None] * d / 2
    ids, ds = trace_cartesian_rays((n,) * 3, 1 / n, start, -d)
    np.testing.assert_array_equal(ids[:, :, 0], np.broadcast_to(np.arange(n**3)[:, None], ids.shape[:2]))
    np.testing.assert_allclose(2 * ds[..., 0], np.broadcast_to(length, ids.shape[:2]), atol=1e-14)
    ds[..., 0] *= 2
    return ids, ds, prob


def rule(n, angular, order):
    d, w = angular
    if (
        order < 2
        or not np.all(w > 0)
        or not np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-13, rtol=0)
        or not np.allclose(d.T @ (w[:, None] * d), PI4 * np.eye(3) / 3, atol=1e-13, rtol=0)
    ):
        raise ValueError("need volume chords and second moment exact angular rule")
    rows = [chords(n, v, order) for v in d]
    width = max(x.shape[-1] for x, _, _ in rows)
    count = max(len(p) for _, _, p in rows)

    def stack(i):
        return np.stack(
            [np.pad(r[i], ((0, 0), (0, count - len(r[2])), (0, width - r[0].shape[-1]))) for r in rows]
        )

    ids, ds = stack(0), stack(1)
    prob = np.stack([np.pad(p, (0, count - len(p))) for _, _, p in rows])
    # Collapse repeated angle, target, emitter triples before Krylov iterations.
    a, c = np.indices(ids.shape[:2])
    codes = (a[:, :, None, None] * n**3 + ids) * n**3 + c[:, :, None, None]
    keys, group = np.unique(codes[ds > 0], return_inverse=True)
    index = np.flatnonzero(ds)
    return (
        ids,
        ds,
        prob,
        index.astype("i"),
        group.astype("i"),
        (keys // n**3).astype("i"),
        (keys % n**3).astype("i"),
    )


def stellar(n, rays, k, power):
    ids, ds, packed = rays
    tau = k[ids] * ds
    upstream = jnp.pad(jnp.cumsum(tau[:, :-1], 1), ((0, 0), (1, 0)))
    length = ds * jnp.exp(-upstream) * _exponential_integrals(tau)[0]
    direct = jnp.zeros((n**3, 6)).at[ids].add(length[..., None] * packed[:, None]) * power * n**3
    through = power * jnp.mean(jnp.exp(-tau.sum(1)))
    return direct, through


def solve(n, angular, camera, rho, rays, geom, p):
    power, ka, ks = p
    a, s = rho * ka, rho * ks
    k = (a + s).ravel()
    direct, through = stellar(n, rays, k, power)
    ids, ds, prob, index, group, row, col = geom
    tau = k[ids] * ds
    mean, local = _exponential_integrals(tau[..., 0])
    leaving = prob[:, None, :] * mean
    remote = tau[..., 1:]
    depth = jnp.pad(remote.cumsum(-1), ((0, 0), (0, 0), (0, 0), (1, 0)))
    transmitted = leaving[..., None] * jnp.exp(-depth)
    escape = transmitted[..., -1].sum(-1)
    downstream = transmitted[..., :-1] * ds[..., 1:] * _exponential_integrals(remote)[0]
    own = prob[:, None, :] * ds[..., 0] * local
    values = jnp.concatenate((own[..., None], downstream), axis=-1)
    coeff = jnp.zeros(row.shape).at[group].add(values.ravel()[index])
    d, w = angular
    proj = jnp.asarray(base.projector(d))[:, None]

    def scatter(m):
        tensor = m[:, jnp.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])]
        return 1.5 * s.ravel()[None, :, None, None] * (proj @ tensor @ proj)

    def operator(m):
        source = scatter(m)
        # Scalar transport acts identically on each transverse tensor entry.
        packed = source[:, :, base.PACK[0], base.PACK[1]]
        origin = (row // n**3) * n**3 + col
        result = jnp.zeros((len(w) * n**3, 6)).at[row].add(coeff[:, None] * packed.reshape(-1, 6)[origin])
        return m - jnp.einsum("a,aci->ci", w / PI4, result.reshape(len(w), -1, 6))

    valid = jnp.all(jnp.isfinite(p) & (p >= 0))
    rhs = jnp.where(valid, direct, jnp.nan)
    tol = 1e-11 if jax.config.x64_enabled else 1e-6
    m, res = _solve_scattering_linear(operator, rhs, None, tol, 32)
    image = render_rayleigh_cartesian(a, s, 0.0, m.reshape(n, n, n, 6), base.CAMERA_DIRECTION, camera)
    absorbed = PI4 * jnp.mean(a.ravel() * m[:, :3].sum(1))
    out = w @ jnp.mean(escape * jnp.trace(scatter(m), axis1=-2, axis2=-1), axis=1)
    return image, absorbed + through + out - power, m, res


def independent(n, angular, k, albedo, direct, order):
    """Integrate photons launched from tensor Gauss points, no local chord charts."""
    x, w = np.polynomial.legendre.leggauss(order)
    ijk = np.indices((order,) * 3).reshape(3, -1).T
    volume = w[ijk].prod(1) / 8
    origin = (np.indices((n,) * 3).reshape(-1, n**3).T[:, None] + (1 + x[ijk]) / 2) / n
    start = origin.reshape(-1, 3)
    matrices = []
    for d in angular[0]:
        ids, loss, _ = base.segments(n, start, np.broadcast_to(d, start.shape), k)
        emit = np.arange(len(ids)) // len(volume)
        i, j = np.nonzero(loss)
        values = volume[i % len(volume)] * loss[i, j] * k.ravel()[emit[i]] / k.ravel()[ids[i, j]]
        matrices.append(csr_matrix((values, (ids[i, j], emit[i])), shape=(n**3, n**3)))
    return base.iterate(n, angular, k, albedo, direct, vstack(matrices))


def reciprocity(d, geom, k):
    # Unit source function and unit incoming radiance must leave I=1.
    # In a reciprocal pair of ordinates the injection from the boundary
    # equals the reverse escape probability of the same cell.
    ids, ds, prob = geom[:3]
    errors, boundary = [], []
    for index, length, weight in zip(ids, ds, prob, strict=True):
        tau = k.ravel()[index] * length
        own = tau[..., 0]
        transmit = weight * (-np.expm1(-own)) / np.where(own > 0, own, 1)
        out = transmit[..., None] * np.exp(-tau[..., 1:].cumsum(-1))
        loss = -np.diff(np.concatenate((transmit[..., None], out), axis=-1), axis=-1)
        deposited = np.bincount(
            index[..., 1:].ravel(), weights=(loss * k.reshape(-1, 1, 1)).ravel(), minlength=k.size
        )
        errors.append(deposited / k.ravel() - transmit.sum(1))
        boundary.append(out[..., -1].sum(1))
    opposite = np.argmin(d @ d.T, axis=1)
    np.testing.assert_allclose(d[opposite], -d, atol=1e-13)
    return np.max(abs(np.array(errors) + np.array(boundary)[opposite]))


def gradcheck(fn, geom, rays, p, n):
    def render(inputs, q):
        return fn(*inputs, q)[0]

    inputs = (geom, rays)
    weights = jnp.asarray(np.random.default_rng(31).normal(size=(n, n, 4)))
    jvp, _ = base.measure(
        "jvp", lambda x, q, d: jax.jvp(lambda z: render(x, z), (q,), (d,))[1], (inputs, p, p), 3
    )
    _, reverse = base.measure(
        "vjp", lambda x, q, w: jax.vjp(lambda z: render(x, z), q)[1](w)[0], (inputs, p, weights), 3
    )
    return jvp, reverse, weights


def slab():
    def budget(log_tau):
        tau = jnp.exp(log_tau)
        escape, response = _exponential_integrals(tau)
        fraction = tau * response
        source = 1 / (1 - 0.75 * fraction)
        centre = -jnp.expm1(-tau / 2)
        return jnp.array(
            [source * escape, 0.25 * source * fraction, (escape + 0.25 * centre) / (1 - 0.75 * centre) - 1]
        )

    value, tangent = jax.jvp(budget, (jnp.log(4.0),), (jnp.array(1.0),))
    print("slab", value, tangent)
    tol = 1e-9 if jax.config.x64_enabled else 1e-6
    np.testing.assert_allclose(value, [0.565400638, 0.434599362, 0.3131873372], atol=tol, rtol=0)
    np.testing.assert_allclose(tangent[:2], [-0.3013397294, 0.3013397294], atol=tol, rtol=0)


def run(n, *, prepare=rule, solver=solve, audit=reciprocity):
    angular = base.angular_rule(4, 8)
    rho = base.material(n, np.zeros(3))[0] * 1e16 / 3
    camera = base.camera_paths((n,) * 3, 1 / n)
    start = perf_counter()
    geom = prepare(n, angular, 2)
    print(n, "geometry s MiB", perf_counter() - start, sum(x.nbytes for x in geom) / 2**20)
    count = 8192 if n == 4 else 32768
    star = np.array([0.385, 0.375, 0.375])
    rays = base.geometry(n, star, count)

    def fn(g, r, p):
        return solver(n, angular, camera, rho, r, g, p)

    p = jnp.array([1.0, 2.0, 6.0])
    exe, result = base.measure("forward", fn, (geom, rays, p), 3)
    print("closure residual", result[1], result[3])

    jvp, reverse, weights = gradcheck(fn, geom, rays, p, n)
    double = jax.config.x64_enabled
    for i, delta in enumerate(np.eye(3)):
        tangent = np.asarray(jvp((geom, rays), p, jnp.asarray(delta)))
        h = 1e-4 if double else 0.015
        plus, minus = (np.asarray(exe(geom, rays, p + t * delta)[0]) for t in (h, -h))
        fd = (plus - minus) / (2 * h)
        error = base.peak(fd - tangent) / base.peak(fd)
        products = tangent * np.asarray(weights)
        gap = abs(reverse[i] - products.sum()) / abs(products).sum()
        print("grad", i, error, gap)
        assert np.all(tangent[..., 3] == 0)
        assert error.max() < (2e-6 if double else 0.01) and gap < (1e-7 if double else 0.001)
    assert np.isnan(exe(geom, rays, p.at[1].set(-1))[0]).all()
    for ka, ks in [(2.0, 6.0), (0.0625, 0.1875), (1.0, 0.0), (0.0, 2.0)]:
        pos = star if ka != 0.0625 else np.array([0.96, 0.32, 0.54])
        rays = base.geometry(n, pos, count)
        image, defect, m, res = map(np.asarray, exe(geom, rays, jnp.array([1.0, ka, ks])))
        print("case", ka, ks, defect, res)
        assert abs(defect) < (1e-9 if double else 2e-5) and np.all(image[..., 3] == 0)
        if not ks:
            assert np.all(image == 0)
            continue
        if not double:
            continue
        k = rho * (ka + ks)
        direct, through = base.reference_direct(n, pos, count, k)
        escaped = base.escape(n, angular, k, rho * ks, m[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]], 4)
        absorbed = PI4 * np.mean(ka * rho.ravel() * m[:, :3].sum(1))
        print(
            "independent escape defect",
            absorbed + escaped + through - 1,
            "reciprocity",
            audit(angular[0], geom, k),
        )
        if not ka:
            continue
        albedo = ks / (ka + ks)
        exact = independent(n, angular, k, albedo, direct, 4)
        centre = base.reference(n, angular, k, albedo, direct)

        def compare(x, y):
            return base.peak(x - y) / base.peak(y)

        print("vs volume centre/chord", compare(centre, exact), compare(image, exact))
        if ka == 2 and n == 4:
            if solver is solve:
                print("order 3 reciprocity", reciprocity(angular[0], rule(n, angular, 3), k))
            print("Gauss 4 vs 6", compare(exact, independent(n, angular, k, albedo, direct, 6)))
            rotation = Rotation.from_rotvec([0.31, -0.13, 0.25]).as_matrix()
            rotated = (angular[0] @ rotation, angular[1])
            for alt in (rotated, base.angular_rule(6, 12)):
                finer = independent(n, alt, k, albedo, direct, 4)
                print("angular shift", len(alt[0]), compare(exact, finer))


if __name__ == "__main__":
    slab()
    with np.testing.assert_raises(ValueError):
        rule(4, (np.eye(3), np.ones(3)), 2)
    for n in (4, 8):
        run(n)
