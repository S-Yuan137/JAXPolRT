"""Compare fixed Gauss nodes and uniform native samples on identical ordered OH rays."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr

from benchmarks import oh_receiver as base
from jaxpolrt.instrument import spectral_channel_weights
from jaxpolrt.line_model import prepare_cloud_line, render_cloud_line


def rule(edges, q):
    """Fixed receding m/s samples and top-hat means for a small window.

    Prepare on the host. Apply W along the spectral axis after transfer.
    Compare orders on all observables and derivatives before choosing q.
    """
    e = np.asarray(edges, float)
    if (
        e.ndim != 1
        or len(e) < 2
        or not np.all(np.isfinite(e) & (abs(e) < base.c))
        or not np.all(np.diff(e) > 0)
        or type(q) is not int
        or q < 1
    ):
        raise ValueError("invalid velocity edges or order")
    x, w = np.polynomial.legendre.leggauss(q)
    v = (e[:-1, None] + np.diff(e)[:, None] * (1 + x) / 2).ravel()
    W = np.kron(np.eye(len(e) - 1), w / 2)
    if not np.all(np.diff(np.asarray(jnp.asarray(v))) > 0):
        raise ValueError("unresolved nodes")
    assert np.all(w > 0)
    np.testing.assert_allclose(W.sum(1), 1)
    return v, W


def run(root, folder):
    # Controlled unresolved Gaussian at the midpoint between even-order nodes.
    for order in (8, 16, 32):
        velocity, weights = rule([0.0, 200.0], order)
        x = (velocity - 100) / 5
        ratio = (weights @ np.exp(-0.5 * x * x))[0] * 40 / (np.sqrt(2 * np.pi) * (ndtr(20) - ndtr(-20)))
        print("Gaussian recovered fraction", order, ratio)
    for invalid in ([0, 0], [1, 0], [0, np.nan], [0, base.c], [0]):
        with np.testing.assert_raises(ValueError):
            rule(invalid, 4)
    gas = folder / "oh@hfs.dat"
    split = folder / "oh@hfs_zeeman.dat"
    base.check_tables(gas, split)
    cat = base.load_anomalous_catalog(gas, split, (2, 3))
    data = base.cloud()
    standard = base.scene(root, gas, split, 6.25, data)
    cfg = base.load_config(root / "scene.toml")
    cats = base.prepare_line_catalogs(cfg)
    rho, b, v, t = map(jnp.asarray, data)
    cam = base.prepare_forward_camera(cfg, {"density": rho}).camera
    ids, ds = (jnp.asarray(a.ravel()[::-1]) for a in cam.paths)

    def orient(x):
        return x if x.ndim == 0 else x.ravel()[ids]

    def native(p, nodes):
        field = (b.reshape(-1, 3)[ids] @ jnp.asarray(base.BASIS.T)) * jnp.exp(p[0])
        velocity = orient(v @ jnp.asarray(base.LOS)) + 70 * p[1]
        spectra = []
        for line, catalog in zip(cfg.lines, cats, strict=True):
            prepared = prepare_cloud_line(
                line,
                catalog,
                {},
                rho,
                t * jnp.exp(p[2]),
                jnp.asarray(15.0),
                base.ABUNDANCE * jnp.exp(p[3]),
                p.dtype,
            )
            out = render_cloud_line(
                line,
                prepared,
                nodes,
                velocity,
                field,
                ds,
                orient=orient,
                channel_batch_size=8,
                output_contrast=True,
            )
            spectra.append(out["contrast_iquv"])
        return jnp.stack(spectra) / 1e-21

    cases = [np.zeros(4), np.array([0.0, 100 / 70, 0.7, -3.0]), np.array([0.0, 132.5 / 70, -0.8, 1.5])]
    refs = []
    for p in cases:

        def ref(x):
            return base.reference(data, cat, x, 64)

        y = ref(p)
        print("reference", p, base.error(y, base.reference(data, cat, p, 32)).max())
        refs.append((y, [(ref(p + 1e-4 * d) - ref(p - 1e-4 * d)) / 2e-4 for d in np.eye(4)]))
    paired = {}
    for order in (4, 8, 16, 0):
        if order:
            nodes, W = rule(base.EDGES, order)
        else:
            nodes = np.arange(-600 + 3.125, 600, 6.25)
            W = spectral_channel_weights(np.linspace(-600, 600, 193), base.EDGES)
        nodes, W = map(jnp.asarray, (nodes, W))

        def fn(p, nodes=nodes, W=W):
            return jnp.einsum("rn,lns->lrs", W, native(p, nodes))

        x = jnp.zeros(4)
        exe, y = base.measure(str(order), fn, (x,), 5)
        if not order:
            api_error = base.error(np.asarray(y), np.asarray(jax.jit(standard)(x)))
            print("API", api_error)
            assert api_error.max() < 5e-5
        jvp, _ = base.measure("jvp", lambda p, d: jax.jvp(fn, (p,), (d,))[1], (x, x), 4)
        weights = jnp.asarray(
            np.random.default_rng(13).normal(size=y.shape) / np.max(abs(refs[0][0]), axis=1, keepdims=True)
        )
        vjp, _ = base.measure("vjp", lambda p, w: jax.vjp(fn, p)[1](w)[0], (x, weights), 4)
        if order in (16, 0):
            paired[order] = ((exe, (x,)), (jvp, (x, jnp.ones_like(x))), (vjp, (x, weights)))
        for p, (exact, fd) in zip(cases, refs, strict=True):
            p = jnp.asarray(p)
            grad = np.asarray(vjp(p, weights))
            tangent = np.stack([np.asarray(jvp(p, jnp.asarray(d))) for d in np.eye(4)])
            products = tangent * np.asarray(weights)
            gap = abs(grad - products.sum((1, 2, 3))) / abs(products).sum((1, 2, 3))
            assert gap.max() < 5e-5
            if order == 16:
                assert base.error(np.asarray(exe(p)), exact).max() < 3e-4
                assert max(base.error(a, b).max() for a, b in zip(tangent, fd, strict=True)) < 3e-4
            print(
                "order",
                order,
                "IQUV",
                base.error(np.asarray(exe(p)), exact).max(0),
                "BvTa",
                [float(base.error(a, b).max()) for a, b in zip(tangent, fd, strict=True)],
                "adj",
                gap.max(),
            )

    # Alternate already compiled calls so timing does not depend on compile order.
    for i, name in enumerate(("forward", "JVP", "VJP")):
        times = {16: [], 0: []}
        for repeat in range(12):
            for order in (16, 0) if repeat % 2 else (0, 16):
                op, args = paired[order][i]
                start = perf_counter()
                jax.block_until_ready(op(*args))
                times[order].append(1000 * (perf_counter() - start))
        print(name, "paired median ms GL16 / uniform", np.median(times[16]), np.median(times[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    with TemporaryDirectory() as tmp:
        run(Path(tmp), parser.parse_args().folder.resolve())
