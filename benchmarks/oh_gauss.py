"""Public fixed-node API and installed CLI on nine CATS rays and two OH lines."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import oh_receiver as base


def check(root, folder, local):
    gas = folder / "oh@hfs.dat"
    split = folder / "oh@hfs_zeeman.dat"
    base.check_tables(gas, split)
    catalog = base.load_anomalous_catalog(gas, split, (2, 3))
    data = base.cloud()
    if local:
        rho, b, v, t = data
        data = rho * 15, b, v, t * 2.6
    zero = jnp.zeros(4)
    results = []
    for order in (None, 16):
        print("local", local, "order", order, flush=True)
        fn = base.scene(root, gas, split, 6.25, data, order=order, pixels=3, local=local)
        exe, y = base.measure("forward", fn, (zero,), 5)
        jvp, _ = base.measure("jvp", lambda p, d, fn=fn: jax.jvp(fn, (p,), (d,))[1], (zero, zero), 4)
        scale = np.max(abs(np.asarray(y)), axis=(1, 2, 3), keepdims=True)
        weights = jnp.asarray(np.random.default_rng(99).normal(size=y.shape) / scale)
        _, grad = base.measure("vjp", lambda p, w, fn=fn: jax.vjp(fn, p)[1](w)[0], (zero, weights), 4)
        tangent = np.stack([np.asarray(jvp(zero, jnp.asarray(d))) for d in np.eye(4)])
        products = tangent * np.asarray(weights)
        axes = (1, 2, 3, 4, 5)
        gap = abs(products.sum(axes) - np.asarray(grad)) / abs(products).sum(axes)
        print("adjoint", gap)
        assert gap.max() < 1e-3
        results.append(np.asarray(y))
        if not order:
            continue
        subprocess.run(["jaxpolrt", "forward", "--config", "scene.toml"], cwd=root, check=True)
        with np.load(root / "result.npz") as out:
            assert out["receiver_gauss_order"] == order
            w = out["receiver_gauss_weights"]
            for i, name in enumerate(base.LINES):
                prefix = f"line_{name}_"
                if local:
                    assert out[prefix + "excitation_converged"].all()
                native = out[prefix + "contrast_iquv"]
                assert native.shape == (96, 3, 3, 4) and native.dtype == zero.dtype
                expected = np.einsum("q,bq...->b...", w, native.reshape(6, order, 3, 3, 4))
                actual = out[prefix + "receiver_iquv"]
                assert (abs(expected - actual) / 1e-21 / scale[i]).max() < 1e-5
                print("CLI vs Python", name, (abs(actual / 1e-21 - results[-1][i]) / scale[i]).max())
        if not local:
            for p in (
                np.zeros(4),
                np.array([0.0, 100 / 70, 0.7, -3.0]),
                np.array([0.0, 132.5 / 70, -0.8, 1.5]),
            ):

                def ref(x):
                    return base.reference(data, catalog, x, 64)

                image = np.asarray(exe(jnp.asarray(p)))[:, :, 1, 1]
                errors = [base.error(image, ref(p)).max()]
                for d in np.eye(4):
                    fd = (ref(p + 1e-4 * d) - ref(p - 1e-4 * d)) / 2e-4
                    dy = np.asarray(jvp(jnp.asarray(p), jnp.asarray(d)))[:, :, 1, 1]
                    errors.append(base.error(dy, fd).max())
                print("central ray spectrum and slopes", errors)
                assert max(errors) < 0.003
    print("uniform vs Gauss", np.max(abs(results[0] - results[1]) / scale, axis=(1, 2, 3)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for local in (False, True):
        with TemporaryDirectory() as tmp:
            check(Path(tmp), args.folder.resolve(), local)
