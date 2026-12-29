"""Fixed-volume CoreFinder sampling experiment. See core_resolution.md."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import convolve2d

from benchmarks.core_escape import LENGTH, LINES, check_tables, weights
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)


def mean(a):
    return a.reshape(16, 2, 16, 2, 16, 2, *a.shape[3:]).mean((1, 3, 5))


def grid(root, n):
    with np.load(root / "cloud.npz") as data:
        r, b, v = [data[k] for k in ("density", "magnetic_field", "velocity")]
    if n == 16:
        return mean(r), mean(b), mean(r[..., None] * v) / mean(r)[..., None]
    if n == 64:
        return tuple(a.repeat(2, 0).repeat(2, 1).repeat(2, 2) for a in (r, b, v))
    return r, b, v


def run(root, n, s, q, local, pixels=8):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    options = [
        f"input.cell_size_m={32 * LENGTH / n}",
        f'run.precision="{dtype.__name__}"',
        f"observation.oblique.image_shape=[{pixels},{pixels}]",
        f"observation.oblique.pixel_size_m={42 * LENGTH / pixels}",
        f"observation.oblique.subpixels={s}",
        f"observation.receiver_gauss_order={q}",
    ]
    for k in LINES:
        options.append(f"lines.{k}.abundance_per_h2=1e-7")
        if local:
            options.extend(
                f"lines.{k}.{v}"
                for v in [
                    'mode="zeeman_escape_probability"',
                    "levels=8",
                    f"escape_length_m={LENGTH}",
                    'collider_fractions={"2"=0.95,"3"=0.05}',
                ]
            )
    cfg = load_config(root / "scene.toml", options)
    check_tables(cfg.lines[0].catalog, cfg.lines[0].zeeman_catalog)
    r, b, v = [a.astype(dtype) for a in grid(root, n)]
    cam = prepare_forward_camera(cfg, {"density": r})
    cats = prepare_line_catalogs(cfg)
    paths = cam.camera.paths
    print(n, s, q, local, dtype, paths.length.shape, np.sum(~paths.length.any(-1)))
    keys = [f"line_{k}_{kind}iquv" for k in LINES for kind in ("", "contrast_", "beam_", "receiver_")] + [
        "dust_iquv",
        "dust_contrast_iquv",
        "dust_beam_iquv",
    ]

    def image(x):
        fields = {
            "density": r * jnp.exp(0.3 * x),
            "gas_temperature_k": jnp.full(r.shape, 18 * jnp.exp(-0.2 * x)),
            "magnetic_field": b * jnp.exp(0.7 * x),
            "velocity": v - 35 * x * jnp.asarray([1, 2, 3]) / np.sqrt(14.0),
        }
        params = {k: {"abundance_per_h2": 1e-7 * jnp.exp(0.4 * x)} for k in LINES}
        out = render_forward(cfg, fields, camera=cam, line_catalogs=cats, parameters={"lines": params})
        valid = jnp.all(jnp.stack([out[f"line_{k}_excitation_converged"] for k in LINES])) if local else True
        return tuple(jnp.where(valid, out[k], jnp.nan) for k in keys)

    x = jnp.zeros((), dtype)
    from benchmarks.cats_camera_cost import measure

    _, (y, t) = measure(
        "image + JVP", lambda a: jax.jvp(image, (a,), (jnp.ones_like(a),)), (x,), 3 if pixels > 8 else 1
    )
    values = dict(zip(keys + ["d_" + k for k in keys], y + t, strict=True))
    assert all(np.isfinite(a).all() for a in values.values())
    tag = "" if pixels == 8 else f"p{pixels}_"
    np.savez(root / f"{tag}res_{local}_{n}_{s}_{q}_{dtype.__name__}.npz", **values)
    if s == 1 and q == 8:
        w = weights(y, dtype)

        def dot(a):
            return sum(jnp.sum(u * z) for u, z in zip(a, w, strict=True))

        obj = lambda a: dot(image(a))
        g = jax.jit(jax.grad(obj))(x)
        print("adjoint", dot(t), g)
        np.testing.assert_allclose(g, dot(t), rtol=1e-4 if dtype == np.float32 else 1e-8)
        if dtype == np.float64:
            f = jax.jit(obj)
            h = 2e-4
            fd = (f(x + h) - f(x - h)) / (2 * h)
            print("FD", fd)
            np.testing.assert_allclose(g, fd, rtol=1e-5)


def geometry(root, n, s):
    pitch = 42 * LENGTH / 8
    cfg = load_config(
        root / "scene.toml",
        [
            f"input.cell_size_m={32 * LENGTH / n}",
            "observation.oblique.image_shape=[8,8]",
            f"observation.oblique.pixel_size_m={pitch}",
            f"observation.oblique.subpixels={s}",
        ],
    )
    cam = prepare_forward_camera(cfg, {"density": np.empty((n,) * 3)}).camera
    los = np.array([1, 2, 3]) / np.sqrt(14)
    x = np.array([2, -1, 0]) / np.sqrt(5)
    basis = np.stack([x, np.cross(-los, x), -los])
    np.testing.assert_allclose(cam.basis, basis, atol=1e-14)
    for i, j, a, b in np.ndindex(8, 8, s, s):
        origin = ((i - 4 + (a + 0.5) / s) * basis[0] + (j - 4 + (b + 0.5) / s) * basis[1]) * 42 / 8
        cuts = np.unique(((np.linspace(-16, 16, n + 1)[:, None] - origin) / los).ravel())
        mid = (cuts[1:] + cuts[:-1]) / 2
        index = np.floor((origin + mid[:, None] * los + 16) * n / 32).astype(int)
        valid = (index >= 0).all(1) & (index < n).all(1) & (np.diff(cuts) > 1e-11)
        ids, ds = (arr[i, j, a * s + b] for arr in cam.paths)
        mask = ds > LENGTH * 1e-11
        np.testing.assert_array_equal(ids[mask], np.ravel_multi_index(index[valid].T, (n,) * 3))
        np.testing.assert_allclose(ds[mask] / LENGTH, np.diff(cuts)[valid], atol=1e-12, rtol=0)


def audit(root):
    for n, s in [(16, 1), (32, 1), (64, 1), (32, 2), (32, 3)]:
        geometry(root, n, s)

    def read(n=32, s=1, q=8, local=0, bits=64):
        return np.load(root / f"res_{local}_{n}_{s}_{q}_float{bits}.npz")

    def compare(label, a, b, only=False):
        for prefix in ("", "d_"):
            for group in ("contrast", "beam", "receiver", "dust"):
                if only and group != "receiver":
                    continue
                errors = []
                for key in a.files:
                    if key.startswith(prefix + ("dust" if group == "dust" else "line")) and (
                        group == "dust" or group in key
                    ):
                        peak = abs(b[key]).max((0, 1, 2))
                        errors.append(abs(a[key] - b[key]).max((0, 1, 2)) / np.where(peak > 0, peak, 1))
                print(label, prefix + group, np.max(errors, 0))

    for bits in (32, 64):
        a, b = read(64, bits=bits), read(bits=bits)
        compare("split" + str(bits), a, b)
        for k in a.files:
            peak = abs(b[k]).max((0, 1, 2))
            assert np.all(abs(a[k] - b[k]).max((0, 1, 2)) <= peak * (1e-4 if bits == 32 else 1e-8))
    for local in (0, 1):
        compare("coarse" + str(local), read(16, local=local), read(local=local))
    for s in (1, 2):
        compare("sub" + str(s), read(s=s), read(s=3))
    for q in (4, 8):
        compare("GL" + str(q), read(q=q), read(q=16), True)
    xx, yy = np.mgrid[-5:6, -5:6] * 42 * LENGTH / 8 / 4.32e18
    angle = np.deg2rad(27)
    u = xx * np.cos(angle) + yy * np.sin(angle)
    v = yy * np.cos(angle) - xx * np.sin(angle)
    major, minor = np.deg2rad(np.array([45, 32]) / 3600)
    kernel = np.exp(-4 * np.log(2) * ((u / major) ** 2 + (v / minor) ** 2))
    kernel /= kernel.sum()
    for data in (read(), read(local=1), read(s=3)):
        for prefix in ("", "d_"):
            for stem in ("dust", "line_oh1665", "line_oh1667"):
                raw = data[prefix + stem + "_contrast_iquv"]
                beam = np.array(
                    [[convolve2d(m, kernel, mode="same") for m in band] for band in raw.transpose(0, 3, 1, 2)]
                ).transpose(0, 2, 3, 1)
                for kind in ["beam"] if stem == "dust" else ["beam", "receiver"]:
                    target = (
                        beam
                        if kind == "beam"
                        else np.einsum(
                            "q,bq...->b...",
                            np.polynomial.legendre.leggauss(8)[1] / 2,
                            beam.reshape(6, 8, 8, 8, 4),
                        )
                    )
                    error = abs(data[prefix + stem + "_" + kind + "_iquv"] - target).max((0, 1, 2))
                    assert np.all(error <= 1e-12 * abs(target).max((0, 1, 2)))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "audit":
        audit(root)
    else:
        run(root, *map(int, sys.argv[2:]))
