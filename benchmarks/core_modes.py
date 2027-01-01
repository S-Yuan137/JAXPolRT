"""Finite-field spatial sampling audit. See core_modes.md."""

import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import convolve2d

from benchmarks.cats_camera_cost import measure
from benchmarks.core_escape import LENGTH, LINES, check_tables, weights
from benchmarks.oh_information import PITCH
from benchmarks.oh_receiver import BASIS, EDGES, LOS
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)

# Per-component peak relative differences against a finite reference.
GOAL = np.array([0.01, 0.05, 0.05, 0.01])
DGOAL = 0.05


def chords(cam, s):
    # Independent infinite-line / cube slab intersections in cell units.
    x = (np.arange(11 * s) + 0.5) / s - 5.5
    xy = np.stack(np.meshgrid(x, x, indexing="ij"), -1)
    pos = xy @ BASIS[:2] * (PITCH / LENGTH)
    length = np.maximum(0, ((8 - pos) / LOS).min(-1) - ((-8 - pos) / LOS).max(-1))
    expected = length.reshape(11, s, 11, s).transpose(0, 2, 1, 3).reshape(11, 11, s * s)
    np.testing.assert_allclose(
        cam.camera.paths.length.sum(-1) / LENGTH, expected, atol=1e-11
    )


def instrument(products):
    x, y = np.mgrid[-5:6, -5:6] * PITCH / 4.32e18 * 648000 / np.pi
    a = np.deg2rad(27)
    kernel = np.exp(
        -4
        * np.log(2)
        * (
            ((x * np.cos(a) + y * np.sin(a)) / 45) ** 2
            + ((y * np.cos(a) - x * np.sin(a)) / 32) ** 2
        )
    )
    kernel /= kernel.sum()
    for n in range(3):
        native, observed = map(np.asarray, products[2 * n : 2 * n + 2])
        if n < 2:
            native = np.einsum(
                "bqxyc,q->bxyc",
                native.reshape(6, 8, 11, 11, 4),
                np.polynomial.legendre.leggauss(8)[1] / 2,
            )
        expected = np.stack(
            [
                [convolve2d(a, kernel, mode="same") for a in np.moveaxis(plane, -1, 0)]
                for plane in native
            ]
        ).transpose(0, 2, 3, 1)
        delta = abs(expected - observed).max((0, 1, 2))
        assert np.all(delta <= 3e-6 * abs(expected).max((0, 1, 2)) + 1e-35), delta


def run(root, folder, model, s, batch, profile):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    local = model == "local"
    assert local or model == "lte"
    opts = [
        f"observation.oblique.subpixels={s}",
        "observation.oblique.image_shape=[11,11]",
        f"observation.oblique.pixel_size_m={PITCH}",
        f"observation.oblique.ray_batch_size={batch}",
        f'run.precision="{dtype.__name__}"',
    ]
    for key in LINES:
        settings = ["abundance_per_h2=1e-7"]
        if local:
            settings += [
                'mode="zeeman_escape_probability"',
                "levels=8",
                f"escape_length_m={LENGTH}",
                'collider_fractions={"2"=0.95,"3"=0.05}',
            ]
        opts.extend(f"lines.{key}.{t}" for t in settings)
    start = perf_counter()
    cfg = load_config(root / "scene.toml", opts)
    np.testing.assert_array_equal(cfg.observation.receiver_velocity_edges_m_s, EDGES)
    check_tables(cfg.lines[0].catalog, cfg.lines[0].zeeman_catalog)
    cats = prepare_line_catalogs(cfg)
    with np.load(root / "cloud.npz") as data:
        rho, v, b = [
            data[k][8:24, 8:24, 8:24].astype(dtype)
            for k in ("density", "velocity", "magnetic_field")
        ]
    prep = perf_counter()
    cam = prepare_forward_camera(cfg, {"density": rho})
    now = perf_counter()
    chords(cam, s)
    paths = cam.camera.paths
    print(
        "input+catalog, camera seconds, path bytes, real segments, allocated tile slots",
        prep - start,
        now - prep,
        paths.cell_index.nbytes + paths.length.nbytes,
        np.count_nonzero(paths.length),
        ((121 + batch - 1) // batch) * batch * s * s * paths.length.shape[-1],
    )
    x = (np.arange(16) - 7.5) * LENGTH
    modes = np.zeros((2, *b.shape), dtype=dtype)
    modes[0, ..., 0] = 5e-10 * np.cos(2 * np.pi * x[None, :, None] / (16 * LENGTH))
    modes[1, ..., 2] = 5e-10 * np.sin(2 * np.pi * x[:, None, None] / (8 * LENGTH))

    def image(p, rho, v, b):
        fields = {
            "density": rho,
            "velocity": v,
            "gas_temperature_k": jnp.full_like(rho, 18),
            "magnetic_field": b + p[0] * modes[0] + p[1] * modes[1],
        }
        out = render_forward(cfg, fields, camera=cam, line_catalogs=cats)
        keys = [
            f"line_{k}_{kind}_iquv" for k in LINES for kind in ("contrast", "receiver")
        ] + ["dust_contrast_iquv", "dust_beam_iquv"]
        ok = (
            jnp.all(jnp.stack([out[f"line_{k}_excitation_converged"] for k in LINES]))
            if local
            else True
        )
        return tuple(jnp.where(ok, out[k], jnp.nan) for k in keys)

    p = jnp.zeros(2, dtype)
    args = (p, rho, v, b)
    e = jnp.eye(2, dtype=dtype)

    def jvp(d, p, *rest):
        return jax.jvp(lambda x: image(x, *rest), (p,), (d,))

    exe, (y, t) = measure("JVP", jvp, (e[0], *args), 2 if profile else 1)
    _, u = jax.block_until_ready(exe(e[1], *args))
    for part in (y, t, u):
        instrument(part)
        assert all(np.isfinite(a).all() for a in part)
    if profile:
        forward, z = measure("FWD", image, args, 2)
        instrument(z)
        cot = weights(y, dtype)

        def pull(cot, p, *rest):
            return jax.vjp(lambda x: image(x, *rest), p)[1](cot)[0]

        _, grad = measure("VJP", pull, (cot, *args), 2)
        dots = [
            sum(np.vdot(np.asarray(a, dtype=float), c) for a, c in zip(part, cot))
            for part in (t, u)
        ]
        print("adjoint", grad, dots)
        np.testing.assert_allclose(
            grad, dots, rtol=1e-3 if dtype == np.float32 else 1e-8, atol=1e-5
        )
        step = 0.02 if dtype == np.float32 else 0.0002
        plus = forward(p + step, *args[1:])
        minus = forward(p - step, *args[1:])
        for a, c, h, l in zip(t, u, plus, minus):
            d = np.asarray(a + c)
            fd = (np.asarray(h) - np.asarray(l)) / (2 * step)
            scale = abs(d).max((0, 1, 2))
            print("FD", abs(fd - d).max((0, 1, 2)) / np.where(scale > 0, scale, 1))
    start = perf_counter()
    path = folder / f"{model}_{s}_{batch}_{dtype.__name__}.npz"
    np.savez(
        path,
        **{
            f"{label}{i}": a
            for label, part in zip("ytu", (y, t, u))
            for i, a in enumerate(part)
        },
    )
    print("save seconds, bytes", perf_counter() - start, path.stat().st_size)


def errors(data, ref, tag):
    # Normalize by each component's own spatial and spectral peak.
    def relative(a, b):
        peak = np.max(abs(b), axis=(0, 1, 2))
        delta = np.max(abs(a - b), axis=(0, 1, 2))
        assert np.all(delta[peak == 0] == 0)
        return delta / np.where(peak > 0, peak, 1.0)

    for label in "ytu":
        e = np.stack(
            [relative(data[label + str(i)], ref[label + str(i)]) for i in range(6)]
        )
        print(
            tag,
            label,
            "OH native, receiver, dust native, beam",
            np.maximum(e[0], e[2]),
            np.maximum(e[1], e[3]),
            e[4],
            e[5],
        )
        key1, key2 = label + "1", label + "3"
        a, b = ref[key1][..., 3], ref[key2][..., 3]
        gain = np.vdot(a, b) / np.vdot(a, a)
        residual = b - gain * a
        test = data[key2][..., 3] - gain * data[key1][..., 3]
        diff = np.linalg.norm(test - residual) / np.linalg.norm(residual)
        print(
            "gain, residual fraction, residual change",
            gain,
            np.linalg.norm(residual) / np.linalg.norm(b),
            diff,
        )
        print(
            "receiver and dust beam target",
            np.all(e[1::2] <= (GOAL if label == "y" else DGOAL)),
        )


def audit(folder):
    for model in ("lte", "local"):
        with np.load(folder / f"{model}_4_2_float64.npz") as ref:
            for s, batch in ((1, 32), (2, 8), (3, 4)):
                with np.load(folder / f"{model}_{s}_{batch}_float64.npz") as data:
                    errors(data, ref, f"{model} {s}")
        if model == "local":
            with np.load(folder / "local_6_1_float64.npz") as ref:
                for s, batch in ((2, 8), (3, 4), (4, 2)):
                    with np.load(folder / f"local_{s}_{batch}_float64.npz") as data:
                        errors(data, ref, f"local vs 6, {s}")
        with np.load(folder / f"{model}_2_8_float64.npz") as ref:
            with np.load(folder / f"{model}_2_8_float32.npz") as data:
                errors(data, ref, f"{model} precision")
            if model == "local":
                with np.load(folder / "local_2_32_float64.npz") as data:
                    errors(data, ref, "batch")
                    for key in ref:
                        np.testing.assert_allclose(
                            data[key], ref[key], rtol=2e-8, atol=1e-34
                        )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        audit(Path(sys.argv[1]))
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:]))
