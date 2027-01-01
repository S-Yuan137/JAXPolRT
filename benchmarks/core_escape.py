"""CoreFinder local OH excitation audit. Run after core_joint_camera.py."""

import argparse
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.cats_camera_cost import measure
from benchmarks.oh_pair import LINES, check_tables, ref
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)
from jaxpolrt.catalogs import load_lamda_catalog

LENGTH = 154283879074568.38


def weights(y, dtype):
    rng = np.random.default_rng(19)
    return tuple(
        jnp.asarray(rng.normal(size=a.shape), dtype) / jnp.where(s > 0, s, 1)
        for a in y
        for s in [abs(a).max((0, 1, 2))]
    )


def run(root, n, mode):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    options = [f'run.precision="{dtype.__name__}"', f"observation.oblique.image_shape=[{n // 2},{n // 2}]"]
    for k in LINES:
        options.extend(
            f"lines.{k}.{v}"
            for v in [
                'mode="zeeman_escape_probability"',
                "levels=8",
                f"escape_length_m={LENGTH}",
                'collider_fractions={"2"=0.95,"3"=0.05}',
                "abundance_per_h2=1e-7",
            ]
        )
    cfg = load_config(root / "scene.toml", options)
    check_tables(cfg.lines[0].catalog, cfg.lines[0].zeeman_catalog)
    if cfg.input.cell_size_m != LENGTH or tuple(cfg.observation.oblique.los_direction) != (1, 2, 3):
        raise ValueError("Use the default CoreFinder view")
    data = np.load(root / "cloud.npz")
    sl = slice(16 - n // 2, 16 + n // 2)
    rho, b, v = [data[k][sl, sl, sl].astype(dtype) for k in ["density", "magnetic_field", "velocity"]]
    camera = prepare_forward_camera(cfg, {"density": rho})
    cats = prepare_line_catalogs(cfg)

    def model(p):
        ortho = 0.05 * jnp.exp(p[3])
        fields = {
            "density": rho * jnp.exp(p[0]),
            "gas_temperature_k": jnp.full_like(jnp.asarray(rho), 18 * jnp.exp(p[1])),
            "velocity": v + 70 * p[4] * jnp.asarray([1, 2, 3]) / np.sqrt(14.0),
            "magnetic_field": b * jnp.exp(p[5]),
        }
        lines = {
            k: {"abundance_per_h2": 1e-7 * jnp.exp(p[2]), "collider_fractions": {"2": 1 - ortho, "3": ortho}}
            for k in LINES
        }
        return render_forward(cfg, fields, camera=camera, line_catalogs=cats, parameters={"lines": lines})

    def volume(p):
        out = model(p)
        return tuple(
            jnp.stack([out[f"line_{k}_{s}"] for k in LINES])
            for s in [
                "population_fraction",
                "excitation_converged",
                "excitation_iterations",
                "excitation_relative_balance_error",
            ]
        )

    p = jnp.zeros(6, dtype)
    keys = [f"line_{k}_{s}iquv" for k in LINES for s in ("", "contrast_", "beam_", "receiver_")] + [
        "dust_iquv",
        "dust_contrast_iquv",
        "dust_beam_iquv",
    ]

    def images(x):
        out = model(x)
        return tuple(out[k] for k in keys)

    if mode == "cli":
        stem = f"local{n}_{dtype.__name__}"
        np.savez(
            root / (stem + ".npz"),
            density=rho,
            velocity=v,
            magnetic_field=b,
            gas_temperature_k=np.full_like(rho, 18),
        )
        options.extend([f'input.path="{stem}.npz"', f'run.output="{stem}_out.npz"'])
        args = ["jaxpolrt", "forward", "--config", str(root / "scene.toml")]
        for option in options:
            args.extend(["--set", option])
        subprocess.run(args, check=True)
        with (
            np.load(root / (stem + "_out.npz")) as out,
            np.load(root / f"escape{n}_{dtype.__name__}.npz") as saved,
        ):
            for k in keys:
                error = abs(out[k] - saved[k]).max((0, 1, 2)) / np.maximum(
                    abs(saved[k].astype(float)).max((0, 1, 2)), 1e-60
                )
                print(k, error)
                assert error.max() < (1e-4 if dtype == np.float32 else 1e-8)
        return
    if mode in ("profile", "replay", "camera"):
        from unittest.mock import patch

        import jaxpolrt.line_model as lm

        saved = np.load(root / f"escape{n}_{dtype.__name__}.npz")
        f = jnp.asarray(saved["f"])
        y = tuple(jnp.asarray(saved[k]) for k in keys)
        w = weights(y, dtype)

        if mode == "replay":

            def whole(x, c):
                return jax.vjp(images, x)[1](c)[0]

            checkpoint = lm.checkpoint
            _, baseline = measure("whole replay", whole, (p, w), 3)
            with patch.object(
                lm, "checkpoint", lambda fn: fn if fn.__name__ == "render_plane" else checkpoint(fn)
            ):
                _, tape = measure("whole retained", lambda x, c: whole(x, c), (p, w), 3)
            for grad in [baseline, tape]:
                print(grad)
                np.testing.assert_allclose(grad, saved["g"], rtol=2e-4 if dtype == np.float32 else 1e-8)
            return

        def camera_only(x, fractions):
            def inject(
                line,
                catalog,
                fields,
                hydrogen,
                molecule,
                temperature,
                micro,
                dtype,
                occupation,
                variance,
                copies,
            ):
                start = list(LINES).index(line.name)
                for i in range(copies):
                    yield molecule[..., None] * fractions[start + i], {}

            with patch.object(lm, "_local_populations", inject):
                return images(x)

        if mode == "camera":
            # Replay the same fractional volumes, including their physical
            # tangent. Keep these dynamic arguments in all three executables.
            d = jnp.asarray([.3, -.2, .4, .6, -.5, .7], dtype)
            df = jnp.asarray(saved["df"])
            _, actual = measure("camera", camera_only, (p, f), 3)
            _, tangent = measure(
                "camera JVP",
                lambda x, a, t, b: jax.jvp(camera_only, (x, a), (t, b))[1],
                (p, f, d, df), 3,
            )
            for prefix, arrays in [("", actual), ("d_", tangent)]:
                for key, value in zip(keys, arrays, strict=True):
                    expected = saved[prefix + key]
                    peak = abs(expected).max((0, 1, 2))
                    error = abs(np.asarray(value) - expected).max((0, 1, 2))
                    assert np.all(error <= peak * (5e-5 if dtype == np.float32 else 1e-8))

        _, (direct, cot) = measure(
            "camera VJP", lambda x, a, c: jax.vjp(camera_only, x, a)[1](c), (p, f, w), 3
        )

        if mode == "camera":
            projected = np.asarray(direct, float) @ d + np.sum(np.asarray(cot, float) * np.asarray(df))
            np.testing.assert_allclose(projected, saved["g"] @ d, rtol=1e-4 if dtype == np.float32 else 1e-8)
            return

        def pull(x, c):
            return jax.vjp(lambda z: volume(z)[0], x)[1](c)[0]

        _, indirect = measure("population VJP", pull, (p, cot), 3)
        checkpoint = lm.checkpoint
        with patch.object(
            lm, "checkpoint", lambda fn: fn if fn.__name__ == "render_plane" else checkpoint(fn)
        ):
            _, tape = measure("population retained VJP", lambda x, c: pull(x, c), (p, cot), 3)

        def select(fn):
            if fn.__name__ != "render_plane":
                return checkpoint(fn)
            return checkpoint(fn, policy=lambda prim, *args, **kw: prim.name == "while")

        with patch.object(lm, "checkpoint", select):
            _, partial = measure("population while VJP", lambda x, c: pull(x, c), (p, cot), 3)
            _, full = measure("whole while VJP", lambda x, c: jax.vjp(images, x)[1](c)[0], (p, w), 3)
        for grad in [direct + indirect, direct + tape, direct + partial, full]:
            print("split", grad, saved["g"])
            np.testing.assert_allclose(grad, saved["g"], rtol=2e-4 if dtype == np.float32 else 1e-8)
        cat = load_lamda_catalog(cfg.lines[0].catalog, levels=8)

        def rates(x):
            o = 0.05 * jnp.exp(x[3])
            return lm._cloud_collision_rates(
                cat,
                {2: 1 - o, 3: o},
                rho * jnp.exp(x[0]) / ref.MASS_PER_H2,
                jnp.full_like(jnp.asarray(rho), 18 * jnp.exp(x[1])),
                dtype,
                vacuum_limit=True,
            )

        measure("downward rates", rates, (p,), 5)
        return
    _, (f, ok, it, err) = measure("volume", volume, (p,), 3)
    print(
        "OK",
        ok.sum(),
        ok.size,
        "max iterations/error",
        it.max(),
        err.max(),
        "density cm-3",
        np.percentile(rho / ref.MASS_PER_H2 / 1e6, [0, 50, 100]),
    )
    for flag in [True, False]:
        a = rho[np.asarray(ok[0]) == flag] / ref.MASS_PER_H2
        if a.size:
            print(flag, len(a), a.min(), a.max())
    assert ok.all() and jnp.isfinite(f).all()
    cat = load_lamda_catalog(cfg.lines[0].catalog, levels=8)
    pop = np.asarray(f)
    margin = pop[..., cat.lower] * (cat.weights[cat.upper] / cat.weights[cat.lower]) - pop[..., cat.upper]
    print("minimum absorption population difference", margin.min())
    assert margin.min() >= 0
    np.testing.assert_allclose(pop.sum(-1), 1, atol=2e-6, rtol=0)
    d = jnp.asarray([0.3, -0.2, 0.4, 0.6, -0.5, 0.7], dtype)
    push, df = measure("volume JVP", lambda x, t: jax.jvp(lambda a: volume(a)[0], (x,), (t,))[1], (p, d), 3)
    for unit in jnp.eye(6, dtype=dtype)[:4]:
        delta = np.asarray(push(p, unit))
        print("tangent", unit, np.isfinite(delta).all(), abs(delta.sum(-1)).max(), abs(delta).max())
        assert np.isfinite(delta).all() and abs(delta.sum(-1)).max() < 1e-8
    exe, y = measure("images", images, (p,), 3)
    _, dy = measure("image JVP", lambda x, t: jax.jvp(images, (x,), (t,))[1], (p, d), 3)
    w = weights(y, dtype)
    _, g = measure("image VJP", lambda x, c: jax.vjp(images, x)[1](c)[0], (p, w), 3)

    def dot(arr):
        return sum(np.sum(np.asarray(a, float) * np.asarray(b, float)) for a, b in zip(arr, w, strict=True))

    print("grad", g, "adjoint", dot(dy), g @ d)
    np.testing.assert_allclose(dot(dy), g @ d, rtol=1e-3 if dtype == np.float32 else 1e-8)
    np.savez(
        root / f"escape{n}_{dtype.__name__}.npz",
        f=f,
        df=df,
        g=g,
        **dict(zip(keys, y)),
        **dict(zip(["d_" + k for k in keys], dy)),
    )
    if dtype == np.float64:
        h = 2e-4
        for unit in jnp.eye(6):
            slope = (dot(exe(h * unit)) - dot(exe(-h * unit))) / (2 * h)
            print("FD", unit, slope)
            np.testing.assert_allclose(slope, g @ unit, rtol=1e-4, atol=1e-5)


def audit(root, n):
    from benchmarks.oh_receiver import EDGES

    cfg = load_config(root / "scene.toml", (f"observation.oblique.image_shape=[{n // 2},{n // 2}]",))
    gas = cfg.lines[0].catalog
    check_tables(gas, cfg.lines[0].zeeman_catalog)
    cat = load_lamda_catalog(gas, levels=8)
    full = load_lamda_catalog(gas)
    sl = slice(16 - n // 2, 16 + n // 2)
    if cfg.input.cell_size_m != LENGTH or tuple(cfg.observation.oblique.los_direction) != (1, 2, 3):
        raise ValueError("Use the default CoreFinder view")
    data = np.load(root / "cloud.npz")
    rho, b, v = [data[k][sl, sl, sl] for k in ["density", "magnetic_field", "velocity"]]
    camera = prepare_forward_camera(cfg, {"density": rho}).camera
    i, j = n // 4, n // 4 - 1
    ids, ds = (a[i, j, 0] for a in camera.paths)
    ids, ds = ids[ds > 0], ds[ds > 0]
    los = -camera.basis[2]
    field = b.reshape(-1, 3)[ids] @ camera.basis.T
    velocity = v.reshape(-1, 3)[ids] @ los
    nodes = np.polynomial.legendre.leggauss(8)[0]
    channels = (EDGES[:-1, None] + np.diff(EDGES)[:, None] * (nodes + 1) / 2).ravel()
    nu = cat.frequency_hz
    bath = 2 * ref.H * nu**3 / ref.C**2 / np.expm1(ref.H * nu / (ref.K * 2.725))
    selected = np.r_[ids, rho.argmin(), rho.argmax()]
    radiation = np.repeat(bath[:, None], len(selected), axis=1)

    def solve(h):
        hydrogen = rho.ravel()[selected] / ref.MASS_PER_H2 * np.exp(0.3 * h)
        t = np.full_like(hydrogen, 18 * np.exp(-0.2 * h))
        a = 1e-7 * np.exp(0.4 * h)
        ortho = 0.05 * np.exp(0.6 * h)
        f, tau, _ = ref.reference_populations(
            cat,
            radiation,
            np.zeros_like(radiation),
            temperatures=t,
            abundance=a,
            colliders={"2": 1 - ortho, "3": ortho},
            bands=nu,
            hydrogen=hydrogen,
            micro_width=70.0,
            escape_length=LENGTH,
        )
        assert tau.min() > 0
        if h == 0:
            print("selected depths", tau.min(), tau.max(), tau[:, 1:3].max())
        stokes = np.stack(
            [
                ref.reference_stokes(
                    f[:-2],
                    full,
                    transition=number,
                    temperatures=t[:-2],
                    abundance=a,
                    magnetic=field * np.exp(0.7 * h),
                    velocity=velocity - 35 * h,
                    length=ds,
                    channels=channels,
                    hydrogen=hydrogen[:-2],
                    micro_width=70.0,
                    bath=2.725,
                )
                for number in LINES.values()
            ]
        )
        return f, stokes

    f, y = solve(0)
    h = 2e-4
    df, dy = [(a - b) / (2 * h) for a, b in zip(solve(h), solve(-h), strict=True)]
    with np.load(root / f"escape{n}_float32.npz") as a, np.load(root / f"escape{n}_float64.npz") as b:
        for key in b.files:
            if key.endswith("iquv"):
                error = abs(a[key] - b[key]).max((0, 1, 2)) / np.maximum(abs(b[key]).max((0, 1, 2)), 1e-60)
                print(key, error)
                assert error.max() < 5e-5
        np.testing.assert_allclose(a["g"], b["g"], rtol=5e-4)
        np.testing.assert_allclose(a["f"], b["f"], atol=3e-7)
        np.testing.assert_allclose(a["df"], b["df"], atol=2e-7)
    for prec in ["float32", "float64"]:
        with np.load(root / f"escape{n}_{prec}.npz") as out:
            for prefix, pop, target in [("", f, y), ("d_", df, dy)]:
                actual = out["df" if prefix else "f"].reshape(2, -1, 8)[:, selected]
                image = np.stack([out[prefix + f"line_{k}_iquv"][:, i, j] for k in LINES])
                assert abs(actual - pop).max() < (3e-7 if prec == "float32" else 1e-9)
                assert (abs(image - target).max(1) / abs(target).max(1)).max() < (
                    3e-5 if prec == "float32" else 1e-7
                )
                print(
                    n,
                    prec,
                    prefix,
                    "pop abs",
                    abs(actual - pop).max(),
                    "image",
                    abs(image - target).max(1) / abs(target).max(1),
                )


def controls(root):
    """Hold local column fixed while splitting the camera segment or varying OH."""
    from dataclasses import replace

    dtype = np.float64 if jax.config.x64_enabled else np.float32

    def test(count, fixed=None, invalid=False):
        cfg = load_config(
            root / "scene.toml",
            [
                f"input.cell_size_m={LENGTH / count}",
                "observation.oblique.los_direction=[0,0,1]",
                "observation.oblique.sky_up=[0,1,0]",
                "observation.oblique.image_shape=[1,1]",
                "observation.oblique.ray_batch_size=1",
                f'run.precision="{dtype.__name__}"',
            ],
        )
        if fixed is None:
            lines = tuple(
                replace(
                    line,
                    mode="zeeman_escape_probability",
                    levels=8,
                    escape_length_m=LENGTH,
                    collider_fractions=((2, 0.95), (3, 0.05)),
                    abundance_per_h2=1e-7,
                )
                for line in cfg.lines
            )
        else:
            lines = tuple(
                replace(line, mode="zeeman_populations", levels=None, abundance_per_h2=None)
                for line in cfg.lines
            )
        cfg = replace(cfg, lines=lines)
        rho = np.full((1, 1, count), 2e10 * ref.MASS_PER_H2, dtype)
        camera = prepare_forward_camera(cfg, {"density": rho})
        cats = prepare_line_catalogs(cfg)

        def solve(s):
            fields = {
                "density": rho,
                "gas_temperature_k": np.full_like(rho, 18),
                "velocity": np.array([0, 0, 40], dtype),
                "magnetic_field": np.array([2, 3, 4], dtype) * 1e-9,
            }
            a = 1e-7 * jnp.exp(s)
            params = {}
            for i, k in enumerate(LINES):
                if fixed is None:
                    fields[k + "_escape_length_m"] = LENGTH * jnp.exp(-s)
                    if invalid and i == 0:
                        fields[k + "_escape_length_m"] = -LENGTH
                    params[k] = {"abundance_per_h2": a}
                else:
                    # Prescribed mode takes the complete 24-level table.
                    # Only the low four entries enter these two windows.
                    fields[k + "_populations_m3"] = (
                        jnp.pad(fixed[i], ((0, 0), (0, 0), (0, 0), (0, 16)))
                        * ((rho / ref.MASS_PER_H2) * a)[..., None]
                    )
            out = render_forward(cfg, fields, camera=camera, line_catalogs=cats, parameters={"lines": params})
            image = jnp.stack([out[f"line_{k}_contrast_iquv"] for k in LINES])
            f = jnp.stack([out[f"line_{k}_population_fraction"] for k in LINES]) if fixed is None else fixed
            return f, image

        return jax.jit(lambda s: jax.jvp(solve, (s,), (jnp.ones_like(s),)))(jnp.asarray(0.0, dtype))

    (bad, _), (dbad, _) = test(1, invalid=True)
    assert np.isnan(bad[0]).all() and np.isnan(dbad[0]).all()
    assert np.isfinite(bad[1]).all() and np.isfinite(dbad[1]).all()
    (f, image), (df, di) = test(1)
    assert np.isfinite(f).all() and np.max(abs(df)) < 1e-8 and np.max(abs(di)) > 0
    for (other, y), (delta, dy) in (test(2), test(1, f)):
        np.testing.assert_allclose(other, np.broadcast_to(f, other.shape), rtol=1e-5)
        assert np.max(abs(delta)) < 1e-8
        for actual, target in [(y, image), (dy, di)]:
            e = abs(actual - target).max((1, 2, 3)) / abs(target).max((1, 2, 3))
            print("column invariant", abs(delta).max(), e)
            assert e.max() < (5e-5 if dtype == np.float32 else 1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("n", type=int, choices=(16, 32))
    parser.add_argument("mode", choices=("measure", "replay", "cli", "audit", "profile", "camera", "controls"))
    args = parser.parse_args()
    root, n, mode = args.root, args.n, args.mode
    if mode == "audit":
        audit(root, n)
    elif mode == "controls":
        controls(root)
    else:
        run(root, n, mode)
