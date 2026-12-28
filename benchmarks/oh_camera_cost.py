"""Profile a dispersed, mixed OH and polarized dust camera on CATS."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.cats_camera_cost import measure
from benchmarks.oh_pair import check_tables
from examples.cats_data import CATS_CROP, CELL_LENGTH, load_crop
from jaxpolrt import load_config, prepare_forward_camera, prepare_line_catalogs, render_forward


def run(args, root):
    gas = args.catalog.resolve() / "oh@hfs.dat"
    split = gas.with_name("oh@hfs_zeeman.dat")
    check_tables(gas, split)
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    n = args.grid // 16
    arrays = load_crop(CATS_CROP)
    for axis in range(3):
        arrays = tuple(a.repeat(n, axis) for a in arrays)
    rho, b, v = (a.astype(dtype) for a in arrays)
    mode = "zeeman_populations" if args.populations else "zeeman"
    abundance = "" if args.populations else f"abundance_per_h2={args.abundance}"
    dust_config = "" if args.line_only else """[dust]
temperature_k=18.0
kappa_i_m2_kg=0.01
alignment=0.8
"""
    dust = "" if args.line_only else "dust_kappa_i_m2_kg=0.01\ndust_kappa_p_m2_kg=0.0015"
    scene = root / "scene.toml"
    scene.write_text(f"""
[input]
format="npz"
path="cloud.npz"
cell_size_m={CELL_LENGTH / n}
{dust_config}[lines.oh]
mode="{mode}"
catalog={json.dumps(str(gas))}
zeeman_catalog={json.dumps(str(split))}
transitions=[3]
temperature_k=10.0
{abundance}
micro_sigma_m_s=70.0
dispersion=true
damping="natural"
background_temperature_k=2.725
{dust}
[observation]
line_channels=17
line_velocity_min_m_s=-1200.0
line_velocity_max_m_s=1200.0
output_contrast=true
[observation.oblique]
los_direction=[1,2,3]
sky_up=[0,0,1]
image_shape=[{args.pixels},{args.pixels}]
pixel_size_m={1.5 * CELL_LENGTH}
subpixels=1
ray_batch_size={args.rays}
[run]
channel_batch_size={args.channels}
precision="{dtype.__name__}"
output="out.npz"
""")
    cfg = load_config(scene)
    cats = prepare_line_catalogs(cfg)
    start = perf_counter()
    cam = prepare_forward_camera(cfg, {"density": rho})
    paths = cam.camera.paths
    print(args, dtype, "geometry_s", perf_counter() - start, paths.length.shape,
          "active", np.count_nonzero(paths.length), "bytes", sum(x.nbytes for x in paths), flush=True)
    keys = ("line_oh_iquv", "line_oh_contrast_iquv")

    # Prescribed fractional populations for levels 1 through 4 in file order.
    fractions = np.zeros(24, dtype)
    fractions[:4] = [3, 5, 2.97, 4.95]
    fractions /= fractions.sum()

    def fields(r, field, velocity):
        data = dict(density=r, magnetic_field=field, velocity=velocity)
        if args.populations:
            data["oh_populations_m3"] = (r * (args.abundance / (2.8 * 1.6735575e-27)))[..., None] * fractions
        return data

    def render(r, field, velocity):
        out = render_forward(cfg, fields(r, field, velocity), camera=cam, line_catalogs=cats)
        return jnp.stack([out[k] for k in keys])

    x = jax.device_put((rho, b, v))
    d = jax.device_put((.1 * rho, .15 * np.roll(b, 1, axis=-1), .05 * v))
    jax.block_until_ready((x, d))
    f, y = measure("forward", render, x, args.repeats)
    _, (_, dy) = measure("jvp", lambda a, t: jax.jvp(render, a, t), (x, d), args.repeats)
    w = jax.block_until_ready(jnp.asarray(np.random.default_rng(5).normal(size=y.shape), dtype))
    _, g = measure("vjp", lambda a, p: jax.vjp(render, *a)[1](p), (x, w), args.repeats)
    h = .02 if dtype == np.float32 else .0002

    def shifted(step):
        return np.asarray(f(*(a + step * t for a, t in zip(x, d, strict=True))))

    fd = (shifted(h) - shifted(-h)) / (2 * h)
    err = relative(dy, fd)
    lhs = np.sum(np.asarray(dy, float) * np.asarray(w))
    rhs = sum(np.sum(np.asarray(a, float) * np.asarray(t)) for a, t in zip(g, d, strict=True))
    print("FD", err, "adjoint", lhs, rhs, flush=True)
    if args.save:
        np.savez(args.save, native=y, tangent=dy, density=g[0], field=g[1], velocity=g[2])
    np.testing.assert_allclose(lhs, rhs, rtol=1e-4 if dtype == np.float32 else 1e-9, atol=0)
    np.testing.assert_array_less(err, .02 if dtype == np.float32 else 1e-5)
    if args.cli:
        inputs = fields(rho, b, v)
        np.savez(root / "cloud.npz", **inputs)
        subprocess.run(["jaxpolrt", "forward", "--config", scene.name], cwd=root, check=True)
        with np.load(root / "out.npz") as data:
            archive = np.stack([data[k] for k in keys])
        error = relative(archive, y)
        print("CLI vs JIT", error)
        if args.populations:
            # Compare identical supplied populations outside the outer JIT,
            # which also forms the populations from density in the AD run.
            eager = render_forward(cfg, inputs, camera=cam, line_catalogs=cats)
            np.testing.assert_array_equal(archive, np.stack([eager[k] for k in keys]))
            if args.save:
                np.savez(args.save.with_suffix(".cli.npz"), native=archive)
        limit = 5e-4 if args.populations else 2e-4
        np.testing.assert_array_less(error, limit if dtype == np.float32 else 1e-9)


def relative(a, b):
    axes = (1, 2, 3)
    return np.max(abs(np.asarray(a) - np.asarray(b)), axis=axes) / np.max(abs(np.asarray(b)), axis=axes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--populations", action="store_true")
    parser.add_argument("--line-only", action="store_true")
    parser.add_argument("--pixels", type=int, default=13)
    parser.add_argument("--grid", type=int, choices=(16, 32), default=16)
    parser.add_argument("--rays", type=int, default=16)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--abundance", type=float, default=3e-7)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--cli", action="store_true")
    with TemporaryDirectory() as tmp:
        run(parser.parse_args(), Path(tmp))
