"""One process per native oblique CATS camera measurement (Linux CPU)."""

import argparse
from pathlib import Path
import resource
import subprocess
import tempfile
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from examples.cats_data import CATS_CROP, CELL_LENGTH, load_crop
from jaxpolrt import load_config, prepare_forward_camera, render_forward


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def measure(name, fn, args, repeats):
    start = perf_counter()
    exe = jax.jit(fn).lower(*args).compile()
    compile_s = perf_counter() - start
    samples = []
    for _ in range(repeats + 1):
        start = perf_counter()
        result = jax.block_until_ready(exe(*args))
        samples.append(1000 * (perf_counter() - start))
    temp = exe.memory_analysis().temp_size_in_bytes / 2**20
    print(name, "compile_s first_ms median_ms temp_MiB rss_peak_MiB",
          *(round(x, 3) for x in (compile_s, samples[0], np.median(samples[1:]), temp, rss())), flush=True)
    return exe, result


def run(root, args):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    rho, field, _ = load_crop(CATS_CROP)
    factor = args.grid // 16
    for axis in range(3):
        rho = rho.repeat(factor, axis)
        field = field.repeat(factor, axis)
    rho, field = rho.astype(dtype), field.astype(dtype)
    pixels = args.pixels
    path = root / "scene.toml"
    path.write_text(f"""
[input]
format = "npz"
path = "cloud.npz"
cell_size_m = {CELL_LENGTH / factor}
[dust]
temperature_k = 18.0
kappa_i_m2_kg = [0.01, 0.02, 0.04]
kappa_p_m2_kg = [0.0015, 0.003, 0.006]
alignment = 0.8
background_temperature_k = 2.725
[observation]
dust_frequencies_hz = [2.3e11, 3.52697e11, 6.67e11]
output_contrast = true
[observation.oblique]
los_direction = [1.0, 2.0, 3.0]
sky_up = [0.0, 0.0, 1.0]
image_shape = [{pixels}, {pixels}]
pixel_size_m = {28 * CELL_LENGTH / pixels}
subpixels = 2
ray_batch_size = {args.batch}
[run]
precision = "{dtype.__name__}"
output = "image.npz"
""")
    cfg = load_config(path)
    start = perf_counter()
    camera = prepare_forward_camera(cfg, {"density": rho})
    prep = perf_counter() - start
    paths = camera.camera.paths
    print(args, dtype.__name__, jax.__version__, jax.devices()[0], "prep_s", round(prep, 4),
          "shape", paths.length.shape, "active", np.count_nonzero(paths.length),
          "path_MiB", sum(x.nbytes for x in paths) / 2**20, "rss_peak_MiB", rss(), flush=True)

    def render(r, b):
        out = render_forward(cfg, {"density": r, "magnetic_field": b}, camera=camera)
        return jnp.stack((out["dust_iquv"], out["dust_contrast_iquv"]))

    def jvp(x, d):
        return jax.jvp(render, x, d)

    def vjp(x, w):
        return jax.vjp(render, *x)[1](w)

    x = jax.device_put((rho, field))
    d = jax.device_put((rho * .2, np.roll(field, 1, axis=-1) * .1))
    jax.block_until_ready((x, d))
    forward, y = measure("forward", render, x, args.repeats)
    _, (_, dy) = measure("jvp", jvp, (x, d), args.repeats)
    w = jax.block_until_ready(jnp.asarray(np.random.default_rng(13).normal(size=y.shape), dtype))
    _, grad = measure("vjp", vjp, (x, w), args.repeats)

    h = .01 if dtype == np.float32 else .0001
    def shifted(step):
        return np.asarray(forward(*(a + step * b for a, b in zip(x, d, strict=True))))

    fd = (shifted(h) - shifted(-h)) / (2 * h)
    np.testing.assert_array_equal(np.asarray(y)[..., 3], 0.)
    np.testing.assert_array_equal(np.asarray(dy)[..., 3], 0.)
    axes = (1, 2, 3)
    err = np.max(abs(fd - np.asarray(dy)), axis=axes)[:, :3] / np.max(abs(fd), axis=axes)[:, :3]
    left = np.sum(np.asarray(w, float) * np.asarray(dy))
    right = sum(np.sum(np.asarray(a, float) * np.asarray(b)) for a, b in zip(grad, d, strict=True))
    print("FD", err, "adjoint", left, right)
    tol = .005 if dtype == np.float32 else 2e-6
    assert np.max(err) < tol
    np.testing.assert_allclose(left, right, rtol=tol, atol=0)
    if args.parent:
        # Repetition of a parent value transposes to summation over its children.
        with np.load(args.parent) as parent:
            for key, value in zip(("native", "tangent", "density", "field"), (y, dy, *grad), strict=True):
                expected = parent[key]
                actual = np.asarray(value)
                if key in ("density", "field"):
                    n = expected.shape[0]
                    r = args.grid // n
                    actual = actual.reshape(n, r, n, r, n, r, -1).sum((1, 3, 5)).reshape(expected.shape)
                assert expected.shape == actual.shape
                error = np.max(abs(actual - expected)) / np.max(abs(expected))
                print(key, "relative to parent", error)
                assert error < (1e-5 if dtype == np.float32 else 1e-10)
    if args.save:
        np.savez(args.save, native=y, tangent=dy, density=grad[0], field=grad[1])
    if args.cli:
        np.savez(root / "cloud.npz", density=rho, magnetic_field=field)
        subprocess.run(["jaxpolrt", "forward", "--config", path.name], cwd=root, check=True)
        with np.load(root / "image.npz") as data:
            for key, expected in zip(("dust_iquv", "dust_contrast_iquv"), y, strict=True):
                np.testing.assert_allclose(data[key], expected, rtol=tol, atol=1e-31)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--pixels", type=int, default=32)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--parent", type=Path, help="compare a saved run at equal or coarser grid resolution")
    parser.add_argument("--save", type=Path, help="save native, JVP and both VJP arrays for comparison")
    parser.add_argument("--cli", action="store_true")
    with tempfile.TemporaryDirectory() as directory:
        args = parser.parse_args()
        if args.repeats < 1:
            parser.error("repeats must be positive")
        run(Path(directory), args)
