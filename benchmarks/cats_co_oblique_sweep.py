"""One M23 compact transport sweep at fixed LTE populations, without a rate solve."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import h, k

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP, HYDROGEN_MASS
from jaxpolrt import load_lamda_catalog
from jaxpolrt.nonlocal_transport import cartesian_excitation_transport
from .cats_co_memory import measure
from .cats_co_oblique import ANGLE_RULES, ORDERS, prepare_geometry
from .cats_co_p0 import _memory
from .cats_co_sweep import boltzmann
from .nonlocal_cartesian import Cloud, CO_CATALOG_SHA256, line_strength


def material(catalog, fields):
    """Match the existing 10 K fixed-source sweep on the CATS aperture."""
    scene = Cloud(fields["cell_size_m"], fields["density"] / (2.8 * HYDROGEN_MASS),
                  1e-4, fields["gas_temperature_k"], fields["velocity"], 85.,
                  fields["velocity_variance_m2_s2"])
    width = np.sqrt(k * scene.kinetic_k / catalog.mass_kg + scene.micro_m_s**2)
    f = np.broadcast_to(boltzmann(catalog), (width.size, catalog.weights.size))
    u, lower = catalog.upper, catalog.lower
    difference = f[:, lower] * (catalog.weights[u] / catalog.weights[lower]) - f[:, u]
    bath = 1 / np.expm1(h * catalog.frequency_hz / (k * 2.725))
    return (width, scene.velocity_m_s.reshape(-1, 3), scene.variance_m2_s2.reshape(-1, 3),
            line_strength(catalog, scene), bath, f[:, u], difference)


def sweep(rays, data, *, ray_batch_size=64):
    width, velocity, variance, strength, bath, upper, difference = data
    exchange, *_ = cartesian_excitation_transport(
        jnp.linspace(-2100., 2100., 65), *rays, width.ravel(), velocity, variance, strength, bath,
        grid_shape=width.shape, active_profiles=jnp.ones(width.size, dtype=bool),
        ray_batch_size=ray_batch_size, spectral_batch_size=128,
    )
    return exchange(upper, difference)


def response(rays, data, *, ray_batch_size=64):
    # Only line density varies with the abundance multiplier at unity.
    def evaluate(strength):
        return sweep(rays, (*data[:3], strength, *data[4:]), ray_batch_size=ray_batch_size)

    return jax.jvp(evaluate, (data[3],), (data[3],))


def run(args, data, dx, grouped, ray_batch_size):
    grid, info = prepare_geometry(args.order, args.size, dx, args.angles, True, grouped=grouped)
    start = perf_counter()
    inputs = jax.block_until_ready(jax.device_put((grid[:3], data)))
    upload = perf_counter() - start
    kernel = partial(response if args.jvp else sweep, ray_batch_size=ray_batch_size)
    result, stats = measure(kernel, inputs, args.repeats)
    stats.update(grouped=grouped, ray_batch_size=ray_batch_size, chords=info["ray_count"], path_bytes=info["path_bytes"],
                 geometry_s=info["geometry_s"], upload_s=upload, process_peak_bytes=_memory())
    for phase in ("compile", "execution"):
        stats.setdefault(f"allocator_peak_after_{phase}_bytes", None)
    arrays = jax.tree.leaves(result)
    if any(not np.isfinite(x).all() or not np.any(x) for x in arrays):
        raise ValueError("Nonfinite or identically zero transport output")
    names = ("transmission", "incident", "d_transmission", "d_incident")
    stats["means"] = {name: float(x.mean()) for name, x in zip(names[:len(arrays)], arrays, strict=True)}
    return arrays, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--levels", type=int, choices=(2, 6), default=6)
    parser.add_argument("--size", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--angles", type=int, choices=ANGLE_RULES, default=4)
    parser.add_argument("--order", type=int, choices=ORDERS, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--jvp", action="store_true", help="include the fixed-population abundance tangent")
    parser.add_argument("--grouped", action="store_true", help="share profiles across chords of one direction")
    parser.add_argument("--ray-batch-size", type=int, default=64)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-batch", type=int, help="check another ray cap with the same layout")
    mode.add_argument("--compare", action="store_true", help="also run the other layout and check all cells")
    args = parser.parse_args(argv)
    if args.ray_batch_size < 1 or (args.compare_batch is not None and args.compare_batch < 1):
        parser.error("ray batch sizes must be positive")
    if args.repeats < 0:
        parser.error("repeats must be nonnegative")
    jax.config.update("jax_enable_x64", True)
    digest = sha256(args.catalog.read_bytes()).hexdigest()
    if args.levels == 6 and digest != CO_CATALOG_SHA256:
        parser.error("expected pinned M23 CO catalog")
    fields = scene_fields(args.size)
    dx = fields["cell_size_m"]
    data = material(load_lamda_catalog(args.catalog, levels=args.levels), fields)
    values, stats = run(args, data, dx, args.grouped, args.ray_batch_size)
    report = dict(size=args.size, angles=args.angles, order=args.order, levels=args.levels,
                  catalog_sha256=digest, crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest(),
                  jax=jax.__version__, device=jax.devices()[0].device_kind, backend=jax.default_backend(),
                  jvp=args.jvp, primary=stats)
    if args.compare or args.compare_batch is not None:
        grouped = not args.grouped if args.compare else args.grouped
        other, report["comparison"] = run(args, data, dx, grouped, args.compare_batch or args.ray_batch_size)
        errors = {}
        for name, x, y in zip(stats["means"], values, other, strict=True):
            np.testing.assert_allclose(x, y, rtol=2e-11, atol=2e-14)
            errors[name] = float(np.max(abs(x - y)) / np.max(abs(x)))
        report["peak_relative_errors"] = errors
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
