"""M23 experiment with one population vector per eight supplied gas cells."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP, HYDROGEN_MASS
from jaxpolrt.excitation import (
    _collision_rates, _normalized_generator, _population_balance_error, _rate_scale, _solve_implicit_krylov,
)
from jaxpolrt.nonlocal_transport import cartesian_excitation_transport
from .cats_co_camera import replay
from .cats_co_memory import measure
from .cats_co_oblique import prepare_geometry
from .cats_co_oblique_sweep import material
from .cats_co_p0 import _memory, forward
from .cats_co_refinement import subdivide
from .cats_co_spatial import peak_error, unpack
from .cats_co_subcell import paired_camera
from .nonlocal_cartesian import Cloud, CO_CATALOG_SHA256, co_catalog, jax_inputs


def restrict(values, density):
    """Molecule-weighted average before any per-parent rate scaling."""
    n = density.shape[0] // 2
    cells = (n, 2) * 3
    extra = values.shape[1:]
    weights = density.reshape(cells + (1,) * len(extra))
    axes = (1, 3, 5)
    return ((weights * values.reshape(cells + extra)).sum(axis=axes)
            / weights.sum(axis=axes)).reshape((n**3,) + extra)


def solve(catalog, scale, fields, rays, data):
    """Positive equal-volume gas only. Child-resolved transport, parent balance."""
    width, velocity, variance, strength, bath = data
    rho = fields["density"]
    temp = fields["gas_temperature_k"]
    scene = Cloud(fields["cell_size_m"], rho / (2.8 * HYDROGEN_MASS), 1e-4 * scale,
                  temp, fields["velocity"], 85., fields["velocity_variance_m2_s2"])
    down, _, _ = jax_inputs(catalog, scene)
    n = rho.shape[0] // 2
    levels = catalog.weights.size
    collision = _collision_rates(down, catalog.energies_k, catalog.weights, temp)
    collision = restrict(collision.reshape(-1, levels, levels), rho)
    units = _rate_scale(collision, catalog.einstein_a_s * (1 + bath))
    collision = collision / units[:, None, None]
    a = catalog.einstein_a_s / units[:, None]
    upper, lower = catalog.upper, catalog.lower
    ratio = catalog.weights[upper] / catalog.weights[lower]
    exchange, lo, hi, valid = cartesian_excitation_transport(
        jnp.linspace(-2100., 2100., 65), *rays, width.ravel(), velocity, variance, strength * scale, bath,
        grid_shape=rho.shape, active_profiles=jnp.ones(rho.size, dtype=bool),
        ray_batch_size=64, spectral_batch_size=128)
    parent = jnp.arange(n**3).reshape((n,) * 3)
    for axis in range(3):
        parent = jnp.repeat(parent, 2, axis=axis)
    parent = parent.ravel()
    empty = jnp.zeros(n**3, dtype=bool)
    target = jnp.zeros((n**3, levels)).at[:, 0].set(1.)

    def rates(escape, incident):
        r = collision.at[:, upper, lower].add(a * (escape + incident))
        return r.at[:, lower, upper].add(a * ratio * incident)

    def populations(f):
        return f[:, upper], ratio * f[:, lower] - f[:, upper]

    def matrix(f):
        # Shared fractions make the target-cell source elimination commute
        # with summation of the child balance equations at the root.
        escape, remote = exchange(*populations(f[parent]))
        return _normalized_generator(rates(restrict(escape, rho), restrict(remote, rho)), empty)

    def residual(f):
        return jnp.einsum("cij,cj->ci", matrix(f), f) - target

    def iterate(_, initial):
        def step(state):
            i, f, _ = state
            new = jnp.linalg.solve(matrix(f), target[..., None])[..., 0]
            return i + 1, new, jnp.max(jnp.abs(new - f) / jnp.maximum(jnp.abs(new), 1e-16))

        i, f, change = lax.while_loop(lambda t: (t[0] < 500) & (t[2] > 2e-10), step,
                                      (0, initial, jnp.inf))
        return f, (i.astype(f.dtype), change)

    def tangent(linear, rhs):
        return _solve_implicit_krylov(linear, rhs, 2e-10, 48,
                                      rate_blocks=_normalized_generator(rates(1, bath), empty),
                                      restart=16, row_basis=True)

    initial = catalog.weights * jnp.exp(-catalog.energies_k / temp.reshape(-1, 1))
    initial = restrict(initial / initial.sum(axis=-1, keepdims=True), rho)
    f, (iterations, change) = lax.custom_root(residual, initial, iterate, tangent, has_aux=True)
    up, diff = populations(f[parent])
    photons = exchange(up, diff, total_occupation=True)
    balance = _population_balance_error(rates(1, restrict(photons, rho)), f)
    ok = valid & (change <= 2e-10) & jnp.all(diff > 0) & jnp.all(photons >= 0)
    return f.reshape(n, n, n, levels), (ok, iterations, balance.max(), lo, hi)


def problem(catalog, mode, angles):
    gas = scene_fields(8)
    fields = scene_fields(4) if mode == "coarse" else gas
    grid, _ = prepare_geometry(2, len(fields["density"]), fields["cell_size_m"], angles, True, grouped=True)
    data = material(catalog, fields)[:5] if mode == "projected" else ()

    def predict(scale, fields, gas, grid, data):
        if mode == "projected":
            f, diag = solve(catalog, scale, fields, grid[:3], data)
        else:
            (image, f), diag = forward(catalog, scale, fields, grid, krylov_restart=16)
        if mode == "fine":
            return (image, f), diag
        return (paired_camera(catalog, gas, f, scale), f), diag

    args = jax.block_until_ready(jax.device_put((np.float64(1), fields, gas, grid, data)))
    return predict, args


def experiment(catalog, mode, angles):
    predict, args = problem(catalog, mode, angles)

    def response(scale, *args):
        return jax.jvp(lambda s: predict(s, *args), (scale,), (jnp.ones_like(scale),), has_aux=True)

    return measure(response, args, 2)


def validate(diag):
    ok, iterations, balance, lo, hi = diag
    if not ok or not 0 <= balance <= 1e-9 or not .995 <= lo <= hi <= 1.005:
        raise ValueError(f"Failed rate or coverage check {diag}")
    return dict(iterations=int(iterations), balance=float(balance), coverage=[float(lo), float(hi)])


def endpoints(catalog, angles):
    predict, args = problem(catalog, "projected", angles)

    @jax.jit
    def population(scale, *inputs):
        (_, f), diag = predict(scale, *inputs)
        return f, diag

    gas = scene_fields(8)
    stats = []

    def endpoint(s):
        f, diag = jax.device_get(population(np.float64(s), *args[1:]))
        stats.append(dict(validate(diag), scale=s))
        child = subdivide(f)
        w = replay(catalog, dict(gas, density=gas["density"] * s), child, np.zeros_like(child))
        return unpack(w)[0], f

    derivatives = {}
    for h in (.002, .001):
        plus, minus = endpoint(1 + h), endpoint(1 - h)
        for name, high, low in zip(("dw", "df"), plus, minus, strict=True):
            derivatives[f"{name}_{h}"] = (high - low) / (2 * h)
    return derivatives, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=("projected", "fine", "coarse", "fd"))
    parser.add_argument("--angles", type=int, choices=(4, 16), default=4)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 molecular catalog")
    if args.mode == "fd":
        derivatives, stats = endpoints(catalog, args.angles)
        args.directory.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(args.directory / f"fd-{args.angles}.npz", **derivatives,
                            meta=json.dumps(stats, allow_nan=False))
        return
    result, timing = experiment(catalog, args.mode, args.angles)
    (w, f), (dw, df), diag = result
    record = dict(validate(diag), timing=timing, rss_bytes=_memory(), mode=args.mode, angles=args.angles,
                  jax=jax.__version__, backend=jax.default_backend(), catalog_sha256=CO_CATALOG_SHA256,
                  crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest())
    if np.any(f < 0) or not np.all(np.isfinite(f)):
        raise ValueError("Invalid fractions")
    for x, total in ((f, 1), (df, 0)):
        np.testing.assert_allclose(x.sum(-1), total, atol=1e-9, rtol=0)
    child, tangent = (f, df) if args.mode == "fine" else (subdivide(f), subdivide(df))
    camera = unpack(replay(catalog, scene_fields(8), child, tangent), pixels=len(f))
    record["replay"] = float(peak_error(camera, np.stack([w, dw])).max())
    np.testing.assert_array_less(record["replay"], 1e-10)
    args.directory.mkdir(exist_ok=True, parents=True)
    path = args.directory / f"{args.mode}-{args.angles}.npz"
    np.savez_compressed(path, w=w, dw=dw, f=f, df=df, meta=json.dumps(record, allow_nan=False))
    print(record, flush=True)


if __name__ == "__main__":
    main()
