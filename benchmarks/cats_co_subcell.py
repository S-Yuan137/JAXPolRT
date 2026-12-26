"""Matched gas controls and a two-depth camera with prescribed parent populations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP, HYDROGEN_MASS
from .cats_co_camera import VELOCITY, _boundary, _prefactor, _ray_columns, replay
from .cats_co_memory import measure
from .cats_co_metrics import area_average
from .cats_co_oblique import prepare, rule
from .cats_co_p0 import forward
from .cats_co_refinement import read_case, split_fields, subdivide
from .cats_co_spatial import peak_error, unpack
from .cats_co_velocity import average_profiles
from .cats_co_velocity_groups import render_velocity_groups
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


def paired_camera(catalog, fields, f, scale):
    """Two child profiles per parent depth, four independent sky rays per pixel.

    The child gas is supplied. Fractions f are constant in each parent.
    Return integrated W on the parent sky. Positive net absorption required.
    """
    n = f.shape[0]
    if f.shape[:3] != (n,) * 3 or fields["density"].shape != (2 * n,) * 3:
        raise ValueError("Expected a cubic gas grid twice the population resolution")
    rest = catalog.frequency_hz[:2]
    delta = f[..., :2] * (catalog.weights[1:3] / catalog.weights[:2]) - f[..., 1:3]
    source = (2 * h / c**2) * rest**3 * f[..., 1:3] / jnp.where(delta > 0, delta, jnp.nan)
    column = fields["density"] * fields["cell_size_m"] / (2.8 * HYDROGEN_MASS)
    intrinsic = k * fields["gas_temperature_k"] / catalog.mass_kg + 85.**2
    maps = []
    for axis in range(3):
        sky = ((axis + 1) % 3, (axis + 2) % 3, axis)

        def children(x):
            return x.transpose(sky).reshape(n, 2, n, 2, n, 2)

        def parents(x):
            return x.transpose(3, *sky)[:, :, None, :, None, :]

        width = jnp.sqrt(intrinsic + fields["velocity_variance_m2_s2"][..., axis])
        contrast = render_velocity_groups(
            VELOCITY, -children(fields["velocity"][..., axis]), children(width),
            children(column) * parents(delta * _prefactor(catalog))[..., None],
            parents(source), _boundary(rest).T.reshape(len(VELOCITY), 2, 1, 1, 1, 1), scale)
        maps.append(jnp.trapezoid(contrast, VELOCITY, axis=0).mean(axis=(2, 4)))
    return jnp.stack(maps)


def profiles(columns, density):
    """Hold pair column or spectral shape fixed, in depth-first camera order."""
    if np.any(density <= 0):
        raise ValueError("Pair controls require positive density")
    pair = average_profiles(columns, 2, 1)
    voxel = average_profiles(columns, 2, 2)
    rho = density[..., None]
    pair_mass = average_profiles(rho, 2, 1)
    voxel_mass = average_profiles(rho, 2, 2)
    return {
        "voxel": voxel,
        "mass_only": voxel * (pair_mass / voxel_mass),
        "shape_only": pair * (voxel_mass / pair_mass),
        "pair": pair,
        "equal_weights": average_profiles(columns / rho, 2, 1) * pair_mass,
    }


def gas_path(catalog, f, df, anchor):
    gas = scene_fields(8)
    start = unpack(replay(catalog, split_fields(), f, df))
    end = unpack(replay(catalog, gas, f, df))
    by_axis = []
    for axis in range(3):
        rho = gas["density"].transpose(axis, (axis + 1) % 3, (axis + 2) % 3)
        by_axis.append(profiles(_ray_columns(catalog, gas, axis), rho))
    maps = {name: unpack(replay(catalog, gas, f, df, profile_at_axis=lambda a: by_axis[a][name]))
            for name in by_axis[0]}
    # Average marginal effects over both orders of introducing mass and shape.
    voxel, pair = maps["voxel"], maps["pair"]
    mass = .5 * ((maps["mass_only"] - voxel) + (pair - maps["shape_only"]))
    shape = .5 * ((maps["shape_only"] - voxel) + (pair - maps["mass_only"]))
    effects = dict(mixture=voxel - start, mass=mass, shape=shape, ordering=end - pair,
                   interaction=pair - maps["mass_only"] - maps["shape_only"] + voxel,
                   weighting=pair - maps["equal_weights"], total=end - start)
    norm = np.max(np.abs(anchor), axis=(-2, -1), keepdims=True)
    np.testing.assert_allclose((voxel - start + mass + shape + end - pair) / norm,
                               (end - start) / norm, atol=1e-13)
    return {key: dict(pixel=float((value / norm)[1, 2, 0, 2, 1]),
                      maxima=np.max(np.abs(value / norm), axis=(1, 2, 3, 4)).tolist())
            for key, value in effects.items()}


def projection():
    """Test the full covariance identity against direct projection of child means."""
    parent = scene_fields(4)
    # Child diagonal variances alone omit within-child cross terms. Use the
    # original 16^3 samples when measuring the full 4^3 covariance instead.
    gas = scene_fields(16)
    rho = gas["density"]
    dv = gas["velocity"] - subdivide(subdivide(parent["velocity"]))

    def block(x):
        return x.reshape((4, 4) * 3 + x.shape[3:]).sum(axis=(1, 3, 5))

    covariance = block(rho[..., None, None] * dv[..., :, None] * dv[..., None, :]) / block(rho)[..., None, None]
    diagonal = parent["velocity_variance_m2_s2"]
    np.testing.assert_allclose(np.diagonal(covariance, axis1=-2, axis2=-1), diagonal, rtol=1e-13)
    rays = rule(16)[0]
    full = np.einsum("ai,...ij,aj->...a", rays, covariance, rays)
    direct = block(rho[..., None] * (dv @ rays.T)**2) / block(rho)[..., None]
    np.testing.assert_allclose(full, direct, rtol=1e-12)
    return float(np.max(np.abs(full - diagonal @ (rays.T**2))))


def errors(ref, test):
    return peak_error(ref, test).max(axis=(1, 2)).tolist()


def coupled_fd(catalog, response):
    """Fresh parent solves and an independent, unmerged child camera."""
    args, _ = prepare("cats", 2, compact=True)
    gas = scene_fields(8)

    @jax.jit
    def solve(scale, material, grid):
        (_, f), diag = forward(catalog, scale, material, grid, krylov_restart=16)
        return f, diag

    endpoints = []

    def endpoint(scale):
        f, (ok, iterations, residual, lo, hi) = jax.device_get(solve(np.float64(scale), *args[1:]))
        if not ok or not 0 <= residual <= 1e-9 or not .995 <= lo <= hi <= 1.005:
            raise ValueError(f"Unresolved abundance endpoint {scale}")
        endpoints.append(dict(scale=scale, iterations=int(iterations), residual=float(residual),
                              coverage=[float(lo), float(hi)]))
        # Scale only the column in this replay. Line widths and f stay fixed.
        material = dict(gas, density=scale * gas["density"])
        child = subdivide(f)
        return unpack(replay(catalog, material, child, np.zeros_like(child)))[0]

    fd = {}
    for step in (.002, .001):
        approx = (endpoint(1 + step) - endpoint(1 - step)) / (2 * step)
        fd[str(step)] = float(peak_error(response, approx).max())
    if fd["0.001"] > 1e-5:
        raise ValueError(f"Coupled derivative mismatch: {fd}")
    return dict(errors=fd, endpoints=endpoints)


def check(catalog, coarse, resolved):
    images, f, df, _ = coarse
    n = len(f)
    gas = scene_fields(2 * n)
    reference = unpack(replay(catalog, gas, subdivide(f), subdivide(df)), pixels=n)

    def predict(s, gas, f, df):
        return paired_camera(catalog, gas, f + (s - 1) * df, s)

    def response(s, gas, f, df):
        return jax.jvp(lambda x: predict(x, gas, f, df), (s,), (jnp.ones_like(s),))

    args = jax.block_until_ready(jax.device_put((np.float64(1), gas, f, df)))
    values, stats = measure(response, args, 3)
    trial = np.stack(values)
    parity = errors(reference, trial)
    np.testing.assert_array_less(parity, 1e-10)
    run = jax.jit(predict)
    fd = {}
    for step in (.002, .001):
        approx = (run(1. + step, *args[1:]) - run(1. - step, *args[1:])) / (2 * step)
        fd[str(step)] = float(peak_error(trial[1], np.asarray(approx)).max())
    if fd["0.001"] > 1e-5:
        raise ValueError(f"Camera tangent mismatch: {fd}")
    spectral = {}
    for channels, limit in ((257, 2000), (385, 3000)):
        dense = replay(catalog, gas, subdivide(f), subdivide(df), velocity=np.linspace(-limit, limit, channels))
        spectral[str(channels)] = errors(reference, unpack(dense, pixels=n))
    coverage = []
    for axis in range(3):
        column = gas["density"] * gas["cell_size_m"] / (2.8 * HYDROGEN_MASS)
        integral = np.trapezoid(_ray_columns(catalog, gas, axis), VELOCITY, axis=-1)
        coverage.append(integral / column.transpose(axis, (axis + 1) % 3, (axis + 2) % 3))
    target = np.stack([area_average(x, 4) for x in resolved[0]])
    result = dict(parity=parity, fd=fd, spectral=spectral, timing=stats,
                  coverage=[float(np.min(coverage)), float(np.max(coverage))],
                  coarse=errors(target, np.stack([area_average(x, 4) for x in images])),
                  paired=errors(target, np.stack([area_average(x, 4) for x in trial])))
    if n == 4:
        result["coupled_fd"] = coupled_fd(catalog, trial[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 molecular catalog")
    crop = sha256(CATS_CROP.read_bytes()).hexdigest()
    runs = {name: read_case(args.directory, name, catalog, crop)
            for name in ("parent", "split", "native", "few", "fine")}
    result = dict(archives={key: value[3]["sha256"] for key, value in runs.items()},
                  crop_sha256=crop, catalog_sha256=CO_CATALOG_SHA256, backend=jax.default_backend(), jax=jax.__version__,
                  max_variance_difference_m2_s2=projection(),
                  path=gas_path(catalog, *runs["split"][1:3], runs["parent"][0]),
                  four=check(catalog, runs["parent"], runs["native"]),
                  eight=check(catalog, runs["few"], runs["fine"]))
    (args.directory / "subcell.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
