"""Fixed-grid M23 vacuum and derivative controls. Run after the tutorial CLI."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.cats_co_scene import scene_fields
from jaxpolrt import load_config, prepare_line_catalogs, prepare_nonlocal_geometry, render_forward
from .cats_co import EXAMPLE
from .cats_co_reference import _VELOCITY, _camera, _solve, m20


def control(options, collar=False):
    """Render native cubes and gas-only abundance derivatives at fixed cell size."""
    tolerance = 1e-10
    config = load_config(EXAMPLE, [*options, f"lines.co.nonlocal_excitation.tolerance={tolerance}"])
    fields = scene_fields(4)
    if collar:
        for key, value in fields.items():
            if np.ndim(value):
                widths = [(1, 1)] * 3 + [(0, 0)] * (value.ndim - 3)
                fields[key] = np.pad(value, widths, mode="constant" if key == "density" else "edge")
    gas = fields["density"] > 0
    catalogs = prepare_line_catalogs(config)
    geometry = prepare_nonlocal_geometry(config, fields)

    def render(scale, data):
        abundance = scale * config.lines[0].abundance_per_h2 * gas
        p = render_forward(config, dict(data, co_abundance_per_h2=abundance),
                           line_catalogs=catalogs, nonlocal_geometry=geometry)
        cubes = jnp.stack([p[f"view_m{axis}__line_co_iquv"] for axis in "xyz"])
        boundary = jnp.stack([p[f"view_m{axis}__line_co_boundary_iquv"] for axis in "xyz"])
        return (cubes, p["line_co_population_fraction"], boundary), tuple(
            p["line_co_excitation_" + k] for k in ("converged", "iterations", "relative_balance_error")
        )

    @jax.jit
    def run(data):
        return jax.jvp(lambda s: render(s, data), (1.,), (1.,), has_aux=True)

    primal, tangent, (ok, iterations, residual) = jax.device_get(run(fields))
    print("collar", collar, "iterations", np.max(iterations), "balance", np.max(residual))
    if not np.all(ok) or not np.max(residual) <= tolerance:
        raise RuntimeError("Unresolved CO populations")
    if not all(np.isfinite(x).all() for x in jax.tree.leaves((primal, tangent))):
        raise RuntimeError("Nonfinite camera or population response")
    return primal, tangent


def check_collar(options, bare):
    padded = control(options, collar=True)
    for (cube, pop, bath), (outer, fractions, incident) in zip(bare, padded, strict=True):
        np.testing.assert_array_equal(incident, bath)
        rim = np.ones((6, 6), dtype=bool)
        rim[1:-1, 1:-1] = False
        vacuum = outer[:, :, :, rim, :]
        np.testing.assert_allclose(vacuum, np.broadcast_to(bath[..., None, :], vacuum.shape),
                                   rtol=1e-13, atol=0)
        np.testing.assert_allclose(fractions[1:-1, 1:-1, 1:-1], pop, rtol=1e-7, atol=1e-11)
        if not np.all(np.max(abs(cube[..., 0]), axis=(2, 3, 4)) > 0):
            raise ValueError("Expected signal in every line and view")
        np.testing.assert_array_equal(cube[..., 1:], 0)
        interior = outer[:, :, :, 1:-1, 1:-1]
        print("maximum absolute cube difference", np.max(abs(interior - cube)))
        np.testing.assert_allclose(interior, cube, rtol=1e-8, atol=1e-30)
    np.testing.assert_array_equal(padded[1][2], 0)


def check_reference(catalog, products, bare):
    """Use independent voxel intersections, SciPy rates and ordered cameras."""
    cubes, pop, _ = bare[0]
    scene, (fractions, _, residual) = _solve(catalog, 2.)
    print("SciPy balance", residual)
    np.testing.assert_allclose(pop, fractions, rtol=1e-8, atol=0)
    with np.load(products, allow_pickle=False) as p:
        meta = json.loads(p["metadata_json"].item())
        if (meta["catalogs"]["co"]["catalog"]["sha256"] != m20.CO_CATALOG_SHA256
                or not p["line_co_excitation_converged"].item()):
            raise ValueError("Expected converged CLI products for the pinned M23 catalog")
        np.testing.assert_allclose(p["line_co_population_fraction"], pop, rtol=1e-9, atol=0)
        for axis, name in enumerate("xyz"):
            prefix = f"view_m{name}__line_co_"
            bath, absolute, peak = _camera(catalog, scene, fractions, axis)
            print(name, "peak tau", peak)
            np.testing.assert_array_less(10., peak)
            np.testing.assert_allclose(p[prefix + "velocity_receding_m_s"], _VELOCITY, atol=1e-10, rtol=0)
            np.testing.assert_allclose(p[prefix + "iquv"], cubes[axis], rtol=1e-9, atol=0)
            np.testing.assert_allclose(p[prefix + "boundary_iquv"][..., 0], bath, rtol=1e-12, atol=0)
            np.testing.assert_allclose(cubes[axis, ..., 0], absolute, rtol=1e-8, atol=0)

    def endpoint(scale):
        # The M23 reference scale is relative to 1e-4, our multiplier to 2e-4.
        cloud, (f, _, _) = _solve(catalog, 2 * scale)
        maps = []
        for axis in range(3):
            bath, intensity, _ = _camera(catalog, cloud, f, axis)
            maps.append(np.trapezoid(intensity - bath[..., None, None], _VELOCITY, axis=1))
        return np.stack(maps), f

    dcube, df, _ = bare[1]  # The incident bath is independent of abundance.
    dw = np.trapezoid(dcube[..., 0], _VELOCITY, axis=2)
    for step in (.002, .001):
        plus, minus = endpoint(1 + step), endpoint(1 - step)
        fd, df_fd = ((a - b) / (2 * step) for a, b in zip(plus, minus, strict=True))
        map_error = np.max(abs(fd - dw), axis=(-2, -1)) / np.max(abs(fd), axis=(-2, -1))
        pop_error = np.max(abs(df_fd - df)) / np.max(abs(df_fd))
        print("step", step, "peak-relative errors (W, fractions)", map_error.max(), pop_error)
        np.testing.assert_array_less([map_error.max(), pop_error], 1e-5)


def main():
    folder = EXAMPLE.parents[1] / "build/cats_co"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=Path, required=True)
    parser.add_argument("--co-catalog", type=Path, default=folder / "molecule_co.inp")
    args = parser.parse_args()
    catalog, source = m20.co_catalog(args.co_catalog, levels=3)
    if source["catalog_sha256"] != m20.CO_CATALOG_SHA256:
        parser.error("expected pinned M23 CO catalog")
    jax.config.update("jax_enable_x64", True)
    options = [f"lines.co.catalog={json.dumps(str(args.co_catalog.resolve()))}",
               "lines.co.levels=3", "lines.co.abundance_per_h2=2e-4",
               "lines.co.nonlocal_excitation.polar_order=4",
               "lines.co.nonlocal_excitation.azimuth_count=4",
               "lines.co.nonlocal_excitation.channels=65"]
    bare = control(options)
    check_collar(options, bare)
    check_reference(catalog, args.products, bare)


if __name__ == "__main__":
    main()
