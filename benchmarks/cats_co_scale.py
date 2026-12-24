"""Fixed-aperture M23 size ladder. Run one grid and one mode per process."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import k

from examples.cats_co_scene import _smooth, scene_fields
from examples.cats_data import CELL_LENGTH, HYDROGEN_MASS
from .cats_co_camera import smooth_limit
from .cats_co_memory import measure
from .cats_co_p0 import _memory, camera, forward, geometry
from .cats_co_spatial import peak_error, unpack
from .cats_co_sweep import boltzmann, one_sweep
from .nonlocal_cartesian import Cloud, CO_CATALOG_SHA256, co_catalog


def smooth_fields(n):
    """Analytic cell moments of the same cloud at every size, including above 16³."""
    density, velocity, variance = _smooth(n)
    return dict(density=density, velocity=velocity, velocity_variance_m2_s2=variance,
                gas_temperature_k=np.full(density.shape, 10.))


def lte(catalog, n, tile, repeats):
    # Use the transition frequencies to enforce Kirchhoff's law at line centre.
    fractions = boltzmann(catalog)
    average = np.repeat(np.eye(4), n // 4, axis=1) * (4 / n)
    lengths = (np.full(n, CELL_LENGTH * (16 / n)),) * 3

    def response(fields, pixels, spacing):
        scene = Cloud(spacing, fields["density"] / (2.8 * HYDROGEN_MASS), 1.e-4,
                      fields["gas_temperature_k"], fields["velocity"], 85.,
                      fields["velocity_variance_m2_s2"])
        sigma = jnp.sqrt(k * scene.kinetic_k / catalog.mass_kg + scene.micro_m_s**2)

        def predict(s):
            f = jnp.broadcast_to(fractions, (*scene.kinetic_k.shape, len(fractions)))
            return camera(catalog, scene, scene.hydrogen_m3 * scene.abundance * s, sigma, f,
                          spacing, (pixels,) * 3, ray_batch_size=tile)
        return jax.jvp(predict, (1.,), (1.,))

    args = jax.block_until_ready(jax.device_put((smooth_fields(n), average, lengths)))
    result, record = measure(response, args, repeats)
    record["measurement_rss_bytes"] = _memory()
    # Compare the full map and tangent against independent continuous spatial
    # quadrature at the same 129 camera channels. Keep this outside the timer.
    low, reference = (unpack(smooth_limit(catalog, order)) for order in (24, 48))
    check = peak_error(reference, low)
    np.testing.assert_array_less(check, 1e-10)
    error = peak_error(reference, np.stack(result))
    record.update(reference_check_w_dw=check.max(axis=(1, 2)).tolist(),
                  peak_errors_w_dw=error.max(axis=(1, 2)).tolist(),
                  median_s=float(np.median(record["warm_s"])))
    return result, record


def coupled(catalog, n, model, tile, restart, mode):
    """Profile one radiation sweep, compile the coupled JVP or execute a full solve."""
    start = perf_counter()
    if model == "cats":
        fields = scene_fields(16, model=model)
        fields.pop("cell_size_m")
        material_size = 16
    else:
        fields = smooth_fields(n)
        material_size = n
    grid = geometry((np.linspace(0., 4., n + 1),) * 3, 4, 4 * CELL_LENGTH,
                    compact=True, material_size=material_size)
    paths = grid[2]
    segments = int(np.count_nonzero(paths.length[:, :, 1:])) * n
    # Count true upstream segments, excluding the target's local chord. A
    # batch with any nonempty segment executes the step for all 64 lanes.
    stats = dict(material_size=material_size, geometry_s=perf_counter() - start,
                 grid_bytes=sum(x.nbytes for x in jax.tree.leaves(grid)),
                 upstream_segments_per_sweep=segments, stored_path_shape=list(paths.length.shape))

    if mode == "sweep":
        if material_size != n:
            lookup = np.ix_(*grid[3])
            fields = {key: value[lookup] for key, value in fields.items()}
        stats.update(one_sweep(catalog, fields, grid[:3]))
        return None, stats

    def response(scale, material, mesh):
        def predict(s):
            return forward(catalog, s, material, mesh, keep_layers=True,
                           camera_batch=tile, krylov_restart=restart)
        return jax.jvp(predict, (scale,), (jnp.ones_like(scale),), has_aux=True)

    args = jax.block_until_ready(jax.device_put((np.float64(1.), fields, grid)))
    result, record = measure(response, args, 0, compile_only=mode == "compile")
    stats.update(record, measurement_rss_bytes=_memory())
    if mode == "compile":
        return None, stats
    (w, _, f), (dw, _, df), diag = result
    if (not diag[0] or not 0 <= diag[2] <= 1e-9 or not .995 <= diag[3] <= diag[4] <= 1.005
            or not all(np.isfinite(x).all() for x in (w, dw, f, df))):
        raise RuntimeError(f"Invalid equilibrium, profile coverage or tangent {diag}")
    np.testing.assert_allclose(f.sum(axis=-1), 1., rtol=0, atol=1e-9)
    np.testing.assert_allclose(df.sum(axis=-1), 0., rtol=0, atol=1e-9)
    stats.update(iterations=int(diag[1]), balance=float(diag[2]), coverage=list(map(float, diag[3:])))
    return (w, dw), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lte", "compile", "coupled", "sweep"), required=True)
    parser.add_argument("--model", choices=("cats", "smooth"), default="smooth")
    parser.add_argument("--size", type=int, choices=(8, 16, 32, 64, 128), required=True)
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--restart", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3, help="warm LTE camera samples")
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-scale"))
    args = parser.parse_args()
    if min(args.tile, args.restart, args.repeats) < 1:
        parser.error("positive tile, restart and repeat counts required")
    if args.model == "cats" and (args.mode == "lte" or args.size < 16):
        parser.error("CATS requires N >= 16 and fixed native 16³ gas. LTE uses the continuous smooth cloud.")
    jax.config.update("jax_enable_x64", True)
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned CO catalog")
    report = dict(mode=args.mode, size=args.size, model=args.model, tile=args.tile,
                  jax=jax.__version__, backend=jax.default_backend(), device=jax.devices()[0].device_kind)
    if args.mode == "lte":
        result, stats = lte(catalog, args.size, args.tile, args.repeats)
    else:
        if args.mode == "sweep":
            report.pop("tile")
        else:
            report["restart"] = args.restart
        result, stats = coupled(catalog, args.size, args.model, args.tile, args.restart, args.mode)
    report.update(stats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.model}-{args.mode}-{args.size}"
    if result is not None:
        np.savez_compressed(path.with_suffix(".npz"), w=result[0], dw=result[1])
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "temporary bytes", stats["temp_bytes"], "execution s", stats.get("first_s"))


if __name__ == "__main__":
    main()
