"""Measure M23 FP64 temporary storage in the ordered camera and coupled abundance JVP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import k

from examples.cats_co_scene import scene_fields
from examples.cats_data import HYDROGEN_MASS
from .cats_co_layers import settings
from .cats_co_p0 import camera, forward, geometry, mesh
from .cats_co_p0_report import load
from .cats_co_spatial import peak_error
from .nonlocal_cartesian import Cloud, CO_CATALOG_SHA256, co_catalog


def measure(fn, args, repeats, compile_only=False):
    start = perf_counter()
    lowered = jax.jit(fn).lower(*args)
    traced = perf_counter()
    executable = lowered.compile()
    ready = perf_counter()
    memory = executable.memory_analysis()
    metrics = dict(lower_s=traced - start, compile_s=ready - traced,
                   argument_bytes=None if memory is None else memory.argument_size_in_bytes,
                   temp_bytes=None if memory is None else memory.temp_size_in_bytes)

    def record_peak(phase):
        # Cumulative device high-water marks, when exposed by this backend.
        try:
            stats = jax.devices()[0].memory_stats()
        except NotImplementedError:
            return
        if stats and stats.get("peak_bytes_in_use") is not None:
            metrics[f"allocator_peak_after_{phase}_bytes"] = int(stats["peak_bytes_in_use"])

    record_peak("compile")
    if compile_only:
        return None, metrics
    times = []
    for _ in range(1 + repeats):
        start = perf_counter()
        output = jax.block_until_ready(executable(*args))
        times.append(perf_counter() - start)
    record_peak("execution")
    metrics.update(first_s=times[0], warm_s=times[1:])
    return jax.device_get(output), metrics


def camera_profile(catalog, fields, grid, fractions, maps, batch, repeats):
    _, _, _, parents, lengths, average = grid
    ix = np.ix_(*parents)
    scene = Cloud(lengths, fields["density"][ix] / (2.8 * HYDROGEN_MASS), 1.e-4,
                  fields["gas_temperature_k"][ix], fields["velocity"][ix], 85.,
                  fields["velocity_variance_m2_s2"][ix])
    sigma = np.sqrt(k * scene.kinetic_k / catalog.mass_kg + scene.micro_m_s**2)
    args = jax.block_until_ready(jax.device_put((scene, sigma, average, *fractions)))

    def run(cap, transpose):
        def evaluate(material, width, pixels, fraction, tangent):
            def predict(molecules, populations):
                return camera(catalog, material, molecules, width, populations, material.spacing_m,
                              pixels, ray_batch_size=cap)

            n = material.hydrogen_m3 * material.abundance
            if transpose:
                w, pullback = jax.vjp(predict, n, fraction)
                return pullback(jnp.linspace(-.5, 1., w.size).reshape(w.shape))
            return jax.jvp(predict, (n, fraction), (n, tangent))
        return measure(evaluate, args, repeats)

    result = {}
    for mode, cap in (("full", None), ("tiled", batch)):
        primal, jvp = run(cap, False)
        error = peak_error(maps, np.stack(primal))
        np.testing.assert_array_less(error, 1e-10)
        gradients, vjp = run(cap, True)
        if mode == "full":
            reference = gradients
        difference = [float(np.max(abs(x - y)) / np.max(abs(y))) for x, y in zip(gradients, reference, strict=True)]
        np.testing.assert_array_less(difference, 1e-10)
        result[mode] = dict(jvp=jvp, vjp=vjp, peak_errors_w_dw=error.max(axis=(1, 2)).tolist(),
                            vjp_errors_density_f=difference)
    return result


def coupled_profile(catalog, fields, grid, fractions, maps, batch, restart, mode):
    args = jax.block_until_ready(jax.device_put((np.float64(1.), fields, grid)))

    def run(cap, basis):
        def response(scale, material, mesh):
            def predict(s):
                return forward(catalog, s, material, mesh, keep_layers=True,
                               camera_batch=cap, krylov_restart=basis)
            return jax.jvp(predict, (scale,), (jnp.ones_like(scale),), has_aux=True)
        return measure(response, args, 0, compile_only=mode == "compile")

    result = {}
    for name, cap, basis in (("original", None, None), ("tiled_row", batch, restart)):
        if name == "original" and mode == "optimized":
            # Reuse the saved full solution for parity only, never for timing.
            continue
        values, record = run(cap, basis)
        if values is not None:
            (w, _, f), (dw, _, df), diag = values
            if not diag[0] or not 0 <= diag[2] <= 1e-9:
                raise ValueError(f"Failed balance for {name}")
            error = peak_error(maps, np.stack([w, dw]))
            delta = [float(np.max(abs(x - y)) / np.max(abs(y))) for x, y in zip((f, df), fractions, strict=True)]
            np.testing.assert_array_less(error, 1e-9)
            np.testing.assert_array_less(delta, 1e-9)
            record.update(balance=float(diag[2]), peak_errors_w_dw=error.max(axis=(1, 2)).tolist(),
                          peak_errors_f_df=delta)
        result[name] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cats", "smooth"), default="cats")
    parser.add_argument("--method", choices=("tau2", "tau6"), default="tau6")
    parser.add_argument("--mode", choices=("camera", "coupled", "compile", "optimized"), default="camera",
                        help="optimized runs only the tiled, row-basis solve against a saved reference")
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-layers"))
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--restart", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5, help="camera warm samples")
    args = parser.parse_args()
    if min(args.repeats, args.tile, args.restart) < 1:
        parser.error("positive tile size, restart and warm repeat count required")
    jax.config.update("jax_enable_x64", True)
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 catalog")
    params = settings(args.method)
    arrays, meta = load(args.output_dir, args.model, args.method, rule=params["rule"])
    with np.load(args.output_dir / f"{args.model}-{args.method}.npz", allow_pickle=False) as data:
        fractions = data["children"], data["dchildren"]
    fields = scene_fields(4, model=args.model)
    edges, _ = mesh(catalog, fields, None, optical_depths=params["optical_depths"])
    np.testing.assert_allclose(meta["edges"], edges, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(meta["optical_depths"], params["optical_depths"])
    grid = geometry(edges, params["rule"][0], fields.pop("cell_size_m"), compact=True)
    inputs = (catalog, fields, grid, fractions, np.stack([arrays["w"], arrays["dw"]]), args.tile)
    report = dict(model=args.model, method=args.method, jax=jax.__version__, backend=jax.default_backend(),
                  device=jax.devices()[0].device_kind, tile=args.tile, mode=args.mode)
    if args.mode == "camera":
        report["measurements"] = camera_profile(*inputs, args.repeats)
    else:
        report["restart"] = args.restart
        report["measurements"] = coupled_profile(*inputs, args.restart, args.mode)
    path = args.output_dir / f"{args.model}-{args.method}-{args.mode}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
