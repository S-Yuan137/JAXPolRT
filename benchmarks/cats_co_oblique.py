"""Fixed-aperture CO and independent absorber checks for oblique target chords."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP
from .cats_co_angular_control import _rotated, angular_rule, control, directional_volume
from .cats_co_camera import STEP, VELOCITY, replay
from .cats_co_memory import measure
from .cats_co_metrics import compare
from .cats_co_oblique_grid import paths_for
from .cats_co_p0 import _memory, forward
from .cats_co_p0_control import ray_average
from .cats_co_spatial import peak_error, unpack
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


ORDERS = (1, 2, 3, 4, 6)
MODELS = ("cats", "smooth")
METRICS = ("mean", "bright_p95", "response")
ANGLE_RULES = {4: (2, 2), 16: (4, 4), 32: (4, 8), 48: (6, 8), 96: (8, 12), 192: (12, 16)}


def rule(angles=16, *, twice=False):
    """Rotate all angular quadratures in exactly the same way."""
    rays, weights = angular_rule(*ANGLE_RULES[angles])
    rays = _rotated(rays)
    return (_rotated(rays) if twice else rays), weights


def absorber_control():
    """Independent continuum reference, at the same discrete angles."""
    rays = np.array([[0., 0., 1.], [.6, 0., .8], [2., -3., 5.], [1., 1., 1.], [1e-12, 1., -2.]])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    names = ("axial", "coplanar", "oblique", "diagonal", "near_coplanar")
    result = {}
    for label, shape, lengths in (("cube4", (4, 4, 4), (1., 1., 1.)),
                                  ("cube8", (8, 8, 8), (1., 1., 1.)),
                                  ("rectangle", (4, 5, 6), (.8, 1., 1.3))):
        side = np.asarray(lengths)
        spacing = side / np.asarray(shape)
        voxels = int(np.prod(shape))
        volumes = np.full(voxels, 1 / voxels)
        cases = {}
        for name, d in zip(names, rays, strict=True):
            # Normalizing the physical coordinate by each box side changes
            # the directional rates to d/side. Rescale the path parameter.
            rate = d / side
            exact = np.stack([directional_volume(rate, tau / np.linalg.norm(rate)) for tau in (1., 10., 40.)])
            levels = {}
            for order in ORDERS:
                _, weights, paths = paths_for(shape, spacing, d[None], np.ones(1), order)
                ds = np.asarray(paths.length)
                outputs = np.stack([ray_average(tau, ds, weights, volumes) for tau in (1., 10., 40.)])
                # Polyhedral boxes have a separable exact one-direction
                # solution on axis, including for the unsplit chord rule.
                if name == "axial":
                    np.testing.assert_allclose(outputs, exact, rtol=5e-13, atol=0)
                levels[str(order)] = {"ray_count": len(weights), "storage_bytes": paths.cell_index.nbytes + ds.nbytes,
                                      "values": outputs.tolist(),
                                      "relative_error_percent": (100 * np.abs((outputs - exact) / exact)).tolist()}
            cases[name] = {"direction": d.tolist(), "exact": exact.tolist(), "orders": levels}
        result[label] = dict(shape=shape, side=lengths, directions=cases)
    # Separate the finite angular rule's bias from the within-cell error
    # on exactly the 16 directions used by the CO benchmark.
    d, weights = rule()
    exact = weights @ directional_volume(d, 40.)
    continuum = np.asarray(control()["side_depths"]["40"]["continuum"])
    paired = {"matched_angle": exact.tolist(), "continuous_sphere": continuum.tolist(),
              "angular_relative_percent": (100 * np.abs((exact - continuum) / continuum)).tolist(),
              "orders": {}}
    for order in ORDERS:
        _, w, paths = paths_for((4,) * 3, (.25,) * 3, d, weights, order)
        values = ray_average(40., paths.length, w, np.full(64, 1 / 64))
        paired["orders"][str(order)] = dict(values=values.tolist(),
                                            spatial_error_percent=(100 * np.abs((values - exact) / exact)).tolist(),
                                            sphere_error_percent=(100 * np.abs((values - continuum) / continuum)).tolist())
    return {"side_opacity_per_unit": [1., 10., 40.], "products": ["T", "dT_ds"], "boxes": result,
            "rotation_matched_cube4_tau40": paired}


def prepare_geometry(order, n, dx, angles, compact, *, grouped=False, cycle_axes=False, twice=False):
    directions, weights = rule(angles, twice=twice)
    if cycle_axes:
        directions = directions[:, [1, 2, 0]]
    start = perf_counter()
    rays = paths_for((n,) * 3, (dx,) * 3, directions, weights, order, compact=compact, grouped=grouped)
    indexes = (np.arange(n, dtype=np.int32),) * 3
    lengths = (np.full(n, dx),) * 3
    grid = (*rays, indexes, lengths, (np.eye(n),) * 3)
    prep_s = perf_counter() - start
    geometry_bytes = sum(x.nbytes for x in jax.tree.leaves(grid))
    paths = rays[2]
    path_bytes = sum(x.nbytes for x in jax.tree.leaves(paths))
    chords = paths.chords if grouped else paths
    ray_count = int(np.count_nonzero(paths.probabilities)) if grouped else len(rays[1])
    groups = dict(grouped=True, chord_slots=paths.probabilities.size) if grouped else {}
    # An explicit int32 index and FP64 length per cell and segment, including the local half chord.
    explicit_path_bytes = n**3 * ray_count * (chords.near.shape[-1] + 1) * 12 if compact else path_bytes
    return grid, dict(size=n, cell_size_m=float(dx), angles=angles, compact=compact, geometry_s=prep_s,
                      geometry_bytes=geometry_bytes,
                      path_bytes=path_bytes, explicit_path_bytes=explicit_path_bytes, ray_count=ray_count,
                      directions=directions.tolist(), angular_weights=weights.tolist(), **groups)


def prepare(model, order, *, size=4, angles=16, compact=False, grouped=False):
    fields = scene_fields(size, model=model)
    grid, geometry = prepare_geometry(order, size, fields.pop("cell_size_m"), angles, compact, grouped=grouped)
    start = perf_counter()
    args = jax.block_until_ready(jax.device_put((np.float64(1), fields, grid)))
    return args, dict(geometry, input_upload_s=perf_counter() - start)


def _case_name(model, order, size, angles, compact, grouped=False):
    name = f"{model}-{order}"
    if (size, angles) != (4, 16):
        name += f"-{size}cube-{angles}angles"
    return name + ("-grouped" if grouped else "-compact" if compact else "")


def _load_reference(reference, case, *, same_layout=False):
    with np.load(reference, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
        for key, default in (("size", 4), ("angles", 16), ("model", None), ("order", None), ("ray_count", None),
                             ("catalog_sha256", None), ("crop_sha256", None)):
            if meta.get(key, default) != case[key]:
                raise ValueError(f"Reference solve mismatch for {key}: {reference}")
        if meta.get("control") != case.get("control"):
            raise ValueError(f"Reference control mismatch: {reference}")
        if same_layout:
            for key in ("compact", "grouped"):
                if meta.get(key, False) != case.get(key, False):
                    raise ValueError(f"Reference layout mismatch for {key}: {reference}")
        elif meta.get("grouped", False) or (meta.get("compact", False) and not case.get("grouped", False)):
            raise ValueError("Use an explicit reference or a legacy compact reference for a grouped solve")
        lo, hi = meta["coverage"]
        if not 0 <= meta["balance"] <= 1e-9 or not 0.995 <= lo <= hi <= 1.005:
            raise ValueError("Reference solve failed residual or coverage checks")
        for key in ("directions", "angular_weights"):
            np.testing.assert_allclose(meta[key], case[key], rtol=0, atol=1e-14)
        return [archive[key] for key in ("w", "dw", "f", "df")]


def _compare_reference(reference, case, values):
    expected = _load_reference(reference, case)
    if any((ref.shape, ref.dtype) != (value.shape, value.dtype) for ref, value in zip(expected, values, strict=True)):
        raise ValueError("Reference solve returned different array shapes or precision")
    w, dw, f, df = values
    errors = [*np.max(peak_error(np.stack(expected[:2]), np.stack([w, dw])), axis=(1, 2)),
              *(np.max(np.abs(value - ref)) / np.max(np.abs(ref))
                for value, ref in zip((f, df), expected[2:], strict=True))]
    np.testing.assert_array_less(errors, 1e-9)
    return dict(archive_sha256=sha256(reference.read_bytes()).hexdigest(), peak_errors_w_dw_f_df=errors)


def evaluate(catalog, model, order, output, repeats, *, size=4, angles=16, compact=False, reference=None,
             compile_only=False, grouped=False):
    args, geometry = prepare(model, order, size=size, angles=angles, compact=compact, grouped=grouped)

    name = _case_name(model, order, size, angles, compact, grouped)
    return _evaluate_prepared(catalog, model, order, output, repeats, args, geometry, name,
                              reference=reference, compile_only=compile_only)


def _evaluate_prepared(catalog, model, order, output, repeats, args, geometry, name, *,
                       reference=None, compile_only=False):
    size = geometry["size"]
    grouped = geometry.get("grouped", False)

    def response(scale, material, geometry):
        def predict(s):
            return forward(catalog, s, material, geometry, krylov_restart=16)
        return jax.jvp(predict, (scale,), (np.float64(1),), has_aux=True)

    result, stats = measure(response, args, repeats, compile_only=compile_only)
    meta = dict(model=model, order=order, jax=jax.__version__, backend=jax.default_backend(),
                device=jax.devices()[0].device_kind, case_seconds=stats, **geometry, process_rss_bytes=_memory(),
                catalog_sha256=CO_CATALOG_SHA256, crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    if compile_only:
        path = output / f"{name}-compile.json"
        path.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print("Compiled without execution. Wrote", path)
        return

    values, tangents, (ok, iterations, residual, lo, hi) = result
    w, f = values
    dw, df = tangents
    if not ok or not 0 <= residual <= 1e-9 or not 0.995 <= lo <= hi <= 1.005:
        raise RuntimeError(f"Failed CO residual/coverage: {residual}, {(lo, hi)}")
    for x, total in ((f, 1), (df, 0)):
        np.testing.assert_allclose(x.sum(-1), total, rtol=0, atol=1e-9)
    if not all(np.isfinite(x).all() for x in (w, dw, f, df)) or np.any(f < 0):
        raise ValueError("Invalid CO result")
    meta.update(iterations=int(iterations), balance=float(residual), coverage=[float(lo), float(hi)])
    if geometry["compact"]:
        fields = dict(jax.device_get(args[1]), cell_size_m=geometry["cell_size_m"])
        independent = unpack(replay(catalog, fields, f, df), pixels=size)
        error = peak_error(np.stack([w, dw]), independent)
        np.testing.assert_array_less(error, 1e-9)
        meta["replay_error_w_dw"] = np.max(error, axis=(1, 2)).tolist()
    if reference is not None:
        key = "matched_reference" if grouped else "explicit_reference"
        meta[key] = _compare_reference(reference, meta, (w, dw, f, df))
    path = output / f"{name}.npz"
    np.savez_compressed(path, w=w, dw=dw, f=f, df=df, meta=json.dumps(meta, allow_nan=False))
    print(path, meta["ray_count"], "chords per target", "first seconds", stats["first_s"], flush=True)


def check_tangent(catalog, model, order, directory, *, size=4, angles=16, compact=False, grouped=False):
    """Independently re-solve statistical equilibrium at shifted abundance."""
    name = _case_name(model, order, size, angles, compact, grouped)
    path = directory / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Run the matching forward benchmark first: {path}")
    args, geometry = prepare(model, order, size=size, angles=angles, compact=compact, grouped=grouped)
    case = dict(geometry, model=model, order=order, catalog_sha256=CO_CATALOG_SHA256,
                crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest())
    _, dw, _, df = _load_reference(path, case, same_layout=True)
    if dw.shape != (3, 2, size, size) or df.shape != (size, size, size, 6):
        raise ValueError(f"Unexpected tangent shapes: {path}")
    if any(x.dtype != np.float64 or not np.isfinite(x).all() or not np.any(x) for x in (dw, df)):
        raise ValueError(f"Expected nonzero finite FP64 tangents: {path}")
    reference = (dw, df)

    @jax.jit
    def solution(s, fields, grid):
        return forward(catalog, s, fields, grid, krylov_restart=16)

    def predicted(s):
        values, (ok, _, residual, lo, hi) = jax.device_get(solution(np.float64(s), *args[1:]))
        if not ok or not 0 <= residual <= 1e-9 or not 0.995 <= lo <= hi <= 1.005:
            raise RuntimeError(f"Unresolved finite-difference endpoint at abundance multiplier {s}")
        return values

    records = []
    for step in (.002, .001):
        left, right = predicted(1 - step), predicted(1 + step)
        dw_fd, df_fd = ((b - a) / (2 * step) for a, b in zip(left, right, strict=True))
        error = [float(np.max(peak_error(reference[0], dw_fd))),
                 float(np.max(np.abs(reference[1] - df_fd)) / np.max(np.abs(reference[1])))]
        records.append(dict(step=step, error_w_f=error))
        print(model, order, "FD", step, error, flush=True)
    np.testing.assert_array_less([record["error_w_f"] for record in records], 1e-5)
    result = dict(model=model, order=order, size=size, angles=angles, compact=compact, grouped=grouped,
                  archive_sha256=sha256(path.read_bytes()).hexdigest(), steps=records)
    (directory / f"{name}-fd.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def summarize(catalog, directory):
    report = dict(
        absorber=absorber_control(), jax=jax.__version__, backend=jax.default_backend(),
        scope="4^3 transfer and material cells, 0.125 pc, 16 rotated directions, six CO levels, "
              "65 excitation and 129 camera samples. Abundance tangent at s=1.",
        products=["contrast", "abundance tangent"], models={},
    )
    directions, weights = rule()
    crop_sha = sha256(CATS_CROP.read_bytes()).hexdigest()
    limits = (0.01, 0.03, 0.03)
    for model in MODELS:
        fields = scene_fields(4, model=model)
        cases, maps, spectra = {}, {}, {}
        for order in ORDERS:
            path = directory / f"{model}-{order}.npz"
            with np.load(path, allow_pickle=False) as z:
                w, dw, f, df = (z[name] for name in ("w", "dw", "f", "df"))
                meta = json.loads(z["meta"].item())
            if (meta["catalog_sha256"] != CO_CATALOG_SHA256 or meta["crop_sha256"] != crop_sha
                    or meta["backend"] != jax.default_backend() or meta["jax"] != jax.__version__
                    or meta["model"] != model or meta["order"] != order
                    or not 0 <= meta["balance"] <= 1e-9 or not 0.995 <= meta["coverage"][0] <= meta["coverage"][1] <= 1.005):
                raise ValueError(f"Unexpected archived solve {path}")
            np.testing.assert_allclose(meta["directions"], directions, rtol=0, atol=1e-14)
            np.testing.assert_allclose(meta["angular_weights"], weights, rtol=0, atol=1e-14)
            for x, total in ((f, 1), (df, 0)):
                if x.shape != (4, 4, 4, 6) or x.dtype != np.float64 or not np.isfinite(x).all():
                    raise ValueError(f"Unexpected population arrays {path}")
                np.testing.assert_allclose(x.sum(-1), total, atol=1e-9, rtol=0)
            if np.any(f < 0):
                raise ValueError(f"Negative fractions in {path}")
            values = np.stack([w, dw])
            if values.shape != (2, 3, 2, 4, 4) or values.dtype != np.float64:
                raise ValueError(f"Unexpected maps {path}")
            cube = replay(catalog, fields, f, df, integrate=False)
            independent = unpack(np.trapezoid(cube, VELOCITY, axis=-1))
            replay_error = peak_error(values, independent)
            np.testing.assert_array_less(replay_error, 1e-9)
            meta["replay_error_w_dw"] = replay_error.max(axis=(1, 2)).tolist()
            meta["archive_sha256"] = sha256(path.read_bytes()).hexdigest()
            samples = meta["case_seconds"]["warm_s"]
            meta["median_warm_seconds"] = median(samples) if samples else None
            maps[order], spectra[order], cases[order] = values, np.stack([cube.real, cube.imag / STEP]), meta

        def step(old, new):
            reference, trial = maps[old], maps[new]
            stats = compare(reference[0], trial[0], reference[1], trial[1], anchor=maps[1][0])
            peak = np.abs(spectra[old]).max(axis=(-3, -2, -1))
            spectral = np.abs(spectra[new] - spectra[old]).max(axis=(-3, -2, -1)) / peak
            stats.update(old=old, new=new, spectral_peak_relative=spectral.tolist())
            return stats

        steps = [step(a, b) for a, b in zip(ORDERS, ORDERS[1:])]
        passed = all(row[f"max_{key}_relative"] < limit for row in steps[-2:]
                     for key, limit in zip(METRICS, limits, strict=True))
        report["models"][model] = dict(cases=cases, steps=steps, center_to_last=step(1, ORDERS[-1]),
                                        last_two_steps_within_targets=passed)
    fd_path = directory / "cats-2-fd.json"
    if fd_path.exists():
        fd = json.loads(fd_path.read_text())
        if fd["archive_sha256"] != report["models"]["cats"]["cases"][2]["archive_sha256"]:
            raise ValueError("Finite differences refer to a different CATS order-two archive")
        np.testing.assert_array_less([row["error_w_f"] for row in fd["steps"]], 1e-5)
        report["finite_difference"] = fd
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-oblique"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--order", choices=ORDERS, type=int)
    parser.add_argument("--size", choices=(4, 8, 16), type=int, default=4, help="cells per side")
    parser.add_argument("--angles", choices=ANGLE_RULES, type=int, default=16, help="angular directions before chord sampling")
    parser.add_argument("--compact", action="store_true", help="translate compact chord templates in device tiles")
    parser.add_argument("--grouped", action="store_true", help="share spectral work across chords in each direction")
    parser.add_argument("--reference", type=Path,
                        help="compare with a matching explicit NPZ or a compact NPZ for a grouped solve")
    parser.add_argument("--repeats", type=int, default=0, help="warm calls after the synchronized first call")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--absorber-only", action="store_true")
    mode.add_argument("--geometry-only", action="store_true", help="measure host path preparation and storage without a solve")
    mode.add_argument("--compile-only", action="store_true", help="lower and compile an individual case without execution")
    mode.add_argument("--verify", action="store_true", help="check the matching archived JVP by re-solving around s=1")
    args = parser.parse_args()
    if args.grouped and not args.compact:
        parser.error("--grouped requires --compact")
    if args.geometry_only:
        if args.order is None or args.model is not None or args.repeats != 0:
            parser.error("--geometry-only needs --order and takes no --model or --repeats")
    elif args.repeats < 0 or (args.model is None) != (args.order is None):
        parser.error("Choose both --model and --order and a nonnegative repeat count")
    if args.verify and (args.model is None or args.repeats):
        parser.error("--verify needs --model and --order and takes no --repeats")
    if args.absorber_only and args.model is not None:
        parser.error("--absorber-only does not take a CO model or order")
    solve = args.model is not None and not args.verify
    if args.compile_only and (not solve or args.repeats != 0):
        parser.error("--compile-only needs --model and --order and takes no --repeats")
    if not (solve or args.verify or args.geometry_only) and (args.compact or (args.size, args.angles) != (4, 16)):
        parser.error("--compact, --size, and --angles apply to individual solves, verification or geometry measurements")
    if args.reference is not None and not (solve and args.compact and not args.compile_only):
        parser.error("--reference applies to an individual compact solve")
    if args.reference is not None and not args.reference.is_file():
        parser.error(f"Reference NPZ is missing: {args.reference}")
    jax.config.update("jax_enable_x64", True)
    if args.absorber_only:
        report = absorber_control()
        basename = "cats_co_oblique_absorber.json"
    elif args.geometry_only:
        dx = scene_fields(args.size, model="smooth")["cell_size_m"]
        _, report = prepare_geometry(args.order, args.size, dx, args.angles, args.compact, grouped=args.grouped)
        report.update(order=args.order, process_rss_bytes=_memory())
        basename = _case_name("geometry", args.order, args.size, args.angles, args.compact, args.grouped) + ".json"
    else:
        catalog, source = co_catalog(args.co_catalog, levels=6)
        if source["catalog_sha256"] != CO_CATALOG_SHA256:
            raise ValueError("Expected pinned M23 molecular catalog")
        if args.verify:
            return check_tangent(catalog, args.model, args.order, args.output_dir,
                                 size=args.size, angles=args.angles, compact=args.compact, grouped=args.grouped)
        if solve:
            return evaluate(catalog, args.model, args.order, args.output_dir, args.repeats,
                            size=args.size, angles=args.angles, compact=args.compact, reference=args.reference,
                            compile_only=args.compile_only, grouped=args.grouped)
        report = summarize(catalog, args.output_dir)
        basename = "cats_co_oblique.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / basename
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
