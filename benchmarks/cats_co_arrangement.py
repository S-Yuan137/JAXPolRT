"""M23 fixed-aperture controls for velocity arrangement and selective gas resolution."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP
from .cats_co_camera import STEP, VELOCITY, replay
from .cats_co_metrics import area_average, compare
from .cats_co_refinement import read_case, subdivide
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


def permutation(density, seed, *, stratified=False):
    """Return source indices for each destination in disjoint 2³ parents."""
    if density.ndim != 3 or any(n % 2 for n in density.shape):
        raise ValueError("expected an even XYZ grid")
    shape = tuple(n // 2 for n in density.shape)
    cells = np.arange(density.size).reshape(shape[0], 2, shape[1], 2, shape[2], 2)
    rows = cells.transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)
    if stratified:
        order = np.argsort(density.ravel()[rows], axis=1, kind="stable")
        rows = np.take_along_axis(rows, order, axis=1).reshape(-1, 2)
    source = np.empty(density.size, dtype=int)
    source[rows] = np.random.default_rng(seed).permuted(rows, axis=1)
    return source.reshape(density.shape)


def shuffle(fields, source, *, paired):
    """Move entire XYZ velocities, optionally carrying the density with them."""
    result = dict(fields, velocity=fields["velocity"].reshape(-1, 3)[source])
    if paired:
        result["density"] = fields["density"].ravel()[source]
    return result


def metrics(reference, trial):
    """Relative L2 by observable, view and line. Average spectra before differencing."""
    result = {}
    for name, transform in (
        ("native", lambda a: a),
        ("aperture", lambda a: a.mean(axis=(-3, -2))),
        ("integrated_map", lambda a: np.trapezoid(a, VELOCITY, axis=-1)),
    ):
        a, b = map(transform, (reference, trial))
        axes = tuple(range(3, a.ndim))
        norm = np.sum(a**2, axis=axes)
        if not np.all(np.isfinite(norm) & (norm > 0)) or not np.isfinite(b).all():
            raise ValueError("unresolved signal or invalid spectra")
        result[name] = (100 * np.sqrt(np.sum((b - a)**2, axis=axes) / norm)).tolist()
    return result


def frozen(directory, catalog, seeds):
    # One excitation state per parent keeps the source and opacity per
    # molecule fixed within a block. Do not propagate its archived tangent.
    crop = sha256(CATS_CROP.read_bytes()).hexdigest()
    _, parent, _, record = read_case(directory, "few", catalog, crop)
    fractions = subdivide(parent)
    fields = scene_fields(16)
    equal = dict(fields, density=subdivide(scene_fields(8)["density"]))

    def spectra(scene):
        a = replay(catalog, scene, fractions, np.zeros_like(fractions), integrate=False)
        return np.stack((a.real, a.imag / STEP))

    intact, uniform = spectra(fields), spectra(equal)
    # Swap the two depths on each -z child ray. With a common source
    # within each parent, reversing both gas properties is an exact null.
    # Swapping only velocities keeps the same two centres on each ray,
    # but changes which column multiplies each profile.
    swap = np.arange(fields["density"].size).reshape(fields["density"].shape)[:, :, np.arange(16) ^ 1]
    depth = {}
    for label, scene, reference, paired in (
        ("paired", fields, intact, True), ("velocity", fields, intact, False), ("equal_density", equal, uniform, False),
    ):
        altered = spectra(shuffle(scene, swap, paired=paired))
        depth[label] = metrics(reference[:, 2:], altered[:, 2:])
    results = []
    for seed in range(seeds):
        source = permutation(fields["density"], seed)
        near = permutation(fields["density"], seed, stratified=True)
        results.append({
            "seed": seed,
            "paired": metrics(intact, spectra(shuffle(fields, source, paired=True))),
            "velocity": metrics(intact, spectra(shuffle(fields, source, paired=False))),
            "rank_pair": metrics(intact, spectra(shuffle(fields, near, paired=False))),
            "equal_density": metrics(uniform, spectra(shuffle(equal, source, paired=False))),
        })
    return dict(parent=record, crop_sha256=crop, depth_swap_mz=depth, seeds=results)


def retain(fields, parent, priority, count):
    """Keep exact gas in count parents, repeat moment-matched gas elsewhere."""
    if not 0 <= count <= priority.size or priority.shape != parent["density"].shape:
        raise ValueError("invalid parent selection")
    order = np.argsort(-priority.ravel(), kind="stable")
    selected = np.zeros(priority.size, dtype=bool)
    selected[order[:count]] = True
    mask = subdivide(selected.reshape(priority.shape))
    scene = dict(fields)
    for key in ("density", "velocity", "velocity_variance_m2_s2"):
        scene[key] = np.where(mask if key == "density" else mask[..., None], fields[key], subdivide(parent[key]))
    return scene


def coupled(catalog_path, reference_directory=None, *, selective=False):
    """Resolve the full gas grid with six axial ordinates, including excitation response."""
    import jax
    import jax.numpy as jnp

    from jaxpolrt import load_config, prepare_line_catalogs, prepare_nonlocal_geometry, render_forward

    jax.config.update("jax_enable_x64", True)
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    prefix = "lines.co.nonlocal_excitation."
    config = load_config(Path("examples/cats_co.toml"), [
        "lines.co.catalog=" + json.dumps(str(catalog_path.resolve())),
        prefix + "directions=" + json.dumps(directions.tolist()),
        prefix + "weights_sr=" + json.dumps([float(4 * np.pi / 6)] * 6),
        prefix + "channels=65", prefix + "krylov_restart=16", prefix + "ray_batch_size=64",
    ])
    fields = scene_fields(16)
    catalogs = prepare_line_catalogs(config)
    geometry = prepare_nonlocal_geometry(config, fields)

    def render(scale, density, velocity, variance=None):
        scene = dict(fields, density=density, velocity=velocity, co_abundance_per_h2=1e-4 * scale)
        if variance is not None:
            scene["velocity_variance_m2_s2"] = variance
        products = render_forward(config, scene, line_catalogs=catalogs, nonlocal_geometry=geometry)
        spectra = jnp.stack([products[f"view_m{x}__line_co_contrast_iquv"][..., 0] for x in "xyz"])
        diagnostics = tuple(products["line_co_excitation_" + name].max() for name in (
            "converged", "iterations", "relative_balance_error", "minimum_profile_coverage", "maximum_profile_coverage"))
        return jnp.moveaxis(spectra, 2, -1), diagnostics

    def response(density, velocity, variance=None):
        return jax.jvp(lambda scale: render(scale, density, velocity, variance), (1.,), (1.,), has_aux=True)

    if reference_directory is not None:
        return verify(reference_directory, catalog_path, fields, render, response)

    return study(fields, response, selective)


def cases(fields, selective):
    """Yield the intact reference first, then fixed-budget controls."""
    if selective:
        parent = scene_fields(8)
        trace = parent["velocity_variance_m2_s2"].sum(axis=-1)
        random = np.random.default_rng(1).random(trace.shape)
        for label, count, score in (
            ("intact", 512, trace), ("trace25", 128, trace), ("random25", 128, random),
            ("trace50", 256, trace), ("trace75", 384, trace), ("trace87_5", 448, trace),
            ("trace93_75", 480, trace),
        ):
            yield label, retain(fields, parent, score, count), count
        return

    source = permutation(fields["density"], 0)
    coarse = scene_fields(8)
    score = coarse["velocity_variance_m2_s2"][..., 2]
    for label, priority in (("intact", None), ("paired", None), ("variance", score),
                            ("random", np.random.default_rng(1).random(score.shape))):
        indices = source
        if priority is not None:
            keep = subdivide(priority >= np.quantile(priority, .75))
            indices = np.where(keep, np.arange(source.size).reshape(source.shape), source)
        scene = fields if label == "intact" else shuffle(fields, indices, paired=True)
        yield label, scene, None


def study(fields, response, selective):
    from .cats_co_memory import measure
    from .cats_co_p0 import _memory

    report = {}
    reference = None
    for label, scene, count in cases(fields, selective):
        args = (scene["density"], scene["velocity"])
        if selective:
            args += (scene["velocity_variance_m2_s2"],)
        (cube, derivative, diag), timing = measure(response, args, 1)
        if not diag[0] or not np.isfinite(derivative).all():
            raise RuntimeError(f"Invalid solution for {label}: {diag}")
        result = np.stack((cube, derivative))
        if reference is None:
            reference = result
            w, dw = np.trapezoid(reference, VELOCITY, axis=-1)
        report[label] = dict(diagnostics=[x.item() for x in diag], timing=timing,
                             errors=metrics(reference, result), process_peak_bytes=_memory())
        maps = np.trapezoid(result, VELOCITY, axis=-1)
        report[label]["common_sky"] = compare(w, maps[0], dw, maps[1], anchor=area_average(w, 4))
        if selective:
            report[label].update(retained=count, integrated=compare(w, maps[0], dw, maps[1], anchor=w))
    return report


def verify(directory, catalog_path, fields, render, response):
    """Compare fresh axial solves with FD and the archived oblique solution."""
    import jax

    from .cats_co_memory import measure

    catalog, _ = co_catalog(catalog_path, levels=6)
    crop = sha256(CATS_CROP.read_bytes()).hexdigest()
    archive = {}
    for label in ("fine_center", "fine"):
        maps, _, _, record = read_case(directory, label, catalog, crop)
        archive[label] = maps, record
    args = (fields["density"], fields["velocity"])
    (cube, derivative, diag), timing = measure(response, args, 0)
    if not diag[0] or not np.isfinite(derivative).all():
        raise RuntimeError("invalid axial JVP")
    evaluate = jax.jit(render)

    def solve(scale):
        value, status = jax.device_get(evaluate(scale, *args))
        if not status[0]:
            raise RuntimeError(f"failed solve at abundance scale {scale}")
        return value

    fd = {}
    for h in (.002, .001):
        estimate = (solve(1 + h) - solve(1 - h)) / (2 * h)
        fd[str(h)] = metrics(derivative[None], estimate[None])
    axial, tangent = np.trapezoid(np.stack((cube, derivative)), VELOCITY, axis=-1)
    angular = {}
    for label, ((w, dw), record) in archive.items():
        angular[label] = dict(oblique=record, common_sky=compare(w, axial, dw, tangent, anchor=area_average(w, 4)))
    return dict(finite_difference=fd, angular=angular, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--directory", type=Path, help="directory with the 8³ four-direction order-two compact archive")
    parser.add_argument("--catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--seeds", type=int, default=8)
    mode.add_argument("--coupled", action="store_true")
    mode.add_argument("--verify", type=Path, help="directory with the 16³ four-direction grouped archives at orders one and two")
    mode.add_argument("--selective", action="store_true", help="solve with selected fine gas on a fixed transport grid")
    args = parser.parse_args()
    catalog, info = co_catalog(args.catalog, levels=6)
    if info["catalog_sha256"] != CO_CATALOG_SHA256 or args.seeds < 1:
        parser.error("use the pinned CO catalog and at least one seed")
    if args.directory is not None:
        report = frozen(args.directory, catalog, args.seeds)
    else:
        report = coupled(args.catalog, args.verify, selective=args.selective)
    print(json.dumps(dict(catalog_sha256=info["catalog_sha256"], crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest(),
                          results=report), allow_nan=False))


if __name__ == "__main__":
    main()
