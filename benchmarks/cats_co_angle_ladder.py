"""Fixed-gas angular refinement of native CO spectra and their abundance responses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP
from .cats_co_angular_control import central_chords, control, directional_volume
from .cats_co_arrangement import metrics
from .cats_co_camera import STEP, VELOCITY, _boundary, replay
from .cats_co_metrics import area_average, compare
from .cats_co_oblique import _case_name, _evaluate_prepared, _load_reference, prepare_geometry, rule
from .cats_co_oblique_grid import chord_rule, paths_for
from .cats_co_p0_control import ray_average
from .cats_co_spatial import peak_error
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


COUNTS = (16, 32, 48, 96)


def _rotated_name(angles, volume):
    return f"twice-volume-{angles}" if volume else f"twice-{angles}"


def rotated_case(catalog, directory, angles, *, volume=False):
    """Apply the same proper rotation a second time, holding all fields fixed."""
    size, order = (8, 2) if volume else (16, 1)
    fields = scene_fields(size)
    grid, geometry = prepare_geometry(order, size, fields.pop("cell_size_m"), angles, True,
                                      twice=True, grouped=volume)
    geometry["control"] = "twice"
    start = perf_counter()
    args = jax.block_until_ready(jax.device_put((np.float64(1), fields, grid)))
    geometry["input_upload_s"] = perf_counter() - start
    name = _rotated_name(angles, volume)
    _evaluate_prepared(catalog, "cats", order, directory, 0, args, geometry, name)


def absorber(angles, twice, size, order, reference):
    """Separate exact-volume angular bias from discrete chord bias."""
    rays, weights = rule(angles, twice=twice)
    if order == 2:
        # Materialize only one direction at a time. The path average is
        # independent of the coupled transport kernel.
        volumes = np.full(size**3, 1 / size**3)
        discrete = np.zeros((len(reference), 2))
        for ray, weight in zip(rays, weights, strict=True):
            _, probability, paths = paths_for((size,) * 3, 1 / size, ray, weight, order)
            for i, tau in enumerate(reference):
                discrete[i] += ray_average(float(tau), paths.length, probability, volumes)

    results = {}
    for i, (depth, row) in enumerate(reference.items()):
        tau = float(depth)
        exact = weights @ directional_volume(rays, tau)
        sphere = np.asarray(row["continuum"])
        sampled = weights @ central_chords(rays, tau, size) if order == 1 else discrete[i]
        results[depth] = dict(exact=exact.tolist(), sampled=sampled.tolist(),
                              angular_percent=(100 * (exact - sphere) / sphere).tolist(),
                              spatial_percent=(100 * (sampled - exact) / sphere).tolist())
    return results


def _check_geometry(meta, geometry):
    """Match the deterministic grouped template metadata, excluding build time."""
    for key, value in geometry.items():
        if key != "geometry_s" and meta.get(key) != value:
            raise ValueError(f"Grouped geometry mismatch for {key}")


def read(directory, catalog, angles, size, order, twice):
    """Validate the archive and recover channel-resolved intensity and derivative."""
    rays, weights = rule(angles, twice=twice)
    grouped = order == 2
    name = _rotated_name(angles, grouped) if twice else _case_name("cats", order, size, angles, True, grouped)
    path = directory / f"{name}.npz"
    expected = dict(model="cats", size=size, angles=angles, order=order, control="twice" if twice else None,
                    compact=True, grouped=grouped, directions=rays, angular_weights=weights,
                    ray_count=sum(len(chord_rule(1., d, order)[1]) for d in rays),
                    catalog_sha256=CO_CATALOG_SHA256, crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest())
    w, dw, f, df = _load_reference(path, expected, same_layout=True)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
    fields = scene_fields(size)
    # The older 16-A and 32-A archives predate cell_size_m metadata.
    if grouped and angles == 48:
        _, geometry = prepare_geometry(order, size, fields["cell_size_m"], angles, True,
                                       twice=twice, grouped=True)
        _check_geometry(meta, geometry)
    if (w.shape != (3, 2, size, size) or dw.shape != w.shape or f.shape != (size, size, size, 6)
            or df.shape != f.shape or np.any(f < 0) or not all(np.isfinite(x).all() for x in (w, dw, f, df))):
        raise ValueError(f"Invalid CO arrays in {path}")
    for x, total in ((f, 1.), (df, 0.)):
        np.testing.assert_allclose(x.sum(axis=-1), total, atol=1e-9, rtol=0)
    contrast = replay(catalog, fields, f, df, integrate=False)
    spectra = np.stack((contrast.real, contrast.imag / STEP))
    error = peak_error(np.stack((w, dw)), np.trapezoid(spectra, VELOCITY, axis=-1))
    np.testing.assert_array_less(error, 1e-9)
    incident = _boundary(catalog.frequency_hz[:2])[None, :, None, None, :]
    info = {key: meta[key] for key in ("iterations", "balance", "coverage", "jax", "backend",
                                       "case_seconds", "process_rss_bytes")}
    info.update(archive_sha256=sha256(path.read_bytes()).hexdigest(), replay_max=float(error.max()),
                peak_si=np.max(abs(spectra), axis=(-3, -2, -1)).tolist())
    return (w, dw, spectra, spectra[0] + incident), info


def difference(before, after, anchor):
    w, dw, spectra, intensity = before
    other, derivative, trial, image = after
    return dict(common=compare(w, other, dw, derivative, anchor=anchor),
                spectra_percent=metrics(spectra, trial),
                intensity_percent=metrics(intensity[None], image[None])["native"][0])


def report(catalog=None, directory=None, *, volume_pair=False):
    """Without a catalog run the analytic controls alone."""
    reference = control()["side_depths"]
    output = dict(continuum={key: row["continuum"] for key, row in reference.items()})
    if catalog is not None:
        output.update(crop_sha256=sha256(CATS_CROP.read_bytes()).hexdigest(), catalog_sha256=CO_CATALOG_SHA256)
    for size, order, counts in ((16, 1, COUNTS), (8, 2, COUNTS[:-1])):
        cases, changes = {}, {}
        previous = {}
        for angles in counts:
            paired = order == 1 or (volume_pair and angles == 48)
            for twice in ((False, True) if paired else (False,)):
                key = f"{angles}-{'B' if twice else 'A'}"
                cases[key] = dict(absorber=absorber(angles, twice, size, order, reference))
                if catalog is None:
                    continue
                current, info = read(directory, catalog, angles, size, order, twice)
                cases[key].update(info)
                if not previous:
                    anchor = area_average(current[0], 4)
                if twice in previous:
                    last, data = previous[twice]
                    changes[f"{last}_to_{key}"] = difference(data, current, anchor)
                if twice:
                    first, data = previous[False]
                    changes[f"{first}_to_{key}"] = difference(data, current, anchor)
                previous[twice] = key, current
        output[f"size{size}_order{order}"] = dict(cases=cases, changes=changes)
    return output


def check_native(catalog, catalog_path, directory):
    """Check channel replay and abundance slope against actual 16³ forward products."""
    import jax.numpy as jnp

    from jaxpolrt import load_config, prepare_line_catalogs, prepare_nonlocal_geometry, render_forward
    from .cats_co_memory import measure

    (_, _, expected, intensity), _ = read(directory, catalog, 16, 16, 1, False)
    rays, weights = rule(16)
    prefix = "lines.co.nonlocal_excitation."
    config = load_config("examples/cats_co.toml", [
        "lines.co.catalog=" + json.dumps(str(catalog_path.resolve())),
        prefix + "directions=" + json.dumps(rays.tolist()),
        prefix + "weights_sr=" + json.dumps((4 * np.pi * weights).tolist()),
        prefix + "channels=65", prefix + "ray_batch_size=64", prefix + "krylov_restart=16",
    ])
    fields = scene_fields(16)
    catalogs = prepare_line_catalogs(config)
    geometry = prepare_nonlocal_geometry(config, fields)

    def render(scale):
        scene = dict(fields, co_abundance_per_h2=1e-4 * scale)
        products = render_forward(config, scene, line_catalogs=catalogs, nonlocal_geometry=geometry)
        stokes = jnp.stack([products[f"view_m{x}__line_co_iquv"] for x in "xyz"])
        return jnp.moveaxis(stokes, 2, -2), products["line_co_excitation_converged"]

    (cube, tangent, valid), timing = measure(lambda s: jax.jvp(render, (s,), (1.,), has_aux=True), (1.,), 0)
    if not valid or np.any(cube[..., 1:]) or np.any(tangent[..., 1:]):
        raise RuntimeError("Expected converged unpolarized CO products")
    for value, reference in ((cube[..., 0], intensity), (tangent[..., 0], expected[1])):
        scale = np.max(abs(reference), axis=(-3, -2, -1), keepdims=True)
        np.testing.assert_allclose(value / scale, reference / scale, atol=1e-8, rtol=0)
    evaluate = jax.jit(render)

    def solve(scale):
        result, converged = jax.device_get(evaluate(scale))
        if not converged:
            raise RuntimeError(f"Failed displaced abundance solve at {scale}")
        return result[..., 0]

    fd = {}
    for h in (.002, .001):
        estimate = (solve(1 + h) - solve(1 - h)) / (2 * h)
        fd[str(h)] = metrics(tangent[None, ..., 0], estimate[None])
    return dict(timing=timing, fd_percent=fd, replay_percent=metrics(
        np.stack((intensity, expected[1])), np.stack((cube[..., 0], tangent[..., 0]))))


def _endpoint_spectrum(catalog, fields, scale, result):
    (w, fractions), (ok, _, balance, lo, hi) = result
    if not ok or not 0 <= balance <= 1e-9 or not 0.995 <= lo <= hi <= 1.005:
        raise RuntimeError(f"Unresolved solution at abundance multiplier {scale}")
    # Only the camera column scales here. The collider density in the
    # independent excitation solve stays fixed.
    columns = dict(fields, density=fields["density"] * scale)
    spectrum = replay(catalog, columns, fractions, np.zeros_like(fractions), integrate=False).real
    np.testing.assert_array_less(peak_error(w, np.trapezoid(spectrum, VELOCITY, axis=-1)), 1e-9)
    return spectrum


def check_volume_fd(catalog, directory):
    """Check the 48-B implicit derivative against fresh nonlinear solves."""
    from .cats_co_p0 import forward

    (_, _, spectra, _), info = read(directory, catalog, 48, 8, 2, True)
    fields = scene_fields(8)
    grid, _ = prepare_geometry(2, 8, fields["cell_size_m"], 48, True, grouped=True, twice=True)
    material = {key: value for key, value in fields.items() if key != "cell_size_m"}

    @jax.jit
    def solve(scale, gas, geometry):
        return forward(catalog, scale, gas, geometry, krylov_restart=16)

    def endpoint(scale):
        result = jax.device_get(solve(np.float64(scale), material, grid))
        return _endpoint_spectrum(catalog, fields, scale, result)

    errors = {}
    for h in (.002, .001):
        estimate = (endpoint(1 + h) - endpoint(1 - h)) / (2 * h)
        errors[str(h)] = metrics(spectra[1:], estimate[None])
    return dict(archive_sha256=info["archive_sha256"], fd_percent=errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="directory of validated coupled archives")
    parser.add_argument("--catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--absorber-only", action="store_true", help="check both angular orientations without CO files")
    mode.add_argument("--check-native", action="store_true", help="run forward model and fresh centered solves")
    mode.add_argument("--twice", type=int, choices=COUNTS)
    mode.add_argument("--volume-twice", action="store_true", help="solve grouped 8³ order-two 48-B")
    mode.add_argument("--volume-pair", action="store_true", help="include grouped 48-B in the ladder report")
    mode.add_argument("--volume-fd", action="store_true", help="run four displaced grouped 48-B solves")
    args = parser.parse_args(argv)
    if args.absorber_only:
        print(json.dumps(report(volume_pair=True), allow_nan=False, indent=2))
        return
    if args.directory is None:
        parser.error("provide an archive directory for coupled CO cases")
    jax.config.update("jax_enable_x64", True)
    catalog, info = co_catalog(args.catalog, levels=6)
    if info["catalog_sha256"] != CO_CATALOG_SHA256:
        parser.error("expected the pinned CO catalog")
    if args.volume_twice:
        rotated_case(catalog, args.directory, 48, volume=True)
        return
    if args.twice:
        rotated_case(catalog, args.directory, args.twice)
        return
    if args.check_native:
        result = check_native(catalog, args.catalog, args.directory)
    elif args.volume_fd:
        result = check_volume_fd(catalog, args.directory)
    else:
        result = report(catalog, args.directory, volume_pair=args.volume_pair)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
