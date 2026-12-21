"""M23 spatial controls. Keep each physical cube fixed while subdividing its cells."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP
from .cats_co import configuration, prepare
from .cats_co_camera import STEP, cube_transmission, lte_depth, lte_maps, replay, smooth_limit
from .cats_co_metrics import area_average, compare
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


def replicate(values):
    """Copy each XYZ voxel to its eight children, leaving trailing axes untouched."""
    for axis in range(3):
        values = np.repeat(values, 2, axis=axis)
    return values


def material(model, n, subdivide):
    fields = scene_fields(n // 2 if subdivide else n, model=model)
    if subdivide:
        fields = {key: value / 2 if key == "cell_size_m" else replicate(value)
                  for key, value in fields.items()}
    return fields


def collect(catalog, output, model, size, subdivide, polar=4, azimuth=4):
    """Write the fractional populations, their JVPs and the resulting camera maps."""
    if sha256(catalog.read_bytes()).hexdigest() != CO_CATALOG_SHA256:
        raise ValueError("Expected the M23 CO catalog")
    cfg = configuration(catalog, levels=6, polar=polar, azimuth=azimuth, channels=65, camera=129)
    solve = prepare(cfg, size, populations=True)
    output.mkdir(parents=True, exist_ok=True)
    for name in model:
        for repeat in subdivide:
            if repeat and size == 4:
                continue
            key = f"{name}-{size}-{'split' if repeat else 'native'}-{polar}x{azimuth}"
            print("Solving", key, flush=True)
            (w, fractions), (dw, df), metrics = solve(material(name, size, repeat))
            metrics.update(model=name, size=size, subdivide=repeat, polar=polar, azimuth=azimuth,
                           jax=jax.__version__, backend=jax.default_backend(), catalog_sha256=CO_CATALOG_SHA256)
            np.savez_compressed(output / (key + ".npz"), w=w, dw=dw, fractions=fractions, df=df,
                                metrics=json.dumps(metrics))
            print("Saved", key, metrics["max_iterations"], metrics["max_relative_balance_error"], flush=True)


def unpack(values, pixels=4):
    """Take the same arithmetic area average of both the primal and tangent."""
    return np.stack([area_average(values.real, pixels), area_average(values.imag / STEP, pixels)])


def peak_error(reference, trial):
    """Worst absolute error normalized by the reference peak of each nonzero map."""
    peak = np.max(np.abs(reference), axis=(-2, -1))
    if not np.all(peak > 0):
        raise ValueError("the reference map has no signal")
    relative = np.max(np.abs(trial - reference), axis=(-2, -1)) / peak
    if not np.isfinite(relative).all():
        raise ValueError("nonfinite camera comparison")
    return relative


def _signed(change, baseline, at):
    """Use one response pixel per line/view so signed increments remain additive."""
    dw = change[1].reshape(3, 2, -1)
    return {
        "mean_percent": (100 * change[0].mean(axis=(-2, -1)) / baseline[0].mean(axis=(-2, -1))).tolist(),
        "response_percent_at_total_peak": (100 * np.take_along_axis(dw, at, axis=-1)[..., 0]
                                           / np.max(np.abs(baseline[1]), axis=(-2, -1))).tolist(),
    }


def budget(before, after, contributions):
    """A difference of maps can be decomposed. Maxima and percentiles cannot."""
    delta = after - before
    np.testing.assert_array_less(peak_error(before, after - sum(contributions.values())), 1e-10)
    at = np.argmax(np.abs(delta[1]).reshape(3, 2, -1), axis=-1, keepdims=True)
    return {
        "response_pixel_xy": np.stack(np.unravel_index(at[..., 0], (4, 4)), axis=-1).tolist(),
        "total": _signed(delta, before, at),
        **{name: _signed(value, before, at) for name, value in contributions.items()},
    }


def _load(output, model, n, rule, split=False):
    key = f"{model}-{n}-{'split' if split else 'native'}-{rule}"
    with np.load(output / (key + ".npz"), allow_pickle=False) as data:
        meta = json.loads(data["metrics"].item())
        if (meta["catalog_sha256"] != CO_CATALOG_SHA256 or meta["model"] != model or meta["size"] != n
                or meta["subdivide"] != split or f"{meta['polar']}x{meta['azimuth']}" != rule
                or meta["jax"] != jax.__version__ or meta["backend"] != jax.default_backend()
                or not meta["max_relative_balance_error"] < 2e-9):
            raise ValueError(f"Inconsistent solve {key}")
        w, dw, f, df = (data[name] for name in ("w", "dw", "fractions", "df"))
        if not all(x.dtype == np.float64 and np.isfinite(x).all() for x in (w, dw, f, df)):
            raise ValueError(f"Expected finite FP64 data for {key}")
        np.testing.assert_allclose(f.sum(axis=-1), 1, rtol=0, atol=2e-10)
        np.testing.assert_allclose(df.sum(axis=-1), 0, rtol=0, atol=2e-9)
        return np.stack([w, dw]), (f, df), meta["max_relative_balance_error"]


def foreground_change(catalog, gas, coarse, split, total):
    """Share the interaction between the nearest parent layer and all other layers.

    For each camera, update the two nearest child planes first and last, then
    average both increments. Keep all upstream excitation dependencies in df.
    """
    first, last = [], []
    for axis in range(3):
        mask = np.arange(gas["density"].shape[axis]) >= gas["density"].shape[axis] - 2
        mask = np.expand_dims(mask, tuple(i for i in range(4) if i != axis))
        near = [np.where(mask, b, a) for a, b in zip(coarse, split, strict=True)]
        rest = [np.where(mask, a, b) for a, b in zip(coarse, split, strict=True)]
        first.append(replay(catalog, gas, *near, axes=(axis,))[0])
        last.append(replay(catalog, gas, *rest, axes=(axis,))[0])
    return (total + unpack(np.stack(first) - np.stack(last))) / 2


def nonlocal_step(catalog, output, model, n, rule, anchor, archived):
    """A → B holds the gas fixed. B → C restores the fine gas at fixed resolution."""
    a, pa, ra = _load(output, model, n // 2, rule)
    b, pb, rb = _load(output, model, n, rule, True)
    c, pc, rc = _load(output, model, n, rule)
    gas_b, gas_c = material(model, n, True), material(model, n, False)
    # Four cameras, with gas first and excitation second. Mixed cases are
    # diagnostic replays only and are never fed back into statistical equilibrium.
    bb, cc = replay(catalog, gas_b, *pb), replay(catalog, gas_c, *pc)
    cb, bc = replay(catalog, gas_c, *pb), replay(catalog, gas_b, *pc)
    repeated = tuple(map(replicate, pa))
    frozen = replay(catalog, gas_b, *repeated)
    checks = np.stack([peak_error(a, unpack(frozen, n // 2)),
                       peak_error(b, unpack(bb, n)), peak_error(c, unpack(cc, n))])
    np.testing.assert_array_less(checks, 1e-9)

    def coarse(values):
        return np.stack([area_average(v, 4) for v in values])

    before, split, after = map(coarse, (a, b, c))
    change = compare(before[0], after[0], before[1], after[1], anchor=anchor)
    if archived is not None:
        for quantity in ("mean_relative", "bright_p95_relative", "response_relative"):
            np.testing.assert_allclose(change[quantity], archived[quantity], rtol=1e-9, atol=1e-12)

    # Symmetric average over the two orders of changing gas and excitation.
    interaction = unpack(cc - cb - bc + bb)
    direct = unpack(cb - bb) + interaction / 2
    feedback = unpack(bc - bb) + interaction / 2
    front = foreground_change(catalog, gas_b, repeated, pb, split - before)
    parts = budget(before, after, dict(split_same_gas=split - before, direct_gas=direct,
                                       excitation_feedback=feedback))
    at = np.argmax(np.abs(after[1] - before[1]).reshape(3, 2, -1), axis=-1, keepdims=True)
    return {
        "max_rate_residual": max(ra, rb, rc),
        "frozen_split_error_w_dw": checks[0].max(axis=(1, 2)).tolist(),
        "replay_error_w_dw": checks[1:].max(axis=(0, 2, 3)).tolist(),
        "original_step_max_percent": [100 * change[k] for k in
                                      ("max_mean_relative", "max_bright_p95_relative", "max_response_relative")],
        "budget": parts, "nearest_parent_part_of_split": _signed(front, before, at),
        "interaction_already_shared": _signed(interaction, before, at),
    }


def lte_steps(catalog, model):
    results = {}
    previous = None
    for n in (4, 8, 16):
        depth = lte_depth(catalog, material(model, n, False))
        current = unpack(lte_maps(catalog, depth))
        if previous is not None:
            # Compare each 2×2 set of rays with one ray through their mean tau(v).
            mean_tau = depth.reshape(3, 2, n // 2, 2, n // 2, 2, -1).mean(axis=(3, 5))
            averaged = unpack(lte_maps(catalog, mean_tau))
            if np.any(current[0] > averaged[0] * (1 + 1e-12)):
                raise ValueError("violated concavity of isothermal emission")
            parts = budget(previous, current, dict(profile=averaged - previous, transverse=current - averaged))
            results[str(n)] = parts
        previous = current
    if model == "smooth":
        low, high = (unpack(smooth_limit(catalog, order)) for order in (24, 48))
        errors = peak_error(high, low).max(axis=(1, 2))
        np.testing.assert_array_less(errors, 1e-10)
        results["quadrature_24_vs_48_peak_relative"] = errors.tolist()
        results["grid16_vs_continuous_peak_relative"] = peak_error(high, current).max(axis=(1, 2)).tolist()
    return results


def chord_control():
    """Uniform pure absorption at one frequency, not a statistical-equilibrium solve."""
    rows = {}
    # Independent diagnostic directions. The tilted one is a node of the
    # 4×4 rule. These are not an alternative angular rule for the cloud.
    mu = np.polynomial.legendre.leggauss(4)[0][-1]
    for name, direction in (("axis", [0., 0., 1.]), ("tilted", [np.sqrt(1 - mu**2), 0., mu])):
        rows[name] = {"direction": direction}
        for tau in (1, 10, 40):
            exact, _ = cube_transmission(4, direction, tau)
            values = [cube_transmission(n, direction, tau)[1] for n in (4, 8, 16, 32, 64)]
            if name == "axis":
                np.testing.assert_allclose(values, exact, rtol=1e-12, atol=0)
            rows[name][str(tau)] = dict(volume=exact, central_chords=values)
    return rows


def summarize(catalog_path, output):
    catalog, source = co_catalog(catalog_path, levels=6)
    original = Path(__file__).parent / "results/cats_co_report.json"
    archived = json.loads(original.read_text(encoding="utf-8"))
    if (source["catalog_sha256"] != CO_CATALOG_SHA256 or archived["catalog_sha256"] != CO_CATALOG_SHA256
            or archived["cats_sha256"] != sha256(CATS_CROP.read_bytes()).hexdigest()):
        raise ValueError("Inconsistent M23 inputs")
    report = {
        **source, "cats_sha256": archived["cats_sha256"], "jax": jax.__version__,
        "backend": jax.default_backend(), "precision": "float64", "parent": original.name,
        "parent_sha256": sha256(original.read_bytes()).hexdigest(),
        "views": archived["views"], "transitions": archived["transitions"],
        "targets": archived["targets"],
        "grid": "same 0.125 pc aperture, 4x4 common pixels, 6 levels, 65 excitation and 129 camera samples",
        "indices": "model, polar x azimuth, refined side (coarse side is half), then [view][transition]",
        "percent": "signed W mean change / initial mean, signed dW/ds change at total absolute-change maximum / initial absolute peak",
        "original_step_max_percent": ["absolute mean", "bright P95", "absolute response"],
        "states": {"A": "coarse gas", "B": "coarse gas replicated on finer grid", "C": "fine gas"},
        "interaction": "CC - CB - BC + BB (gas first), half included in each of direct_gas and excitation_feedback",
        "near": "nearest parent layer, already included in split_same_gas",
        "chord": chord_control(),
        "lte": {}, "nonlocal": {}, "chord_sizes": [4, 8, 16, 32, 64],
    }
    for model in ("cats", "smooth"):
        report["lte"][model] = lte_steps(catalog, model)
        rows = report["nonlocal"][model] = {}
        for rule, sizes in (("4x4", (8, 16)), ("6x8", (8,))):
            anchor = _load(output, model, 4, rule)[0][0]
            rows[rule] = {}
            for i, n in enumerate(sizes):
                baseline = archived["series"]["spatial_" + model]["steps"][i] if rule == "4x4" else None
                rows[rule][str(n)] = nonlocal_step(catalog, output, model, n, rule, anchor, baseline)
        # Only 16 directions have both spatial steps. Do not score a single
        # 48-direction comparison against the two-step M23 criterion.
        limits = [100 * report["targets"][key] for key in ("mean", "bright_p95", "response")]
        changes = [row["original_step_max_percent"] for row in rows["4x4"].values()]
        passed = len(changes) >= report["targets"]["successive_refinements"] and bool(np.all(np.array(changes) < limits))
        if passed != archived["series"]["spatial_" + model]["last_two_steps_within_targets"]:
            raise ValueError(f"disagreed with published spatial gate for {model}")
        rows["last_two_steps_within_targets"] = {"4x4": passed, "6x8": None}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-spatial"))
    parser.add_argument("--summarize-only", action="store_true", help="reuse all 16 solves from the same experiment")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if not args.summarize_only:
        for polar, azimuth, sizes in ((4, 4, (4, 8, 16)), (6, 8, (4, 8))):
            for n in sizes:
                collect(args.co_catalog, args.output_dir, ("cats", "smooth"), n, (False, True), polar, azimuth)
    report = summarize(args.co_catalog, args.output_dir)
    from .plot_cats_co import save_spatial_budget

    target = args.output_dir / "cats_co_spatial.json"
    save_spatial_budget(report, target.with_suffix(".png"))
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Matched M23 spatial steps, checked frozen subdivision and sensitivity replays.", target)


if __name__ == "__main__":
    main()
