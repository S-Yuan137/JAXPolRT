"""M23 coupled CO angular and spatial controls on fixed physical apertures."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import numpy as np

from examples.cats_data import CATS_CROP
from .cats_co_angular_control import control
from .cats_co_camera import STEP, VELOCITY, replay
from .cats_co_metrics import area_average, compare
from .cats_co_spatial import _load, collect, material, nonlocal_step, peak_error, unpack
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


RULES = {"4x4": (4, 4), "6x8": (6, 8), "8x12": (8, 12), "12x16": (12, 16)}
NATIVE_CHECK = "16x24"
MODELS = ("cats", "smooth")
STATES = {"coarse": (4, False), "split": (8, True), "native": (8, False)}
METRICS = ("mean", "bright_p95", "response")


def changes(before, after, anchor):
    return compare(before[0], after[0], before[1], after[1], anchor=anchor)


def interaction(low, high, anchor):
    """Difference of signed spatial increments normalized to one fixed reference.

    The interaction answers how much raising the angular order changes the
    apparent spatial step. Subtracting maxima or percentiles would lose sign
    and need not compare the same pixel.
    """
    deltas = {}
    for name, start, stop in (("split", "coarse", "split"), ("material", "split", "native"),
                               ("combined", "coarse", "native")):
        increment = (high[stop] - high[start]) - (low[stop] - low[start])
        deltas[name] = peak_error(anchor, anchor + increment).tolist()
    return deltas


def checked_case(output, catalog, model, state, rule):
    """Read a converged response and compare its native camera with NumPy."""
    size, split = STATES[state]
    tag = "split" if split else "native"
    path = output / f"{model}-{size}-{tag}-{rule}.npz"
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metrics"].item())
    coverage = meta["profile_area_range"]
    if not 0.995 <= coverage[0] <= coverage[1] <= 1.005:
        raise ValueError(f"Invalid sampling coverage in {path}")
    values, (f, df), _ = _load(output, model, size, rule, split)
    if (values.shape != (2, 3, 2, size, size) or f.shape != (size, size, size, 6)
            or df.shape != f.shape or np.min(f) < 0):
        raise ValueError(f"Invalid case arrays in {path}")
    direct = replay(catalog, material(model, size, split), f, df, integrate=False)
    integrated = np.trapezoid(direct, VELOCITY, axis=-1)
    error = peak_error(values, unpack(integrated, size))
    np.testing.assert_array_less(error, 1e-9)
    projected = np.stack([area_average(field, 4) for field in values])
    metadata = {
        "sha256_npz": sha256(path.read_bytes()).hexdigest(),
        "iterations": meta["max_iterations"], "balance": meta["max_relative_balance_error"],
        "profile_area_range": coverage, "replay_error_w_dw": error.max(axis=(1, 2)).tolist(),
    }
    block = size // 4
    spectra = direct.reshape(3, 2, 4, block, 4, block, VELOCITY.size).mean(axis=(3, 5))
    return projected, np.stack([spectra.real, spectra.imag / STEP]), metadata


def spectral_change(before, after):
    """Maximum difference per view/line normalized to its earlier cube peak."""
    peak = np.abs(before).max(axis=(-3, -2, -1))
    if np.any(peak <= 0) or not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Expected finite nonzero spectral cubes")
    return (np.abs(after - before).max(axis=(-3, -2, -1)) / peak).tolist()


def summarize(catalog_path, output):
    catalog, source = co_catalog(catalog_path, levels=6)
    baseline = Path(__file__).parent / "results/cats_co_report.json"
    original = json.loads(baseline.read_text(encoding="utf-8"))
    crop = sha256(CATS_CROP.read_bytes()).hexdigest()
    if source["catalog_sha256"] != CO_CATALOG_SHA256 or original["cats_sha256"] != crop:
        raise ValueError("Expected pinned M23 inputs")
    limits = original["targets"]
    report = {
        **source, "cats_sha256": crop, "parent_sha256": sha256(baseline.read_bytes()).hexdigest(),
        "jax": jax.__version__, "backend": jax.default_backend(), "precision": "float64",
        "states": STATES, "rules": RULES, "native_confirmation_rule": NATIVE_CHECK, "targets": limits,
        "controls": "0.125 pc cube, 10 K, bath 2.725 K, CO/H2 1e-4, microturbulent sigma 85 m/s; "
                    "six levels, 65 excitation and 129 camera samples; central chords",
        "meanings": {"coarse": "4^3 cells and 4^3 gas", "split": "8^3 cells and replicated 4^3 gas",
                     "native": "8^3 cells and 8^3 gas"},
        "axes": original["views"], "transitions": original["transitions"],
        "angular_metric": "earlier angular solution denominator; 4x4 bright mask from coarse state",
        "spectral_peak_relative": "independent replay per view/line, peak over both sky and channel, [I_nu - I_bg, dI_nu/ds]",
        "spatial_interaction": "difference of signed spatial increments at two angular orders, normalized to coarse 4x4 rule peak",
        "absorber": control(), "models": {},
    }
    for model in MODELS:
        maps, spectra, cases = {}, {}, {}
        for rule in RULES:
            maps[rule], spectra[rule], cases[rule] = {}, {}, {}
            for state in STATES:
                result = checked_case(output, catalog, model, state, rule)
                maps[rule][state], spectra[rule][state], cases[rule][state] = result
        w, cube, meta = checked_case(output, catalog, model, "native", NATIVE_CHECK)
        maps[NATIVE_CHECK] = {"native": w}
        spectra[NATIVE_CHECK] = {"native": cube}
        cases[NATIVE_CHECK] = {"native": meta}
        anchor = maps["4x4"]["coarse"]
        pairs = list(zip(RULES, list(RULES)[1:]))
        angular, spatial = {}, {}
        for state in STATES:
            comparisons = pairs + [(next(reversed(RULES)), NATIVE_CHECK)] if state == "native" else pairs
            steps = [
                {"from": a, "to": b, **changes(maps[a][state], maps[b][state], anchor[0]),
                 "spectral_peak_relative": spectral_change(spectra[a][state], spectra[b][state])}
                for a, b in comparisons
            ]
            count = limits["successive_refinements"]
            passed = all(step["max_" + key + "_relative"] < limits[key]
                         for step in steps[-count:] for key in METRICS)
            angular[state] = dict(steps=steps, last_two_steps_within_targets=passed)
        for rule in RULES:
            a, b, c = (maps[rule][key] for key in STATES)
            sp = spectra[rule]
            spatial[rule] = dict(split=changes(a, b, anchor[0]), material=changes(b, c, anchor[0]),
                                 combined=changes(a, c, anchor[0]),
                                 combined_spectral_peak_relative=spectral_change(sp["coarse"], sp["native"]))
        # Preserve comparison to the original spatial validation. Differences
        # in the bright mask between old and new reports concern different
        # references, so rely on the independently replayed maps here.
        published = original["series"][f"spatial_{model}"]["steps"][0]
        for key in ("mean_relative", "bright_p95_relative", "response_relative"):
            np.testing.assert_allclose(spatial["4x4"]["combined"][key], published[key], rtol=1e-9, atol=1e-12)
        report["models"][model] = dict(
            cases=cases, angular=angular, spatial=spatial,
            interactions={f"{a}_to_{b}": interaction(maps[a], maps[b], anchor)
                          for a, b in [*pairs, ("4x4", "12x16")]},
            resolved_budget=nonlocal_step(catalog, output, model, 8, "12x16", anchor[0], None),
            spatial_two_step_status=original["series"][f"spatial_{model}"]["last_two_steps_within_targets"],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-angular"))
    parser.add_argument("--collect", nargs=2, metavar=("MODEL", "RULE"),
                        help="write one set of CO solves before summarizing; 16x24 checks native 8³ only")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.collect:
        model, rule = args.collect
        if model not in MODELS or rule not in (*RULES, NATIVE_CHECK):
            parser.error(f"choose MODEL in {MODELS} and RULE in {(*RULES, NATIVE_CHECK)}")
        if rule == NATIVE_CHECK:
            # One additional angular step at fixed 8³ material and geometry.
            collect(args.co_catalog, args.output_dir, (model,), 8, (False,), 16, 24)
        else:
            for n in (4, 8):
                collect(args.co_catalog, args.output_dir, (model,), n, (False, True), *RULES[rule])
        return
    report = summarize(args.co_catalog, args.output_dir)
    target = args.output_dir / "cats_co_angular.json"
    target.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote", target)


if __name__ == "__main__":
    main()
