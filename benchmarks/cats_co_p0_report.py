"""Run the M23 CO factorial experiment in fresh processes or check existing arrays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from examples.cats_data import CATS_CROP
from .cats_co_metrics import compare
from .cats_co_p0 import METHODS
from .cats_co_p0_control import control
from .nonlocal_cartesian import CO_CATALOG_SHA256


MODELS = ("cats", "smooth")
CANDIDATES = ("central", "quadrature", "surface", "combined")
METRICS = ("max_mean_relative", "max_bright_p95_relative", "max_response_relative")


def load(directory, model, method, *, rule=None):
    order = METHODS[method][0] if rule is None else rule[0]
    with np.load(directory / f"{model}-{method}.npz", allow_pickle=False) as data:
        info = json.loads(data["meta"].item())
        arrays = {key: data[key] for key in ("w", "dw", "f", "df")}
    if (info["model"] != model or info["method"] != method or info["chords"] != order
            or info["catalog_sha256"] != CO_CATALOG_SHA256
            or info["cats_sha256"] != sha256(CATS_CROP.read_bytes()).hexdigest()
            or not 0 <= info["balance"] <= 1e-9 or not 0.995 <= info["coverage"][0] <= info["coverage"][1] <= 1.005):
        raise ValueError(f"Invalid case or residual for {model}/{method}")
    for key, array in arrays.items():
        expected = (3, 2, 4, 4) if key in ("w", "dw") else (4, 4, 4, 6)
        if array.shape != expected or array.dtype != np.float64 or not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid {key} for {model}/{method}")
    np.testing.assert_allclose(arrays["f"].sum(axis=-1), 1., atol=1e-9, rtol=0)
    np.testing.assert_allclose(arrays["df"].sum(axis=-1), 0., atol=1e-9, rtol=0)
    if method in CANDIDATES:
        error = np.asarray(info["fd_max_relative_w_population"])
        if error.shape != (2, 2) or not np.all((error >= 0) & (error < 1e-5)):
            raise ValueError(f"Derivative check failed for {model}/{method}")
        for key in ("forward", "forward_jvp"):
            samples = np.array(info[key]["warm_s"])
            if not samples.size or not np.all(np.isfinite(samples) & (samples > 0)):
                raise ValueError("Missing synchronized warm timing")
            info[key]["median_s"] = float(np.median(samples))
    return arrays, info


def errors(reference, trial, anchor):
    result = compare(reference["w"], trial["w"], reference["dw"], trial["dw"], anchor=anchor)
    if not np.any(reference["df"]):
        raise ValueError("Missing population response")
    return {
        **{key: result[key] for key in (*METRICS, "mean_relative", "bright_p95_relative", "response_relative")},
        "population_max_abs": float(np.max(abs(trial["f"] - reference["f"]))),
        "population_jvp_peak_relative": float(np.max(abs(trial["df"] - reference["df"])) /
                                              np.max(abs(reference["df"]))),
    }


def summarize(directory):
    original = Path(__file__).parent / "results/cats_co_report.json"
    archive = json.loads(original.read_text(encoding="utf-8"))
    report = {
        "parent_sha256": sha256(original.read_bytes()).hexdigest(),
        "grid": "M23 4^3 fixed gas, six levels, 4x4 angular rule, 65 excitation and 129 camera samples",
        "map_axes": [archive["views"], archive["transitions"]],
        "timing": "seconds, separate compiled forward and forward+JVP, resident inputs, synchronized outputs",
        "fd": "CO/H2 scale s=1, centered fixed-grid steps 0.002, 0.001. Each row is [W JVP, population JVP].",
        "reference": "ref10 is a finite numerical comparator. ref8 to ref10 is one refinement only.",
        "spatial_convergence": "unverified for new methods; original spatial criteria remain failed",
        "uniform_cube": control(), "models": {},
    }
    identities = set()
    for model in MODELS:
        arrays, cases = {}, {}
        for name in METHODS:
            arrays[name], info = load(directory, model, name)
            cases[name] = info
            identities.add((info["jax"], info["backend"], info["device"]))
        base = arrays["central"]
        published = archive["cases"][f"{model}_n4_l6_p4a4f65_c129"]
        for key, expected in (("w", "mean_w"), ("dw", "mean_dw_ds")):
            np.testing.assert_allclose(base[key].mean(axis=(-2, -1)), published[expected], rtol=1e-9, atol=0.)
        for name in CANDIDATES:
            cases[name]["cost_ratio_to_central"] = {
                key: cases[name][key]["median_s"] / cases["central"][key]["median_s"]
                for key in ("forward", "forward_jvp")
            }
        for pair in (("central", "quadrature", "volume_check"), ("surface", "combined", "surface_check")):
            for name in pair[1:]:
                for x, y in zip(cases[pair[0]]["edges"], cases[name]["edges"], strict=True):
                    np.testing.assert_array_equal(x, y)
        rows = {
            "cases": cases,
            "relative_to_ref10": {name: errors(arrays["ref10"], arrays[name], base["w"])
                                  for name in (*CANDIDATES, "ref8", "volume_check", "surface_check")},
            "relative_to_ref8": {name: errors(arrays["ref8"], arrays[name], base["w"]) for name in CANDIDATES},
            "fixed_coarse_relative_to_12_chords": {
                name: errors(arrays["volume_check"], arrays[name], base["w"]) for name in ("central", "quadrature")
            },
        }
        rows["fixed_surface_relative_to_12_chords"] = {
            name: errors(arrays["surface_check"], arrays[name], base["w"]) for name in ("surface", "combined")
        }
        # Form interactions on signed maps, never by subtracting maxima.
        for key in ("w", "dw"):
            a, q, s, qs = (arrays[method][key] for method in CANDIDATES)
            interaction = (qs - s) - (q - a)
            rows[f"interaction_{key}_peak_relative"] = (
                np.max(abs(interaction), axis=(-2, -1)) / np.max(abs(a), axis=(-2, -1))
            ).tolist()
        probe = json.loads((directory / f"{model}-adjoint.json").read_text(encoding="utf-8"))
        if (probe["model"] != model or probe["jax"] != cases["combined"]["jax"]
                or probe["backend"] != cases["combined"]["backend"] or not 0 <= probe["relative_error"] < 1e-7):
            raise ValueError(f"Invalid transpose probe for {model}")
        rows["combined_transpose"] = probe
        report["models"][model] = rows
    if len(identities) != 1:
        raise ValueError(f"Use matched JAX and devices: {identities}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-p0"))
    parser.add_argument("--run", action="store_true", help="run all 16 solves first, including expensive references")
    args = parser.parse_args()
    if args.run:
        for model in MODELS:
            for name in METHODS:
                subprocess.run([sys.executable, "-m", "benchmarks.cats_co_p0", "--co-catalog", str(args.co_catalog),
                                "--output-dir", str(args.output_dir), "--model", model, "--method", name], check=True)
            subprocess.run([sys.executable, "-m", "benchmarks.cats_co_p0", "--co-catalog", str(args.co_catalog),
                            "--output-dir", str(args.output_dir), "--model", model, "--method", "combined",
                            "--adjoint"], check=True)
    report = summarize(args.output_dir)
    path = args.output_dir / "cats_co_p0.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    from .plot_cats_co import save_p0
    save_p0(report, path.with_suffix(".png"))
    print("Wrote", path, "and", path.with_suffix(".png"))


if __name__ == "__main__":
    main()
