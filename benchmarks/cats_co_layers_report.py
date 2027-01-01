"""Audit saved M23 layer solves. No JAX compilation or cloud re-solves."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples.cats_co_scene import scene_fields
from .cats_co_camera import STEP, replay
from .cats_co_layers import CASES, settings
from .cats_co_p0 import mesh
from .cats_co_p0_report import METRICS, MODELS, errors, load
from .cats_co_skin_control import KNOTS, control
from .cats_co_spatial import peak_error
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


def replay_layers(catalog, fields, edges, face_tau, path, maps):
    """Independent ordered camera on unequal cells and two fixed near-side depth bands."""
    widths = [np.diff(e) for e in edges]
    parent = [np.floor(e[:-1]).astype(int) for e in edges]
    ix = np.ix_(*parent)
    gas = {k: v[ix] for k, v in fields.items() if k != "cell_size_m"}
    weights = [np.eye(4)[:, p] * w for p, w in zip(parent, widths, strict=True)]
    with np.load(path, allow_pickle=False) as data:
        f, df = data["children"], data["dchildren"]
    for each, key, norm in ((f, "f", 1), (df, "df", 0)):
        if each.shape != (*gas["density"].shape, 6) or not np.isfinite(each).all():
            raise ValueError(f"Invalid child array {key}")
        np.testing.assert_allclose(each.sum(axis=-1), norm, rtol=0, atol=1e-9)
        avg = np.einsum("ix,jy,kz,xyzl->ijkl", *weights, each, optimize=True)
        np.testing.assert_allclose(avg, maps[key], rtol=0, atol=1e-13)

    result, fixed, bands = [], [], []
    for axis in range(3):
        x, y = (axis + 1) % 3, (axis + 2) % 3
        gas["cell_size_m"] = fields["cell_size_m"] * np.expand_dims(widths[axis], (x, y))

        def integrate(tangent):
            fine = replay(catalog, gas, f, tangent, axes=(axis,))[0]
            return np.einsum("ix,lxy,jy->lij", weights[x], fine, weights[y])

        result.append(integrate(df))
        fixed.append(integrate(np.zeros_like(df)).imag / STEP)
        # For a negative LOS, photons travel to the observer in the positive
        # direction. The high-index face is nearest. Compare volume means
        # on identical intervals even if a cut straddles a band edge. Depth is the frozen per-face LTE proxy.
        t = (4 - edges[axis]) * face_tau[axis][1]
        overlap = np.stack([np.clip(t[:-1], a, b) - np.clip(t[1:], a, b)
                            for a, b in ((0., 1.), (1., 4.))])
        np.testing.assert_allclose(overlap.sum(axis=1), [1., 3.], atol=1e-13, rtol=0)
        matrices = weights.copy()
        matrices[axis] = overlap / np.array([[1.], [3.]])
        band = np.einsum("ix,jy,kz,xyzl->ijkl", *matrices, f + 1j * df, optimize=True)
        bands.append(band.transpose(axis, x, y, 3))
    result = np.stack(result)
    error = peak_error(np.stack([maps["w"], maps["dw"]]), np.stack([result.real, result.imag / STEP]))
    np.testing.assert_array_less(error, 1e-9)
    return np.stack(fixed), np.stack(bands), error.max(axis=(1, 2)).tolist()


def step(a, b, arrays, anchor, limits, diagnostics):
    before, after = arrays[a], arrays[b]
    result = errors(before, after, anchor)
    passed = [result[key] < limits[name] for key, name in zip(METRICS, ("mean", "bright_p95", "response"))]
    result.update(steps=[a, b], within_targets=all(passed))
    peak = np.max(abs(before["dw"]), axis=(-2, -1), keepdims=True)
    delta = (after["dw"] - before["dw"]) / peak
    at = np.unravel_index(np.argmax(abs(delta)), delta.shape)
    result["peak_response_index"] = [int(x) for x in at]
    if a in diagnostics and b in diagnostics:
        direct = (diagnostics[b][0] - diagnostics[a][0]) / peak
        result["signed_at_peak"] = dict(total=float(delta[at]), direct=float(direct[at]),
                                         via_populations=float((delta - direct)[at]))
        change = diagnostics[b][1] - diagnostics[a][1]
        result["band_max_abs_f_df"] = [abs(x).max(axis=(0, 2, 3, 4)).tolist()
                                        for x in (change.real, change.imag)]
    return result


def summarize(directory, catalog_path):
    archive = Path(__file__).parent / "results/cats_co_report.json"
    original = json.loads(archive.read_text(encoding="utf-8"))
    limits = original["targets"]
    catalog, source = co_catalog(catalog_path, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Use the pinned M23 CO catalog")
    report = dict(parent_sha256=sha256(archive.read_bytes()).hexdigest(), targets=limits,
                  gas="Fixed 4^3 CATS or smooth field, 10 K, 0.125 pc, micro sigma 85 m/s.",
                  transport="6 CO levels, 16 directions, 65 excitation and 129 camera samples.",
                  response="CO/H2 = 1e-4 s. Differentiate at s=1 on a frozen mesh.",
                  timing="Seconds per synchronized resident call. first_s excludes compile and lowering.",
                  memory="Grid input bytes, XLA temporary estimate and Linux process peak RSS separately.",
                  axes=[original["views"], original["transitions"], "sky x", "sky y"],
                  comparison="Steps use first mesh as denominator and the central 4^3 mask.",
                  bands="Near face LTE proxy depths [0,1] and [1,4]. Absolute changes in f then df/ds.",
                  analytic=control(), models={})
    identities = set()
    for model in MODELS:
        fields = scene_fields(4, model=model)
        arrays, cases, diagnostics = {}, {}, {}
        for method in CASES:
            options = settings(method)
            rule = options["rule"]
            knots = options.get("optical_depths")
            data, info = load(directory, model, method, rule=rule)
            edges, tau = mesh(catalog, fields, rule[1], optical_depths=knots)
            np.testing.assert_allclose(info["edges"], edges, rtol=1e-13, atol=0)
            np.testing.assert_allclose(info["face_tau"], tau, rtol=1e-13, atol=0)
            if bool(options.get("compact")) != ("full_grid_bytes" in info):
                raise ValueError("Unexpected path layout")
            identities.add((info["jax"], info["backend"], info["device"]))
            if knots is not None:
                np.testing.assert_array_equal(info["optical_depths"], knots)
                path = directory / f"{model}-{method}.npz"
                direct, bands, error = replay_layers(catalog, fields, edges, tau, path, data)
                info["replay_w_dw"] = error
                diagnostics[method] = direct, bands
            arrays[method], cases[method] = data, info

        published = original["cases"][f"{model}_n4_l6_p4a4f65_c129"]
        for key, saved in (("w", "mean_w"), ("dw", "mean_dw_ds")):
            np.testing.assert_allclose(arrays["central"][key].mean(axis=(-2, -1)), published[saved], rtol=1e-9)
        error = np.asarray(cases["tau2"]["fd_max_relative_w_population"])
        if error.shape != (2, 2) or not np.all((error >= 0) & (error < 1e-5)):
            raise ValueError("Failed two-step finite difference")
        probe = json.loads((directory / f"{model}-tau2-adjoint.json").read_text(encoding="utf-8"))
        w, dw = arrays["tau2"]["w"], arrays["tau2"]["dw"]
        cotangent = np.linspace(-.5, 1., w.size).reshape(w.shape) / (w.size * np.max(abs(w)))
        expected = np.sum(dw * cotangent)
        np.testing.assert_allclose(probe["jvp"], expected, rtol=1e-12, atol=0)
        if (probe["model"] != model or probe["method"] != "tau2" or not 0 <= probe["relative_error"] < 1e-7
                or not abs(probe["vjp"] - expected) < 1e-7 * abs(expected)):
            raise ValueError("Failed transpose check")
        identities.add((probe["jax"], probe["backend"], probe["device"]))
        parity = {}
        for full, packed in (("combined", "tau1"), ("tau2full", "tau2")):
            np.testing.assert_array_equal(cases[full]["edges"], cases[packed]["edges"])
            if cases[full]["grid_bytes"] != cases[packed]["full_grid_bytes"]:
                raise ValueError("Inconsistent expanded path size")
            parity[packed] = {}
            with (np.load(directory / f"{model}-{full}.npz", allow_pickle=False) as original_grid,
                  np.load(directory / f"{model}-{packed}.npz", allow_pickle=False) as compact_grid):
                keys = list(arrays[full])
                if full == "tau2full":
                    keys.extend(["children", "dchildren"])
                for key in keys:
                    reference = original_grid[key]
                    difference = np.max(abs(reference - compact_grid[key])) / np.max(abs(reference))
                    if not difference < 1e-10:
                        raise ValueError(f"Translation parity failed for {model} {packed} {key}")
                    parity[packed][key] = float(difference)

        def pair(a, b):
            return step(a, b, arrays, arrays["central"]["w"], limits, diagnostics)

        def series(names):
            rows = [pair(a, b) for a, b in zip(names, names[1:])]
            count = limits["successive_refinements"]
            return dict(steps=rows, last_two_pass=len(rows) >= count and all(
                row["within_targets"] for row in rows[-count:]))

        adaptive = series(tuple(KNOTS))
        report["models"][model] = dict(
            cases=cases, tau2_transpose=probe, translation_peak_errors=parity,
            skin_first=series(("ref8", "ref10", "ref12", "ref14")),
            middle_first=series(("ref8", "ref10", "ref12mid", "ref14")),
            equal_budget=pair("ref12", "ref12mid"), net_reference_change=pair("ref10", "ref14"),
            deeper_check=pair("ref10", "ref12deep"),
            adaptive_through_14=series(tuple(KNOTS)[:5])["last_two_pass"],
            adaptive=adaptive, quadrature=pair("tau3q8", "tau3"),
            relative_to_ref14=[pair("ref14", name) for name in (*KNOTS, "tau3q8")],
        )
    if len(identities) != 1:
        raise ValueError(f"Mixed JAX versions or devices {identities}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-layers"))
    args = parser.parse_args()
    report = summarize(args.output_dir, args.co_catalog)
    path = args.output_dir / "cats_co_layers.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for model, rows in report["models"].items():
        print(model, "adaptive through 14", "PASS" if rows["adaptive_through_14"] else "FAIL")
        for name in ("skin_first", "middle_first", "adaptive"):
            print(model, name, "last two steps", "PASS" if rows[name]["last_two_pass"] else "FAIL")
    from .plot_cats_co import save_layers
    save_layers(report, path.with_suffix(".png"))
    print("Wrote", path, "and", path.with_suffix(".png"))


if __name__ == "__main__":
    main()
