"""M23 CO controls that separate optical layer placement from material resolution."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from examples.cats_co_scene import scene_fields
from .cats_co_camera import replay
from .cats_co_depth import CASES, DEFAULT_DIR, GAS, SLAB, options
from .cats_co_layers_report import replay_layers, step
from .cats_co_p0 import mesh
from .cats_co_p0_report import MODELS, load
from .cats_co_skin_control import control
from .cats_co_spatial import budget, peak_error, unpack
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


def material(model, size):
    """Repeat coarse values exactly. The computation uses the native 16³ lattice."""
    fields = scene_fields(size, model=model)
    block = 16 // size
    cell = fields.pop("cell_size_m") / block
    index = np.arange(16) // block
    return {k: x[np.ix_(index, index, index)] for k, x in fields.items()} | {"cell_size_m": cell}


def check_moments(model, size):
    """Check all parents against native-cell mass, momentum and diagonal second moments."""
    def moments(n):
        fields = scene_fields(n, model=model)
        rho = fields["density"][..., None]
        v = fields["velocity"]
        return np.concatenate((rho, rho * v, rho * (v**2 + fields["velocity_variance_m2_s2"])), axis=-1)

    block = 16 // size
    native = moments(16).reshape((size, block) * 3 + (7,)).mean(axis=(1, 3, 5))
    peak = abs(native).max(axis=(0, 1, 2))
    error = abs(native - moments(size)).max(axis=(0, 1, 2)) / peak
    np.testing.assert_array_less(error, 1e-12)
    return error.tolist()


def populations(path, data):
    with np.load(path, allow_pickle=False) as raw:
        f, df = raw["children"], raw["dchildren"]
    for value, key, norm in ((f, "f", 1), (df, "df", 0)):
        if value.shape != (16, 16, 16, 6) or value.dtype != np.float64 or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} child array for {path}")
        np.testing.assert_allclose(value.sum(axis=-1), norm, atol=1e-9, rtol=0)
        mean = value.reshape((4, 4) * 3 + (6,)).mean(axis=(1, 3, 5))
        np.testing.assert_allclose(mean, data[key], atol=1e-13, rtol=0)
    return f, df


def gas_budget(catalog, before, after):
    """Split each signed change at the same sky pixel using the two replacement orders."""
    g0, f0, w0 = before
    g1, f1, w1 = after
    w10 = unpack(replay(catalog, g1, *f0))
    w01 = unpack(replay(catalog, g0, *f1))
    direct = ((w10 - w0) + (w1 - w01)) / 2
    feedback = ((w01 - w0) + (w1 - w10)) / 2
    result = budget(w0, w1, dict(direct_gas=direct, excitation_feedback=feedback))

    # Resolve the direct term without changing its definition. At each
    # population endpoint average all six orders of the three gas updates.
    keys = ("density", "velocity", "velocity_variance_m2_s2")
    for key in g0.keys() - set(keys):
        np.testing.assert_array_equal(g0[key], g1[key])
    parts = {key: np.zeros_like(w0) for key in keys}
    orders = tuple(permutations(keys))
    for pop, start, end in ((f0, w0, w10), (f1, w01, w1)):
        cache = {frozenset(): start, frozenset(keys): end}
        for order in orders:
            changed = frozenset()
            for key in order:
                previous = cache[changed]
                changed = changed | {key}
                if changed not in cache:
                    gas = g0 | {k: g1[k] for k in changed}
                    cache[changed] = unpack(replay(catalog, gas, *pop))
                parts[key] += (cache[changed] - previous) / (2 * len(orders))
    np.testing.assert_array_less(peak_error(w0, w0 + sum(parts.values()) - direct), 1e-10)
    # Keep the same *total* peak pixel, including excitation feedback.
    breakdown = budget(w0, w1, dict(**parts, excitation_feedback=feedback))
    result["direct_components"] = {key: breakdown[key] for key in keys}
    return result


def summarize(directory, catalog_path):
    previous = Path(__file__).parent / "results/cats_co_report.json"
    archive = json.loads(previous.read_text(encoding="utf-8"))
    limits = archive["targets"]
    catalog, source = co_catalog(catalog_path, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 catalog")
    report = dict(
        original_sha256=sha256(previous.read_bytes()).hexdigest(), targets=limits,
        axes=[archive["views"], archive["transitions"], "sky x", "sky y"],
        controls="CO 6 levels, 16 directions, 4 chords, 65 excitation and 129 camera channels.",
        anchor="4³ central chords for fixed mask. Earlier map sets denominator. CO abundance scale at 1.",
        layers="4³ gas. Compare equal cell counts with the same chords.",
        analytic=control(extra_grids=SLAB),
        timing="Synchronized calls on resident inputs. first_s excludes compilation and lowering.",
        storage="Bytes. XLA temporary estimate is separate from Linux process peak RSS.",
        gas="Uniform 16³ transfer lattice. Vary only the gas. Re-solve all populations.",
        gas_budget="Direct gas and excitation share the interaction equally. Direct gas components "
                   "average all six update orders at both population endpoints. Signed terms use "
                   "the same total-change response pixel per map. Component values are percentages.",
        moments="Peak-normalized native block means, rho, rho*v_xyz, rho*(v_xyz^2+variance_xyz).",
        models={},
    )
    identities = set()
    for model in MODELS:
        fields = scene_fields(4, model=model)
        arrays, diagnostics, gas, cases = {}, {}, {}, {}
        for method in CASES:
            kwargs = options(method)
            data, info = load(directory, model, method, rule=kwargs["rule"])
            identities.add((info["jax"], info["backend"], info["device"]))
            arrays[method], cases[method] = data, info
            path = directory / f"{model}-{method}.npz"
            if method == "central":
                published = archive["cases"][f"{model}_n4_l6_p4a4f65_c129"]
                for key, saved in (("w", "mean_w"), ("dw", "mean_dw_ds")):
                    np.testing.assert_allclose(data[key].mean(axis=(-2, -1)), published[saved], rtol=1e-9)
                continue
            if "full_grid_bytes" not in info:
                raise ValueError(f"Expected translated rays for {method}")
            if method in GAS:
                size = GAS[method]
                if info["uniform_material"] != size or info["face_tau"] is not None:
                    raise ValueError(f"Unexpected gas for {method}")
                np.testing.assert_array_equal(info["edges"], np.tile(np.linspace(0, 4, 17), (3, 1)))
                info["moment_errors"] = check_moments(model, size)
                field = material(model, size)
                pop = populations(path, data)
                result = unpack(replay(catalog, field, *pop))
                error = peak_error(np.stack([data["w"], data["dw"]]), result)
                np.testing.assert_array_less(error, 1e-9)
                info["replay_w_dw"] = error.max(axis=(1, 2)).tolist()
                gas[method] = field, pop, result
            else:
                knots = kwargs["optical_depths"]
                edges, tau = mesh(catalog, fields, None, optical_depths=knots)
                np.testing.assert_array_equal(info["optical_depths"], knots)
                np.testing.assert_allclose(info["edges"], edges, atol=0, rtol=1e-13)
                np.testing.assert_allclose(info["face_tau"], tau, atol=0, rtol=1e-13)
                direct, bands, error = replay_layers(catalog, fields, edges, tau, path, data)
                info["replay_w_dw"] = error
                diagnostics[method] = direct, bands

        def pair(a, b):
            return step(a, b, arrays, arrays["central"]["w"], limits, diagnostics)

        def sequence(names):
            rows = [pair(a, b) for a, b in zip(names, names[1:])]
            return dict(steps=rows, passed=len(rows) >= limits["successive_refinements"]
                        and all(row["within_targets"] for row in rows[-limits["successive_refinements"]:]))

        refinement = sequence(tuple(GAS))
        for row in refinement["steps"]:
            a, b = row["steps"]
            row["gas_budget"] = gas_budget(catalog, gas[a], gas[b])
        report["models"][model] = dict(
            cases=cases, surface=sequence(("tau4", "tau5", "tau6")),
            interior=sequence(("tau4", "deep14", "deep16")),
            equal_cells=[pair("tau5", "deep14"), pair("tau6", "deep16")],
            uniform_vs_graded=pair("deep16", "gas4"), material=refinement,
        )
    if len(identities) != 1:
        raise ValueError(f"Mixed JAX versions or devices {identities}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    report = summarize(args.output_dir, args.co_catalog)
    target = args.output_dir / "cats_co_depth.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for model, rows in report["models"].items():
        for label in ("surface", "interior", "material"):
            print(model, label, "PASS" if rows[label]["passed"] else "FAIL")
    print("Wrote", target)


if __name__ == "__main__":
    main()
