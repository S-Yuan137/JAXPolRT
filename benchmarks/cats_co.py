"""M23 fixed-aperture CO resolution experiments. Run with python -m benchmarks.cats_co."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP, CELL_LENGTH
from jaxpolrt import load_config, prepare_line_catalogs, prepare_nonlocal_geometry, render_forward

from .cats_co_metrics import compare
from .nonlocal_cartesian import CO_CATALOG_SHA256, CO_CATALOG_SOURCE


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cats_co.toml"


def configuration(catalog, levels=6, polar=8, azimuth=12, channels=97, camera=129, local=False, abundance=1e-4):
    options = [
        f"lines.co.catalog={json.dumps(str(catalog.resolve()))}",
        f"lines.co.abundance_per_h2={abundance}", f"lines.co.levels={levels}", f"observation.line_channels={camera}",
    ]
    if local:
        length = 16 * CELL_LENGTH
        options.extend(['lines.co.mode="escape_probability"', 'lines.co.nonlocal_excitation=false',
                        f'lines.co.escape_length_m={length}'])
    else:
        options.extend(f"lines.co.nonlocal_excitation.{key}={value}" for key, value in (
            ("polar_order", polar), ("azimuth_count", azimuth), ("channels", channels),
        ))
    return load_config(EXAMPLE, options)


def prepare(config, size, *, populations=False):
    """Build one JIT for W and its abundance tangent on a fixed spatial and angular grid."""
    catalogs = prepare_line_catalogs(config)
    geometry = prepare_nonlocal_geometry(config, scene_fields(size))
    line = config.lines[0]

    def integrated(scale, fields):
        products = render_forward(
            config, dict(fields, co_abundance_per_h2=scale * line.abundance_per_h2),
            line_catalogs=catalogs, nonlocal_geometry=geometry,
        )
        maps = []
        for axis in "xyz":
            prefix = f"view_m{axis}__line_co_"
            velocity = products[prefix + "velocity_receding_m_s"]
            maps.append(jnp.trapezoid(products[prefix + "contrast_iquv"][..., 0], velocity, axis=1))
        info = {key.removeprefix("line_co_excitation_"): value for key, value in products.items()
                if key.startswith("line_co_excitation_") and key != "line_co_excitation_mean_photon_occupation"}
        w = jnp.stack(maps)
        if populations:
            return (w, products["line_co_population_fraction"]), info
        return w, info

    @jax.jit
    def solve(fields):
        return jax.jvp(lambda scale: integrated(scale, fields), (1.,), (1.,), has_aux=True)

    def evaluate(fields):
        primal, tangent, diag = jax.device_get(solve(fields))
        if populations:
            (w, fractions), (dw, df) = primal, tangent
            if not (np.isfinite(fractions).all() and np.isfinite(df).all()):
                raise RuntimeError("invalid CO fractions or population response")
        else:
            w, dw = primal, tangent
        if not (np.all(diag["converged"]) and np.isfinite(diag["relative_balance_error"]).all()
                and np.isfinite(w).all() and np.isfinite(dw).all()):
            raise RuntimeError(f"invalid CO solve or tangent: {np.max(diag['relative_balance_error'])}")
        metrics = {
            "max_iterations": int(np.max(diag["iterations"])),
            "max_relative_balance_error": float(np.max(diag["relative_balance_error"])),
            "mean_w": w.mean(axis=(-2, -1)).tolist(),
            "mean_dw_ds": dw.mean(axis=(-2, -1)).tolist(),
        }
        if line.nonlocal_excitation:
            metrics["profile_area_range"] = [float(diag[key + "_profile_coverage"]) for key in ("minimum", "maximum")]
        return primal, tangent, metrics

    return evaluate


class Case(NamedTuple):
    size: int = 4
    levels: int = 6
    polar: int = 8
    azimuth: int = 12
    channels: int = 97
    camera: int = 129
    model: str = "cats"
    local: bool = False

    @property
    def name(self):
        rule = "local" if self.local else f"p{self.polar}a{self.azimuth}f{self.channels}"
        return f"{self.model}_n{self.size}_l{self.levels}_{rule}_c{self.camera}"

    def fields(self):
        fields = scene_fields(self.size, model="smooth" if self.model == "smooth" else "cats")
        if self.model == "warm":
            fields["gas_temperature_k"] *= 2
            fields["density"] *= 0.5
            fields["velocity"] *= 0.75
            fields["velocity_variance_m2_s2"] *= 0.75**2
        return fields


# Each series changes one numerical control. The inexpensive 16-direction
# spatial sequence measures the grid sensitivity at that same angular rule.
SERIES = {
    "levels": [Case(levels=lvl) for lvl in (3, 6, 9, 12)],
    "angles": [Case(polar=p, azimuth=a) for p, a in ((4, 4), (6, 8), (8, 12), (12, 16), (16, 24), (24, 32))],
    "excitation": [Case(channels=f) for f in (49, 97, 193)],
    "camera": [Case(camera=c) for c in (65, 129, 257)],
    "closure_refined": [Case(polar=24, azimuth=32), Case(local=True)],
    **{f"closure_{model}": [Case(model=model), Case(model=model, local=True)]
       for model in ("cats", "warm", "low")},
    **{f"spatial_{model}": [Case(n, polar=4, azimuth=4, channels=65, model=model) for n in (4, 8, 16)]
       for model in ("cats", "smooth")},
}


def run(catalog, series):
    # Reuse the same compiled solve for clouds sharing grids and controls.
    cases = dict.fromkeys(case for group in series.values() for case in group)
    groups = {}
    for case in cases:
        key = case._replace(model="cats") if case.model in ("warm", "smooth") else case
        groups.setdefault(key, []).append(case)
    results = {}
    for key, group in groups.items():
        config = configuration(
            catalog, key.levels, key.polar, key.azimuth, key.channels, key.camera,
            local=key.local, abundance=1e-5 if key.model == "low" else 1e-4,
        )
        solve = prepare(config, key.size)
        for case in group:
            print(f"Solving {case.name}", flush=True)
            results[case] = solve(case.fields())
    return results


def summarize(results, series):
    """Keep failed refinement criteria visible even when every discrete solve converged."""
    report = {
        "jax": jax.__version__, "backend": jax.default_backend(), "precision": str(next(iter(results.values()))[0].dtype),
        "fixture": "examples/cats_co.toml", "catalog_source": CO_CATALOG_SOURCE,
        "catalog_sha256": CO_CATALOG_SHA256, "cats_sha256": hashlib.sha256(CATS_CROP.read_bytes()).hexdigest(),
        "box_side_m": 16 * CELL_LENGTH, "views": ["-x", "-y", "-z"], "transitions": ["CO(1-0)", "CO(2-1)"],
        "w_units": "W m^-2 Hz^-1 sr^-1 m s^-1", "s": "multiplier of prescribed CO/H2, evaluated at s=1",
        "models": {
            "cats": "10 K, CO/H2 1e-4, bundled 16^3 CATS crop",
            "warm": "CATS at 20 K, half density, resolved velocities and subcell dispersions scaled by 0.75, micro sigma 85 m/s",
            "low": "CATS at 10 K, CO/H2 1e-5",
            "smooth": "10 K, CO/H2 1e-4, analytic cell moments over the same box",
        },
        "case_keys": "model_n(size)_l(levels)_p(polar)a(azimuth)f(excitation samples)_c(camera samples)",
        "excitation_velocity_range_m_s": [-2100., 2100.], "camera_velocity_range_m_s": [-2000., 2000.],
        "comparison": "after minus before, relative to before. Response uses each earlier map's absolute peak.",
        "bright_mask": "absolute W at or above 1% of each first map's peak on the common grid",
        "local_escape_length_m": 16 * CELL_LENGTH,
        "targets": {"mean": 0.01, "bright_p95": 0.03, "response": 0.03, "successive_refinements": 2},
        "cases": {case.name: diag for case, (_, _, diag) in results.items()},
        "series": {},
    }
    for name, group in series.items():
        # Use one fixed brightness mask and native coarsest pixels throughout.
        anchor = results[group[0]][0]
        steps = []
        for before, after in zip(group, group[1:]):
            w, dw, _ = results[before]
            w2, dw2, _ = results[after]
            metrics = compare(w, w2, dw, dw2, anchor=anchor)
            steps.append({"from": before.name, "to": after.name, **metrics})
        item = {"steps": steps}
        if not name.startswith("closure_"):
            limits = report["targets"]
            count = limits["successive_refinements"]
            item["last_two_steps_within_targets"] = len(steps) >= count and all(
                step["max_mean_relative"] < limits["mean"]
                and step["max_bright_p95_relative"] < limits["bright_p95"]
                and step["max_response_relative"] < limits["response"] for step in steps[-count:]
            )
        report["series"][name] = item
    return report


def save(results, series, output):
    from .plot_cats_co import save_figure

    report = summarize(results, series)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cats_co_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    arrays = {}
    for case, (w, dw, _) in results.items():
        arrays[case.name + "_w"] = w
        arrays[case.name + "_dw"] = dw
    np.savez_compressed(output / "cats_co_maps.npz", **arrays)
    for name, first, last, label, refined in (
        ("levels", 0, 1, "3 levels", "6 levels"),
        ("spatial_cats", 0, -1, "4³ cells", "16³ cells, averaged to 4 × 4"),
        ("closure_cats", 0, 1, "non-local", "local escape"),
    ):
        if name in series:
            group = series[name]
            save_figure(results[group[first]][0], results[group[last]][0], output / f"cats_co_{name}.png",
                        before_label=label, after_label=refined)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co"))
    parser.add_argument("--series", nargs="+", choices=SERIES, default=list(SERIES))
    args = parser.parse_args()
    if hashlib.sha256(args.co_catalog.read_bytes()).hexdigest() != CO_CATALOG_SHA256:
        parser.error("use the pinned CO catalog in docs/tutorials/cats-co.md")
    jax.config.update("jax_enable_x64", True)
    series = {name: SERIES[name] for name in args.series}
    report = save(run(args.co_catalog, series), series, args.output_dir)
    for name, item in report["series"].items():
        if "last_two_steps_within_targets" in item:
            print(name, "last two refinements within targets", item["last_two_steps_within_targets"])
    print("Wrote", args.output_dir)


if __name__ == "__main__":
    main()
