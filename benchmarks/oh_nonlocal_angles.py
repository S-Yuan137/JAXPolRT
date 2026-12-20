"""Refine only the angular quadrature in the M22 OH cloud.

The differences are between numerical solutions on the same spatial and
spectral grids. The finest rule is a comparison point, not an exact solution.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax

from jaxpolrt import load_config, load_forward_fields

from .oh_nonlocal import EXAMPLE, SITE, _camera, _peak, scene_overrides


_RULES = ((2, 6), (4, 12), (8, 12), (8, 24), (12, 32), (16, 48), (24, 64), (32, 96), (48, 128))


def study(overrides):
    fields = load_forward_fields(load_config(EXAMPLE, overrides))
    rows, spectra = [], []
    for polar, azimuth in _RULES:
        config = load_config(EXAMPLE, [
            *overrides,
            f"lines.oh.nonlocal_excitation.polar_order={polar}",
            f"lines.oh.nonlocal_excitation.azimuth_count={azimuth}",
        ])
        camera = _camera(config, fields)
        base, tangent, nominal = camera(fields["magnetic_field"])
        raised, _, perturbed = camera(fields["magnetic_field"], 1.01)
        v = base[:, 0, 0, 3]
        delta = raised[:, 0, 0, 3] - v
        values = {"v": v, "delta_v": delta, "dv_ds": tangent}
        if any(_peak(spectrum) == 0 for spectrum in values.values()):
            raise RuntimeError(f"missing signal at {polar} x {azimuth} directions")
        residual = max(_peak(x["line_oh_excitation_relative_balance_error"]) for x in (nominal, perturbed))
        rows.append({
            "polar_order": polar, "azimuth_count": azimuth, "directions": polar * azimuth,
            "max_relative_balance_error": residual, "delta_v_over_peak_v_at_1pct": _peak(delta) / _peak(v),
            "peaks_si": {name: _peak(y) for name, y in values.items()},
        })
        spectra.append(values)

    def difference(coarse, fine):
        return {name: _peak(coarse[name] - y) / _peak(y) for name, y in fine.items()}

    for i, row in enumerate(rows):
        row["relative_to_finest"] = difference(spectra[i], spectra[-1])
        if i:
            row["change_from_previous"] = difference(spectra[i - 1], spectra[i])
    return {
        "jax": jax.__version__, "backend": jax.default_backend(), "precision": str(v.dtype),
        "fixture": "examples/oh_nonlocal.toml", "camera_pixel": [0, 0], "perturbed_world_cell": list(SITE),
        "normalization": "max absolute spectral difference divided by peak magnitude of finer spectrum",
        "scope": "angular sensitivity only, fixed cells and frequency grids",
        "rules": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with TemporaryDirectory() as directory:
        report = study(scene_overrides(Path(directory)))
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
