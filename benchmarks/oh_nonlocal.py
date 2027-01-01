"""M22 forward audit from non-local rate balance to the emergent Zeeman spectrum.

Run from a checkout with python -m benchmarks.oh_nonlocal. The reference
re-solves the entire cloud for each finite difference. No fitted parameters.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from examples.oh_nonlocal_scene import make_scene
from jaxpolrt import (
    config_from_mapping, config_to_mapping, load_config, load_forward_fields,
    prepare_line_catalogs, prepare_nonlocal_geometry, render_forward,
)

from .oh_nonlocal_reference import solve as reference


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "oh_nonlocal.toml"
# At +z, pixel (0,0) crosses world column (1,0,:). Keep the perturbed cell
# in the adjacent column. Local escape probability must give zero response.
SITE = (0, 0, 1)


def scene_overrides(directory):
    """Generate all inputs in a private directory without changing the example."""
    make_scene(directory)
    return [
        f"{key}={json.dumps(str(directory / name))}"
        for key, name in (
            ("input.path", "cloud.npz"), ("lines.oh.catalog", "gas.dat"),
            ("lines.oh.zeeman_catalog", "splitting.dat"),
        )
    ]


def _camera(config, fields):
    catalogs = prepare_line_catalogs(config)
    geometry = prepare_nonlocal_geometry(config, fields)

    def render(scale, magnetic):
        density = jnp.asarray(fields["density"]).at[SITE].multiply(scale)
        result = render_forward(
            config, dict(fields, density=density, magnetic_field=magnetic),
            line_catalogs=catalogs, nonlocal_geometry=geometry,
        )
        auxiliary = {key: value for key, value in result.items()
                     if key.startswith("line_oh_excitation_") or key in (
                         "line_oh_population_fraction", "line_oh_velocity_receding_m_s",
                     )}
        return result["line_oh_contrast_iquv"], auxiliary

    @jax.jit
    def response(magnetic, scale):
        # Differentiate only the spectrum. Keep the physical diagnostics as
        # auxiliary outputs so the same solve supplies the nominal state.
        return jax.jvp(lambda s: render(s, magnetic), (scale,), (1.,), has_aux=True)

    def evaluate(magnetic, scale=1.):
        cube, tangent, diagnostics = jax.device_get(response(magnetic, scale))
        if not np.all(diagnostics["line_oh_excitation_converged"]):
            raise RuntimeError("OH populations failed to converge")
        if not (np.isfinite(cube).all() and np.isfinite(tangent).all()):
            raise RuntimeError("nonfinite OH contrast or tangent")
        return cube, tangent[:, 0, 0, 3], diagnostics

    return evaluate


def _reference_v(fields, delta):
    density = fields["density"].copy()
    density[SITE] *= 1 + delta
    return reference(dict(fields, density=density))[2][:, 0, 0, 3]


def _reference_response(fields, step):
    return (_reference_v(fields, step) - _reference_v(fields, -step)) / (2 * step)


def _peak(values):
    return float(np.max(np.abs(values)))


def benchmark(config):
    """Return JSON-ready metrics and the spectra needed for the diagnostic plot."""
    fields = load_forward_fields(config)
    fractions, photons, expected, tau, reference_residual = reference(fields)
    camera = _camera(config, fields)
    field = fields["magnetic_field"]
    cube, tangent, result = camera(field)
    fraction_error = _peak(result["line_oh_population_fraction"] - fractions)
    photon_error = _peak(result["line_oh_excitation_mean_photon_occupation"] - photons) / _peak(photons)
    peaks = np.max(np.abs(expected), axis=(0, 1, 2))
    if not np.all(peaks > 0):
        raise RuntimeError("the tilted-field reference must excite every Stokes component")
    errors = np.max(np.abs(cube - expected), axis=(0, 1, 2)) / peaks

    # The symmetry test uses a purely longitudinal field. Flipping an
    # arbitrary field need not preserve U in dispersive polarized transfer.
    longitudinal = np.zeros_like(field)
    longitudinal[..., 2] = 1.44e-9
    positive, _, _ = camera(longitudinal)
    negative, _, _ = camera(-longitudinal)
    zero, _, _ = camera(np.zeros_like(field))
    longitudinal_ref = reference(dict(fields, magnetic_field=longitudinal))[2]
    sign_error = _peak(positive[..., 3] - longitudinal_ref[..., 3]) / _peak(longitudinal_ref[..., 3])
    reversal_i = _peak(positive[..., 0] - negative[..., 0]) / _peak(positive[..., 0])
    reversal_v = _peak(positive[..., 3] + negative[..., 3]) / _peak(positive[..., 3])
    zero_polarization = _peak(zero[..., 1:]) / _peak(zero[..., 0])

    # A fixed escape length makes this a geometrical control, not a fit.
    mapping = config_to_mapping(config)
    line = mapping["lines"]["oh"]
    line.pop("nonlocal_excitation")
    line.update(mode="zeeman_escape_probability", escape_length_m=2e14)
    local_camera = _camera(config_from_mapping(mapping), fields)
    local, local_tangent, _ = local_camera(field)

    # Measure a finite change in actual forward spectra as well as the
    # infinitesimal response. Each run recomputes the non-LTE populations.
    v = cube[:, 0, 0, 3]
    change = camera(field, 1.01)[0][:, 0, 0, 3] - v
    local_change = local_camera(field, 1.01)[0][:, 0, 0, 3] - local[:, 0, 0, 3]
    reference_change = _reference_v(fields, 0.01) - expected[:, 0, 0, 3]
    if not _peak(reference_change) > 0 or not _peak(v) > 0:
        raise RuntimeError("the reference response or the target V spectrum vanished")
    change_error = _peak(change - reference_change) / _peak(reference_change)

    coarse = _reference_response(fields, 2e-3)
    fine = _reference_response(fields, 1e-3)
    if not _peak(fine) > 0:
        raise RuntimeError("the independent cross-ray V response vanished")
    refinement = _peak(coarse - fine) / _peak(fine)
    derivative_error = _peak(tangent - fine) / _peak(fine)
    max_balance = _peak(result["line_oh_excitation_relative_balance_error"])
    excitation = config.lines[0].nonlocal_excitation
    report = {
        "jax": jax.__version__, "scipy": scipy.__version__, "backend": jax.default_backend(),
        "precision": str(cube.dtype), "fixture": "examples/oh_nonlocal.toml",
        "scope": "synthetic two-level OH, scalar excitation, polarized camera, fixed discretization",
        "grid_xyz": list(fields["density"].shape), "los_axis": config.observation.los_axis,
        "transition_ids": result["line_oh_excitation_transition_ids"].tolist(),
        "rest_frequency_hz": result["line_oh_excitation_rest_frequency_hz"].tolist(),
        "excitation_directions": excitation.polar_order * excitation.azimuth_count,
        "excitation_channels": excitation.channels, "camera_channels": cube.shape[0],
        "profile_area_range": [float(result["line_oh_excitation_" + key + "_profile_coverage"])
                               for key in ("minimum", "maximum")],
        "iterations": int(result["line_oh_excitation_iterations"]),
        "max_relative_balance_error": max_balance,
        "independent_max_rate_residual_over_a": reference_residual,
        "reference_peak_tau_i": tau, "max_absolute_population_error": fraction_error,
        "peak_relative_photon_error": photon_error,
        "reference_peak_contrast_iquv_si": peaks.tolist(),
        "peak_relative_error_per_stokes": errors.tolist(),
        "longitudinal_v_reference_error": sign_error,
        "reversal_i_error": reversal_i, "reversal_v_error": reversal_v,
        "zero_field_polarization_over_i": zero_polarization,
        "cross_ray": {
            "perturbed_world_cell": list(SITE), "camera_pixel": [0, 0],
            "target_peak_v_si": _peak(v), "peak_delta_v_at_1pct_si": _peak(change),
            "delta_v_over_peak_v_at_1pct": _peak(change) / _peak(v),
            "relative_delta_v_error_at_1pct": change_error,
            "local_peak_delta_v_at_1pct_si": _peak(local_change),
            "scale_steps": [2e-3, 1e-3], "relative_step_change": refinement,
            "reference_peak_dv_ds_si": _peak(fine), "jax_peak_dv_ds_si": _peak(tangent),
            "relative_jvp_error": derivative_error, "local_peak_dv_ds_si": _peak(local_tangent),
            "local_peak_v_si": _peak(local[:, 0, 0, 3]),
        },
        "checks": {
            "finite_depth": tau > 1,
            "populations_and_radiation": max_balance <= 5e-12 and fraction_error <= 1e-8 and photon_error <= 1e-7,
            "ordered_iquv": bool(np.all(errors <= 1e-7)),
            "polarity_and_zero_field": sign_error <= 1e-7 and max(reversal_i, reversal_v, zero_polarization) <= 1e-12,
            "cross_ray_forward": change_error <= 1e-5 and _peak(local_change) == 0,
            "cross_ray_response": refinement <= 1e-5 and derivative_error <= 1e-5,
            "local_control": _peak(local[:, 0, 0, 3]) > 0 and _peak(local_tangent) == 0,
        },
    }
    arrays = dict(
        velocity_m_s=result["line_oh_velocity_receding_m_s"], contrast=cube, reference=expected,
        delta_v_at_1pct=change, reference_delta_v_at_1pct=reference_change, local_delta_v_at_1pct=local_change,
        cross_ray_v=tangent, reference_cross_ray_v=fine, local_cross_ray_v=local_tangent,
        longitudinal_v=positive[:, 0, 0, 3], reversed_v=negative[:, 0, 0, 3], zero_field_v=zero[:, 0, 0, 3],
    )
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--arrays", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with TemporaryDirectory() as directory:
        config = load_config(EXAMPLE, scene_overrides(Path(directory)))
        report, arrays = benchmark(config)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    if args.arrays:
        args.arrays.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.arrays, **arrays)
    if not all(report["checks"].values()):
        raise SystemExit("OH non-local benchmark failed")


if __name__ == "__main__":
    main()
