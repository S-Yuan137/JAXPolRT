"""M23 three-level CATS control using the independent M20 SciPy rate equations.

Only the input fields and catalog reader are shared with the tested workflow.
The camera uses no CLI populations, transport coefficients, rays or boundaries.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.constants import c, h, k
from scipy.special import exprel

from examples.cats_co_scene import scene_fields
from . import nonlocal_cartesian as m20


_EXCITATION = np.linspace(-2100., 2100., 65)
_VELOCITY = np.linspace(-2000., 2000., 129)


def _solve(catalog, scale=1.):
    fields = scene_fields(4)
    shape = fields["density"].shape
    scene = m20.Cloud(
        np.full(3, fields["cell_size_m"]), fields["density"] / (2.8 * 1.6735575e-27),
        np.full(shape, 1e-4 * scale), fields["gas_temperature_k"], fields["velocity"],
        np.full(shape, 85.), fields["velocity_variance_m2_s2"],
    )
    # The public TOML rule starts at azimuth zero. Use exact axial projections
    # of the transverse component, unlike the rotated rule in the M20 case.
    mu, weights = np.polynomial.legendre.leggauss(4)
    xy = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    directions = np.empty((4, 4, 3))
    directions[:, :, :2] = np.sqrt(1 - mu[:, None, None]**2) * xy
    directions[:, :, 2] = mu[:, None]
    directions = directions.reshape(-1, 3)
    paths = m20.intersect_voxels(shape, scene.spacing_m, directions)
    return scene, m20.reference(
        catalog, scene, directions, weights.repeat(4), paths, channels=_EXCITATION,
    )


def _camera(catalog, scene, fractions, axis):
    # LOS -x, -y, -z: photons travel toward increasing coordinates. A
    # positive gas velocity toward the observer peaks at negative radio v.
    rest = catalog.frequency_hz[:, None]
    nu = rest * (1 - _VELOCITY / c)
    bath = 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * 2.725))
    profile = m20.profiles(catalog, scene, -_VELOCITY, np.eye(3)[axis:axis + 1])[0]
    coeff = scene.spacing_m[axis] * m20.line_strength(catalog, scene)[..., None] * profile[:, None, :]
    upper, lower = catalog.upper, catalog.lower
    difference = fractions[..., lower] * catalog.weights[upper] / catalog.weights[lower] - fractions[..., upper]

    def layers(pop):
        values = coeff.reshape(*pop.shape, -1) * pop[..., None]
        # Depth first, then both transverse coordinates in right-handed order.
        return values.transpose(axis, (axis + 1) % 3, (axis + 2) % 3, 3, 4)

    tau = layers(difference)
    if not np.all(tau >= 0):
        raise RuntimeError("unexpected inversion in the CATS control")
    emitted = layers(fractions[..., upper]) * (2 * h * rest**3 / c**2)
    outgoing = bath
    for depth, source in zip(tau, emitted, strict=True):
        outgoing = outgoing * np.exp(-depth) + source * exprel(-depth)
    return bath, outgoing.transpose(2, 3, 0, 1), tau.sum(axis=0).max(axis=(0, 1, 3))


def _intensity(array, shape):
    if array.shape != (*shape, 4) or not np.all(np.isfinite(array)) or np.any(array[..., 1:] != 0):
        raise ValueError("expected finite scalar Stokes I and zero QUV on the reference grid")
    return array[..., 0]


def _errors(got, expected):
    axes = tuple(range(1, expected.ndim))
    peaks = np.max(np.abs(expected), axis=axes)
    if not (np.isfinite(got).all() and np.isfinite(peaks).all() and np.all(peaks > 0)):
        raise ValueError("nonfinite product or missing reference signal")
    return (np.max(np.abs(got - expected), axis=axes) / peaks).tolist()


def compare(catalog_path, products):
    catalog, provenance = m20.co_catalog(catalog_path, levels=3)
    metadata = json.loads(products["metadata_json"].item())
    if (provenance["catalog_sha256"] != m20.CO_CATALOG_SHA256
            or metadata["catalogs"]["co"]["catalog"]["sha256"] != m20.CO_CATALOG_SHA256):
        raise ValueError("the reference and CLI require the pinned RADMC-3D CO catalog")
    line = metadata["config"]["lines"]["co"]
    rule = line.get("nonlocal_excitation")
    if (not rule or line["mode"] != "nonlocal" or line["levels"] != 3 or line["transitions"] != [1, 2]
            or (rule["polar_order"], rule["azimuth_count"], rule["channels"]) != (4, 4, 65)
            or (rule["velocity_min_m_s"], rule["velocity_max_m_s"]) != (-2100., 2100.)
            or rule["directions"] is not None or metadata["positive_los"] != "away_from_observer"
            or not np.array_equal(products["line_co_excitation_converged"], True)
            or not np.array_equal(products["line_co_excitation_transition_ids"], [1, 2])):
        raise ValueError("expected the converged three-level 4×4-direction CATS control")
    scene, (fractions, photons, residual) = _solve(catalog)
    pop = products["line_co_population_fraction"]
    occupation = products["line_co_excitation_mean_photon_occupation"]
    if pop.shape != fractions.shape or occupation.shape != photons.shape or not np.isfinite(pop).all():
        raise ValueError("expected finite level fractions and occupations on the 4³ CATS grid")
    fraction_error = float(np.max(np.abs(pop - fractions)))
    photon_error = _errors(np.moveaxis(occupation, -1, 0), np.moveaxis(photons, -1, 0))
    errors = {}
    for axis, name in enumerate("xyz"):
        prefix = f"view_m{name}__line_co_"
        bath, absolute, peak_tau = _camera(catalog, scene, fractions, axis)
        velocity = products[prefix + "velocity_receding_m_s"]
        if velocity.shape != _VELOCITY.shape or not np.allclose(velocity, _VELOCITY, rtol=0, atol=1e-10):
            raise ValueError("expected 129 camera samples over ±2000 m/s")
        errors["-" + name] = {
            "peak_optical_depth": peak_tau.tolist(),
            "boundary": _errors(_intensity(products[prefix + "boundary_iquv"], bath.shape), bath),
            "absolute": _errors(_intensity(products[prefix + "iquv"], absolute.shape), absolute),
            "contrast": _errors(_intensity(products[prefix + "contrast_iquv"], absolute.shape),
                                absolute - bath[..., None, None]),
        }
    balance = float(np.max(np.abs(products["line_co_excitation_relative_balance_error"])))
    coverage = [float(products[f"line_co_excitation_{key}_profile_coverage"]) for key in ("minimum", "maximum")]
    return {
        **provenance, "input_sha256": metadata["input_sha256"], "scipy": scipy.__version__,
        "jax": metadata["jax_version"], "backend": metadata["jax_backend"],
        "grid": [4, 4, 4], "levels": 3, "directions": 16, "excitation_channels": 65, "camera_channels": 129,
        "transitions": ["CO(1-0)", "CO(2-1)"], "independent_rate_residual_over_max_A": residual,
        "max_relative_balance_error": balance, "profile_area_range": coverage,
        "max_absolute_fraction_error": fraction_error, "peak_relative_occupation_error": photon_error,
        "peak_relative_errors_and_depth_by_view": errors,
        "checks": {
            "balance_and_coverage": balance < 2e-9 and 0.99999 < coverage[0] <= coverage[1] < 1.00001,
            "populations_and_radiation": fraction_error < 2e-8 and max(photon_error) < 2e-7,
            "finite_depth_and_spectra": all(
                min(view["peak_optical_depth"]) > 1 and max(view["boundary"]) < 1e-12
                and max(*view["absolute"], *view["contrast"]) < 2e-7 for view in errors.values()
            ),
        },
    }


def check_response(catalog_path):
    """Compare the abundance JVP with independently re-equilibrated difference quotients."""
    import jax
    from .cats_co import configuration, prepare

    jax.config.update("jax_enable_x64", True)
    config = configuration(catalog_path, levels=3, polar=4, azimuth=4, channels=65)
    _, tangent, _ = prepare(config, 4)(scene_fields())
    catalog, _ = m20.co_catalog(catalog_path, levels=3)

    def maps(scale):
        scene, (fractions, _, _) = _solve(catalog, scale)
        result = []
        for axis in range(3):
            bath, absolute, _ = _camera(catalog, scene, fractions, axis)
            result.append(np.trapezoid(absolute - bath[..., None, None], _VELOCITY, axis=1))
        return np.stack(result)

    coarse, fine = [(maps(1 + step) - maps(1 - step)) / (2 * step) for step in (0.002, 0.001)]
    peak = np.max(np.abs(fine), axis=(-2, -1))
    if not np.all(np.isfinite(peak) & (peak > 0)):
        raise RuntimeError("invalid reference abundance response")
    return {
        "steps": [0.002, 0.001],
        "peak_relative_difference_between_steps": (np.max(np.abs(coarse - fine), axis=(-2, -1)) / peak).tolist(),
        "peak_relative_jvp_error": (np.max(np.abs(tangent - fine), axis=(-2, -1)) / peak).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", required=True, type=Path)
    parser.add_argument("--products", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--response", action="store_true", help="also re-solve the cloud at four perturbed abundances")
    args = parser.parse_args()
    with np.load(args.products, allow_pickle=False) as products:
        report = compare(args.co_catalog, products)
    if args.response:
        metrics = check_response(args.co_catalog)
        report["abundance_response"] = metrics
        report["checks"]["abundance_response"] = all(
            np.max(metrics[key]) <= 1e-5 for key in ("peak_relative_difference_between_steps", "peak_relative_jvp_error")
        )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    if not all(report["checks"].values()):
        raise SystemExit("CATS reference comparison failed")


if __name__ == "__main__":
    main()
