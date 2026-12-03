"""Make polarized dust and OH Zeeman diagnostics from a CoreFinder forward archive."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from jaxpolrt import (
    config_from_mapping, linear_polarization, load_forward_fields,
    observer_axes, observer_projection, weak_zeeman_fit,
)

from plot_corefinder_maps import plot_dust_maps, plot_zeeman_maps


_T_PER_MICROGAUSS = 1e-10


def _finite_median(array):
    finite = array[np.isfinite(array)]
    return float(np.median(finite)) if finite.size else None


def _sky_columns(fields, los_axis, camera_axes):
    axes = tuple("xyz".index(axis[1]) for axis in camera_axes)
    reverse = tuple(slice(None, None, -1 if axis[0] == "-" else 1) for axis in camera_axes)
    density = np.asarray(fields["density"]).transpose(axes)[reverse]
    b_los = np.asarray(observer_projection(fields["magnetic_field"], los_axis=los_axis))
    b_los = b_los.transpose(axes)[reverse]
    sum_density = density.sum(axis=-1)
    return np.divide(
        (density * b_los).sum(axis=-1),
        sum_density,
        out=np.full(sum_density.shape, np.nan),
        where=sum_density > 0,
    )


def _load_products(path, core):
    with np.load(path, allow_pickle=False) as products:
        metadata = json.loads(products["metadata_json"].item())
        if metadata["positive_los"] != "away_from_observer":
            raise ValueError("expected receding-positive velocity and magnetic field")
        config = config_from_mapping(metadata["config"])
        los_axis = config.observation.los_axis
        camera_axes = observer_axes(los_axis=los_axis)
        if tuple(metadata["camera_axes_in_world"]) != camera_axes:
            raise ValueError("archive camera basis disagrees with its configuration")
        if config.dust is None or config.zeeman is None or config.input.format != "corefinder":
            raise ValueError("the archive must contain both dust and Zeeman for CoreFinder data")
        dust = products["dust_iquv"] - products["dust_boundary_iquv"][:, None, None, :]
        line = products["zeeman_iquv"] - products["zeeman_boundary_iquv"][:, None, None, :]
        if "line_frequency_offset_hz" in products:
            frequency = products["line_frequency_offset_hz"]
        else:
            frequency = products["line_frequency_hz"]
        dust_frequency = products["dust_frequency_hz"]
        spacing = products["pixel_size_m"]

    if core is not None:
        config = replace(config, input=replace(config.input, path=core.resolve()))
    with config.input.path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["input_sha256"]:
            raise ValueError("CoreFinder input differs from the one used to render the archive")
    fields = load_forward_fields(config)
    reference = _sky_columns(fields, los_axis, camera_axes)
    if dust.shape[1:3] != reference.shape or line.shape[1:3] != reference.shape:
        raise ValueError("projected CoreFinder fields and Stokes cubes do not share an image grid")
    return config, (dust, line, frequency, dust_frequency, spacing, camera_axes), reference


def _sampling_check(fit_function, frequency, line, coefficient, finest, valid):
    convergence = {}
    for stride in (2, 4, 8):
        if (frequency.size - 1) % stride != 0 or (frequency.size - 1) // stride + 1 < 3:
            continue
        reduced = fit_function(frequency[::stride], line[::stride], coefficient)
        common = valid & np.asarray(reduced.valid)
        if np.any(common):
            error = np.abs(np.asarray(reduced.b_los_t)[common] - finest[common]) / _T_PER_MICROGAUSS
            convergence[str(frequency[::stride].size)] = {
                "median_absolute_difference_microgauss": float(np.median(error)),
                "p95_absolute_difference_microgauss": float(np.percentile(error, 95)),
            }
    return convergence


def make_maps(forward_product, output_dir, *, core=None):
    """Return summary statistics after writing the images and the underlying maps."""
    config, arrays, b_mass = _load_products(forward_product, core)
    dust, line, frequency, dust_frequency, spacing, camera_axes = arrays
    p, angle = (np.asarray(value) for value in linear_polarization(dust))
    fit_function = jax.jit(weak_zeeman_fit)
    fit = fit_function(frequency, line, config.zeeman.coefficient_hz_per_t)
    b_fit, leakage, residual, valid = (np.asarray(value) for value in fit)
    circular = line[..., 3].astype(np.float64)
    circular_rms = np.sqrt(np.mean(circular**2, axis=0))
    relative_residual = np.divide(
        residual, circular_rms, out=np.full_like(residual, np.nan),
        where=valid & (circular_rms > 0),
    )
    common = valid & np.isfinite(b_mass)
    if not np.any(common):
        raise ValueError("none of the rays has both a finite Zeeman fit and a simulated column field")
    b_fit_microgauss = b_fit[common] / _T_PER_MICROGAUSS
    b_mass_microgauss = b_mass[common] / _T_PER_MICROGAUSS
    delta = b_fit_microgauss - b_mass_microgauss
    report = {
        "los_axis": config.observation.los_axis,
        "camera_axes_in_world": list(camera_axes),
        "positive_los": "away_from_observer",
        "dust_frequency_hz": dust_frequency.tolist(),
        "dust_p_median_percent": [_finite_median(band * 100) for band in p],
        "line_channels": int(frequency.size),
        "valid_zeeman_rays": int(common.sum()),
        "median_b_fit_microgauss": float(np.median(b_fit_microgauss)),
        "median_b_mass_microgauss": float(np.median(b_mass_microgauss)),
        "median_absolute_fit_minus_mass_microgauss": float(np.median(np.abs(delta))),
        "p95_absolute_fit_minus_mass_microgauss": float(np.percentile(np.abs(delta), 95)),
        "median_relative_v_residual": _finite_median(relative_residual),
        "sampling_against_full_spectrum": _sampling_check(
            fit_function, frequency, line, config.zeeman.coefficient_hz_per_t, b_fit, valid,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dust_maps(
        output_dir / "corefinder_dust_polarization.png",
        dust, p, angle, dust_frequency, spacing, camera_axes, valid=np.isfinite(p),
    )
    plot_zeeman_maps(
        output_dir / "corefinder_zeeman.png", b_fit, b_mass, valid, relative_residual, spacing, camera_axes,
        velocity_label=f"{frequency.size} channels",
    )
    np.savez_compressed(
        output_dir / "corefinder_maps.npz", dust_stokes_contrast_si=dust, dust_p_fraction=p,
        dust_angle_rad=angle, dust_frequency_hz=dust_frequency, b_fit_los_t=b_fit, b_mass_los_t=b_mass,
        zeeman_valid=valid, zeeman_leakage=leakage, zeeman_v_residual_rms_si=residual,
        zeeman_v_relative_residual=relative_residual, pixel_size_m=spacing,
        metadata_json=np.asarray(json.dumps(report, allow_nan=False)),
    )
    (output_dir / "corefinder_maps_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward_product", type=Path)
    parser.add_argument("--core", type=Path, help="path to the same CoreFinder input if the archive was moved")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    report = make_maps(args.forward_product, args.output_dir, core=args.core)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
