"""Compare dust and weak Zeeman emission on a small CATS Cartesian crop."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    integrate_optically_thin,
    planck_nu,
    render_thermal_dust,
    thermal_dust_emissivity,
    weak_zeeman_emissivity,
)
from radmc3d import run_radmc3d


LIGHT_SPEED = 299_792_458.0
PLANCK_CONSTANT = 6.62607015e-34
BOLTZMANN_CONSTANT = 1.380649e-23
HYDROGEN_MASS = 1.6735575e-27
PARSEC = 3.085677581491367e16
VACUUM_PERMEABILITY = 1.25663706127e-6

# Illustrative dimensional scales for the isothermal, scale-free Cho-ENO run.
DENSITY_UNIT = 1e9 * 2.8 * HYDROGEN_MASS
VELOCITY_UNIT = np.sqrt(BOLTZMANN_CONSTANT * 10.0 / (2.33 * HYDROGEN_MASS * 0.1))
MAGNETIC_FIELD_UNIT = VELOCITY_UNIT * np.sqrt(VACUUM_PERMEABILITY * DENSITY_UNIT)
CELL_LENGTH = 2.0 * PARSEC / 256

DUST_TEMPERATURE = 18.0
WAVELENGTH_UM = 850.0
DUST_FREQUENCY = LIGHT_SPEED / (WAVELENGTH_UM * 1e-6)
KAPPA_I = 0.01
KAPPA_P = 0.0015
ALIGNMENT = 0.8

LINE_REST_FREQUENCY = 1.665e9
LINE_WIDTH = 550.0
LINE_PER_MASS = 2e-14
ZEEMAN_COEFFICIENT = 2e10
CATS_CROP = Path(__file__).resolve().parent / "data" / "cats_cho_b1p.1_t900_16.npz"


def load_crop(path):
    """Read x,y,z arrays in CATS code units and apply the chosen SI scales."""
    with np.load(path, allow_pickle=False) as crop:
        density = np.asarray(crop["density"], dtype=np.float64)
        field = np.asarray(crop["magnetic_field"], dtype=np.float64)
        velocity = np.asarray(crop["velocity"], dtype=np.float64)
    if density.ndim != 3 or any(size == 0 or size > 256 for size in density.shape):
        raise ValueError("density must be a nonempty Cartesian crop of a 256³ grid")
    if field.shape != density.shape + (3,) or velocity.shape != field.shape:
        raise ValueError("magnetic_field and velocity must have a final XYZ component axis")
    if np.any(density <= 0) or not all(np.isfinite(a).all() for a in (density, field, velocity)):
        raise ValueError("the CATS crop must contain finite values and positive density")
    return density * DENSITY_UNIT, field * MAGNETIC_FIELD_UNIT, velocity * VELOCITY_UNIT


def relative_errors(candidate, reference, components):
    """Report per-Stokes maximum error normalized by peak reference magnitude."""
    return {
        name: float(np.max(np.abs(candidate[..., index] - reference[..., index])))
        / max(float(np.max(np.abs(reference[..., index]))), np.finfo(np.float64).tiny)
        for name, index in components
    }


def dust_benchmark(density, field, executable, workdir):
    emissivity = thermal_dust_emissivity(
        DUST_FREQUENCY, DUST_TEMPERATURE, density, KAPPA_I, KAPPA_P, field, ALIGNMENT
    )
    thin = np.asarray(integrate_optically_thin(emissivity, CELL_LENGTH))

    blackbody = planck_nu(DUST_FREQUENCY, DUST_TEMPERATURE)
    full = np.asarray(jax.jit(render_thermal_dust)(
        DUST_FREQUENCY, DUST_TEMPERATURE, density, KAPPA_I, KAPPA_P,
        field, CELL_LENGTH, ALIGNMENT,
    ))

    external = run_radmc3d(
        executable,
        density,
        field,
        cell_length_m=CELL_LENGTH,
        temperature_k=DUST_TEMPERATURE,
        wavelength_um=WAVELENGTH_UM,
        kappa_i=KAPPA_I,
        kappa_p=KAPPA_P,
        alignment=ALIGNMENT,
        workdir=workdir,
    )

    # Independent complex-polarization integral and Planck formula in SI.
    bx, by, bz = np.moveaxis(field, -1, 0)
    field_squared = bx**2 + by**2 + bz**2
    projected = np.divide(
        (bx + 1j * by) ** 2,
        field_squared,
        out=np.zeros_like(bx, dtype=complex),
        where=field_squared > 0,
    )
    planck_numpy = (2 * PLANCK_CONSTANT * DUST_FREQUENCY**3 / LIGHT_SPEED**2) / np.expm1(
        PLANCK_CONSTANT * DUST_FREQUENCY / (BOLTZMANN_CONSTANT * DUST_TEMPERATURE)
    )
    intensity = KAPPA_I * planck_numpy * CELL_LENGTH * density.sum(axis=-1)
    linear = -KAPPA_P * ALIGNMENT * planck_numpy * CELL_LENGTH * (density * projected).sum(axis=-1)
    numpy_reference = np.stack((intensity, linear.real, linear.imag, np.zeros_like(intensity)), axis=-1)

    components = (("I", 0), ("Q", 1), ("U", 2))
    # RADMC-3D's bplanck uses rounded coefficients. Compare both raw SI images
    # and transfer normalized by each solver's own blackbody source function.
    radmc_blackbody = 1.47455e-50 * DUST_FREQUENCY**3 / np.expm1(
        4.7989e-11 * DUST_FREQUENCY / DUST_TEMPERATURE
    )
    return {
        "max_scalar_optical_depth": float(KAPPA_I * CELL_LENGTH * density.sum(axis=-1).max()),
        "thin_vs_numpy": relative_errors(thin, numpy_reference, components),
        "finite_depth_vs_radmc3d": relative_errors(full, external, components),
        "finite_depth_vs_radmc3d_blackbody_normalized": relative_errors(
            full / float(blackbody), external / radmc_blackbody, components
        ),
        "thin_vs_radmc3d": relative_errors(thin, external, components),
        "radmc3d_max_abs_v_over_peak_i": float(np.max(np.abs(external[..., 3])))
        / float(np.max(np.abs(external[..., 0]))),
    }


def line_offset_grid(velocity_los):
    """Return channel and Doppler-centre offsets from the common rest frequency."""
    # Light propagates toward the observer along +z, so positive vz is approaching.
    center_offsets = (LINE_REST_FREQUENCY / LIGHT_SPEED) * np.asarray(velocity_los, dtype=np.float64)
    channel_offsets = np.linspace(center_offsets.min() - 5 * LINE_WIDTH, center_offsets.max() + 5 * LINE_WIDTH, 97)
    return channel_offsets, center_offsets


def line_frequency_grid(velocity_los):
    """Return the absolute frequency grid for metadata and external references."""
    channel_offsets, center_offsets = line_offset_grid(velocity_los)
    return LINE_REST_FREQUENCY + channel_offsets, LINE_REST_FREQUENCY + center_offsets


def weak_zeeman_cube(channel_offsets, center_offsets, density, field_toward):
    emissivity = weak_zeeman_emissivity(
        None, None, LINE_WIDTH,
        density * LINE_PER_MASS, -field_toward, -ZEEMAN_COEFFICIENT,
        detuning_hz=channel_offsets[:, None, None, None] - center_offsets,
    )
    return integrate_optically_thin(emissivity, CELL_LENGTH)


def finite_split_zeeman_cube(channel_offsets, center_offsets, density, b_los):
    """Independent NumPy integration of equal-strength circular modes."""
    # The R-L convention gives +C_Z B_los dI/dnu in the small-shift limit.
    shift = ZEEMAN_COEFFICIENT * b_los
    offset = channel_offsets[:, None, None, None] - center_offsets
    normalization = 0.5 * CELL_LENGTH * density * LINE_PER_MASS / (np.sqrt(2 * np.pi) * LINE_WIDTH)
    right = (normalization * np.exp(-0.5 * ((offset + shift) / LINE_WIDTH) ** 2)).sum(axis=-1)
    left = (normalization * np.exp(-0.5 * ((offset - shift) / LINE_WIDTH) ** 2)).sum(axis=-1)
    zeros = np.zeros_like(right)
    return np.stack((right + left, zeros, zeros, right - left), axis=-1)


def zeeman_benchmark(density, field, velocity):
    channel_offsets, center_offsets = line_offset_grid(velocity[..., 2])
    b_los = field[..., 2]

    @jax.jit
    def spectrum(field_scale):
        return weak_zeeman_cube(channel_offsets, center_offsets, density, field_scale * b_los)

    weak = np.asarray(spectrum(1.0))
    exact = finite_split_zeeman_cube(channel_offsets, center_offsets, density, b_los)

    peak_channel = np.unravel_index(np.argmax(np.abs(weak[..., 3])), weak[..., 3].shape)
    peak_v = weak[peak_channel + (3,)]
    if peak_v == 0:
        raise ValueError("the Zeeman benchmark requires at least one nonzero Stokes V sample")

    def response(field_scale):
        return spectrum(field_scale)[peak_channel + (3,)] / peak_v

    gradient = float(jax.grad(response)(1.0))
    step = 1e-4
    difference = float((response(1.0 + step) - response(1.0 - step)) / (2 * step))
    return {
        "channels": len(channel_offsets),
        "max_shift_over_sigma": float(np.max(np.abs(ZEEMAN_COEFFICIENT * b_los)) / LINE_WIDTH),
        "weak_vs_finite_split_numpy": relative_errors(weak, exact, (("I", 0), ("V", 3))),
        "los_field_gradient_abs_error": abs(gradient - difference),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", nargs="?", type=Path, default=CATS_CROP, help="CATS crop NPZ")
    parser.add_argument("--radmc3d", default="radmc3d", help="RADMC-3D executable")
    parser.add_argument("--workdir", type=Path, required=True, help="Directory for RADMC-3D input and output")
    args = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    density, field, velocity = load_crop(args.crop)
    dust = dust_benchmark(density, field, args.radmc3d, args.workdir)
    zeeman = zeeman_benchmark(density, field, velocity)
    report = {
        "jax": jax.__version__,
        "grid_shape_xyz": list(density.shape),
        "cell_length_m": CELL_LENGTH,
        "density_unit_kg_m3": DENSITY_UNIT,
        "magnetic_field_unit_t": MAGNETIC_FIELD_UNIT,
        "velocity_unit_m_s": VELOCITY_UNIT,
        "dust": dust,
        "zeeman": zeeman,
    }
    print(json.dumps(report, indent=2))
    checks = (
        ("optically thin dust integral", max(dust["thin_vs_numpy"].values()), 2e-12),
        ("finite-depth dust IQU vs RADMC-3D", max(dust["finite_depth_vs_radmc3d"].values()), 2e-4),
        ("RADMC-3D dust Stokes V", dust["radmc3d_max_abs_v_over_peak_i"], 1e-12),
        ("weak-field Zeeman model", max(zeeman["weak_vs_finite_split_numpy"].values()), 0.01),
        ("line-of-sight field gradient", zeeman["los_field_gradient_abs_error"], 1e-8),
    )
    for label, error, tolerance in checks:
        if not np.isfinite(error) or error > tolerance:
            raise SystemExit(f"{label} error {error:.3g} exceeds tolerance {tolerance:.3g}")


if __name__ == "__main__":
    main()
