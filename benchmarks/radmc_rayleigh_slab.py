"""Compare self-consistent Rayleigh transfer with RADMC-3D's native slab mode.

RADMC-3D v2.0 gridding and dust scattering formats:
https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_radmc3d/gridding.html#1-d-plane-parallel-models
https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_radmc3d/inputoutputfiles.html#sec-dustkapscatmat-files
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import jax
import numpy as np

from benchmarks.radmc3d import _read_stokes_image
from jaxpolrt import planck_nu
from jaxpolrt.rayleigh_slab import solve_rayleigh_slab


_WAVELENGTH_UM = 450.0
_TEMPERATURE_K = 18.0
_FREQUENCY_HZ = 299_792_458.0e6 / _WAVELENGTH_UM
_INCLINATIONS_DEG = np.array([0.0, 45.0, 60.0, 75.0])
_SEEDS = (5415, 17285, 315731)
_RADMC_CELLS = 32
_JAX_CELLS = 512
_JAX_ANGULAR_NODES = 128


def _write_radmc_model(directory, photons, seed):
    # Density 1e-13 g/cm^3, thickness 1e13 cm, and kappa_ext 1 cm^2/g
    # give a normal optical depth of one. Both boundaries are vacuum.
    with (directory / "amr_grid.inp").open("w") as stream:
        stream.write(f"1\n0\n10\n0\n0 0 1\n1 1 {_RADMC_CELLS}\n-1e90 1e90\n-1e90 1e90\n")
        np.savetxt(stream, np.linspace(0, 1e13, _RADMC_CELLS + 1), fmt="%.17e")
    for filename, scalar in (
        ("dust_density.inp", 1e-13),
        ("dust_temperature.dat", _TEMPERATURE_K),
    ):
        np.savetxt(
            directory / filename, np.full(_RADMC_CELLS, scalar),
            header=f"1\n{_RADMC_CELLS}\n1", comments="", fmt="%.17e",
        )

    wavelengths_um = np.array([400.0, _WAVELENGTH_UM, 500.0])
    np.savetxt(
        directory / "wavelength_micron.inp", wavelengths_um,
        header=str(wavelengths_um.size), comments="", fmt="%.17e",
    )
    (directory / "dustopac.inp").write_text("2\n1\n================\n10\n0\nrayleigh\n----------------\n")
    (directory / "radmc3d.inp").write_text(
        f"nphot_scat = {photons}\nscattering_mode_max = 5\nsetthreads = 1\niseed = {-seed}\n"
    )

    # Style 10 matrix entries are differential scattering opacities in
    # cm^2 g^-1 sr^-1. The Rayleigh matrix integrates to kappa_sca = 0.5.
    angles_deg = np.linspace(0, 180, 361)
    cosine = np.cos(np.deg2rad(angles_deg))
    phase = (3 * 0.5 / (16 * np.pi)) * np.column_stack((
        1 + cosine**2, cosine**2 - 1, 1 + cosine**2, 2 * cosine,
        np.zeros_like(cosine), 2 * cosine,
    ))
    constant_opacity = np.tile((0.5, 0.5, 0.0), (wavelengths_um.size, 1))
    opacity = np.column_stack((wavelengths_um, constant_opacity))
    with (directory / "dustkapscatmat_rayleigh.inp").open("w") as stream:
        stream.write(f"1\n{wavelengths_um.size}\n{angles_deg.size}\n\n")
        np.savetxt(stream, opacity, fmt="%.17e")
        np.savetxt(stream, angles_deg, fmt="%.17e")
        np.savetxt(stream, np.tile(phase, (wavelengths_um.size, 1)), fmt="%.17e")


def _radmc_stokes(executable, directory, inclination_deg, photons, seed):
    directory.mkdir()
    _write_radmc_model(directory, photons, seed)
    command = [
        executable, "image", "stokes", "lambda", str(_WAVELENGTH_UM),
        "incl", str(inclination_deg), "phi", "0", "posang", "0",
    ]
    log = directory / "radmc3d.log"
    with log.open("w") as stream:
        run = subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT)
    image = directory / "image.out"
    if run.returncode or not image.is_file():
        raise RuntimeError(f"RADMC-3D did not write a slab image. See {log}")

    image_si = _read_stokes_image(image, 1, 1, 1.0, _WAVELENGTH_UM)[0, 0]
    # Match the source factors in RADMC-3D's bplanck (rtglobal_module.f90).
    nu = _FREQUENCY_HZ
    bnu_si = 1e-3 * 1.47455e-47 * nu**3 / np.expm1(4.7989e-11 * nu / _TEMPERATURE_K)
    # The image +Q axis lies transverse to the meridian. Rotate into the
    # meridian (+Q=I_theta-I_phi), changing signs of Q and U.
    return image_si * np.array([1.0, -1.0, -1.0, 1.0]) / bnu_si


def _jax_stokes(probe_mu):
    nodes, weights = np.polynomial.legendre.leggauss(_JAX_ANGULAR_NODES)
    # Zero-weight diagnostic rays use the solved source without altering it.
    mu = np.concatenate((nodes, probe_mu))
    weights = np.concatenate((weights, np.zeros_like(probe_mu)))
    bnu = planck_nu(_FREQUENCY_HZ, _TEMPERATURE_K)
    # A one-metre slab gives the same optical depth and albedo at these rates.
    solution = jax.jit(solve_rayleigh_slab)(
        mu, weights, np.full(_JAX_CELLS, 1.0 / _JAX_CELLS), 0.5, 0.5, bnu
    )
    emergent = np.asarray(solution.emergent[-probe_mu.size:] / bnu)
    residual = float(solution.relative_residual)
    if not np.isfinite(emergent).all() or not np.isfinite(residual):
        raise RuntimeError("JAXPolRT slab solver returned a nonfinite result")
    return emergent, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--radmc3d", default="radmc3d", help="RADMC-3D executable")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Destination for inputs and report"
    )
    parser.add_argument(
        "--photons", type=int, default=200_000, help="Photon packets per image and seed"
    )
    args = parser.parse_args()
    binary = shutil.which(args.radmc3d)
    if binary is None:
        parser.error(f"RADMC-3D executable not found: {args.radmc3d}")
    if args.photons < 1:
        parser.error("--photons must be a positive integer")

    jax.config.update("jax_enable_x64", True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = Path(tempfile.mkdtemp(prefix="radmc-rayleigh-", dir=args.output_dir))
    executable = str(Path(binary).resolve())
    samples = np.array([
        [
            _radmc_stokes(
                executable, runs / f"incl-{inclination:g}-seed-{seed}",
                inclination, args.photons, seed,
            )
            for seed in _SEEDS
        ]
        for inclination in _INCLINATIONS_DEG
    ])
    mu = np.cos(np.deg2rad(_INCLINATIONS_DEG))
    model, residual = _jax_stokes(mu)
    mean = samples.mean(axis=1)
    report = {
        "inclination_deg": _INCLINATIONS_DEG.tolist(),
        "mu": mu.tolist(),
        "wavelength_um": _WAVELENGTH_UM,
        "temperature_k": _TEMPERATURE_K,
        "normal_optical_depth": 1.0,
        "single_scattering_albedo": 0.5,
        "boundary": "vacuum",
        "stokes_convention": "Q = I_theta - I_phi",
        "jax_depth_cells": _JAX_CELLS,
        "jax_quadrature_nodes": _JAX_ANGULAR_NODES,
        "jax_relative_source_residual": residual,
        "jax_iq_over_bnu": model.tolist(),
        "radmc_depth_cells": _RADMC_CELLS,
        "radmc_photons_per_image": args.photons,
        "radmc_seeds": list(_SEEDS),
        "radmc_mean_iquv_over_bnu": mean.tolist(),
        "radmc_seed_std_iquv_over_bnu": samples.std(axis=1, ddof=1).tolist(),
        "max_abs_iq_difference_over_bnu": np.max(np.abs(model - mean[:, :2]), axis=0).tolist(),
    }
    encoded = json.dumps(report, indent=2)
    (runs / "comparison.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    print(f"RADMC-3D inputs, logs and comparison saved in {runs}")


if __name__ == "__main__":
    main()
