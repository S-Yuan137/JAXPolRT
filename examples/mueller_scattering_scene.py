"""Generate an illuminated cloud and an illustrative Mueller optical model."""

import argparse
from pathlib import Path

import numpy as np


_SHAPE = (3, 3, 3)
_CELL_SIZE_M = (1.2e13, 1.0e13, 1.1e13)
_FREQUENCY_HZ = np.array([2.30e11, 3.45e11])
_DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "build" / "mueller_scattering"


def make_scene(output_directory: Path) -> None:
    """Write reproducible SI scene, dust model and source spectrum files."""
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, size) for size in _SHAPE), indexing="ij")
    core = np.exp(-0.65 * ((x - 0.3)**2 + (y + 0.2)**2 + (z - 0.1)**2))
    density = 8.0e-14 + 1.7e-13 * core
    temperature = 11.0 + 3.0 * core + z

    cosine = np.linspace(-1, 1, 257)
    rayleigh = np.zeros((cosine.size, 4, 4))
    rayleigh[:, 0, 0] = rayleigh[:, 1, 1] = 0.75 * (1 + cosine**2)
    rayleigh[:, 0, 1] = rayleigh[:, 1, 0] = 0.75 * (1 - cosine**2)
    rayleigh[:, 2, 2] = rayleigh[:, 3, 3] = 1.5 * cosine
    # Match the integral of the tabulated, piecewise-linear phase function.
    rayleigh /= 0.5 * np.trapezoid(rayleigh[:, 0, 0], cosine)

    depolarizer = np.zeros_like(rayleigh)
    depolarizer[:, 0, 0] = 1
    rayleigh_fraction = np.array([0.80, 0.55])[:, None, None, None]
    matrix = rayleigh_fraction * rayleigh + (1 - rayleigh_fraction) * depolarizer

    output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_directory / "cloud.npz", density=density, cell_size_m=_CELL_SIZE_M,
        dust_temperature_k=temperature,
    )
    np.savez_compressed(
        output_directory / "optical_model.npz", frequency_hz=_FREQUENCY_HZ,
        kappa_abs_m2_kg=[0.040, 0.075], kappa_sca_m2_kg=[0.075, 0.130],
        scattering_cosine=cosine, mueller_matrix=matrix,
    )
    np.savez_compressed(
        output_directory / "compact_source.npz", frequency_hz=_FREQUENCY_HZ,
        spectral_luminosity_w_hz=[5.0e12, 1.2e13],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_DIRECTORY,
                        help="where to write the generated NPZ inputs")
    args = parser.parse_args()
    make_scene(args.output_dir)
    print(f"Wrote cloud.npz, optical_model.npz and compact_source.npz to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
