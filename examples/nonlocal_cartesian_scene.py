"""Generate the self-contained cloud and two-level CO catalog for the 3D tutorial."""

import argparse
from pathlib import Path

import numpy as np


_SHAPE = (3, 2, 4)
_CELL_SIZE_M = (1.6e14, 1.8e14, 1.0e14)
_HYDROGEN_MASS_KG = 1.6735575e-27
_LIGHT_SPEED = 299792458.0
_CO_FREQUENCY_GHZ = 115.2712018
_DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "build" / "nonlocal_cartesian"


def make_scene(output_directory: Path) -> None:
    """Write deterministic SI fields and an illustrative LAMDA-format catalog."""
    x, y, z = np.meshgrid(*(np.linspace(-1.0, 1.0, size) for size in _SHAPE), indexing="ij")
    concentration = np.exp(-0.8 * (x**2 + y**2 + (z - 0.25)**2))
    hydrogen = 2.5e8 + 1.05e9 * concentration
    density = 2.8 * _HYDROGEN_MASS_KG * hydrogen
    temperature = 9.5 + 2.25 * (z + 1) + 1.4 * concentration
    velocity = np.stack((170 * x + 50 * z, -120 * y + 35 * x, 240 * z + 90 * x - 40 * y), axis=-1)
    abundance = 7.0e-5 + 3.0e-5 * concentration

    output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_directory / "cloud.npz", density=density, velocity=velocity,
        gas_temperature_k=temperature, co_abundance_per_h2=abundance, cell_size_m=_CELL_SIZE_M,
    )

    wavenumber_cm = _CO_FREQUENCY_GHZ * 1e9 / (100 * _LIGHT_SPEED)
    catalog = f"""! Tutorial CO J=1 to J=0 surrogate with illustrative H2 rates
CO
28.0
2
1 0.0 1.0 0
2 {wavenumber_cm:.14g} 3.0 1
1
1 2 1 7.203e-8 {_CO_FREQUENCY_GHZ} 5.53
1
1 H2_illustrative
1
3
5.0 10.0 20.0
1 2 1 2.5e-11 3.2e-11 3.8e-11
"""
    (output_directory / "co_tutorial.dat").write_text(catalog, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_DIRECTORY,
                        help="where to write cloud.npz and co_tutorial.dat")
    args = parser.parse_args()
    make_scene(args.output_dir)
    print(f"Wrote cloud.npz and co_tutorial.dat to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
