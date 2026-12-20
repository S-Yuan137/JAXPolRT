"""Generate a small OH-like cloud with illustrative collisions and a tilted field.

Transition 3 in the POLARIS OH hyperfine catalogs supplies the frequency,
Einstein A, statistical weights, Landé factors and dipole strengths.
https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas
See oh@hfs.dat and oh@hfs_zeeman.dat. Only the selected decay is retained.
The two-level approximation, H2 collision rate and abundance are synthetic.
"""

import argparse
from pathlib import Path

import numpy as np


_DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "build" / "oh_nonlocal"


def make_scene(output_dir: Path) -> None:
    """Write SI fields, a LAMDA-format gas table and the magnetic components."""
    output_dir.mkdir(parents=True, exist_ok=True)
    x, y, z = np.indices((2, 2, 3))
    density = 2e-18 * (1 + 0.3 * x + 0.2 * y + 0.1 * z)
    velocity = np.stack((12.0 * y, 22.0 * z, 57.0 * (z - 1)), axis=-1)
    # Vary the transverse direction along each ray. Each component is
    # independent of its own coordinate, with B_los = +14.4 microgauss.
    field = np.stack((
        1e-8 * (1.2 + 0.10 * y - 0.08 * z),
        1e-8 * (0.5 + 0.06 * x + 0.04 * z),
        np.full(x.shape, 1.44e-9),
    ), axis=-1)
    np.savez_compressed(
        output_dir / "cloud.npz", density=density, gas_temperature_k=np.full(x.shape, 10.0),
        velocity=velocity, magnetic_field=field,
    )

    # Remap levels 2 and 4 to 1 and 2. Set their separation from the rest
    # frequency to keep the two-level detailed balance consistent.
    frequency_ghz = 1.667359
    separation_cm = frequency_ghz * 1e9 / (100 * 299792458.0)
    gas = f"""! Two-level model of the OH 1667 MHz line
OH
17.0
2
1 0.0 5
2 {separation_cm:.17g} 5
1
3 2 1 7.663e-11 {frequency_ghz}
! Illustrative downward rate at 10 K in cm^3/s
1
1 H2
1
1
10
1 2 1 3e-12
"""
    (output_dir / "gas.dat").write_text(gas, encoding="utf-8")

    # POLARIS stores one strength per row in pi, sigma+, sigma- order.
    pi = (0.4, 0.1, 0.0, 0.1, 0.4)
    sigma = (0.1, 0.15, 0.15, 0.1)
    splitting = """OH
9.7e-11
1
3
0.700973560462
0.700973560462
5
5
"""
    splitting += "".join(f"{weight}\n" for weight in pi + sigma + sigma)
    (output_dir / "splitting.dat").write_text(splitting, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_DIRECTORY)
    directory = parser.parse_args().output_dir
    make_scene(directory)
    print(f"Wrote cloud.npz, gas.dat and splitting.dat to {directory.resolve()}")
