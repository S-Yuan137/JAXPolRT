"""Generate an illuminated cloud with a prescribed, twisting grain frame."""

import argparse
from pathlib import Path

import numpy as np


_DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "build" / "aligned_dipole"


def make_scene(output_directory: Path) -> None:
    """Write the example SI scene and optical coefficients for two bands."""
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, 3) for _ in range(3)), indexing="ij")
    core = np.exp(-0.62 * ((x - 0.2)**2 + (y + 0.1)**2 + (z - 0.15)**2))
    density = 1.4e-13 + 1.5e-13 * core
    temperature = 12.0 + 4 * core + z

    # Body axes in world Cartesian coordinates. The local frame twists
    # with depth and tilts across the face, as Rz(azimuth) @ Ry(tilt).
    azimuth = 0.25 + 0.66 * z + 0.35 * x
    tilt = 0.33 + 0.22 * y
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    ct, st = np.cos(tilt), np.sin(tilt)
    grain_frame = np.stack((
        np.stack((ca * ct, -sa, ca * st), axis=-1),
        np.stack((sa * ct, ca, sa * st), axis=-1),
        np.stack((-st, np.zeros_like(z), ct), axis=-1),
    ), axis=-2)

    absorption = np.array([np.diag([0.075, 0.030, 0.047]), np.diag([0.105, 0.045, 0.066])])
    retardance = np.array([np.diag([0.16, -0.08, 0.02]), np.diag([0.23, -0.10, 0.03])])
    # Each channel is an amplitude. Its squared contribution has mass-opacity units.
    first = np.diag(np.sqrt([0.089, 0.040, 0.056]))
    second = np.diag(np.sqrt([0.016, 0.009, 0.019]))
    channels = np.stack((first, second))
    phases = np.stack((np.diag([0.0, 0.037, -0.025]), np.diag([0.013, -0.016, 0.009])))
    scales = np.sqrt([1.0, 1.32])[:, None, None, None]

    output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_directory / "cloud.npz", density=density, cell_size_m=(1.0e13, 0.9e13, 1.2e13),
        dust_temperature_k=temperature, illumination_grain_frame=grain_frame,
    )
    np.savez_compressed(
        output_directory / "optical_model.npz", frequency_hz=[2.30e11, 3.45e11],
        absorption_tensor_m2_kg=absorption, retardance_tensor_rad_m2_kg=retardance,
        scattering_jones_real_sqrt_m2_kg=scales * channels,
        scattering_jones_imag_sqrt_m2_kg=scales * phases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_DIRECTORY,
                        help="where to write the generated NPZ inputs")
    args = parser.parse_args()
    make_scene(args.output_dir)
    print(f"Wrote cloud.npz and optical_model.npz to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
