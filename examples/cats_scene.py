"""Convert the checked-in CATS crop to the forward workflow's SI arrays."""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .cats_data import CATS_CROP, CELL_LENGTH, load_crop
else:
    from cats_data import CATS_CROP, CELL_LENGTH, load_crop


_DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "build" / "cats"


def make_scene(output_directory: Path, crop: Path = CATS_CROP) -> Path:
    density, magnetic_field, velocity = load_crop(crop)
    output_directory.mkdir(parents=True, exist_ok=True)
    scene = output_directory / "cloud.npz"
    np.savez_compressed(
        scene, density=density, magnetic_field=magnetic_field, velocity=velocity, cell_size_m=CELL_LENGTH,
    )
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, default=CATS_CROP, help="CATS crop in code units")
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_DIRECTORY, help="where to write cloud.npz")
    args = parser.parse_args()
    print(f"Wrote {make_scene(args.output_dir, args.crop)}")


if __name__ == "__main__":
    main()
