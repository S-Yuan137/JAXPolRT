"""Prepare a 10 K scalar CO scene on a fixed 0.125 pc cube at 4³, 8³ or 16³.

The default scene uses the bundled CATS Cho-ENO crop. See examples/data/README.md
for the simulation, citations and licensing. The optional smooth cloud uses exact
cell moments of a continuous density and velocity field on the same aperture.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

if __package__:
    from .cats_data import CATS_CROP, CELL_LENGTH, DENSITY_UNIT, load_crop
else:
    from cats_data import CATS_CROP, CELL_LENGTH, DENSITY_UNIT, load_crop


_NATIVE = 16
_SIZES = (4, 8, _NATIVE)
_DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "build" / "cats_co"


def fetch_catalog(output_dir: Path) -> Path:
    """Fetch the pinned LAMDA table on request. Verify any existing copy in place."""
    url = (
        "https://raw.githubusercontent.com/dullemond/radmc3d-2.0/"
        "669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp"
    )
    digest = "dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9"
    target = output_dir / "molecule_co.inp"
    exists = target.exists()
    if exists:
        data = target.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"CO table SHA-256 mismatch for {target}. Check the source or use a fresh directory.")
    if not exists:
        output_dir.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)
    return target


def _cats(size, full_covariance=False):
    density, _, velocity = load_crop(CATS_CROP)
    if density.shape != (_NATIVE,) * 3:
        raise ValueError("expected the bundled 16³ CATS crop")
    if size == _NATIVE:
        return density, velocity, np.zeros((*density.shape, 3, 3)) if full_covariance else np.zeros_like(velocity)

    # Group adjacent fine voxels in each dimension without trimming the box.
    block = _NATIVE // size
    shape = (size, block) * 3
    axes = (1, 3, 5)
    rho = density.reshape(shape)
    v = velocity.reshape(*shape, 3)
    weight = rho[..., None]
    total = weight.sum(axis=axes)
    mean = (weight * v).sum(axis=axes) / total
    # A centred second pass avoids subtracting two large bulk velocity terms.
    residual = v - mean[:, None, :, None, :, None, :]
    if full_covariance:
        products = residual[..., :, None] * residual[..., None, :]
        variance = (weight[..., None] * products).sum(axis=axes) / total[..., None]
    else:
        variance = (weight * residual**2).sum(axis=axes) / total
    return rho.mean(axis=axes), mean, variance


def _smooth(size):
    # In coordinates r in [-1, 1]³, rho = rho0 prod_i(1+a_i r_i), v_i = g_i r_i.
    # Within a cell centred at c, the uniform variance in r is u = 1/(3 N²).
    # Weighting by rho shifts the mean by a u/(1+a c), leaving E[(r-c)²] = u.
    a = np.array([0.35, -0.25, 0.20])
    g = np.array([160., -100., 200.])  # m/s
    centres = (np.arange(size) + 0.5) * (2 / size) - 1
    c = np.stack(np.meshgrid(centres, centres, centres, indexing="ij"), axis=-1)
    factor = 1 + a * c
    u = 1 / (3 * size**2)
    shift = a * u / factor
    return DENSITY_UNIT * factor.prod(axis=-1), g * (c + shift), g**2 * (u - shift**2)


def scene_fields(size=4, *, model="cats", full_covariance=False):
    """Return SI arrays for a fixed volume, including subcell velocity variance.

    Density is a volume mean in kg/m³. Velocity (m/s) and velocity second central moments
    (m²/s²) are mass-weighted, in XYZ order. Treating unresolved motion as
    Gaussian broadening omits subcell ordering. Set full_covariance=True
    to retain cross terms as well as diagonal variances. Thermal
    and prescribed microturbulent widths enter separately in the line model.
    """
    if not isinstance(size, (int, np.integer)) or size not in _SIZES:
        raise ValueError(f"size must be one of {_SIZES}")
    size = int(size)
    if model == "cats":
        density, velocity, variance = _cats(size, full_covariance)
    elif model == "smooth":
        density, velocity, variance = _smooth(size)
        if full_covariance:
            variance = variance[..., None] * np.eye(3)
    else:
        raise ValueError("model must be 'cats' or 'smooth'")
    fields = dict(
        density=density, velocity=velocity,
        gas_temperature_k=np.full(density.shape, 10.0), cell_size_m=_NATIVE * CELL_LENGTH / size,
    )
    fields["velocity_covariance_m2_s2" if full_covariance else "velocity_variance_m2_s2"] = variance
    return fields


def make_scene(output_dir: Path, size=4, *, model="cats", full_covariance=False) -> Path:
    """Write the selected cloud as a forward-compatible NPZ archive."""
    fields = scene_fields(size, model=model, full_covariance=full_covariance)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "cloud.npz"
    np.savez_compressed(path, **fields)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cats", "smooth"), default="cats")
    parser.add_argument("--size", type=int, choices=_SIZES, default=4, help="cells per side")
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_DIRECTORY)
    parser.add_argument("--full-covariance", action="store_true", help="retain XYZ velocity cross terms")
    parser.add_argument("--fetch-catalog", action="store_true",
                        help="download the pinned CO file if missing, or verify an existing file")
    args = parser.parse_args()
    if args.fetch_catalog:
        try:
            print(f"Verified {fetch_catalog(args.output_dir)}")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    print(f"Wrote {make_scene(args.output_dir, args.size, model=args.model, full_covariance=args.full_covariance)}")
