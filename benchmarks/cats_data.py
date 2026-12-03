"""Read the repository's CATS crop and apply the reference example's SI scales."""

from pathlib import Path

import numpy as np


BOLTZMANN_CONSTANT = 1.380649e-23
HYDROGEN_MASS = 1.6735575e-27
PARSEC = 3.085677581491367e16
VACUUM_PERMEABILITY = 1.25663706127e-6

# Illustrative dimensional scales for the isothermal, scale-free Cho-ENO run.
DENSITY_UNIT = 1e9 * 2.8 * HYDROGEN_MASS
VELOCITY_UNIT = np.sqrt(BOLTZMANN_CONSTANT * 10.0 / (2.33 * HYDROGEN_MASS * 0.1))
MAGNETIC_FIELD_UNIT = VELOCITY_UNIT * np.sqrt(VACUUM_PERMEABILITY * DENSITY_UNIT)
CELL_LENGTH = 2.0 * PARSEC / 256
CATS_CROP = Path(__file__).resolve().parents[1] / "examples" / "data" / "cats_cho_b1p.1_t900_16.npz"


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
