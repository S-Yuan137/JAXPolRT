"""Read the CO LAMDA spectroscopy and collision data used by the benchmark."""

from dataclasses import dataclass
from operator import index
from pathlib import Path

import numpy as np


_WAVENUMBER_TO_K = 100 * 6.62607015e-34 * 299_792_458.0 / 1.380649e-23
_ATOMIC_MASS_KG = 1.66053906892e-27


@dataclass(frozen=True)
class CollisionPartner:
    lamda_id: int
    temperature_k: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    downward_m3_s: np.ndarray


@dataclass(frozen=True)
class COCatalog:
    energies_k: np.ndarray
    weights: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    frequency_hz: np.ndarray
    einstein_a_s: np.ndarray
    mass_kg: float
    partners: tuple[CollisionPartner, ...]


def _transition_table(rows, count, values_per_row, level_count):
    if count < 0:
        raise ValueError("transition counts must be nonnegative")
    upper = np.empty(count, dtype=int)
    lower = np.empty(count, dtype=int)
    values = np.empty((count, values_per_row))
    for i in range(count):
        row = next(rows)
        row_index, high, low = map(int, row[:3])
        if row_index != i + 1 or not 1 <= low < high <= level_count:
            raise ValueError("invalid transition index or level indices")
        upper[i], lower[i] = high - 1, low - 1
        data = row[3:3 + values_per_row]
        if len(data) != values_per_row:
            raise ValueError("missing Einstein coefficients, frequencies or collision rates")
        values[i] = [float(value.replace("D", "E").replace("d", "e")) for value in data]
    if not np.all(np.isfinite(values)):
        raise ValueError("nonfinite spectroscopic or collisional values")
    return upper, lower, values


def load_co_catalog(path, *, levels=None):
    """Load CO levels, radiative transitions and collision partners in SI units.

    Level indices are zero-based. Statistical weights are dimensionless and
    energies are divided by Boltzmann's constant. Each downward collision
    table has shape (n_transitions, n_temperatures), in m³/s. If `levels`
    is set, retain the first that many levels and transitions between them.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        rows = (
            content.split()
            for line in stream
            if (content := line.split("!", 1)[0].strip())
        )
        try:
            if next(rows) != ["CO"]:
                raise ValueError("expected a LAMDA catalog for CO")
            mass_kg = float(next(rows)[0]) * _ATOMIC_MASS_KG
            level_count = int(next(rows)[0])
            level_limit = level_count if levels is None else index(levels)
            if not 2 <= level_limit <= level_count:
                raise ValueError("retain between two levels and the number available")
            if not np.isfinite(mass_kg) or mass_kg <= 0:
                raise ValueError("molecular mass must be positive and finite")

            energies = np.empty(level_count)
            weights = np.empty(level_count)
            for i in range(level_count):
                label, energy, weight = next(rows)[:3]
                if int(label) != i + 1:
                    raise ValueError("levels must be indexed consecutively from one")
                energies[i], weights[i] = float(energy) * _WAVENUMBER_TO_K, float(weight)
            if (
                not np.all(np.isfinite(energies)) or not np.all(np.diff(energies) > 0)
                or not np.all(np.isfinite(weights) & (weights > 0))
            ):
                raise ValueError("level energies must increase and statistical weights must be positive")

            upper, lower, lines = _transition_table(rows, int(next(rows)[0]), 2, level_count)
            if not np.all(lines > 0):
                raise ValueError("Einstein A coefficients and line frequencies must be positive")
            kept = upper < level_limit

            partner_count = int(next(rows)[0])
            if partner_count < 0:
                raise ValueError("collision partner count must be nonnegative")
            partners = []
            for _ in range(partner_count):
                lamda_id = int(next(rows)[0])
                collision_count = int(next(rows)[0])
                temperature_count = int(next(rows)[0])
                if temperature_count < 1:
                    raise ValueError("each collision partner needs a temperature grid")
                temperature_tokens = []
                while len(temperature_tokens) < temperature_count:
                    temperature_tokens.extend(next(rows))
                temperature = np.asarray(temperature_tokens, dtype=float)
                if (
                    temperature.size != temperature_count
                    or not np.all(np.isfinite(temperature) & (temperature > 0))
                    or not np.all(np.diff(temperature) > 0)
                ):
                    raise ValueError("collision temperatures must be positive and strictly increasing")
                high, low, rates = _transition_table(
                    rows, collision_count, temperature_count, level_count,
                )
                if np.any(rates < 0):
                    raise ValueError("downward collision coefficients must be nonnegative")
                retained = high < level_limit
                partners.append(CollisionPartner(
                    lamda_id, temperature, high[retained], low[retained], rates[retained] * 1e-6,
                ))
        except StopIteration as error:
            raise ValueError(f"incomplete LAMDA CO catalog {path}") from error

    return COCatalog(
        energies[:level_limit], weights[:level_limit], upper[kept], lower[kept],
        lines[kept, 1] * 1e9, lines[kept, 0], mass_kg, tuple(partners),
    )
