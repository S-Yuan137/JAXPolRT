"""Load LAMDA spectroscopy, collision rates, and POLARIS Zeeman components."""

from dataclasses import dataclass, replace
from operator import index as integer_index
from pathlib import Path

import numpy as np

from ._constants import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT

POLARIS_REVISION = "03280f5a555952bd5c6c3dcd7c881454ed637c24"
_WAVENUMBER_TO_K = 100 * _PLANCK_CONSTANT * _LIGHT_SPEED / _BOLTZMANN_CONSTANT
# CODATA 2022 values, in the same SI units as the transfer kernels.
BOHR_MAGNETON_HZ_T = 9.2740100657e-24 / _PLANCK_CONSTANT
_ATOMIC_MASS_KG = 1.66053906892e-27


@dataclass(frozen=True)
class CollisionPartner:
    lamda_id: int
    temperature_k: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    downward_m3_s: np.ndarray


@dataclass(frozen=True)
class LamdaCatalog:
    energies_k: np.ndarray
    weights: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    frequency_hz: np.ndarray
    einstein_a_s: np.ndarray
    mass_kg: float
    partners: tuple[CollisionPartner, ...]
    species: str = "CO"
    transition_ids: np.ndarray | None = None


# Historical name used by the CO regression benchmarks.
COCatalog = LamdaCatalog


@dataclass(frozen=True)
class ZeemanTransition:
    catalog_index: int
    frequency_hz: float
    einstein_a_s: float
    upper: int
    lower: int
    lande_upper: float
    lande_lower: float
    radiative_hwhm_hz: float
    component_shifts_hz_t: np.ndarray
    component_weights: np.ndarray


@dataclass(frozen=True)
class AnomalousCatalog:
    species: str
    energies_k: np.ndarray
    weights: np.ndarray
    mass_kg: float
    collision_radius_m: float
    transitions: tuple[ZeemanTransition, ...]


def _numbers(path):
    with Path(path).open(encoding="utf-8") as stream:
        yield from (
            line.split()
            for raw_line in stream
            if (line := raw_line.split("!", 1)[0].strip())
        )


def _scalar(rows):
    value, = next(rows)
    return value


def _float(token):
    return float(token.replace("D", "E").replace("d", "e"))


def _transition_table(rows, count, values_per_row, level_count):
    if count < 0:
        raise ValueError("transition counts must be nonnegative")
    identifiers, upper, lower = np.empty((3, count), dtype=int)
    values = np.empty((count, values_per_row))
    for i in range(count):
        row = next(rows)
        row_id, high, low = map(int, row[:3])
        if row_id <= 0 or not (1 <= low <= level_count and 1 <= high <= level_count) or low == high:
            raise ValueError("invalid transition ID or level indices")
        identifiers[i], upper[i], lower[i] = row_id, high - 1, low - 1
        data = row[3:3 + values_per_row]
        if len(data) != values_per_row:
            raise ValueError("missing spectroscopic or collisional values")
        values[i] = list(map(_float, data))
    if len(np.unique(identifiers)) != count or not np.all(np.isfinite(values)):
        raise ValueError("expected unique transition IDs and finite spectroscopic or collisional values")
    return identifiers, upper, lower, values


def _read_spectroscopy(rows):
    species = " ".join(next(rows))
    mass = _float(next(rows)[0]) * _ATOMIC_MASS_KG
    level_count = int(next(rows)[0])
    if not np.isfinite(mass) or mass <= 0 or level_count < 2:
        raise ValueError("invalid molecular mass or level count")
    energies, weights = np.empty((2, level_count))
    for zero_index in range(level_count):
        index, energy, weight = next(rows)[:3]
        if int(index) != zero_index + 1:
            raise ValueError("gas levels must be indexed consecutively from one")
        energies[zero_index], weights[zero_index] = _float(energy) * _WAVENUMBER_TO_K, _float(weight)
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("expected finite level energies and positive statistical weights")

    ids, upper, lower, line_data = _transition_table(rows, int(next(rows)[0]), 2, level_count)
    if not np.all(line_data > 0):
        raise ValueError("Einstein A coefficients and line frequencies must be positive")
    einstein_a, frequency_ghz = line_data.T
    return species, energies, weights, mass, ids, upper, lower, einstein_a, frequency_ghz * 1e9


def _read_collision_partners(rows, level_count, level_limit):
    # Some spectroscopy-only files end after the radiative transitions.
    partner_count = int(next(rows, ["0"])[0])
    if partner_count < 0:
        raise ValueError("collision partner count must be nonnegative")
    partners = {}
    for _ in range(partner_count):
        lamda_id = int(next(rows)[0])
        if lamda_id <= 0 or lamda_id in partners:
            raise ValueError("collision partners must have distinct positive LAMDA IDs")
        collision_count = int(next(rows)[0])
        temperature_count = int(next(rows)[0])
        if temperature_count < 1:
            raise ValueError("each collision partner needs a temperature grid")
        temperature_tokens = []
        while len(temperature_tokens) < temperature_count:
            temperature_tokens.extend(next(rows))
        temperatures = np.asarray(list(map(_float, temperature_tokens)))
        if (
            temperatures.size != temperature_count
            or not np.all(np.isfinite(temperatures) & (temperatures > 0))
            or not np.all(np.diff(temperatures) > 0)
        ):
            raise ValueError("collision temperatures must be positive and strictly increasing")
        _, upper, lower, rates = _transition_table(rows, collision_count, temperature_count, level_count)
        if np.any(rates < 0):
            raise ValueError("downward collision coefficients must be nonnegative")
        retained = (upper < level_limit) & (lower < level_limit)
        partners[lamda_id] = CollisionPartner(
            lamda_id, temperatures, upper[retained], lower[retained], rates[retained] * 1e-6,
        )
    return tuple(partners.values())


def load_lamda_catalog(path, *, levels=None):
    """Load molecular spectroscopy and downward collision tables in SI.

    Level indices are zero-based, while transition IDs are the one-based
    catalog labels. Level energies are divided by Boltzmann's constant
    and collision tables have shape (n_transitions, n_temperatures).
    If levels is supplied, retain the first that many catalog levels.
    """
    rows = _numbers(path)
    try:
        species, energies, weights, mass, ids, upper, lower, einstein_a, frequency = _read_spectroscopy(rows)
        level_count = energies.size
        level_limit = level_count if levels is None else integer_index(levels)
        if not 2 <= level_limit <= level_count:
            raise ValueError("retain between two levels and the number available")
        if np.any(energies[upper] < energies[lower]):
            raise ValueError("upper state energies must not be below lower state energies")
        kept = (upper < level_limit) & (lower < level_limit)
        partners = _read_collision_partners(rows, level_count, level_limit)
        if any(np.any(energies[partner.upper] < energies[partner.lower]) for partner in partners):
            raise ValueError("downward collision transitions must go to lower energy states")
    except StopIteration as error:
        raise ValueError(f"incomplete LAMDA catalog {path}") from error
    return LamdaCatalog(
        energies[:level_limit], weights[:level_limit], upper[kept], lower[kept], frequency[kept],
        einstein_a[kept], mass, partners, species=species, transition_ids=ids[kept],
    )


def load_co_catalog(path, *, levels=None):
    """Load a LAMDA CO catalog using the benchmark's legacy entry point."""
    result = load_lamda_catalog(path, levels=levels)
    if result.species != "CO":
        raise ValueError("expected a LAMDA catalog for CO")
    return result


def _read_components(rows, n_upper, n_lower, lande_upper, lande_lower):
    if n_upper < 1 or n_lower < 1 or abs(n_upper - n_lower) > 2 or (n_upper - n_lower) % 2:
        raise ValueError("invalid magnetic sublevel counts for an electric dipole line")
    upper_m = np.arange(n_upper) - (n_upper - 1) / 2
    lower_m = np.arange(n_lower) - (n_lower - 1) / 2
    q = upper_m[:, None] - lower_m
    # POLARIS writes pi, then the branch it labels sigma_+ (m_l-m_u=+1),
    # then sigma_-. Within a branch it visits increasing upper and lower m.
    shifts, strengths = {}, {}
    for branch in (0, -1, 1):
        i, j = np.nonzero(q == branch)
        weights = np.array([_float(_scalar(rows)) for _ in i])
        if not np.all(np.isfinite(weights) & (weights >= 0)) or weights.sum() <= 0:
            raise ValueError("each Zeeman branch needs nonnegative strengths and positive total weight")
        shifts[branch] = BOHR_MAGNETON_HZ_T * (lande_upper * upper_m[i] - lande_lower * lower_m[j])
        strengths[branch] = weights / weights.sum()
    # Magnetic sublevels have equal populations. Opposite helicities must
    # be mirror patterns and pi must be symmetric under m -> -m.
    if (
        not np.allclose(strengths[0], strengths[0][::-1], rtol=0, atol=2e-10)
        or not np.allclose(strengths[1], strengths[-1][::-1], rtol=0, atol=2e-10)
    ):
        raise ValueError("Zeeman strengths are inconsistent with symmetric magnetic sublevels")

    n_component = max(map(len, strengths.values()))
    packed_shifts, packed_weights = np.zeros((2, 3, n_component))
    for group, branch in enumerate((0, 1, -1)):
        count = len(strengths[branch])
        packed_shifts[group, :count] = shifts[branch]
        packed_weights[group, :count] = strengths[branch]
    return packed_shifts, packed_weights


def load_anomalous_catalog(gas, zeeman, transition_ids=(15,)):
    """Load selected one-based transition IDs and all spectroscopic levels.

    Upper and lower level indices in the result are zero-based. The
    natural Lorentz HWHM adds both levels' radiative decay rates divided
    by 4π. Component arrays use the order (pi, blue, red), with the same
    final dimension and zero-weight padding across all selected lines.
    Blue and red designate helicities q=m_u−m_l
    =+1 and −1, respectively. The signed frequency offset of each line
    component is (μ_B/h)(g_u m_u−g_l m_l) |B|. For unequal Landé factors
    an individual component may lie on either side of the unsplit line.
    Each branch is normalized separately to recover the scalar Einstein-A
    opacity at zero field. The numeric sublevel order follows the
    POLARIS reader at POLARIS_REVISION.
    """
    selected = tuple(transition_ids)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("select distinct transition IDs")
    try:
        species, energies, weights, mass, ids, upper, lower, einstein_a, frequency = _read_spectroscopy(
            _numbers(gas),
        )
        lines = dict(zip(ids, zip(upper, lower, einstein_a, frequency, strict=True), strict=True))
        total_decay = np.bincount(upper, weights=einstein_a, minlength=energies.size)
        rows = _numbers(zeeman)
        if " ".join(next(rows)) != species:
            raise ValueError("gas and Zeeman catalog species do not match")
        radius = _float(_scalar(rows))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("expected a positive collision radius")

        transitions = {}
        for _ in range(int(_scalar(rows))):
            index = int(_scalar(rows))
            if index not in lines or index in transitions:
                raise ValueError("unknown or duplicate Zeeman transition")
            upper, lower, einstein_a, frequency = lines[index]
            lande_upper, lande_lower = (_float(_scalar(rows)) for _ in range(2))
            n_upper, n_lower = (_float(_scalar(rows)) for _ in range(2))
            if not np.all(np.isfinite([lande_upper, lande_lower])):
                raise ValueError("Landé factors must be finite")
            if n_upper != weights[upper] or n_lower != weights[lower]:
                raise ValueError("sublevel counts do not match gas catalog statistical weights")
            shifts, strengths = _read_components(
                rows, int(n_upper), int(n_lower), lande_upper, lande_lower,
            )
            natural_hwhm = (total_decay[upper] + total_decay[lower]) / (4 * np.pi)
            transitions[index] = ZeemanTransition(
                index, float(frequency), float(einstein_a), int(upper), int(lower), lande_upper, lande_lower,
                float(natural_hwhm), shifts, strengths,
            )
    except StopIteration as error:
        raise ValueError("incomplete molecular gas or Zeeman catalog") from error

    if any(index not in transitions for index in selected):
        raise ValueError("a selected transition has no Zeeman catalog entry")
    lines = tuple(transitions[index] for index in selected)
    max_components = max(line.component_weights.shape[-1] for line in lines)
    padded = []
    for line in lines:
        padding = ((0, 0), (0, max_components - line.component_weights.shape[-1]))
        padded.append(replace(
            line,
            component_shifts_hz_t=np.pad(line.component_shifts_hz_t, padding),
            component_weights=np.pad(line.component_weights, padding),
        ))
    return AnomalousCatalog(species, energies, weights, mass, radius, tuple(padded))
