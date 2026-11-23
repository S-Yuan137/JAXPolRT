"""Read POLARIS line data for anomalous molecular Zeeman benchmarks."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.constants import c, h, k, physical_constants


POLARIS_REVISION = "03280f5a555952bd5c6c3dcd7c881454ed637c24"
_BOHR_HZ_T = physical_constants["Bohr magneton"][0] / h
_ATOMIC_MASS_KG = physical_constants["atomic mass constant"][0]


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


def _read_gas(path):
    rows = _numbers(path)
    species = _scalar(rows)
    mass = float(_scalar(rows)) * _ATOMIC_MASS_KG
    level_count = int(_scalar(rows))
    if not np.isfinite(mass) or mass <= 0 or level_count < 2:
        raise ValueError("invalid molecular mass or level count")
    energies, weights = np.empty((2, level_count))
    for zero_index in range(level_count):
        index, energy, weight = next(rows)[:3]
        if int(index) != zero_index + 1:
            raise ValueError("gas levels must be indexed consecutively from one")
        energies[zero_index], weights[zero_index] = float(energy) * (100 * h * c / k), float(weight)
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("expected finite level energies and positive statistical weights")

    lines = {}
    total_decay = np.zeros(level_count)
    for _ in range(int(_scalar(rows))):
        index, upper, lower, einstein_a, frequency = next(rows)[:5]
        index, upper, lower = int(index), int(upper) - 1, int(lower) - 1
        einstein_a, frequency = float(einstein_a), float(frequency) * 1e9
        if index in lines or not 0 <= lower < level_count or not 0 <= upper < level_count:
            raise ValueError("duplicate radiative transition or unknown level index")
        if not np.all(np.isfinite([einstein_a, frequency])) or einstein_a <= 0 or frequency <= 0:
            raise ValueError("expected positive and finite Einstein A and rest frequency")
        lines[index] = upper, lower, einstein_a, frequency
        total_decay[upper] += einstein_a
    return species, energies, weights, mass, lines, total_decay


def _read_components(rows, n_upper, n_lower, lande_upper, lande_lower):
    upper_m = np.arange(n_upper) - (n_upper - 1) / 2
    lower_m = np.arange(n_lower) - (n_lower - 1) / 2
    q = upper_m[:, None] - lower_m
    if n_upper < 1 or n_lower < 1 or abs(n_upper - n_lower) > 2 or (n_upper - n_lower) % 2:
        raise ValueError("invalid magnetic sublevel counts for an electric dipole line")
    # POLARIS writes pi, then the branch it labels sigma_+ (m_l-m_u=+1),
    # then sigma_-. Within a branch it visits increasing upper and lower m.
    shifts, strengths = {}, {}
    for branch in (0, -1, 1):
        i, j = np.nonzero(q == branch)
        weights = np.array([float(_scalar(rows)) for _ in i])
        if not np.all(np.isfinite(weights) & (weights >= 0)) or weights.sum() <= 0:
            raise ValueError("each Zeeman branch needs nonnegative strengths and positive total weight")
        shifts[branch] = _BOHR_HZ_T * (lande_upper * upper_m[i] - lande_lower * lower_m[j])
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
        species, energies, weights, mass, lines, total_decay = _read_gas(gas)
        rows = _numbers(zeeman)
        if _scalar(rows) != species:
            raise ValueError("gas and Zeeman catalog species do not match")
        radius = float(_scalar(rows))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("expected a positive collision radius")

        transitions = {}
        for _ in range(int(_scalar(rows))):
            index = int(_scalar(rows))
            if index not in lines or index in transitions:
                raise ValueError("unknown or duplicate Zeeman transition")
            upper, lower, einstein_a, frequency = lines[index]
            lande_upper, lande_lower = (float(_scalar(rows)) for _ in range(2))
            n_upper, n_lower = (float(_scalar(rows)) for _ in range(2))
            if not np.all(np.isfinite([lande_upper, lande_lower])):
                raise ValueError("Landé factors must be finite")
            if n_upper != weights[upper] or n_lower != weights[lower]:
                raise ValueError("sublevel counts do not match gas catalog statistical weights")
            shifts, strengths = _read_components(
                rows, int(n_upper), int(n_lower), lande_upper, lande_lower,
            )
            natural_hwhm = (total_decay[upper] + total_decay[lower]) / (4 * np.pi)
            transitions[index] = ZeemanTransition(
                index, frequency, einstein_a, upper, lower, lande_upper, lande_lower,
                natural_hwhm, shifts, strengths,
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
