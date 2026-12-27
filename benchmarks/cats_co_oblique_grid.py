"""Use the same chord geometry for explicit benchmarks and production transport."""

from jaxpolrt.chord_quadrature import _paths_for as paths_for, chord_rule

__all__ = ["chord_rule", "paths_for"]
