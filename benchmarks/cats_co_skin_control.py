"""M23 surface resolution control for a prescribed, nonuniform scalar source.

Baseline optical depth t runs inward from the observer to T. Scale emission
and extinction together by s, holding S(t) = 1 - 0.8 exp(-t) and all cuts
fixed. This isolates spatial averaging in the formal solution. It does not
test the response of non-LTE populations.
"""

import numpy as np
from scipy.special import exprel


INCIDENT = 0.1

# Each step adds one face plane. The first step reproduces the old combined case.
KNOTS = {
    "tau1": (1.,),
    "tau2": (1., 4.),
    "tau3": (.25, 1., 4.),
    "tau4": (.25, 1., 2., 4.),
    "tau5": (.25, .5, 1., 2., 4.),
    "tau6": (.125, .25, .5, 1., 2., 4.),
}


def continuum(depth):
    """I and dI/ds at s=1 from I_b exp(-sT) + integral s exp(-st) S(t) dt."""
    e = np.exp(-depth)
    # The exponential source term integrates to -0.8 s/(s+1) [1-exp(-(s+1)T)].
    intensity = 1 + (INCIDENT - 1) * e - 0.4 * (1 - e**2)
    response = (1 - INCIDENT) * depth * e - 0.2 * (1 - e**2) - 0.4 * depth * e**2
    return np.array([intensity, response])


def grids(depth, *, extra_grids=None):
    """Compare refining just the skin, splitting a deeper interval and optical cuts."""
    old = [1 / 32, 1 / 8, 3 / 8]
    for name, extra in (("old", []), ("add_1_128", [1 / 128]), ("add_1_16", [1 / 16])):
        yield name, depth * np.array([0, *sorted(old + extra), 1])
    for name, cuts in (KNOTS | (extra_grids or {})).items():
        if callable(cuts):
            yield name, cuts(depth)
        else:
            yield name, np.r_[0., [x for x in cuts if x < depth], depth]
    for n in (1, 2, 4):
        knots = np.exp2(np.arange(-3 * n, np.ceil(n * np.log2(depth))) / n)
        yield f"log{n}", np.r_[0, knots[knots < depth], depth]


def layers(edges):
    """Exact unattenuated mean source per layer, ordered near to far."""
    widths = np.diff(edges)
    return widths, 1 - 0.8 * np.exp(-edges[:-1]) * exprel(-widths)


def discrete(edges):
    """Integrate a piecewise constant source using differences of face transmissions."""
    _, source = layers(edges)
    transmission = np.exp(-edges)
    faces = np.stack([transmission, -edges * transmission])
    return INCIDENT * faces[:, -1] - np.diff(faces, axis=1) @ source


def adaptive_grid(depth, additions=2):
    """Fixed-budget bisections based only on discrete changes of I and dI/ds.

    For each trial split the other layers are unchanged. Normalize the two
    changes by their respective 1% and 3% budgets. Choose the largest score,
    then freeze the grid before differentiating. This is a scalar control
    with a prescribed source, not an error bound for non-local excitation.
    """
    edges = np.array([0., *KNOTS["tau4"], depth])
    for _ in range(additions):
        reference = discrete(edges)
        midpoints = (edges[:-1] + edges[1:]) / 2
        trials = [np.insert(edges, i + 1, t) for i, t in enumerate(midpoints)]
        change = np.abs(np.stack([discrete(trial) for trial in trials]) - reference)
        scores = change / (np.abs(reference) * np.array([.01, .03]))
        edges = trials[np.argmax(scores.max(axis=1))]
    return edges


def control(*, extra_grids=None):
    """Signed observables and absolute relative errors against the continuous law."""
    rows = {}
    for depth in (10, 19, 40):
        exact = continuum(depth)
        entry = rows[str(depth)] = {"exact": exact.tolist()}
        for name, edges in grids(depth, extra_grids=extra_grids):
            result = discrete(edges)
            entry[name] = {
                "cells": len(edges) - 1,
                "values": result.tolist(),
                "error_percent": (100 * np.abs((result - exact) / exact)).tolist(),
            }
            if extra_grids and name in extra_grids:
                entry[name]["edges"] = edges.tolist()
    return {"values": ["intensity", "derivative_at_opacity_scale_one"], "parent_depths": rows}
