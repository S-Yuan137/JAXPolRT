"""Independent checks of the M23 cube angular and spatial reference."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad


def test_co_angular_cube_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_angular_control import central_chords, control, directional_volume
    from benchmarks.cats_co_camera import cube_transmission
    from benchmarks.cats_co_p0_control import volume_reference

    directions = np.array([[[1, 0, 0], [0, 0, -2]], [[2, -3, 5], [-5, 2, 3]]])
    result = control()
    json.dumps(result, allow_nan=False)
    np.testing.assert_allclose(list(result["continuum"]["normalized_weight_sums"].values()), 1, atol=1e-13, rtol=0)

    for depth, row in result["side_depths"].items():
        tau = float(depth)
        axis_mean = -np.expm1(-tau) / tau
        axis_exact = [axis_mean, np.exp(-tau) - axis_mean]

        d = np.abs(directions[1, 0]) / np.linalg.norm(directions[1, 0])
        a, b, c = d

        def density(t):
            x, y, z = 1 - t * d
            return a * y * z + b * z * x + c * x * y

        oblique_exact = [quad(lambda t: np.exp(-tau * t) * density(t), 0, 1 / d.max())[0],
                         quad(lambda t: -tau * t * np.exp(-tau * t) * density(t), 0, 1 / d.max())[0]]
        expected = [[axis_exact, axis_exact], [oblique_exact, oblique_exact]]
        np.testing.assert_allclose(directional_volume(directions, tau), expected, rtol=1e-13, atol=0)
        np.testing.assert_allclose(row["rules"]["4x4"]["unrotated"]["exact"], volume_reference(tau), rtol=1e-13, atol=0)

        for size in (4, 8):
            central = central_chords(directions, tau, size)
            np.testing.assert_allclose(central[0], [axis_exact, axis_exact], rtol=1e-13, atol=0)
            mean = cube_transmission(size, d, tau)[1]
            ds = 1e-3
            outer_left, left, right, outer_right = [cube_transmission(size, d, tau * (1 + i * ds))[1]
                                                    for i in (-2, -1, 1, 2)]
            slope = (outer_left - 8 * left + 8 * right - outer_right) / (12 * ds)
            np.testing.assert_allclose(central[1], [[mean, slope], [mean, slope]], rtol=2e-10, atol=0)

        for rule in row["rules"].values():
            for orientation in rule.values():
                for grid in orientation["grids"].values():
                    components = np.asarray(orientation["angular_component_percent"]) + grid["grid_component_percent"]
                    np.testing.assert_allclose(components, grid["total_component_percent"], rtol=0, atol=1e-13)

    # Independent thick-limit check. For isotropic unit directions the exact
    # moments of the symmetric polynomials in |d_i| give coefficients below.
    # At tau=40 the omitted tail starts at D>=1 and is below FP64 roundoff.
    tau = 40.
    terms = np.array([1.5 / tau, -4 / (np.pi * tau**2), 1.5 / (np.pi * tau**3)])
    limit = [terms.sum(), -terms @ np.arange(1, 4)]
    np.testing.assert_allclose(result["side_depths"]["40"]["continuum"], limit, rtol=2e-14, atol=0)
