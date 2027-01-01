"""Angular and spatial errors for monochromatic absorption in a unit cube."""

import numpy as np
from scipy.special import exprel, hyp1f1

_RULES = ((4, 4), (6, 8), (8, 12), (12, 16))
_GRIDS = (4, 8)
_DEPTHS = (1, 10, 40)
_SECTOR_ORDERS = (24, 48)
_CHECK_RTOL = 1e-12
_ROTATION_RADIANS = (0.37, 0.61)


def _abs_unit(directions):
    directions = np.abs(np.asarray(directions, dtype=float))
    return directions / np.linalg.norm(directions, axis=-1, keepdims=True)


def directional_volume(directions, tau):
    """Exact spatial transmission and opacity-scale derivative at s=1 for each ray."""
    d = _abs_unit(directions)
    cutoff = 1 / d.max(axis=-1)
    a, b, c = np.moveaxis(d * cutoff[..., None], -1, 0)
    # For q=D/cutoff, differentiate the survival probability (1-aq)(1-bq)(1-cq).
    coefficients = np.stack((a + b + c, -2 * (a * b + b * c + c * a), 3 * a * b * c), axis=-1)
    depth = tau * cutoff[..., None]
    # Integrals of q**j exp(-depth*q) over [0,1]. The scaled form includes tau=0.
    powers = np.arange(1, 5)
    integrals = hyp1f1(powers, powers + 1, -depth) / powers
    mean = (coefficients * integrals[..., :3]).sum(axis=-1)
    slope = -(coefficients * integrals[..., 1:] * depth).sum(axis=-1)
    return np.stack((mean, slope), axis=-1)


def central_chords(directions, tau, size):
    """Mean over full centre-crossing chords, weighted by cubic voxel volume."""
    d = _abs_unit(directions)
    centers = (np.arange(size) + 0.5) / size
    points = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), axis=-1).reshape(-1, 3)
    components = d[..., None, :]
    distances = np.full(d.shape[:-1] + points.shape, np.inf)
    np.divide(points, components, out=distances, where=components > 0)
    # Sign changes only permute the equally weighted centres.
    chord = tau / (size * d.max(axis=-1, keepdims=True))
    upstream = tau * distances.min(axis=-1) - chord / 2
    attenuation = np.exp(-upstream)
    mean = attenuation * exprel(-chord)
    slope = -upstream * mean - attenuation * chord * hyp1f1(2, 3, -chord) / 2
    return np.stack((mean.mean(axis=-1), slope.mean(axis=-1)), axis=-1)


def angular_rule(polar_order, azimuth_count):
    """Production polar/azimuth directions and weights normalized to a sphere mean."""
    mu, mu_weights = np.polynomial.legendre.leggauss(polar_order)
    phi = np.arange(azimuth_count) * (2 * np.pi / azimuth_count)
    radius = np.sqrt(1 - mu[:, None] ** 2)
    rays = np.stack((radius * np.cos(phi), radius * np.sin(phi),
                     np.broadcast_to(mu[:, None], (polar_order, azimuth_count))), axis=-1)
    return rays.reshape(-1, 3), np.repeat(mu_weights, azimuth_count) / (2 * azimuth_count)


def _rotated(directions):
    cos_x, cos_y = np.cos(_ROTATION_RADIANS)
    sin_x, sin_y = np.sin(_ROTATION_RADIANS)
    rx = np.array(((1, 0, 0), (0, cos_x, -sin_x), (0, sin_x, cos_x)))
    ry = np.array(((cos_y, 0, sin_y), (0, 1, 0), (-sin_y, 0, cos_y)))
    return directions @ (ry @ rx).T


def _sector_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes = (1 + nodes) / 2
    weights = weights / 2
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    raw = np.stack((np.ones_like(u), u, u * v), axis=-1)
    radius = np.linalg.norm(raw, axis=-1)
    # Forty-eight sign and permutation copies of x >= y >= z >= 0.
    normalized = (48 / (4 * np.pi)) * np.outer(weights, weights) * u / radius**3
    return raw / radius[..., None], normalized


def _percent(value, reference):
    return 100 * (value - reference) / reference


def control():
    """Report angular and grid errors using matched angular and continuous references."""
    rows = {str(depth): {"rules": {}} for depth in _DEPTHS}
    weight_sums = {}
    for order in _SECTOR_ORDERS:
        rays, weights = _sector_rule(order)
        weight_sums[str(order)] = float(weights.sum())
        if not np.isclose(weights.sum(), 1, rtol=0, atol=_CHECK_RTOL):
            raise RuntimeError(f"order-{order} sphere weights do not sum to one")
        for depth in _DEPTHS:
            rows[str(depth)][f"continuum_order_{order}"] = (
                weights.ravel() @ directional_volume(rays, depth).reshape(-1, 2)
            ).tolist()

    coarse_order, fine_order = _SECTOR_ORDERS
    for depth in _DEPTHS:
        row = rows[str(depth)]
        coarse = np.asarray(row[f"continuum_order_{coarse_order}"])
        continuum = np.asarray(row.pop(f"continuum_order_{fine_order}"))
        if not np.allclose(coarse, continuum, rtol=_CHECK_RTOL, atol=0):
            raise RuntimeError(f"sphere integration orders disagree at side depth {depth}")
        row["continuum"] = continuum.tolist()
        row["continuum_order_error_percent"] = np.abs(_percent(coarse, continuum)).tolist()

    for polar, azimuth in _RULES:
        rays, weights = angular_rule(polar, azimuth)
        for name, directions in (("unrotated", rays), ("rotated", _rotated(rays))):
            for depth in _DEPTHS:
                row = rows[str(depth)]
                continuum = np.asarray(row["continuum"])
                entries = row["rules"].setdefault(f"{polar}x{azimuth}", {})
                exact = weights @ directional_volume(directions, depth)
                angular = _percent(exact, continuum)
                grids = {}
                entries[name] = {"exact": exact.tolist(), "angular_error_percent": np.abs(angular).tolist(),
                                 "angular_component_percent": angular.tolist(), "grids": grids}
                for size in _GRIDS:
                    central = weights @ central_chords(directions, depth, size)
                    spatial = 100 * (central - exact) / continuum
                    total = _percent(central, continuum)
                    grids[str(size)] = {"central": central.tolist(),
                                        "grid_error_percent": np.abs(_percent(central, exact)).tolist(),
                                        "total_error_percent": np.abs(total).tolist(),
                                        "grid_component_percent": spatial.tolist(),
                                        "total_component_percent": total.tolist()}
    return {
        "values": ["transmission", "derivative_at_opacity_scale_one"],
        "rotation": {"axes_in_order": ["x", "y"], "radians": list(_ROTATION_RADIANS)},
        "continuum": {"orders": list(_SECTOR_ORDERS), "normalized_weight_sums": weight_sums,
                      "check_relative_tolerance": _CHECK_RTOL},
        "definitions": {
            "exact": "Continuous spatial mean for the specified finite angular rule.",
            "central": "Voxel-volume-weighted mean of full central chords for that rule.",
            "angular_error_percent": "100 * abs((exact - continuum) / continuum)",
            "grid_error_percent": "100 * abs((central - exact) / exact)",
            "total_error_percent": "100 * abs((central - continuum) / continuum)",
            "angular_component_percent": "100 * (exact - continuum) / continuum",
            "grid_component_percent": "100 * (central - exact) / continuum",
            "total_component_percent": "100 * (central - continuum) / continuum",
        },
        "side_depths": rows,
    }
