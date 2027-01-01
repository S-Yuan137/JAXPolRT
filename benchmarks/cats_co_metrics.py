"""Fixed-aperture CO map comparisons for M23.

Maps have axes (LOS, line, camera x, camera y) for −x, −y, −z and CO(1–0),
CO(2–1). W is the integral of background-subtracted I_nu over velocity in m/s.
"""

import numpy as np


def area_average(maps, pixels_per_side):
    """Average aligned, equal-area pixels over the same physical aperture."""
    maps = np.asarray(maps)
    n = pixels_per_side
    if maps.ndim != 4 or maps.shape[:2] != (3, 2) or maps.shape[-2] != maps.shape[-1]:
        raise ValueError("expected CO maps with shape (3, 2, N, N)")
    if n <= 0 or maps.shape[-1] == 0 or maps.shape[-1] % n:
        raise ValueError("each grid must contain whole blocks of the common sky pixels")
    if maps.dtype.kind not in "fiu" or not np.isfinite(maps).all():
        raise ValueError("CO maps must be finite and real")
    block = maps.shape[-1] // n
    return maps.reshape(3, 2, n, block, n, block).mean(axis=(3, 5), dtype=np.float64)


def compare(w_before, w_after, dw_before, dw_after, *, anchor):
    """Compare two solves with the same W anchor for every pair in a series.

    The response dW/ds uses a dimensionless CO abundance multiplier s.
    Relative changes use the earlier solution as denominator. The fixed mask
    selects |W_anchor| >= 1% of each anchor map's peak. Report absolute errors
    elsewhere. A vanishing denominator on the selected pixels invalidates the
    comparison. Every selected pixel contributes to its map's percentile.
    """
    if np.shape(w_before) != np.shape(dw_before) or np.shape(w_after) != np.shape(dw_after):
        raise ValueError("each response must match its W grid")
    n = min(np.shape(x)[-1] for x in (w_before, w_after, anchor))
    before, after, db, da, fixed = (
        area_average(x, n) for x in (w_before, w_after, dw_before, dw_after, anchor)
    )
    anchor_peak = np.max(np.abs(fixed), axis=(-2, -1), keepdims=True)
    bright = np.abs(fixed) >= 0.01 * anchor_peak
    mean = before.mean(axis=(-2, -1))
    response_peak = np.max(np.abs(db), axis=(-2, -1))
    if np.any(anchor_peak == 0) or np.any(response_peak == 0):
        raise ValueError("CO anchor and initial response must each have a nonzero peak per map")
    floor = np.finfo(float).eps * np.max(np.abs(before), axis=(-2, -1))
    if np.any(np.abs(mean) <= floor) or np.any(bright & (np.abs(before) <= floor[..., None, None])):
        raise ValueError("unresolved baseline mean or bright pixel in CO comparison")

    difference = after - before
    mean_relative = difference.mean(axis=(-2, -1)) / mean
    response_relative = np.max(np.abs(da - db), axis=(-2, -1)) / response_peak
    p95 = np.empty_like(mean)
    dark = np.full(mean.shape, None)
    for index in np.ndindex(mean.shape):
        mask = bright[index]
        absolute = np.abs(difference[index])
        p95[index] = np.percentile(absolute[mask] / np.abs(before[index][mask]), 95)
        if not mask.all():
            dark[index] = float(absolute[~mask].max())

    return {
        "pixels_per_side": n,
        "mean_relative": mean_relative.tolist(),
        "bright_pixels": bright.sum(axis=(-2, -1)).tolist(),
        "bright_p95_relative": p95.tolist(),
        "dark_max_absolute": dark.tolist(),
        "response_relative": response_relative.tolist(),
        "max_mean_relative": float(np.max(np.abs(mean_relative))),
        "max_bright_p95_relative": float(p95.max()),
        "max_dark_absolute": max((v for v in dark.flat if v is not None), default=None),
        "max_response_relative": float(response_relative.max()),
    }
