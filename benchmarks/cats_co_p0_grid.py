"""Fixed M23 research meshes. All geometry is prepared once outside JIT."""

import numpy as np

from jaxpolrt import RayPaths
from jaxpolrt.nonlocal_transport import _TranslatedRayPaths


def _nodes(order):
    """Signed square-root probability coordinates for projected volume."""
    if order == 1:
        return np.array([0.]), np.array([1.])
    if order < 2 or order % 2:
        raise ValueError("use one central chord or a positive even spatial order")
    x, w = np.polynomial.legendre.leggauss(order // 2)
    z = (1 + x) / 2
    # Lower-tail probability p=z²/2, dp=z dz. Mirror across the centre.
    return np.r_[-z, z], np.tile(w * z / 2, 2)


def _trace(edges, index, center, width, direction, node):
    """Sample a chord uniformly in volume and compute its ordered upstream segments."""
    i, j = np.flatnonzero(direction)
    di, dj = direction[i], direction[j]
    a, b = abs(dj) * width[i], abs(di) * width[j]
    major, minor = np.maximum(a, b), np.minimum(a, b)
    # The transverse projection of a uniform rectangle is the sum of two
    # uniforms. Invert its triangular tails and flat central interval.
    q = np.where(major * node**2 < minor,
                 (major + minor) / 2 - np.sqrt(major * minor) * abs(node),
                 major * (1 - node**2) / 2) * np.sign(node)
    points = (center[i] - dj * q, center[j] + di * q)
    dims = (i, j)
    planes = [(point[:, None] - edges[d]) / direction[d] for point, d in zip(points, dims)]
    row = np.arange(index.shape[1])
    entry = np.minimum.reduce([t[row, index[d] + int(direction[d] < 0)] for d, t in zip(dims, planes)])
    exit_ = np.maximum.reduce([t[row, index[d] + int(direction[d] > 0)] for d, t in zip(dims, planes)])
    end = np.minimum.reduce([np.maximum(t[:, 0], t[:, -1]) for t in planes])
    times = np.sort(np.concatenate([t[:, 1:-1] for t in planes], axis=1), axis=1)
    times = np.clip(times, entry[:, None], end[:, None])
    times = np.column_stack([entry, times, end])
    ds = np.diff(times, axis=1)
    mid = (times[:, :-1] + times[:, 1:]) / 2
    indices = list(index[:, :, None])
    shape = tuple(len(edge) - 1 for edge in edges)
    for d, point in zip(dims, points):
        indices[d] = np.searchsorted(edges[d], point[:, None] - direction[d] * mid) - 1
    ids = np.ravel_multi_index(np.broadcast_arrays(*indices), shape, mode="clip")
    # Remove zero-length repeats at coincident crossings and pad at the tail.
    valid = ds > 0
    keep = int(valid.sum(axis=1).max())
    gather = np.argsort(~valid, axis=1, kind="stable")[:, :keep]
    ids = np.take_along_axis(ids, gather, axis=1)
    ds = np.take_along_axis(ds, gather, axis=1)
    # The solver integrates the full target chord. A ray may start off-centre.
    return np.column_stack([np.ravel_multi_index(index, shape), ids]).astype(np.int32), np.column_stack([(entry - exit_) / 2, ds])


def paths_for(edges, order, *, compact=False):
    """Expand the 16 M23 directions by a normalized within-cell volume rule.

    Each azimuth of this particular rule is cardinal. Hence exactly two
    components are nonzero and the remaining coordinate factors out.
    In compact mode trace one plane and translate it across the inactive
    axis in device tiles. The two possible copy counts must then agree.
    """
    edges = tuple(np.asarray(x, dtype=float) for x in edges)
    if len(edges) != 3 or any(x.ndim != 1 or x.size < 2 or not np.isfinite(x).all()
                              or np.any(np.diff(x) <= 0) for x in edges):
        raise ValueError("expected three increasing edge vectors")
    shape = tuple(len(x) - 1 for x in edges)
    if compact and shape[0] != shape[1]:
        raise ValueError("compact M23 geometry needs equal x and y cell counts")
    nodes, weights = _nodes(order)
    rays, angles, products, strides = [], [], [], []
    for mu, polar_weight in zip(*np.polynomial.legendre.leggauss(4)):
        for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            a = np.sqrt(1 - mu**2)
            d = np.array([x * a, y * a, mu])
            inactive = int(x != 0)
            plane = list(shape)
            if compact:
                plane[inactive] = 1
            index = np.indices(plane).reshape(3, -1)
            width = [np.diff(edge)[ix] for ix, edge in zip(index, edges)]
            center = [edge[ix] + dx / 2 for ix, edge, dx in zip(index, edges, width)]
            for node, w in zip(nodes, weights):
                angles.append(d)
                products.append(w * polar_weight / 8)
                ids, ds = _trace(edges, index, center, width, d, node)
                if compact:
                    strides.append(np.prod(shape[inactive + 1:]))
                    permutation = np.argsort(np.count_nonzero(ds, axis=1), kind="stable")
                    ids, ds = ids[permutation], ds[permutation]
                rays.append((ids, ds))
    segments = max(ids.shape[1] for ids, _ in rays)
    paths = RayPaths(*(np.stack([np.pad(x, ((0, 0), (0, segments - x.shape[1]))) for x in group])
                       for group in zip(*rays)))
    if compact:
        paths = _TranslatedRayPaths(*paths, np.asarray(strides, dtype=np.int32))
    return np.stack(angles), np.array(products), paths
