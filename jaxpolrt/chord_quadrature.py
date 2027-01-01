"""Positive within-cell chord quadrature for open, uniform Cartesian grids."""

from math import prod
from operator import index

import numpy as np

from .cartesian_rays import RayPaths, _grid
from .streamed_cartesian import _ChordRayTemplate, _GroupedChordRayTemplate


_ChordPaths = _ChordRayTemplate | _GroupedChordRayTemplate
_EPS = np.finfo(np.float64).eps


def _unit_directions(directions):
    directions = np.asarray(directions, dtype=np.float64)
    if not np.all(np.isfinite(directions)):
        raise ValueError("directions must be finite")
    scale = np.max(np.abs(directions), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("directions must be nonzero")
    scaled = directions / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


def _quadrature(order):
    try:
        order = index(order)
    except TypeError as error:
        raise ValueError("spatial order must be a positive integer") from error
    if order < 1:
        raise ValueError("spatial order must be a positive integer")
    if order == 1:
        return np.array([0.5]), np.array([1.0])
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1) / 2, weights / 2


def _local_chords(spacing, direction, nodes, weights):
    # Reflect the cell so the direction runs from lower to upper faces.
    # Scale distances by the longest possible local chord to keep the
    # chart coordinates and their probability density dimensionless.
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        rates = np.abs(direction.astype(np.longdouble)) / spacing
        fastest = int(np.argmax(rates))
        scale = float(1 / rates[fastest])
        advance = np.asarray(rates / rates[fastest], dtype=np.float64)
    if not np.isfinite(scale) or scale / 2 <= 0:
        raise ValueError("maximum half-chord length must be representable in FP64")
    if nodes.size == 1:
        return (1 - advance)[None, :] / 2, np.array([scale]), weights, advance, scale

    entries, lengths, probabilities = [], [], []
    for incoming in np.flatnonzero(advance):
        for outgoing in np.flatnonzero(advance):
            if incoming == outgoing:
                continue
            free = 3 - incoming - outgoing
            transverse = nodes if advance[free] > 0 else np.array([0.5])
            transverse_weight = weights if advance[free] > 0 else np.array([1.0])
            position = np.zeros((nodes.size, transverse.size, 3))
            position[..., outgoing] = (1 - advance[outgoing] * nodes)[:, None]
            span = 1 - advance[free] * nodes
            position[..., free] = span[:, None] * transverse

            # For length s, the incoming face strip has width
            # advance[outgoing] ds. Multiply its projected area by the
            # chord length to get the probability of a uniform volume point.
            probability = advance[incoming] * advance[outgoing] * nodes * span * weights
            probabilities.append(np.outer(probability, transverse_weight).ravel())
            entries.append(position.reshape(-1, 3))
            lengths.append(np.repeat(scale * nodes, transverse.size))

    # An opposite-face chord has constant length. Only a fastest axis
    # can contribute positive face area, and a tie gives zero area.
    other = [axis for axis in range(3) if axis != fastest]
    spans = 1 - advance[other]
    if np.all(spans > 0):
        transverse = [nodes if advance[axis] > 0 else np.array([0.5]) for axis in other]
        transverse_weight = [weights if advance[axis] > 0 else np.array([1.0]) for axis in other]
        coords = np.meshgrid(*(span * node for span, node in zip(spans, transverse, strict=True)), indexing="ij")
        position = np.zeros((coords[0].size, 3))
        position[:, other] = np.stack([coord.ravel() for coord in coords], axis=-1)
        entries.append(position)
        lengths.append(np.full(position.shape[0], scale))
        probabilities.append((spans.prod() * np.outer(*transverse_weight)).ravel())

    entry = np.concatenate(entries)
    length = np.concatenate(lengths)
    probability = np.concatenate(probabilities)
    # An underflowed chart has no representable weight. Retain every
    # positive weight and confirm total probability without rescaling it.
    live = probability > 0
    if not np.isclose(probability.sum(), 1, rtol=0, atol=32 * _EPS):
        raise RuntimeError("within-cell chord probabilities do not sum to one")
    if np.any(length[live] / 2 <= 0):
        raise ValueError("local half-chord lengths must be representable in FP64")
    return entry[live], length[live], probability[live], advance, scale


def chord_rule(spacing, direction, order):
    """Return local XYZ entry fractions, full lengths, and volume probabilities.

    Order one uses the centre-crossing chord. Higher orders integrate the
    positive face-pair charts with Gauss–Legendre nodes. The length average
    along each chord is handled by the transport solver. A parallel axis
    has no effect on the ray's cell sequence and is sampled at its midpoint.
    """
    _, spacing = _grid((1, 1, 1), spacing)
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (3,):
        raise ValueError("direction must be an XYZ vector")
    entry, length, probability, _, _ = _local_chords(spacing, _unit_directions(direction), *_quadrature(order))
    return np.where(direction < 0, 1 - entry, entry), length, probability


def _upstream_template(shape, entry, advance, half_chord):
    """Trace the longest upstream path in reflected cell coordinates."""
    cell_offset = np.zeros(3, dtype=np.intp)
    moving = advance > 0
    times = np.full(3, np.inf)
    offsets, crossings = [], [0.0]
    with np.errstate(over="ignore"):
        while np.all(cell_offset < shape):
            np.divide(entry + cell_offset, advance, out=times, where=moving)
            crossing = times.min()
            if crossing > crossings[-1]:
                offsets.append(cell_offset.copy())
                crossings.append(crossing)
            # Include the local half chord in the roundoff scale. A corner
            # hit at the entry face can have a tiny nonzero time on one axis.
            cell_offset += times <= crossing + 8 * _EPS * (crossing + half_chord)
    return np.asarray(offsets, dtype=np.intp).reshape(-1, 3), np.asarray(crossings)


def _place_template(shape, direction, advance, scale, entry, full_length, template, cell_index, length):
    offsets, crossings = template
    n_cells = cell_index.shape[0]
    cell_index[:, 0] = np.arange(n_cells)
    length[:, 0] = full_length / 2
    if offsets.size == 0:
        return

    strides = np.asarray((shape[1] * shape[2], shape[2], 1))
    forward = direction > 0
    flat_offsets = offsets @ (strides * np.where(forward, -1, 1))
    moving = advance > 0
    ends = crossings[1:]
    segment_count = len(ends)
    block_size = max(1, 262_144 // segment_count)
    for start in range(0, n_cells, block_size):
        rows = np.arange(start, min(start + block_size, n_cells))
        cells = np.stack(np.unravel_index(rows, shape), axis=-1)
        upstream_cells = np.where(forward, cells, shape - 1 - cells)
        valid = np.all(offsets[None, :, :] <= upstream_cells[:, None, :], axis=-1)

        # A given target may leave the grid at any one of the coalesced
        # crossing faces. Use that target's own box exit for its last segment.
        with np.errstate(over="ignore"):
            exit_time = ((upstream_cells[:, moving] + entry[moving]) / advance[moving]).min(axis=-1)
        last = valid.sum(axis=-1) - 1
        live = np.flatnonzero(last >= 0)
        stops = np.broadcast_to(ends, valid.shape).copy()
        stops[live, last[live]] = exit_time[live]
        ds = np.where(valid, np.maximum(stops - crossings[:-1], 0) * scale, 0)
        length[rows, 1:segment_count + 1] = ds
        cell_index[rows, 1:segment_count + 1] = np.where(ds > 0, rows[:, None] + flat_offsets, 0)


def _pack_templates(rules, templates, n_segments, forward):
    n_rays = len(templates)
    offsets = np.zeros((n_rays, n_segments, 3), dtype=np.int32)
    near = np.zeros((n_rays, n_segments), dtype=np.float64)
    far = np.zeros_like(near)
    for ray, (steps, crossings) in enumerate(templates):
        count = len(steps)
        offsets[ray, :count] = steps
        near[ray, :count] = crossings[:-1]
        far[ray, :count] = crossings[1:]

    counts = [len(entries) for _, _, _, entries, _ in rules]
    entry = np.concatenate([entries for _, _, _, entries, _ in rules])
    advance = np.repeat([advance for _, advance, _, _, _ in rules], counts, axis=0)
    scale = np.repeat([scale for _, _, scale, _, _ in rules], counts)
    half_length = np.concatenate([lengths for _, _, _, _, lengths in rules]) / 2
    return _ChordRayTemplate(offsets, near, far, entry, advance, scale, half_length, forward)


def _group_templates(paths, probabilities):
    counts = np.array([len(probability) for probability in probabilities])
    n_directions, n_chords = len(counts), counts.max()
    flat_weights = np.concatenate(probabilities)
    if np.all(counts == n_chords):
        shape = (n_directions, n_chords)
        chords = _ChordRayTemplate(*(value.reshape(*shape, *value.shape[1:]) for value in paths))
        return _GroupedChordRayTemplate(chords, flat_weights.reshape(shape))

    # A fixed chord axis supports scans with JIT and reverse-mode AD.
    # Padding repeats valid geometry but has zero quadrature probability.
    starts = np.cumsum(counts) - counts
    rank = np.arange(n_chords)[None, :]
    live = rank < counts[:, None]
    rows = starts[:, None] + np.where(live, rank, 0)
    chords = _ChordRayTemplate(*(value[rows] for value in paths))
    return _GroupedChordRayTemplate(chords, np.where(live, flat_weights[rows], 0))


def _paths_for(shape, spacing, directions, weights, order, *, compact=False, grouped=False):
    """Expand an angular rule into volume-weighted chords.

    Returned directions are unit vectors. Each angle's input weight is
    distributed according to its chord probabilities without normalization.
    With compact storage, retain one upstream offset sequence per chord
    for translation to XYZ targets in transport tiles. The explicit result
    stores one path per chord and target, with targets flattened in C order.
    Its first segment holds half of the local chord length. The remaining
    segments run upstream from the target's entry face, nearest first,
    with zero padding.

    With ``compact=True, grouped=True``, keep the original angular rule.
    Store each direction's chord probabilities separately to share spectral
    profiles between all chords of the same direction.
    """
    if grouped and not compact:
        raise ValueError("grouped chords require compact paths")
    shape, spacing = _grid(shape, spacing)
    n_cells = prod(shape)
    if n_cells > np.iinfo(np.int32).max:
        raise ValueError("grid is too large for FP64/int32 paths")
    shape = np.asarray(shape, dtype=np.intp)
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(shape * spacing)):
            raise ValueError("grid extent must be finite")
    directions = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    weights = np.atleast_1d(np.asarray(weights, dtype=np.float64))
    if directions.ndim != 2 or not directions.size or directions.shape[1] != 3:
        raise ValueError("directions must have shape (n_angles, 3)")
    if weights.shape != (directions.shape[0],) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("each direction must have a positive finite weight")
    directions = _unit_directions(directions)
    nodes, quadrature_weights = _quadrature(order)

    probabilities, rules, templates = [], [], []
    for direction in directions:
        entries, lengths, probability, advance, scale = _local_chords(spacing, direction, nodes, quadrature_weights)
        rules.append((direction, advance, scale, entries, lengths))
        probabilities.append(probability)
        templates.extend(
            _upstream_template(shape, entry, advance, (chord / scale) / 2)
            for entry, chord in zip(entries, lengths, strict=True)
        )

    expanded_weights = np.concatenate([weight * probability for weight, probability in zip(weights, probabilities, strict=True)])
    if not np.all(expanded_weights > 0) or not np.isfinite(expanded_weights.sum()):
        raise ValueError("expanded angular weights and their sum must be positive and finite")
    counts = [len(probability) for probability in probabilities]
    n_segments = max(len(crossings) for _, crossings in templates)
    if compact:
        paths = _pack_templates(rules, templates, max(1, n_segments - 1), np.repeat(directions > 0, counts, axis=0))
        if grouped:
            return directions, weights, _group_templates(paths, probabilities)
        expanded_directions = np.repeat(directions, counts, axis=0)
        return expanded_directions, expanded_weights, paths
    ray_shape = (expanded_weights.size, n_cells, n_segments)
    cell_index = np.zeros(ray_shape, dtype=np.int32)
    length = np.zeros(ray_shape, dtype=np.float64)
    r = 0
    for direction, advance, scale, entries, lengths in rules:
        for entry, full_length in zip(entries, lengths, strict=True):
            _place_template(shape, direction, advance, scale, entry, full_length, templates[r], cell_index[r], length[r])
            r += 1
    return np.repeat(directions, counts, axis=0), expanded_weights, RayPaths(cell_index, length)


def prepare_chord_quadrature(
    shape, cell_size_m, directions, angle_weights, *, order: int, layout: str = "compact",
) -> tuple[np.ndarray, np.ndarray, _ChordPaths]:
    """Prepare open uniform XYZ geometry outside JIT for solve_nonlocal_cartesian.

    Return (directions, angle_weights, paths). Pass all three together instead
    of cell_size_m. Input directions are photon travel vectors, normalized on
    the host. Weights are positive and spacing is in metres. Compact expands
    the angular rule over chords. Grouped shares each direction's profiles.
    The two layouts use identical positive volume quadrature. Rebuild when
    grid, angular rule or order changes. Order one uses central chords.
    """
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or not 1 <= order <= 6:
        raise ValueError("order must be an integer from 1 through 6")
    if not isinstance(layout, str) or layout not in ("compact", "grouped") or (layout == "grouped" and order == 1):
        raise ValueError("use compact or grouped layout, with grouped requiring order >= 2")
    return _paths_for(shape, cell_size_m, directions, angle_weights, order, compact=True, grouped=layout == "grouped")
