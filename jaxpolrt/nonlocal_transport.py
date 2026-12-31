"""Discrete-ordinate molecular line transport along Cartesian cell chords."""

from math import prod
from typing import NamedTuple

from jax import checkpoint, lax, shard_map, tree, vmap
from jax.sharding import NamedSharding, PartitionSpec as P
import jax.numpy as jnp

from ._parallel import angular_sum
from ._velocity import projected_variance
from .cartesian_rays import RayPaths
from .rayleigh_slab import _exponential_integrals
from .streamed_cartesian import (
    _ChordRayTemplate, _GroupedChordRayTemplate, chord_ray_block_from_template,
    map_sharded_chords, volume_ray_block_from_template, volume_ray_template,
)


class _TranslatedRayPaths(NamedTuple):
    """One plane of explicit rays per angle, repeated along a zero direction cosine.

    Indices are flattened XYZ IDs in copy zero. The first segment identifies
    the target, so rows can be grouped by upstream length. Only geometry is
    repeated. Different copies still use their own material and populations.
    """

    cell_index: jnp.ndarray
    length: jnp.ndarray
    stride: jnp.ndarray

    def valid(self, shape, angles):
        n = prod(shape)
        copies = n // self.cell_index.shape[1]
        stride = jnp.asarray(self.stride)
        if stride.shape != (len(angles),) or not jnp.issubdtype(stride.dtype, jnp.integer):
            raise ValueError("expected one integer translation stride per angle")
        allowed = jnp.zeros_like(stride, dtype=bool)
        for d, size in enumerate(shape):
            if size == copies:
                allowed |= (angles[:, d] == 0) & (stride == prod(shape[d + 1:]))
        # All active segments lie in plane zero. Its targets form a
        # permutation. These two checks also guarantee translated indices
        # are in range and the inverse scatter has unique targets.
        safe = jnp.where(allowed, stride, 1)
        first_plane = (self.cell_index // safe[:, None, None]) % copies == 0
        ordered = jnp.sort(self.cell_index[:, :, 0], axis=1)
        return (jnp.all(allowed) & jnp.all(first_plane | (self.length == 0))
                & jnp.all(jnp.diff(ordered, axis=1) > 0))


def _attenuation(tau):
    """Transmission and its cell mean for a passive chord, including the vacuum limit."""
    # Keep the beam and its derivative even when 1 - transmission rounds
    # to one. For small depths use (1 + exp(-tau)) / (tau * coth(tau/2)).
    # The denominator is even, with limit 2. Its series needs only half
    # as many Horner steps as the direct expansion of the mean.
    transmission = jnp.exp(-tau)
    small = tau < 0.25
    x = jnp.where(small, tau, 0)
    z = x * x
    # Coefficients 2 B_{2k} / (2k)!. First omitted denominator term at
    # 1/4 is below 1.1e-19 in FP64 and 2.6e-11 in FP32.
    coefficients = (1 / 6, -1 / 360, 1 / 15120, -1 / 604800, 1 / 23950080, -691 / 653837184000)
    polynomial = 0.
    for coefficient in reversed(coefficients if tau.dtype == jnp.float64 else coefficients[:3]):
        polynomial = coefficient + z * polynomial
    numerator = 1 + jnp.where(small, transmission, -transmission)
    denominator = jnp.where(small, 2 + z * polynomial, tau)
    return transmission, numerator / denominator


def _chord_mean(incoming, chord, alpha, source, weights, total_occupation):
    """Spectrally average the target cell or its two ALI coefficients."""
    escape, response = _exponential_integrals(chord * alpha)
    remote = escape * incoming
    if total_occupation:
        return jnp.sum(weights * (remote + response * chord * source), axis=-1)
    return jnp.stack((jnp.sum(weights * escape, axis=-1), jnp.sum(weights * remote, axis=-1)), axis=-1)


def _upstream_order(shape, template):
    """Batch cells with similar ray lengths so empty tail steps can be skipped."""
    # The first upstream face fixes the length. This key only orders targets.
    # The actual chords still come from the same fixed-geometry DDA template.
    if isinstance(template, _GroupedChordRayTemplate):
        # All chords of a direction share the reflected axes and advance.
        # The componentwise maximum entry bounds their upstream distances
        # from above. Use it only as a shared sort key, never as a ray.
        chords = template.chords
        template = tree.map(lambda x: x[0], chords)._replace(entry=jnp.max(chords.entry, axis=0))

    def distance(axis):
        i = jnp.arange(shape[axis])
        if isinstance(template, _ChordRayTemplate):
            # Measure from the entry point, in the reflected coordinates
            # of chord_ray_block_from_template. Zero advance never exits.
            forward = template.forward[axis]
            speed = template.advance[axis]
            upstream = jnp.where(forward, i, shape[axis] - 1 - i)
            offset = upstream + template.entry[axis]
        else:
            direction = template.direction[axis]
            speed = jnp.abs(direction)
            widths = jnp.where(direction > 0, i, shape[axis] - 1 - i) + 0.5
            offset = widths * template.spacing[axis]
        length = offset / jnp.where(speed > 0, speed, 1)
        return jnp.where(speed > 0, length, jnp.inf)

    plane = jnp.minimum(distance(0)[:, None], distance(1)[None, :])
    depth = jnp.minimum(plane[..., None], distance(2))
    # A compact offset can fit in fewer bits than a flattened target ID.
    dtype = jnp.int64 if prod(shape) > jnp.iinfo(jnp.int32).max else jnp.int32
    return jnp.argsort(depth.ravel()).astype(dtype)


def _ray_tile_shape(n_cells, n_chords, ray_batch_size):
    """Each target/chord pair occupies one lane in the propagation scan."""
    chords = min(4, n_chords, ray_batch_size)
    return min(n_cells, ray_batch_size // chords), chords


def cartesian_excitation_transport(
    channels, directions, angular_weights, paths, width, velocity, variance, line_density, background,
    *, active_profiles, ray_batch_size, spectral_batch_size, grid_shape=None, cell_size_m=None,
    axis_rule=False, angle_mesh=None, cell_mesh=None,
):
    """Build the line transport operator and unnormalized profile coverage.

    The material axes are flattened XYZ cells and transitions. ``line_density``
    is n_mol A (c/nu)^3/(8 pi). A unit-integral profile in velocity units
    multiplies this factor to give the linear coefficients per metre for
    transfer in photon occupation. Angular directions follow photon travel.
    Paths start at the target chord midpoint and run upstream, with the
    target's half chord as their first segment. Prepared quadrature chords
    may share upstream geometry across target cells.
    The coverage extrema use the cells selected by ``active_profiles``.

    ``exchange(upper_fraction, population_difference)`` returns the mean
    transmission of the full target chord and the incident contribution to
    its mean occupation. These quantities give the exact diagonal elimination
    of local spontaneous emission in the statistical equilibrium equation.
    Request the total mean occupation separately with ``total_occupation=True``.
    """
    n_cells, n_lines = line_density.shape
    translated = isinstance(paths, _TranslatedRayPaths)
    chord_template = isinstance(paths, _ChordRayTemplate)
    grouped = isinstance(paths, _GroupedChordRayTemplate)
    n_tiles = (channels.size + spectral_batch_size - 1) // spectral_batch_size
    n_channels = (channels.size + n_tiles - 1) // n_tiles
    spectral_padding = (-channels.size) % n_channels
    chord_count = paths.probabilities.shape[1] if grouped else 1
    batch, chord_batch = _ray_tile_shape(n_cells, chord_count, ray_batch_size)
    padding = (-n_cells) % batch
    normal = jnp.sqrt(jnp.asarray(2 * jnp.pi, dtype=width.dtype))
    angular_weights = angular_weights / jnp.sum(angular_weights)
    half_steps = jnp.diff(channels) / 2
    spectral_weights = jnp.concatenate((half_steps[:1], half_steps[:-1] + half_steps[1:], half_steps[-1:]))
    if n_tiles > 1:
        spectral_tiles = (
            jnp.pad(channels, (0, spectral_padding), mode="edge").reshape(-1, n_channels),
            jnp.pad(spectral_weights, (0, spectral_padding)).reshape(-1, n_channels),
        )
    targets = jnp.minimum(jnp.arange(n_cells + padding), n_cells - 1).reshape(-1, batch)
    geometry = paths if paths is not None else vmap(
        lambda direction: volume_ray_template(grid_shape, cell_size_m, direction),
    )(directions)
    resolved_geometry = True
    if paths is None:
        lengths = geometry.length.astype(width.dtype)
        # Match the explicit-path acceptance checks after the material cast.
        resolved_geometry = jnp.all(jnp.isfinite(lengths)) & jnp.all(lengths[:, 0] > 0)

    def kinematics(direction):
        projected = velocity @ direction
        if variance is None:
            return projected, width
        sigma = jnp.sqrt(width**2 + projected_variance(variance, direction, full=variance.ndim == 3))
        return projected, sigma

    def profile_for(projected, sigma, velocity_samples):
        offset = (velocity_samples - projected[:, None]) / sigma[:, None]
        return jnp.exp(-0.5 * offset**2) / (normal * sigma[:, None])

    def profile_area(projected, sigma):
        if n_tiles == 1:
            return jnp.sum(profile_for(projected, sigma, channels) * spectral_weights, axis=-1)

        def integrate_profile(accumulated, tile):
            samples, weights = tile
            return accumulated + jnp.sum(profile_for(projected, sigma, samples) * weights, axis=-1), None

        # A captured width can carry the outer Auto layout. Create the scan
        # carry in the current context, including inside a manual angle map.
        return lax.scan(checkpoint(integrate_profile), jnp.zeros(width.shape, dtype=width.dtype), spectral_tiles)[0]

    def profile_range(extrema, direction):
        area = profile_area(*kinematics(direction))
        lower, upper = extrema
        area_min = jnp.min(jnp.where(active_profiles, area, jnp.inf))
        area_max = jnp.max(jnp.where(active_profiles, area, 0))
        return (jnp.minimum(lower, area_min), jnp.maximum(upper, area_max)), None

    (minimum_coverage, maximum_coverage), _ = lax.scan(
        checkpoint(profile_range),
        (jnp.asarray(jnp.inf, dtype=width.dtype), jnp.asarray(0., dtype=width.dtype)),
        directions,
    )
    has_profiles = jnp.any(active_profiles)
    minimum_coverage = jnp.where(has_profiles, minimum_coverage, 1)
    maximum_coverage = jnp.where(has_profiles, maximum_coverage, 1)

    def exchange(upper_fraction, population_difference, *, total_occupation=False):
        # Clip trial inversions; at zero net extinction retain the
        # one-sided derivative of the passive transport solution.
        extinction = line_density * jnp.where(population_difference >= 0, population_difference, 0)
        emission = line_density * upper_fraction
        products = () if total_occupation else (2,)

        def integrate_angle(accumulated, angular_data):
            weight, (direction, angle_geometry) = angular_data
            projected, sigma = kinematics(direction)
            order = None
            if translated:
                copies = n_cells // angle_geometry.length.shape[0]
                shifts = jnp.arange(copies, dtype=angle_geometry.cell_index.dtype) * angle_geometry.stride
                order = (angle_geometry.cell_index[:, :1] + shifts).reshape(-1)
            elif cell_mesh is None and (paths is None or chord_template or grouped) and not axis_rule and 1 < batch < n_cells:
                order = _upstream_order(grid_shape, angle_geometry)

            if n_tiles > 1:
                area = profile_area(projected, sigma)
                normalizer = jnp.where(area > 0, area, 1)[:, None]

                def integrate_spectrum(spectrum, tile):
                    samples, weights = tile
                    profile = profile_for(projected, sigma, samples)
                    mean = integrate_channel_block(profile, weights, normalizer, angle_geometry, order)
                    return spectrum + mean, None

                means, _ = lax.scan(checkpoint(integrate_spectrum), jnp.zeros_like(accumulated), spectral_tiles)
            else:
                profile = profile_for(projected, sigma, channels)
                area = jnp.sum(profile * spectral_weights, axis=-1, keepdims=True)
                means = integrate_channel_block(
                    profile, spectral_weights, jnp.where(area > 0, area, 1), angle_geometry, order,
                )
            if order is not None:
                # Invert the permutation after the padded rows have been dropped.
                return accumulated.at[order].add(weight * means, unique_indices=True), None
            return accumulated + weight * means, None

        def integrate_channel_block(profile, quadrature, normalizer, angle_geometry, order):
            if axis_rule:
                return _integrate_axis(
                    grid_shape, angle_geometry, batch, profile, quadrature, normalizer,
                    extinction, emission, background, total_occupation=total_occupation, cell_mesh=cell_mesh,
                )

            def integrate_cells(ray_paths, target, profile=profile, normalizer=normalizer,
                                extinction=extinction, emission=emission):
                cell, length = ray_paths
                target_profile = profile[target]
                chord = (2 * length[:, :1]) * target_profile
                weights = (target_profile * quadrature) / normalizer[target]

                def integrate_line(coefficients):
                    alpha, source, incident = coefficients

                    def propagate(incoming, segment):
                        index, distance = segment
                        # Padding indices are arbitrary, including sentinels.
                        active = distance > 0

                        def through(values):
                            incoming, index = values
                            index = jnp.where(active, index, 0)
                            path = jnp.where(active, distance, 0)[:, None] * profile[index]
                            tau = path * alpha[index, None]
                            emit = path * source[index, None]
                            transmission, mean_transmission = _attenuation(tau)
                            return transmission * incoming + mean_transmission * emit

                        values = (incoming, index)
                        if paths is None or translated or chord_template or grouped:
                            # Fixed-size templates can contain many empty tail steps.
                            return lax.cond(jnp.any(active), through, lambda pair: pair[0], values), None
                        return through(values), None

                    incoming, _ = lax.scan(
                        checkpoint(propagate),
                        jnp.broadcast_to(incident, (target.size, n_channels)),
                        (cell[:, 1:].T, length[:, 1:].T),
                        reverse=True,
                    )
                    return _chord_mean(incoming, chord, alpha[target, None], source[target, None],
                                       weights, total_occupation)

                return lax.map(checkpoint(integrate_line), (extinction.T, emission.T, background)).swapaxes(0, 1)

            if cell_mesh is not None:
                fields = (profile, normalizer, extinction, emission)
                return map_sharded_chords(grid_shape, angle_geometry, ray_batch_size, fields, integrate_cells, cell_mesh)

            if grouped:
                # Pack a small group of chords into the ray axis. This
                # shares the profile tile without keeping all chord states.
                missing = -chord_count % chord_batch

                def blocks_for_chords(values):
                    pad = ((0, missing),) + ((0, 0),) * (values.ndim - 1)
                    return jnp.pad(values, pad, mode="edge").reshape(-1, chord_batch, *values.shape[1:])

                chord_blocks = tree.map(blocks_for_chords, angle_geometry.chords)
                probabilities = jnp.pad(angle_geometry.probabilities, (0, missing)).reshape(-1, chord_batch)

                def integrate_block(target):
                    tiled_targets = jnp.broadcast_to(target, (chord_batch, batch)).reshape(-1)

                    def integrate_chords(accumulated, tile):
                        chords, probability = tile
                        rays = vmap(lambda chord: chord_ray_block_from_template(
                            grid_shape, chord, target, batch, width.dtype,
                        ))(chords)
                        rays = RayPaths(*(values.reshape(chord_batch * batch, -1) for values in rays))
                        means = integrate_cells(rays, tiled_targets).reshape(chord_batch, batch, n_lines, *products)
                        weights = probability.reshape((chord_batch,) + (1,) * (means.ndim - 1))
                        return accumulated + jnp.sum(weights * means, axis=0), None

                    return lax.scan(
                        checkpoint(integrate_chords), jnp.zeros((batch, n_lines, *products), dtype=width.dtype),
                        (chord_blocks, probabilities),
                    )[0]

                blocks = targets if order is None else order[targets]
            elif translated:
                copies = n_cells // angle_geometry.length.shape[0]

                def integrate_block(rows):
                    # Expand only this tile. Never form (angles, cells, segments).
                    plane = rows // copies
                    shift = (rows % copies)[:, None] * angle_geometry.stride
                    rays = RayPaths(angle_geometry.cell_index[plane] + shift, angle_geometry.length[plane])
                    return integrate_cells(rays, order[rows])

                blocks = targets
            elif paths is None or chord_template:
                def integrate_block(target):
                    if chord_template:
                        rays = chord_ray_block_from_template(
                            grid_shape, angle_geometry, target, batch, width.dtype,
                        )
                    else:
                        rays = volume_ray_block_from_template(grid_shape, angle_geometry, target, batch, width.dtype)
                    return integrate_cells(rays, target)

                blocks = targets if order is None else order[targets]
            else:
                def integrate_block(block):
                    cell, length, target = block
                    return integrate_cells(RayPaths(cell, length), target)

                segments = angle_geometry.length.shape[-1]
                blocks = (*[jnp.pad(values, ((0, padding), (0, 0))).reshape(-1, batch, segments)
                            for values in angle_geometry], targets)

            return lax.map(checkpoint(integrate_block), blocks).reshape(-1, n_lines, *products)[:n_cells]

        initial = jnp.zeros((n_cells, n_lines, *products), dtype=width.dtype)
        means = angular_sum(integrate_angle, initial, angular_weights, (directions, geometry), angle_mesh)
        return means if total_occupation else (means[..., 0], means[..., 1])

    return exchange, minimum_coverage, maximum_coverage, resolved_geometry


def _integrate_axis(shape, template, batch, profile, quadrature, normalizer, extinction, emission, background,
                    *, total_occupation, cell_mesh=None):
    """Propagate each aligned column once, returning the exact cell means."""
    n_cells = profile.shape[0]
    n_lines = background.size
    products = () if total_occupation else (2,)

    def along(axis, shape, profile, normalizer, extinction, emission):
        n_cells, n_channels = profile.shape
        index_dtype = jnp.int32 if n_cells <= jnp.iinfo(jnp.int32).max else jnp.int64
        indices = jnp.arange(n_cells, dtype=index_dtype).reshape(shape)
        half_length = template.length[0].astype(profile.dtype)

        depth = shape[axis]
        columns = jnp.moveaxis(indices, axis, 0).reshape(depth, -1)
        n_columns = columns.shape[1]
        block = min(batch, n_columns)
        padding = (-n_columns) % block
        columns = jnp.pad(columns, ((0, 0), (0, padding)), mode="edge").reshape(depth, -1, block).swapaxes(0, 1)
        reverse = template.direction[axis] < 0
        columns = jnp.where(reverse, columns[:, ::-1], columns)
        lengths = jnp.where(jnp.arange(depth) < depth - 1, template.spacing[axis].astype(profile.dtype), 0)

        def integrate_block(rows):
            def integrate_line(coefficients):
                alpha, source, incident = coefficients

                def layer(incoming, data):
                    cells, length = data
                    local_profile = profile[cells]
                    chord = (2 * half_length) * local_profile
                    weights = (local_profile * quadrature) / normalizer[cells]
                    mean = _chord_mean(incoming, chord, alpha[cells, None], source[cells, None],
                                       weights, total_occupation)
                    path = length * local_profile
                    tau = path * alpha[cells, None]
                    transmission, mean_transmission = _attenuation(tau)
                    outgoing = transmission * incoming + mean_transmission * path * source[cells, None]
                    return outgoing, mean

                return lax.scan(
                    checkpoint(layer), jnp.broadcast_to(incident, (block, n_channels)), (rows, lengths),
                )[1]

            return jnp.moveaxis(lax.map(checkpoint(integrate_line), (extinction.T, emission.T, background)), 0, 2)

        means = lax.map(checkpoint(integrate_block), columns).swapaxes(0, 1)
        means = means.reshape(depth, -1, n_lines, *products)[:, :n_columns]
        means = jnp.where(reverse, means[::-1], means)
        transverse = shape[:axis] + shape[axis + 1:]
        return jnp.moveaxis(means.reshape(depth, *transverse, n_lines, *products), 0, axis).reshape(
            n_cells, n_lines, *products,
        )

    def sweep(axis):
        if cell_mesh is None:
            return along(axis, shape, profile, normalizer, extinction, emission)
        rt = cell_mesh.axis_names[0]
        # Only the X sweep needs redistribution to complete columns.
        spec = P(None, rt) if axis == 0 else P(rt)

        def local(p, norm, alpha, source):
            dims = p.shape[:3]
            fields = (x.reshape(-1, x.shape[-1]) for x in (p, norm, alpha, source))
            means = along(axis, dims, *fields)
            return means.reshape(*dims, n_lines, *products)

        fields = (x.reshape(*shape, -1) for x in (profile, normalizer, extinction, emission))
        means = shard_map(local, mesh=cell_mesh, in_specs=spec, out_specs=spec, check_vma=False)(*fields)
        return lax.with_sharding_constraint(means, NamedSharding(cell_mesh, P(rt))).reshape(n_cells, n_lines, *products)

    return lax.switch(jnp.argmax(jnp.abs(template.direction)), tuple(lambda axis=axis: sweep(axis) for axis in range(3)))
