"""Discrete-ordinate molecular line transport along Cartesian cell chords."""

from jax import checkpoint, lax
import jax.numpy as jnp

from .rayleigh_slab import _exponential_integrals
from .stokes import _mean_transmission


def cartesian_excitation_transport(
    channels, directions, angular_weights, paths, width, velocity, variance, line_density, background,
    *, active_profiles, ray_batch_size,
):
    """Build the line transport operator and unnormalized profile coverage.

    The material axes are flattened XYZ cells and transitions. ``line_density``
    is n_mol A (c/nu)^3/(8 pi). A unit-integral profile in velocity units
    multiplies this factor to give the linear coefficients per metre for
    transfer in photon occupation. Angular directions follow photon travel.
    Paths start at the cell centre and run upstream, with the target's half
    chord as their first segment. Prepared paths and quadrature stay fixed.
    The coverage extrema use the cells selected by ``active_profiles``.

    ``exchange(upper_fraction, population_difference)`` returns the mean
    transmission of the full target chord, the incident contribution to its
    mean occupation and the total mean occupation, each shaped (cell, line).
    The first two quantities give the exact diagonal elimination of local
    spontaneous emission in the statistical equilibrium equation.
    """
    n_cells, n_lines = line_density.shape
    n_channels = channels.size
    batch = min(ray_batch_size, n_cells)
    padding = (-n_cells) % batch
    segments = paths.length.shape[-1]
    normal = jnp.sqrt(jnp.asarray(2 * jnp.pi, dtype=width.dtype))
    angular_weights = angular_weights / jnp.sum(angular_weights)
    half_steps = jnp.diff(channels) / 2
    spectral_weights = jnp.concatenate((half_steps[:1], half_steps[:-1] + half_steps[1:], half_steps[-1:]))
    targets = jnp.minimum(jnp.arange(n_cells + padding), n_cells - 1).reshape(-1, batch)

    def profile_for(direction):
        projected = velocity @ direction
        sigma = width if variance is None else jnp.sqrt(width**2 + variance @ direction**2)
        offset = (channels - projected[:, None]) / sigma[:, None]
        return jnp.exp(-0.5 * offset**2) / (normal * sigma[:, None])

    def profile_range(extrema, direction):
        area = jnp.sum(profile_for(direction) * spectral_weights, axis=-1)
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

    def exchange(upper_fraction, population_difference):
        # Clip trial inversions; at zero net extinction retain the
        # one-sided derivative of the passive transport solution.
        extinction = line_density * jnp.where(population_difference >= 0, population_difference, 0)
        emission = line_density * upper_fraction

        def integrate_angle(accumulated, geometry):
            direction, weight, indices, lengths = geometry
            profile = profile_for(direction)
            sampled = profile * spectral_weights
            area = jnp.sum(sampled, axis=-1, keepdims=True)
            averaged_profile = sampled / jnp.where(area > 0, area, 1)
            blocks = (jnp.pad(indices, ((0, padding), (0, 0))).reshape(-1, batch, segments),
                      jnp.pad(lengths, ((0, padding), (0, 0))).reshape(-1, batch, segments), targets)

            def integrate_line(coefficients):
                alpha, source, incident = coefficients

                def integrate_block(block):
                    cell, length, target = block

                    def propagate(incoming, segment):
                        index, distance = segment
                        # Padding indices are arbitrary, including sentinels.
                        active = distance > 0
                        index = jnp.where(active, index, 0)
                        path = jnp.where(active, distance, 0)[:, None] * profile[index]
                        tau = path * alpha[index, None]
                        emit = path * source[index, None]
                        return jnp.exp(-tau) * incoming + _mean_transmission(tau) * emit, None

                    shape = (batch, n_channels)
                    incoming, _ = lax.scan(
                        propagate,
                        jnp.broadcast_to(incident, shape),
                        (cell[:, 1:].T, length[:, 1:].T),
                        reverse=True,
                    )
                    chord = (2 * length[:, :1]) * profile[target]
                    mean_transmission, mean_source = _exponential_integrals(chord * alpha[target, None])
                    mean_incident = mean_transmission * incoming
                    mean_local = mean_source * chord * source[target, None]
                    weights = averaged_profile[target]
                    return jnp.stack((
                        jnp.sum(weights * mean_transmission, axis=-1),
                        jnp.sum(weights * mean_incident, axis=-1),
                        jnp.sum(weights * (mean_incident + mean_local), axis=-1),
                    ), axis=-1)

                return lax.map(checkpoint(integrate_block), blocks).reshape(-1, 3)[:n_cells]

            means = lax.map(checkpoint(integrate_line), (extinction.T, emission.T, background)).swapaxes(0, 1)
            return accumulated + weight * means, None

        means, _ = lax.scan(
            checkpoint(integrate_angle), jnp.zeros((n_cells, n_lines, 3), dtype=width.dtype),
            (directions, angular_weights, paths.cell_index, paths.length),
        )
        return means[..., 0], means[..., 1], means[..., 2]

    return exchange, minimum_coverage, maximum_coverage
