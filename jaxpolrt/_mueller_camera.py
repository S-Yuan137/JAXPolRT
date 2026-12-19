"""Spatial elimination for single-view Mueller emissivity."""

from typing import NamedTuple

from jax import Array, checkpoint, lax, tree
import jax.numpy as jnp

from ._krylov import _solve_scattering_linear


class MuellerCameraResult(NamedTuple):
    """One camera source on the full XYZ grid, with angular diagnostics."""

    emissivity: Array
    relative_residual: Array
    angular_conservation_error: Array

    @property
    def converged(self):
        return jnp.all(jnp.isfinite(self.emissivity))


def _solve_camera_sources(
    shape, sigma, phase, incoming, integrate, incident_source, projection, base, ids, inverse,
    valid, angular_error, *, tol, maxiter, restart,
):
    """Eliminate the zero-scattering cells before building the linear system."""
    angles, cells = phase.shape[0], sigma.size
    geometry = incoming[1]
    scale = sigma[ids]

    def inject(values):
        return jnp.zeros((cells, 4), sigma.dtype).at[ids].set(values, unique_indices=True)

    def scattered(field, row, path):
        signal = jnp.einsum("bij,bkj->ki", row, field, precision=lax.Precision.HIGHEST)
        return integrate(path, inject(scale * signal))

    def operator(field):
        def sweep(data):
            return scattered(field, *data)[ids]
        return field - lax.map(checkpoint(sweep), (phase, geometry))

    rhs = lax.map(checkpoint(lambda data: incident_source(data)[ids]), incoming)
    rhs *= jnp.where(valid, 1, jnp.nan)

    # T = Lambda sigma P. R selects the retained cells and Q the rest.
    # T Q = 0, but dT Q generally survives even in vacuum. The first
    # differential of the missing feedback is R Lambda d(sigma) P Q I.
    # This term only enters the implicit derivative, never the GMRES loop.
    def omitted(y, h):
        passive_sigma = sigma.at[ids].set(0, unique_indices=True)

        def rebuild(data):
            row, ray = data
            return h * incident_source(ray) + scattered(y, row, ray[1])

        # Bound the temporary passive field. Each incoming block contributes
        # to all outgoing ordinates. Rematerialize it in the reverse sweep.
        width = min(8, angles)
        blocks = (angles + width - 1) // width

        def contribution(total, block):
            idx = block * width + jnp.arange(width)
            clipped = jnp.minimum(idx, angles - 1)
            rows = tree.map(lambda a: a[clipped], (phase, incoming))
            passive = lax.map(checkpoint(rebuild), rows)
            passive = jnp.where((idx < angles)[:, None, None], passive, 0)

            def propagate(data):
                row, path = data
                source = jnp.einsum("bij,bcj->ci", row[clipped], passive, precision=lax.Precision.HIGHEST)
                return integrate(path, passive_sigma * source)[ids]

            return total + lax.map(checkpoint(propagate), (phase, geometry)), None

        return lax.scan(checkpoint(contribution), jnp.zeros_like(y), jnp.arange(blocks))[0]

    field, residual = _solve_scattering_linear(
        operator, rhs, inverse, tol, maxiter, krylov_restart=restart, eliminated_feedback=omitted,
    )

    def accumulate(carry, data):
        source, maximum, violation = carry
        matrix, row, ray, active_intensity = data
        values = incident_source(ray) + scattered(field, row, ray[1])
        # Outside the selected cells sigma=0, so only the value of the
        # incident field multiplies d(sigma). Keep the selected dependence.
        values = lax.stop_gradient(values).at[ids].set(active_intensity, unique_indices=True)
        source = source + jnp.dot(values, matrix.T, precision=lax.Precision.HIGHEST)
        # Same relative Stokes cone as the full solution. Defer the global
        # floor tol*max(scale) until after the final direction.
        values = lax.stop_gradient(values)
        size = jnp.max(jnp.abs(values), axis=-1)
        unit = values / jnp.where(size > 0, size, 1)[:, None]
        gap = size * (jnp.linalg.norm(unit[:, 1:], axis=-1) - unit[:, 0])
        eps = 32 * jnp.finfo(size.dtype).eps
        excess = jnp.minimum(gap - eps * size, gap / (1 + eps))
        return (source, jnp.maximum(maximum, size.max()), jnp.maximum(violation, excess.max())), None

    (source, peak, excess), _ = lax.scan(
        checkpoint(accumulate), (jnp.zeros_like(base), 0., 0.), (projection, phase, incoming, field),
    )
    valid &= (excess <= tol * peak) & jnp.isfinite(peak) & jnp.all(jnp.isfinite(field))
    emissivity = base + sigma * source
    valid &= jnp.all(jnp.isfinite(emissivity))
    emissivity *= jnp.where(valid, 1, jnp.nan)
    return MuellerCameraResult(emissivity.reshape(*shape, 4), jnp.where(valid, residual, jnp.inf), angular_error)
