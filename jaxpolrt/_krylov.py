"""Real, restarted GMRES for the implicit scattering equations."""

from jax import lax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


def _dot(x, y):
    return jnp.dot(x, y, precision=lax.Precision.HIGHEST)


def _rotate_column(column, rotations, k):
    """Apply the preceding Givens rotations to Hessenberg column k."""
    def rotate(i, values):
        x, y = values[i], values[i + 1]
        c, s = rotations[i, 0], rotations[i, 1]
        return values.at[i].set(c * x + s * y).at[i + 1].set(c * y - s * x)

    return lax.fori_loop(0, k, rotate, column)


def scattering_gmres(matvec, rhs, apply_inverse, tol, restart, maxiter):
    """Solve A x = b by right preconditioning, returning the true relative residual.

    Called inside custom_linear_solve for real, nonzero, scaled right-hand
    sides only. See Saad & Schultz (1986), doi:10.1137/0907058. Row storage
    allows the final update to use the entire basis without extracting a
    second array of almost the same size. Only the next direction is separate.
    """
    m = min(rhs.size, restart)
    dtype = rhs.dtype
    rhs_norm = jnp.linalg.norm(rhs)
    target = tol * rhs_norm

    def arnoldi(state):
        k, direction, basis, triangular_t, rotations, g = state
        basis = lax.dynamic_update_index_in_dim(basis, direction, k, axis=0)
        image = matvec(apply_inverse(direction.reshape(rhs.shape))).ravel()

        # Two classical Gram-Schmidt passes. Unused rows are exactly zero.
        entries = _dot(basis, image)
        v = image - _dot(entries, basis)
        correction = _dot(basis, v)
        v = v - _dot(correction, basis)
        beta = jnp.linalg.norm(v)
        breakdown = beta <= jnp.finfo(dtype).eps * jnp.linalg.norm(image)
        direction = v / jnp.where(beta > 0, beta, 1)

        column = _rotate_column(entries + correction, rotations, k)
        diagonal = jnp.hypot(column[k], beta)
        # A zero pivot contributes no new direction. Drop that coefficient
        # and let the true residual decide whether the iterate is usable.
        pivot = jnp.where(diagonal == 0, 1, diagonal)
        c, s = column[k] / pivot, beta / pivot
        rotations = rotations.at[k].set(jnp.stack((c, s)))
        triangular_t = triangular_t.at[k].set(column.at[k].set(pivot))
        g = g.at[k].set(c * g[k]).at[k + 1].set(-s * g[k])
        return jnp.where(breakdown, m, k + 1), direction, basis, triangular_t, rotations, g

    def needs_direction(state):
        k, *_, g = state
        return (k < m) & (jnp.abs(g[k]) > target)

    def cycle(state):
        count, x, residual, magnitude = state
        # Identity padding completes the small triangular solve. Its unused
        # coefficients multiply zero rows in the basis, even on early exit.
        initial = (
            0, (residual / magnitude).ravel(), jnp.zeros((m, rhs.size), dtype),
            jnp.eye(m, dtype=dtype), jnp.zeros((m, 2), dtype), jnp.zeros(m + 1, dtype).at[0].set(magnitude),
        )
        _, _, basis, triangular_t, _, g = lax.while_loop(needs_direction, arnoldi, initial)
        y = solve_triangular(triangular_t.T, g[:-1])
        x = x + apply_inverse(_dot(y, basis).reshape(rhs.shape))
        # A restart and final acceptance use the physical equation, never
        # the rotated least-squares estimate or a preconditioned residual.
        residual = rhs - matvec(x)
        return count + 1, x, residual, jnp.linalg.norm(residual)

    def needs_cycle(state):
        count, _, _, magnitude = state
        return (count < maxiter) & (magnitude > target)

    initial = (0, jnp.zeros_like(rhs), rhs, rhs_norm)
    _, solution, _, magnitude = lax.while_loop(needs_cycle, cycle, initial)
    return solution, magnitude / rhs_norm
