"""Checked implicit linear solvers for scattering and molecular excitation."""

from operator import index

from jax import lax, linear_transpose
from jax.sharding import NamedSharding, PartitionSpec as P
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.sparse.linalg import bicgstab


CARTESIAN_SOLVERS = ("gmres", "bicgstab", "source_iteration")


def _dot(x, y):
    return jnp.dot(x, y, precision=lax.Precision.HIGHEST)


def _rotate_column(column, rotations, k):
    """Apply the preceding Givens rotations to Hessenberg column k."""
    def rotate(i, values):
        x, y = values[i], values[i + 1]
        c, s = rotations[i, 0], rotations[i, 1]
        return values.at[i].set(c * x + s * y).at[i + 1].set(c * y - s * x)

    return lax.fori_loop(0, k, rotate, column)


def _gmres_update(matvec, residual, magnitude, apply_inverse, target, restart, basis_mesh=None):
    """One right-preconditioned Arnoldi cycle for a nonzero residual."""
    m = min(residual.size, restart)
    dtype = residual.dtype

    def arnoldi(state):
        k, direction, basis, triangular_t, rotations, g = state
        basis = lax.dynamic_update_index_in_dim(basis, direction, k, axis=0)
        # Partition each vector, keeping every Arnoldi row on each device.
        # The dot products below remain global, including uneven tails.
        if basis_mesh is not None:
            layout = NamedSharding(basis_mesh, P(None, basis_mesh.axis_names[-1]))
            basis = lax.with_sharding_constraint(basis, layout)
        image = matvec(apply_inverse(direction.reshape(residual.shape))).ravel()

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

    # Identity padding completes the small triangular solve. Its unused
    # coefficients multiply zero rows in the basis, even on early exit.
    initial = (
        0, (residual / magnitude).ravel(), jnp.zeros((m, residual.size), dtype),
        jnp.eye(m, dtype=dtype), jnp.zeros((m, 2), dtype), jnp.zeros(m + 1, dtype).at[0].set(magnitude),
    )
    _, _, basis, triangular_t, _, g = lax.while_loop(needs_direction, arnoldi, initial)
    y = solve_triangular(triangular_t.T, g[:-1])
    return apply_inverse(_dot(y, basis).reshape(residual.shape))


def row_gmres(matvec, rhs, apply_inverse, tol, restart, maxiter, basis_mesh=None):
    """Solve A x = b by right preconditioning, returning the true relative residual.

    Called inside custom_linear_solve for real, nonzero, scaled right-hand
    sides only. See Saad & Schultz (1986), doi:10.1137/0907058. Row storage
    allows the final update to use the entire basis without extracting a
    second array of almost the same size. Only the next direction is separate.
    """
    rhs_norm = jnp.linalg.norm(rhs)
    target = tol * rhs_norm

    def cycle(state):
        count, x, residual, magnitude = state
        x = x + _gmres_update(matvec, residual, magnitude, apply_inverse, target, restart, basis_mesh)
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


def _source_iteration(matvec, rhs, tol, steps, correction=None):
    """Iterate on the full residual of A = I - T with an optional correction.

    For the adjoint,
    custom_linear_solve supplies the transpose of A. The iteration count
    and all earlier radiation fields remain outside the AD tape.
    """
    norm = jnp.linalg.norm(rhs)

    def advance(state):
        k, x, residual, _ = state
        x = x + (residual if correction is None else correction(residual))
        residual = rhs - matvec(x)
        return k + 1, x, residual, jnp.linalg.norm(residual) / norm

    initial = 0, jnp.zeros_like(rhs), rhs, jnp.ones((), rhs.dtype)
    _, x, _, error = lax.while_loop(
        lambda state: (state[0] < steps) & (state[-1] > tol), advance, initial,
    )
    return x, error


def _restricted_gmres(matvec, rhs, apply_inverse, tol, restart, maxiter, restriction, transpose, basis_mesh):
    """Eliminate the complement of an orthonormal subspace.

    For A = I - T and P = expand @ pack, solve (I - T P) z = r
    or its transpose. This is exact for the scattering cell restriction.
    An angular projection instead uses the solve to correct the full
    residual once per restart. The implicit derivatives always use A.
    """
    pack, expand, projected = restriction
    norm = jnp.linalg.norm(rhs)

    def iterate(b):
        scale = jnp.max(jnp.abs(b))
        unit = b / scale

        def inverse(y):
            return pack(apply_inverse(expand(y)))

        if projected is not None:
            # A full sweep checks the residual after the angular update.
            # Avoid a redundant transport just to check its projection.
            return scale * _gmres_update(
                projected[transpose], unit, jnp.linalg.norm(unit), inverse, tol * norm / scale, restart, basis_mesh,
            )
        # A large transpose RHS can require a tighter inner solve.
        target = tol * ((norm / scale) / jnp.linalg.norm(unit))
        x, _ = row_gmres(
            lambda y: pack(matvec(expand(y))), unit, inverse, jnp.minimum(tol, target), restart, maxiter, basis_mesh,
        )
        return x * scale

    def correction(residual):
        if transpose:
            # A projected transpose has identity rows on the complement.
            passive = residual - expand(pack(residual))
            reduced = pack(residual - matvec(passive))
        else:
            reduced = pack(residual)

        selected = lax.cond(jnp.any(reduced != 0), iterate, jnp.zeros_like, reduced)
        x = expand(selected)
        if transpose:
            return x + passive
        remainder = residual - matvec(x)
        return x + (remainder - expand(pack(remainder)))

    if projected is not None:
        return _source_iteration(matvec, rhs, tol, maxiter, correction)
    x = correction(rhs)
    return x, jnp.linalg.norm(rhs - matvec(x)) / norm


def _solve_scattering_linear(
    operator, rhs, inverse, tol, maxiter, *, krylov_restart=24, linear_solver="gmres", restriction=None,
    eliminated_feedback=None, basis_mesh=None,
):
    """Check the actual linear equations in primal, JVP and VJP solves.

    GMRES follows Saad & Schultz (1986), doi:10.1137/0907058, and BiCGSTAB
    follows van der Vorst (1992), doi:10.1137/0913035. The residual checks
    and work budget are specific to this solver.
    """
    krylov_restart = index(krylov_restart)
    if krylov_restart < 1:
        raise ValueError("krylov_restart must be positive")
    if linear_solver not in CARTESIAN_SOLVERS:
        raise ValueError(f"linear_solver must be one of {CARTESIAN_SOLVERS}")
    if restriction is not None and linear_solver != "gmres":
        raise ValueError("restricted solves require GMRES")

    def solve(matvec, vector, transpose):
        scale = jnp.max(jnp.abs(vector))

        def apply_inverse(value):
            if inverse is None:
                return value
            if callable(inverse):
                return inverse(value, transpose)
            if inverse.ndim == rhs.ndim:
                return inverse * value
            blocks = inverse.swapaxes(-1, -2) if transpose else inverse
            return jnp.einsum("dij,dj->di", blocks, value, precision=lax.Precision.HIGHEST)

        def nonzero(value):
            normalized = value / scale

            if restriction is not None:
                physical, residual = _restricted_gmres(
                    matvec, normalized, apply_inverse, tol, krylov_restart, maxiter, restriction, transpose, basis_mesh,
                )
            elif linear_solver == "gmres":
                physical, residual = row_gmres(
                    matvec, normalized, apply_inverse, tol, krylov_restart, maxiter, basis_mesh,
                )
            elif linear_solver == "source_iteration":
                physical, residual = _source_iteration(
                    matvec, normalized, tol, index(maxiter) * krylov_restart,
                    correction=apply_inverse if callable(inverse) else None,
                )
            else:
                def preconditioned(vector):
                    return matvec(apply_inverse(vector))

                # A BiCGSTAB iteration applies the operator twice. Keep
                # a comparable budget without storing a restart basis.
                steps = (index(maxiter) * krylov_restart + 1) // 2
                solution, _ = bicgstab(preconditioned, normalized, tol=tol, atol=0, maxiter=steps)
                physical = apply_inverse(solution)
                residual = jnp.linalg.norm(matvec(physical) - normalized) / jnp.linalg.norm(normalized)
            # An accurate unit-scale solution can overflow in physical
            # units. Invalidate the primal and its derivatives together.
            physical = scale * physical
            residual = jnp.where(jnp.all(jnp.isfinite(physical)), residual, jnp.inf)
            valid = jnp.isfinite(residual) & (residual <= tol)
            return jnp.where(valid, physical, jnp.nan), residual

        def zero_or_invalid(value):
            zero = jnp.all(value == 0)
            return jnp.where(zero, jnp.zeros_like(value), jnp.nan), jnp.where(
                zero, jnp.asarray(0, dtype=value.dtype), jnp.inf,
            )

        return lax.cond(jnp.isfinite(scale) & (scale > 0), nonzero, zero_or_invalid, vector)

    # The implicit JVP invokes solve with db - dA x. The VJP invokes
    # transpose_solve. Neither derivative includes the preconditioner or
    # residual gate, which are numerical controls, not model coefficients.
    if eliminated_feedback is None:
        solution, residual = lax.custom_linear_solve(
            operator,
            rhs,
            solve=lambda matvec, vector: solve(matvec, vector, False),
            transpose_solve=lambda matvec, vector: solve(matvec, vector, True),
            has_aux=True,
        )
    else:
        # Retain the differential of a vanishing Schur complement. The
        # homogeneous coordinate h=1 makes the boundary contribution linear.
        # At the evaluation point the augmented operator is diag(A, 1).
        # Its two blocks use independent units and only A needs iteration.
        def append(x, h):
            return jnp.concatenate((x.ravel(), h[None]))

        def split(vector):
            return vector[:-1].reshape(rhs.shape), vector[-1]

        def augmented(vector):
            x, h = split(vector)
            return append(operator(x) - eliminated_feedback(x, h), h)

        adjoint = linear_transpose(operator, rhs)

        def block_solve(vector, transpose):
            b, h = split(vector)
            matvec = (lambda x: adjoint(x)[0]) if transpose else operator
            x, residual = solve(matvec, b, transpose)
            return append(x, h), residual

        result, residual = lax.custom_linear_solve(
            augmented, append(rhs, jnp.ones((), dtype=rhs.dtype)),
            solve=lambda _, vector: block_solve(vector, False),
            transpose_solve=lambda _, vector: block_solve(vector, True),
            has_aux=True,
        )
        solution, _ = split(result)
    residual = lax.stop_gradient(residual)
    # A tangent with an easier right-hand side could otherwise converge
    # even though the primal state being differentiated was invalid.
    usable = jnp.isfinite(residual) & (residual <= tol)
    return solution * jnp.where(usable, 1, jnp.nan), residual
