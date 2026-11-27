"""Self-consistent polarized Rayleigh scattering in a plane-parallel slab."""

from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres
from jax.typing import ArrayLike


class RayleighSlabResult(NamedTuple):
    emergent: Array
    relative_residual: Array

    @property
    def converged(self):
        """Whether the measured moment solve produced usable Stokes values."""
        return jnp.all(jnp.isfinite(self.emergent))


def _solve_scattering_linear(operator, rhs, inverse, tol, maxiter):
    """Check the actual linear equations in primal, JVP and VJP solves."""
    def krylov(matvec, vector, preconditioner):
        scale = jnp.max(jnp.abs(vector))

        def apply_inverse(value):
            return jnp.einsum("dij,dj->di", preconditioner, value)

        def nonzero(value):
            normalized = value / scale
            solution, _ = gmres(
                lambda x: matvec(apply_inverse(x)), normalized,
                tol=tol, maxiter=maxiter, restart=24, solve_method="incremental",
            )
            physical = apply_inverse(solution)
            # GMRES's stopping logic is not an acceptance test. Re-evaluate
            # A x - b (or A^T x - b in reverse mode) in the unpreconditioned
            # equations and return the residual before invalidating output.
            residual = jnp.linalg.norm(matvec(physical) - normalized) / jnp.linalg.norm(normalized)
            valid = jnp.isfinite(residual) & (residual <= tol)
            return scale * jnp.where(valid, physical, jnp.nan), residual

        def zero_or_invalid(value):
            zero = jnp.all(value == 0)
            return jnp.where(zero, jnp.zeros_like(value), jnp.nan), jnp.where(
                zero, jnp.asarray(0, dtype=value.dtype), jnp.inf,
            )

        return lax.cond(jnp.isfinite(scale) & (scale > 0), nonzero, zero_or_invalid, vector)

    # The implicit JVP invokes solve with db - dA x. The VJP invokes
    # transpose_solve. Neither derivative includes the preconditioner or
    # residual gate, which are numerical controls, not model coefficients.
    solution, residual = lax.custom_linear_solve(
        operator,
        rhs,
        solve=lambda matvec, vector: krylov(matvec, vector, inverse),
        transpose_solve=lambda matvec, vector: krylov(matvec, vector, inverse.swapaxes(-1, -2)),
        has_aux=True,
    )
    residual = lax.stop_gradient(residual)
    # A tangent with an easier right-hand side could otherwise converge
    # even though the primal state being differentiated was invalid.
    usable = jnp.isfinite(residual) & (residual <= tol)
    return solution * jnp.where(usable, 1, jnp.nan), residual


def _exponential_integrals(tau):
    """Return the two integrated attenuation factors, with their vacuum limits."""
    small = tau < 1e-2
    x = jnp.where(small, tau, 0)
    regular = jnp.where(small, 1, tau)
    mean = -jnp.expm1(-regular) / regular
    mean_source = (1 - mean) / regular
    thin_mean = 1 + x * (-1 / 2 + x * (1 / 6 + x * (-1 / 24 + x * (1 / 120 - x / 720))))
    thin_source = 1 / 2 + x * (
        -1 / 6 + x * (1 / 24 + x * (-1 / 120 + x * (1 / 720 - x / 5040)))
    )
    return jnp.where(small, thin_mean, mean), jnp.where(small, thin_source, mean_source)


def _local_preconditioner(scattering, average_path, mu_sq, weights):
    """Invert the two-by-two same-cell blocks of the moment operator."""
    transverse = 1 - mu_sq
    response = 1.5 * scattering[:, None] * average_path * weights
    hh = 1 - 0.25 * (response @ (1 + mu_sq**2))
    hz = 0.25 * (response @ (mu_sq * transverse))
    zz = 1 - 0.5 * (response @ transverse**2)
    determinant = hh * zz - 2 * hz**2
    valid = determinant > jnp.finfo(determinant.dtype).eps
    substitute = jnp.where(valid, determinant, 1)
    rows = jnp.stack((zz, hz, 2 * hz, hh), axis=-1).reshape(-1, 2, 2)
    return jnp.where(
        valid[:, None, None], rows / substitute[:, None, None], jnp.eye(2, dtype=determinant.dtype)
    )


def solve_rayleigh_slab(
    mu: ArrayLike,
    weights: ArrayLike,
    ds: ArrayLike,
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    *,
    incident_low: ArrayLike | None = None,
    incident_high: ArrayLike | None = None,
    tol: float | None = None,
    maxiter: int = 32,
) -> RayleighSlabResult:
    """Solve a 1D slab with LTE emission and coherent Rayleigh scattering.

    Use nonzero direction cosines and quadrature weights for integration in
    mu on [-1, 1], such as an even-order Gauss-Legendre rule. The slab is
    axisymmetric and uses Stokes (I, Q) with Q = I_theta - I_phi and U = V = 0.
    The low boundary supplies incident radiation for positive mu, the high
    boundary for negative mu. Each incident array broadcasts to (angles, 2).
    The defaults give zero incident intensity on both sides. Emergent Stokes
    vectors follow the input angle order at each ray's opposite boundary.

    ds (m), absorption and scattering (m^-1), and the unpolarized thermal
    source intensity B_nu broadcast to one depth axis ordered low to high.
    Lengths and coefficients are nonnegative. Source moments are constant
    per cell and are determined self-consistently from cell-averaged rays.
    Angular and depth quadrature resolution control the physical accuracy.

    The returned relative_residual reports the measured norm of the moment
    residual divided by the right-hand-side norm. It is a nondifferentiated
    diagnostic and returns zero for a zero source and zero boundary field.
    Check converged before using the output. A failed solve gives NaN Stokes
    instead of a partially converged spectrum. The implicit tangent and
    adjoint solves check their own residuals against the same tolerance.
    The default solver tolerance is 1e-10 in float64 and 1e-6 in float32.
    maxiter is the static limit on GMRES restarts of up to 24 steps each.
    Optically thick, nearly conservative slabs may require more iterations
    and finer depth cells. The emergent Stokes solution has implicit JVP and
    VJP rules, with accuracy governed by the linear solve tolerance.
    """
    inputs = tuple(
        jnp.asarray(value) for value in (mu, weights, ds, absorption, scattering, thermal_intensity)
    )
    boundaries = tuple(
        jnp.asarray(0 if value is None else value) for value in (incident_low, incident_high)
    )
    dtype = jnp.promote_types(jnp.result_type(*inputs, *boundaries, 0.0), jnp.float32)
    if tol is None:
        tol = 1e-10 if dtype == jnp.float64 else 1e-6
    mu, weights, ds, absorption, scattering, thermal_intensity = (
        value.astype(dtype) for value in inputs
    )
    if mu.ndim != 1 or mu.size == 0 or weights.shape != mu.shape:
        raise ValueError("mu and weights must have the same nonempty one-dimensional shape")
    ds, absorption, scattering, thermal_intensity = jnp.broadcast_arrays(
        jnp.atleast_1d(ds), absorption, scattering, thermal_intensity
    )
    if ds.ndim != 1 or ds.size == 0:
        raise ValueError("the slab inputs must broadcast to a nonempty depth axis")

    low, high = (jnp.broadcast_to(value.astype(dtype), (mu.size, 2)) for value in boundaries)
    forward = mu > 0
    incident = jnp.where(forward[:, None], low, high)
    i, q = jnp.moveaxis(incident, -1, 0)
    boundary = 0.5 * jnp.stack((i + q, i - q), axis=-1)
    zero_boundary = jnp.zeros_like(boundary)
    mu_sq = mu**2

    path = ds[:, None] / jnp.abs(mu)
    tau = (absorption + scattering)[:, None] * path
    mean, mean_source = _exponential_integrals(tau)
    coefficients = jnp.stack((jnp.exp(-tau), mean, path * mean, path * mean_source), axis=-1)

    def in_ray_order(array):
        # Reversing depth twice restores the physical order for negative mu.
        return jnp.where(forward[None, :, None], array, array[::-1])

    ordered_coefficients = in_ray_order(coefficients)

    def sweep(emissivity, incoming):
        def step(enter, cell):
            coeff, source = cell
            trans, mean, exit_path, average_path = jnp.moveaxis(coeff, -1, 0)[..., None]
            exit_modes = trans * enter + exit_path * source
            average = mean * enter + average_path * source
            return exit_modes, average

        exit_modes, means = lax.scan(step, incoming, (ordered_coefficients, in_ray_order(emissivity)))
        theta, phi = jnp.moveaxis(in_ray_order(means), -1, 0)
        # The azimuth-averaged Cartesian coherency tensor is diag(H, H, Z).
        horizontal = 0.25 * ((mu_sq * theta + phi) @ weights)
        vertical = 0.5 * (((1 - mu_sq) * theta) @ weights)
        return exit_modes, jnp.stack((horizontal, vertical), axis=-1)

    thermal = (0.5 * absorption * thermal_intensity)[:, None, None]

    def scatter(moments):
        horizontal, vertical = (1.5 * scattering[:, None] * moments).T
        theta = horizontal[:, None] * mu_sq + vertical[:, None] * (1 - mu_sq)
        phi = jnp.broadcast_to(horizontal[:, None], theta.shape)
        return jnp.stack((theta, phi), axis=-1)

    def operator(moments):
        _, response = sweep(scatter(moments), zero_boundary)
        return moments - response

    _, rhs = sweep(thermal, boundary)
    preconditioner = _local_preconditioner(scattering, coefficients[..., 3], mu_sq, weights)
    moments, residual = _solve_scattering_linear(operator, rhs, preconditioner, tol, maxiter)
    exiting, _ = sweep(thermal + scatter(moments), boundary)
    theta, phi = jnp.moveaxis(exiting, -1, 0)
    emergent = jnp.stack((theta + phi, theta - phi), axis=-1)
    emergent *= jnp.where(jnp.isfinite(residual) & (residual <= tol), 1, jnp.nan)
    return RayleighSlabResult(emergent, residual)
