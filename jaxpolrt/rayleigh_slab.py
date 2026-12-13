"""Self-consistent polarized Rayleigh scattering in a plane-parallel slab."""

from operator import index
from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab
from jax.typing import ArrayLike

from ._krylov import scattering_gmres


class RayleighSlabResult(NamedTuple):
    emergent: Array
    relative_residual: Array

    @property
    def converged(self):
        """Whether the measured moment solve produced usable Stokes values."""
        return jnp.all(jnp.isfinite(self.emergent))


def _solve_scattering_linear(operator, rhs, inverse, tol, maxiter, *, krylov_restart=24, linear_solver="gmres"):
    """Check the actual linear equations in primal, JVP and VJP solves.

    GMRES follows Saad & Schultz (1986), doi:10.1137/0907058, and BiCGSTAB
    follows van der Vorst (1992), doi:10.1137/0913035. The residual checks
    and work budget are specific to this solver.
    """
    krylov_restart = index(krylov_restart)
    if krylov_restart < 1:
        raise ValueError("krylov_restart must be positive")
    if linear_solver not in ("gmres", "bicgstab"):
        raise ValueError("linear_solver must be gmres or bicgstab")
    diagonal = inverse.ndim == rhs.ndim

    def krylov(matvec, vector, preconditioner):
        scale = jnp.max(jnp.abs(vector))

        def apply_inverse(value):
            if diagonal:
                return preconditioner * value
            return jnp.einsum("dij,dj->di", preconditioner, value)

        def nonzero(value):
            normalized = value / scale

            if linear_solver == "gmres":
                physical, residual = scattering_gmres(
                    matvec, normalized, apply_inverse, tol, krylov_restart, maxiter,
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
    solution, residual = lax.custom_linear_solve(
        operator,
        rhs,
        solve=lambda matvec, vector: krylov(matvec, vector, inverse),
        transpose_solve=lambda matvec, vector: krylov(matvec, vector, inverse if diagonal else inverse.swapaxes(-1, -2)),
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


def _two_sum(a, b):
    total = lax.optimization_barrier(a + b)
    part = total - a
    return total, (a - (total - part)) + (b - part)


def _compensated_sum(terms, initial):
    def step(carry, term):
        high, low = carry
        high, error = _two_sum(high, term)
        return (high, low + error), None

    (high, low), _ = lax.scan(step, (initial, jnp.zeros_like(initial)), terms)
    return high + low


def _two_product(a, b):
    product = lax.optimization_barrier(a * b)
    return product, lax.fma(a, b, -product)


def _phase_defect(mu, weights, angular_shape):
    """Return I - P R in the trace and anisotropy basis.

    P turns modal intensities into moments and R turns moments into angular
    source functions. Their composition is identity on the isotropic mode
    for exactly normalized quadratures. Keep the tiny defect of the supplied
    floating-point quadrature before subtraction rounds it away.
    """
    zero, one = jnp.asarray(0, mu.dtype), jnp.asarray(1, mu.dtype)
    isotropic = _compensated_sum(-0.5 * weights, one)
    mu_sq, mu_sq_low = _two_product(mu, mu)
    three_mu_sq, three_mu_sq_low = _two_product(jnp.full_like(mu, 3), mu_sq)
    legendre, legendre_low = _two_sum(jnp.ones_like(mu), -three_mu_sq)
    mixed, mixed_low = _two_product(weights, legendre)
    mixed_low += weights * (legendre_low - three_mu_sq_low - 3 * mu_sq_low)
    cross = -0.25 * (_compensated_sum(mixed, zero) + jnp.sum(mixed_low))
    anisotropy = 1 - 0.125 * ((angular_shape**2 + 1) @ weights)
    return jnp.stack((isotropic, cross, 0.5 * cross, anisotropy)).reshape(2, 2)


def _local_preconditioner(blocks):
    """Invert the two-by-two same-cell blocks of the moment operator."""
    a, b, c, d = blocks.reshape(-1, 4).T
    determinant = a * d - b * c
    valid = determinant > jnp.finfo(determinant.dtype).eps
    substitute = jnp.where(valid, determinant, 1)
    rows = jnp.stack((d, -b, -c, a), axis=-1).reshape(-1, 2, 2)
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

    The returned relative_residual reports the measured norm of the
    source-moment equations (scaled into cell flux-balance form in
    optically thick scattering-dominated cells) divided by the
    right-hand-side norm. It is a nondifferentiated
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
    abs_mu = jnp.abs(mu)
    angular_shape = 2 - 3 * mu**2
    ones = jnp.ones_like(mu)
    phase = 1.5 * jnp.stack((ones, angular_shape, ones, -ones), axis=-1).reshape(-1, 2, 2)
    projection = (
        jnp.stack((ones / 6, ones / 6, angular_shape / 12, -ones / 12), axis=-1)
        .reshape(-1, 2, 2) * weights[:, None, None]
    )
    defect = _phase_defect(mu, weights, angular_shape)

    extinction = absorption + scattering
    normal_tau = extinction * ds
    tau = normal_tau[:, None] / abs_mu
    mean, mean_source = _exponential_integrals(tau)
    transmission = jnp.exp(-tau)
    extinguished = -jnp.expm1(-tau)
    normalized = normal_tau >= 1
    safe_extinction = jnp.where(normalized, extinction, 1)
    source_scattering = jnp.where(normalized, scattering / safe_extinction, scattering * ds)
    source_absorption = jnp.where(normalized, absorption / safe_extinction, absorption * ds)
    exit_source = jnp.where(normalized[:, None], extinguished, mean / abs_mu)
    average_source = jnp.where(normalized[:, None], 1 - mean, mean_source / abs_mu)

    def in_ray_order(array):
        # Reversing depth twice restores the physical order for negative mu.
        direction = forward.reshape((1, mu.size) + (1,) * (array.ndim - 2))
        return jnp.where(direction, array, array[::-1])

    ordered_coefficients = in_ray_order(transmission)[..., None], in_ray_order(exit_source)[..., None]

    def sweep(source, incoming):
        def step(enter, cell):
            trans, exit_coeff, local_source = cell
            return trans * enter + exit_coeff * local_source, enter

        exiting, entering = lax.scan(step, incoming, (*ordered_coefficients, in_ray_order(source)))
        return exiting, in_ray_order(entering)

    # The Rayleigh source is parameterized by (trace/3, (Z - H)/3), where the
    # azimuth-averaged Cartesian coherency tensor is diag(H, H, Z). The
    # unknowns include both thermal and scattering emission. They are source
    # functions in thick cells and emissivities times ds in thin cells.
    thermal = jnp.stack((thermal_intensity / 3, jnp.zeros_like(thermal_intensity)), axis=-1)
    eye = jnp.eye(2, dtype=dtype)
    angular_response = jnp.einsum("aij,ajk->aik", projection, phase)
    mean_blocks = eye - jnp.einsum(
        "da,aij->dij", source_scattering[:, None] * average_source, angular_response,
    )

    # In thick scattering-dominated cells, express q - omega P(mean) as a
    # flux balance by multiplying by tau_normal/omega. The escape
    # contribution uses tau_normal * beta = abs(mu) * (1 - transmission),
    # so weak extinction derivatives remain separate from O(1) sources.
    balanced = normalized & (scattering >= absorption) & (scattering > 0)
    safe_scattering = jnp.where(balanced, scattering, 1)
    absorption_loss = absorption * ds * (1 + jnp.where(balanced, absorption / safe_scattering, 0))
    escape = abs_mu * extinguished
    flux_blocks = (
        absorption_loss[:, None, None] * eye + normal_tau[:, None, None] * defect
        + jnp.einsum("da,aij->dij", escape, angular_response)
    )
    local = jnp.where(balanced[:, None, None], flux_blocks, mean_blocks)
    inflow_coeff = jnp.where(balanced[:, None], escape, source_scattering[:, None] * mean)
    thermal_coeff = jnp.where(balanced, absorption_loss, source_absorption)

    def source(moments):
        return jnp.einsum("aij,dj->dai", phase, moments)

    def inflow(entering):
        return jnp.einsum("aij,da,daj->di", projection, inflow_coeff, entering)

    def operator(moments):
        _, entering = sweep(source(moments), zero_boundary)
        return jnp.einsum("dij,dj->di", local, moments) - inflow(entering)

    _, entering = sweep(jnp.zeros((ds.size, mu.size, 2), dtype=dtype), boundary)
    rhs = thermal_coeff[:, None] * thermal + inflow(entering)
    preconditioner = _local_preconditioner(local)
    moments, residual = _solve_scattering_linear(operator, rhs, preconditioner, tol, maxiter)
    exiting, _ = sweep(source(moments), boundary)
    theta, phi = jnp.moveaxis(exiting, -1, 0)
    emergent = jnp.stack((theta + phi, theta - phi), axis=-1)
    emergent *= jnp.where(jnp.isfinite(residual) & (residual <= tol), 1, jnp.nan)
    return RayleighSlabResult(emergent, residual)
