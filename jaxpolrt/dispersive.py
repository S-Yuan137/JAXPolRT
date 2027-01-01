"""Exact piecewise-constant LTE transport with magneto-optical dispersion.

Jones (1948), doi:10.1364/JOSA.38.000671, describes differential propagation.
See docs/references/README.md for our Pauli basis and LTE source integral.
"""

from math import factorial

from jax import Array, checkpoint, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .stokes import _ray_batch


def _abs_squared(value):
    return value.real**2 + value.imag**2


def _jones_amplitudes(tau, vector):
    """Return scalar and Pauli-vector amplitudes, and unpolarized absorptance."""
    invariant = jnp.sum(vector**2, axis=-1)
    small = _abs_squared(invariant) < 0.25**2
    series_input = jnp.where(small, invariant, 0.0)

    # cosh(sqrt(q)) and sinh(sqrt(q))/sqrt(q) are entire in q. Evaluate
    # them by Taylor series near coalescence, including the nilpotent case.
    cosh = 0
    sinhc = 0
    for order in range(8, -1, -1):
        cosh = 1 / factorial(2 * order) + series_input * cosh
        sinhc = 1 / factorial(2 * order + 1) + series_input * sinhc
    extinction = jnp.exp(-0.5 * tau)

    # With z=x+i*y, the extra transmitted intensity beyond exp(-tau)
    # factors into 2*|x|²*|sinhc|² and a term proportional to Im(q)².
    # The latter uses the divided difference of sinhc(sqrt(t))² at
    # t=Re(sqrt(q))² and t=-Im(sqrt(q))². The series uses their sum and
    # product, avoiding any square roots or false emission for pure rotation.
    real_q = series_input.real
    imag_q_squared = series_input.imag**2
    difference, previous, current = 0, 0, 1
    for order in range(1, 8):
        difference = difference + (2**(2 * order + 1) / factorial(2 * order + 2)) * current
        previous, current = current, real_q * current + (imag_q_squared / 4) * previous
    extra = 2 * jnp.sum(vector.real**2, axis=-1) * _abs_squared(sinhc)
    extra += 0.5 * imag_q_squared * difference
    small_absorptance = -jnp.expm1(-tau) - jnp.exp(-tau) * extra

    series_mean = extinction * cosh
    series_scale = extinction * sinhc

    def mixed():
        # Scale each eigenmode before forming cosh/sinh to keep exp bounded
        # even in an optically thick cell with a nearly transparent mode.
        root = jnp.sqrt(jnp.where(small, 1.0 + 0.0j, invariant))
        upper, lower = jnp.exp(-0.5 * tau + root), jnp.exp(-0.5 * tau - root)
        mean, half_difference = 0.5 * (upper + lower), 0.5 * (upper - lower)
        beta_scale = jnp.where(small, series_scale, half_difference / root)

        # For a non-normal Jones generator, ||z||²-|z·z| equals
        # 4*|Re(z)×Im(z)|²/(||z||²+|z·z|). Use that form in the residual
        # alongside expm1 to retain small absorption in dispersive wings.
        cross_squared = jnp.sum(jnp.cross(vector.real, vector.imag)**2, axis=-1)
        root_squared = _abs_squared(root)
        norm_squared = jnp.sum(_abs_squared(vector), axis=-1)
        extra_factor = 4 * cross_squared / (root_squared * (norm_squared + root_squared))
        large_absorptance = -0.5 * (jnp.expm1(-tau + 2 * root.real) + jnp.expm1(-tau - 2 * root.real))
        large_absorptance -= extra_factor * _abs_squared(half_difference)
        return (
            jnp.where(small, series_mean, mean),
            beta_scale[..., None] * vector,
            jnp.where(small, small_absorptance, large_absorptance),
        )

    def series():
        return series_mean, series_scale[..., None] * vector, small_absorptance

    # Skip the unused eigenmode evaluation and its derivatives only when
    # every lane already selects the series. Mixed batches retain both.
    return lax.cond(jnp.all(small), series, mixed)


def _dispersive_step(stokes, cell):
    eta, rho, source, ds = cell
    tau = eta[..., 0] * ds
    vector = -0.5 * (eta[..., 1:] + 1j * rho) * ds[..., None]
    alpha, beta, absorptance = _jones_amplitudes(tau, vector)

    # The coherency matrix is (I*identity + P·sigma)/2, with Pauli matrices
    # ordered (sigma_z, sigma_x, sigma_y) for (Q, U, V). The expressions
    # below apply J -> E J E† + B/2 (identity - E E†) in this basis.
    intensity = stokes[..., 0]
    polarization = stokes[..., 1:]
    alpha_power = _abs_squared(alpha)
    beta_power = jnp.sum(_abs_squared(beta), axis=-1)
    alpha_beta = alpha.conj()[..., None] * beta
    symmetric = 2 * alpha_beta.real
    antisymmetric = 2 * jnp.cross(beta.real, beta.imag)
    intensity_out = (
        (alpha_power + beta_power) * intensity
        + jnp.sum((symmetric - antisymmetric) * polarization, axis=-1)
        + source * absorptance
    )
    polarization_out = (
        (alpha_power - beta_power)[..., None] * polarization
        + 2 * (beta * jnp.sum(beta.conj() * polarization, axis=-1)[..., None]).real
        - 2 * jnp.cross(alpha_beta.imag, polarization)
        + (symmetric + antisymmetric) * (intensity - source)[..., None]
    )
    return jnp.concatenate((intensity_out[..., None], polarization_out), axis=-1), None


def _formal_solve_lte_dispersive(
    eta: ArrayLike,
    rho: ArrayLike,
    source: ArrayLike,
    ds: ArrayLike,
    stokes_in: ArrayLike | None,
) -> Array:
    """Propagate LTE Stokes radiation along the final broadcast sample axis.

    The absorptive eta and dispersive rho end in (I,Q,U,V) and (Q,U,V),
    respectively, with the signs of propagation_matrix in stokes.py. The
    LTE source is the unpolarized Planck intensity so j = source * eta.
    Cells are ordered from the incident boundary to the observer.
    """
    eta, rho, source, ds = map(jnp.asarray, (eta, rho, source, ds))
    if eta.shape[-1:] != (4,) or rho.shape[-1:] != (3,):
        raise ValueError("eta and rho must end in axes of size 4 and 3, respectively")
    dtype = jnp.promote_types(jnp.result_type(eta, rho, source, ds, 0.0), jnp.float32)
    sample_shape = jnp.broadcast_shapes(eta.shape[:-1], rho.shape[:-1], source.shape, ds.shape)
    ray_shape, incident = _ray_batch(sample_shape, dtype, stokes_in)
    dtype = jnp.result_type(dtype, incident)
    cells = tuple(
        jnp.moveaxis(jnp.broadcast_to(value.astype(dtype), (*ray_shape, *extra)), -1 - len(extra), 0)
        for value, extra in ((eta, (4,)), (rho, (3,)), (source, ()), (ds, ()))
    )
    transmitted, _ = lax.scan(checkpoint(_dispersive_step), incident.astype(dtype), cells)
    return transmitted
