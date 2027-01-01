"""Piecewise-constant propagation of Stokes vectors ordered as (I, Q, U, V)."""

from math import factorial, prod

import jax.numpy as jnp
from jax import Array, checkpoint, lax, vmap
from jax.scipy.linalg import expm
from jax.typing import ArrayLike


def propagation_matrix(eta: ArrayLike, rho: ArrayLike) -> Array:
    """Build K for dS/ds = j - K S.

    The final axes hold eta=(eta_I, eta_Q, eta_U, eta_V) and
    rho=(rho_Q, rho_U, rho_V). Leading axes broadcast. The entries K[Q, U]
    and K[U, Q] are +rho_V and -rho_V, so positive rho_V rotates Q toward U.
    All coefficients have units of inverse path length.
    """
    eta, rho = jnp.asarray(eta), jnp.asarray(rho)
    if eta.shape[-1:] != (4,) or rho.shape[-1:] != (3,):
        raise ValueError("eta and rho must end in axes of size 4 and 3, respectively")

    dtype = jnp.promote_types(jnp.result_type(eta, rho, 0.0), jnp.float32)
    shape = jnp.broadcast_shapes(eta.shape[:-1], rho.shape[:-1])
    eta_i, eta_q, eta_u, eta_v = jnp.moveaxis(
        jnp.broadcast_to(eta.astype(dtype), (*shape, 4)), -1, 0
    )
    rho_q, rho_u, rho_v = jnp.moveaxis(
        jnp.broadcast_to(rho.astype(dtype), (*shape, 3)), -1, 0
    )
    rows = (
        (eta_i, eta_q, eta_u, eta_v),
        (eta_q, eta_i, rho_v, -rho_u),
        (eta_u, -rho_v, eta_i, rho_q),
        (eta_v, rho_u, -rho_q, eta_i),
    )
    return jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)


def rotate_stokes(stokes: ArrayLike, angle: ArrayLike) -> Array:
    """Express Stokes vectors in a basis rotated from +x toward +y.

    In this passive rotation, Q + iU is multiplied by exp(-2i * angle).
    The angle is in radians and broadcasts with the leading Stokes axes.
    """
    stokes, angle = jnp.asarray(stokes), jnp.asarray(angle)
    if stokes.shape[-1:] != (4,):
        raise ValueError("stokes must end in an axis of size 4")

    shape = jnp.broadcast_shapes(stokes.shape[:-1], angle.shape)
    i, q, u, v = jnp.moveaxis(jnp.broadcast_to(stokes, (*shape, 4)), -1, 0)
    cosine = jnp.cos(2 * angle)
    sine = jnp.sin(2 * angle)
    return jnp.stack((i, cosine * q + sine * u, -sine * q + cosine * u, v), axis=-1)


def _transport_arrays(K, j, ds, stokes_in):
    arrays = tuple(jnp.asarray(value) for value in (K, j, ds, stokes_in))
    dtype = jnp.promote_types(jnp.result_type(*arrays, 0.0), jnp.float32)
    return tuple(value.astype(dtype) for value in arrays)



def _multiply(x, y):
    return jnp.matmul(x, y, precision=lax.Precision.HIGHEST)


_SEGMENT_MAX_DOUBLINGS = 22


def _segment_log_scale(generator):
    norm = jnp.max(jnp.sum(jnp.abs(generator), axis=-1), axis=-1)
    return jnp.ceil(jnp.log2(jnp.maximum(0.25, norm))) + 2


def _segment_response(generator, *, max_doublings=_SEGMENT_MAX_DOUBLINGS, multiply=_multiply):
    """Compute exp(G) and phi_1(G) without dividing by a possibly singular G.

    For matrix exponentials and phi functions see Higham (2008), Ch. 10,
    and Al-Mohy & Higham (2011), doi:10.1137/100788860. The doubling
    identity follows by splitting the source integral at its midpoint.
    """
    identity = jnp.eye(4, dtype=generator.dtype)
    log_scale = _segment_log_scale(generator)
    # Scaling changes the numerical representation of the same entire matrix
    # functions. Its piecewise-constant exponent carries no physical derivative.
    shifts = lax.stop_gradient(jnp.clip(log_scale, 0, max_doublings).astype(jnp.int32))
    x = generator * jnp.exp2(-shifts.astype(generator.dtype))[..., None, None]
    x2 = multiply(x, x)
    x3 = multiply(x, x2)
    x4 = multiply(x2, x2)

    # At ||x||∞ <= 1/4 the first omitted phi_1 term is < 1e-17.
    # Three degree-three groups require two more matrix products.
    def taylor_group(order):
        return (
            identity / factorial(order + 1) + x / factorial(order + 2)
            + x2 / factorial(order + 3) + x3 / factorial(order + 4)
        )

    integral = taylor_group(0) + multiply(x4, taylor_group(4) + multiply(x4, taylor_group(8)))
    transmission = identity + multiply(x, integral)
    needed = jnp.max(shifts, initial=0)

    def double(response, level):
        def update(response):
            exp_x, phi_x = response
            mask = (shifts > level)[..., None, None]
            updated_phi = multiply(0.5 * (identity + exp_x), phi_x)
            updated_exp = multiply(exp_x, exp_x)
            return jnp.where(mask, updated_exp, exp_x), jnp.where(mask, updated_phi, phi_x)

        return lax.cond(level < needed, update, lambda response: response, response), None

    (transmission, integral), _ = lax.scan(
        checkpoint(double), (transmission, integral), jnp.arange(max_doublings),
    )
    accepted = (jnp.isfinite(log_scale) & (log_scale <= max_doublings))[..., None, None]
    return jnp.where(accepted, transmission, jnp.nan), jnp.where(accepted, integral, jnp.nan)


def _propagate_cell(K, j, ds, stokes_in, *, max_squarings=20):
    source = j * ds
    # Emission enters linearly, and its units should not set the scaling
    # budget for the matrix exponential. Restore the scale after propagation.
    scale = lax.stop_gradient(jnp.maximum(1, jnp.max(jnp.abs(source))))
    top = jnp.concatenate((-K * ds, (source / scale)[:, None]), axis=1)
    generator = jnp.concatenate((top, jnp.zeros((1, 5), dtype=top.dtype)), axis=0)
    transfer = expm(generator, max_squarings=max_squarings)
    return transfer[:4, :4] @ stokes_in + transfer[:4, 4] * scale


def propagate_cell(K: ArrayLike, j: ArrayLike, ds: ArrayLike, stokes_in: ArrayLike) -> Array:
    """Solve dS/ds = j - K S across one homogeneous cell.

    K is (4, 4), j and stokes_in are (4,), and ds is a scalar path length.
    K and j are per unit length, in the same length unit as ds. The augmented
    matrix exponential includes emission for singular and zero K.
    """
    K, j, ds, stokes_in = _transport_arrays(K, j, ds, stokes_in)
    if K.shape != (4, 4) or j.shape != (4,) or ds.shape != () or stokes_in.shape != (4,):
        raise ValueError("expected K (4, 4), j (4,), scalar ds, and stokes_in (4,)")
    return _propagate_cell(K, j, ds, stokes_in)


def formal_solve(
    K: ArrayLike,
    j: ArrayLike,
    ds: ArrayLike,
    stokes_in: ArrayLike,
    *,
    valid_mask: ArrayLike | None = None,
) -> Array:
    """Propagate one ray through a sequence of homogeneous cells.

    K, j, and ds have shapes (n, 4, 4), (n, 4), and (n,). The cells are
    ordered from the incident boundary toward the observer. stokes_in is
    the boundary Stokes vector of shape (4,). Optional False entries in the
    (n,) valid_mask have zero effect and zero gradient in K, j, and ds.
    Use jax.vmap for batches of rays or frequencies.
    """
    K, j, ds, stokes_in = _transport_arrays(K, j, ds, stokes_in)
    if K.ndim != 3 or K.shape[1:] != (4, 4):
        raise ValueError("K must have shape (n, 4, 4)")
    n = K.shape[0]
    if j.shape != (n, 4) or ds.shape != (n,) or stokes_in.shape != (4,):
        raise ValueError("expected j (n, 4), ds (n,), and stokes_in (4,) for K (n, 4, 4)")

    if valid_mask is not None:
        valid_mask = jnp.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != (n,):
            raise ValueError("valid_mask must have shape (n,)")
        K = jnp.where(valid_mask[:, None, None], K, 0)
        j = jnp.where(valid_mask[:, None], j, 0)
        ds = jnp.where(valid_mask, ds, 0)

    return _scan_stokes(K, j, ds, stokes_in)


def _scan_stokes(K, j, ds, stokes_in, *, max_squarings=20):
    if K.shape[0] == 0:
        return stokes_in

    def step(stokes, cell):
        return _propagate_cell(*cell, stokes, max_squarings=max_squarings), None

    # Retain incoming Stokes vectors and replay the augmented exponential
    # in reverse mode instead of taping every Padé and squaring intermediate.
    stokes_out, _ = lax.scan(checkpoint(step), stokes_in, (K, j, ds))
    return stokes_out


def _scan_stokes_pair(K, sources, ds, incident, *, max_squarings):
    """Propagate both right-hand sides for a block of rays."""
    K, sources, ds, incident = _transport_arrays(K, sources, ds, incident)
    if K.shape[1] == 0:
        return incident
    cells = tuple(jnp.swapaxes(value, 0, 1) for value in (K, sources, ds))

    def cpu_product(x, y):
        # Express each 4-term dot as broadcast products so XLA CPU can
        # fuse small batched matrices with the surrounding polynomial.
        return sum(x[..., i, None] * y[..., None, i, :] for i in range(4))

    def scan(incident, cells, multiply):
        def step(stokes, cell):
            matrix, source, length = cell
            length = length[:, None, None]
            # Taylor starts at norm at most 1/4. Give it enough extra
            # doublings to cover the Padé path's supported cell depths.
            transmission, integral = _segment_response(
                -matrix * length, max_doublings=max_squarings + 6, multiply=multiply,
            )
            return multiply(transmission, stokes) + multiply(integral, source * length), None

        # The transpose recomputes each matrix response from the layer's
        # inputs and incoming Stokes vectors.
        return lax.scan(checkpoint(step), incident, cells)[0]

    return lax.platform_dependent(
        incident, cells, cpu=lambda y, xs: scan(y, xs, cpu_product),
        default=lambda y, xs: scan(y, xs, _multiply),
    )


def _ray_batch(sample_shape, dtype, stokes_in):
    sample_shape = sample_shape or (1,)
    incident = (
        jnp.zeros(4, dtype=dtype) if stokes_in is None else jnp.asarray(stokes_in)
    )
    if incident.shape[-1:] != (4,):
        raise ValueError("stokes_in must have a final Stokes axis of size 4")
    batch_shape = jnp.broadcast_shapes(sample_shape[:-1], incident.shape[:-1])
    return (*batch_shape, sample_shape[-1]), jnp.broadcast_to(incident, (*batch_shape, 4))


def _formal_solve_rays(K, emissivity, ds, stokes_in, *, max_squarings=20, contrast_source=None, initial_pair=None):
    """Propagate broadcast Stokes coefficients along their final sample axis.

    With a shifted source, return absolute Stokes and direct contrast.
    """
    ds = jnp.asarray(ds)
    sample_shape = jnp.broadcast_shapes(emissivity.shape[:-1], ds.shape)
    ray_shape, incident = _ray_batch(sample_shape, emissivity.dtype, stokes_in)
    depth = ray_shape[-1]
    batch_size = prod(ray_shape[:-1])
    stokes_shape = incident.shape

    K = jnp.broadcast_to(K, (*ray_shape, 4, 4)).reshape(batch_size, depth, 4, 4)
    emissivity = jnp.broadcast_to(emissivity, (*ray_shape, 4)).reshape(batch_size, depth, 4)
    ds = jnp.broadcast_to(ds, ray_shape).reshape(batch_size, depth)
    incident = incident.reshape(batch_size, 4)
    if contrast_source is not None:
        contrast_source = jnp.broadcast_to(contrast_source, (*ray_shape, 4)).reshape(batch_size, depth, 4)
        # Both equations use the same matrix transmission and integral.
        emissivity = jnp.stack((emissivity, contrast_source), axis=-1)
        if initial_pair is None:
            incident = jnp.stack((incident, jnp.zeros_like(incident)), axis=-1)
        else:
            incident = jnp.moveaxis(initial_pair, 0, -1).reshape(batch_size, 4, 2)
        result = _scan_stokes_pair(K, emissivity, ds, incident, max_squarings=max_squarings)
        result = result.reshape(*stokes_shape, 2)
        return result[..., 0], result[..., 1]

    def solve_ray(matrix, source, lengths, boundary):
        return _scan_stokes(*_transport_arrays(matrix, source, lengths, boundary), max_squarings=max_squarings)

    result = vmap(solve_ray)(K, emissivity, ds, incident)
    return result.reshape(stokes_shape)


def _mean_transmission(tau):
    """Return (1 - exp(-tau)) / tau with its finite limit at zero."""
    small = jnp.abs(tau) < 1e-3
    regular_tau = jnp.where(small, 1, tau)
    x = jnp.where(small, tau, 0)
    series = 1 + x * (-0.5 + x * (1 / 6 + x * (-1 / 24 + x / 120)))
    return jnp.where(small, series, -jnp.expm1(-regular_tau) / regular_tau)


def _lte_dichroic_step(stokes, cell):
    eta, source, ds, *attenuation_minus = cell
    intensity, polarization = stokes[..., 0], stokes[..., 1:]
    eta_i, eta_pol = eta[..., 0], eta[..., 1:]
    tau = eta_i * ds
    transmission = jnp.exp(-tau)

    max_component = jnp.max(jnp.abs(eta_pol), axis=-1)
    small = max_component * jnp.abs(ds) < 0.01

    # For small splitting, expand even functions in |dichroism|^2. There
    # is no norm or unit-vector derivative at zero in this branch.
    small_vector = jnp.where(small[..., None], eta_pol, 0) * ds[..., None]
    squared = jnp.sum(small_vector**2, axis=-1)
    sinhc = 1 + squared * (1 / 6 + squared * (1 / 120 + squared / 5040))
    coshm1_over_squared = 0.5 + squared * (
        1 / 24 + squared * (1 / 720 + squared / 40320)
    )
    coshm1 = squared * coshm1_over_squared
    dot = jnp.sum(small_vector * polarization, axis=-1)

    # expm1 preserves the emitted intensity even when exp(-tau) rounds to 1.
    small_intensity = (
        transmission * ((1 + coshm1) * intensity - sinhc * dot)
        + (-jnp.expm1(-tau) - transmission * coshm1) * source
    )
    small_polarization = transmission[..., None] * (
        polarization
        + (sinhc * (source - intensity) + coshm1_over_squared * dot)[..., None]
        * small_vector
    )

    # The damped eigenmodes avoid large hyperbolic factors. Normalize after
    # scaling so the norm cannot overflow when squaring large coefficients.
    large_vector = jnp.where(small[..., None], 0, eta_pol)
    scaled = large_vector / jnp.where(small, 1, max_component)[..., None]
    scaled_norm = jnp.sqrt(jnp.where(small, 1, jnp.sum(scaled**2, axis=-1)))
    axis = scaled / scaled_norm[..., None]
    split = jnp.where(small, 0, max_component) * scaled_norm
    projection = jnp.sum(axis * polarization, axis=-1)
    # Subtract the coefficients before scaling the near-transparent mode.
    weak_mode = attenuation_minus[0] if attenuation_minus else eta_i - split
    plus_depth, minus_depth = tau + split * ds, weak_mode * ds
    plus_transmission, minus_transmission = jnp.exp(-plus_depth), jnp.exp(-minus_depth)
    plus = 0.5 * (intensity + projection) * plus_transmission
    minus = 0.5 * (intensity - projection) * minus_transmission
    absorbed = -0.5 * (jnp.expm1(-plus_depth) + jnp.expm1(-minus_depth))
    large_intensity = plus + minus + absorbed * source
    along_axis = plus - minus + 0.5 * (minus_transmission - plus_transmission) * source
    large_polarization = (
        transmission[..., None] * (polarization - projection[..., None] * axis)
        + along_axis[..., None] * axis
    )

    intensity = jnp.where(small, small_intensity, large_intensity)
    polarization = jnp.where(small[..., None], small_polarization, large_polarization)
    return jnp.concatenate((intensity[..., None], polarization), axis=-1), None


def _formal_solve_lte_dichroic(
    eta: ArrayLike,
    source: ArrayLike,
    ds: ArrayLike,
    stokes_in: ArrayLike | None,
    *,
    attenuation_minus: ArrayLike | None = None,
) -> Array:
    """Propagate non-dispersive LTE coefficients along the last sample axis.

    eta ends in (eta_I, eta_Q, eta_U, eta_V). source is the Planck intensity,
    and the corresponding emissivity is source * eta. Path lengths and
    sample axes broadcast. Cells run from the incident boundary to the
    observer. The incident vector defaults to zero when supplied as None.
    A model can supply the smaller attenuation eigenvalue directly when
    its physical coefficients admit a cancellation-free expression.
    """
    eta, source, ds = jnp.asarray(eta), jnp.asarray(source), jnp.asarray(ds)
    if eta.shape[-1:] != (4,):
        raise ValueError("eta must have a final axis of size 4")
    weak_mode_shape = () if attenuation_minus is None else jnp.shape(attenuation_minus)
    sample_shape = jnp.broadcast_shapes(eta.shape[:-1], source.shape, ds.shape, weak_mode_shape)
    ray_shape, incident = _ray_batch(sample_shape, source.dtype, stokes_in)
    eta, source, ds, incident = _transport_arrays(eta, source, ds, incident)
    if ray_shape[-1] == 0:
        return incident

    eta = jnp.moveaxis(jnp.broadcast_to(eta, (*ray_shape, 4)), -2, 0)
    source = jnp.moveaxis(jnp.broadcast_to(source, ray_shape), -1, 0)
    ds = jnp.moveaxis(jnp.broadcast_to(ds, ray_shape), -1, 0)
    inputs = (eta, source, ds)
    if attenuation_minus is not None:
        attenuation_minus = jnp.asarray(attenuation_minus, dtype=eta.dtype)
        inputs += (jnp.moveaxis(jnp.broadcast_to(attenuation_minus, ray_shape), -1, 0),)
    result, _ = lax.scan(checkpoint(_lte_dichroic_step), incident, inputs)
    return result
