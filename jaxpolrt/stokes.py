"""Piecewise-constant propagation of Stokes vectors ordered as (I, Q, U, V)."""

from math import prod

from jax import Array, lax, vmap
import jax.numpy as jnp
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


def _propagate_cell(K, j, ds, stokes_in):
    source = j * ds
    # Emission enters linearly, and its units should not set the scaling
    # budget for the matrix exponential. Restore the scale after propagation.
    scale = lax.stop_gradient(jnp.maximum(1, jnp.max(jnp.abs(source))))
    top = jnp.concatenate((-K * ds, (source / scale)[:, None]), axis=1)
    generator = jnp.concatenate((top, jnp.zeros((1, 5), dtype=top.dtype)), axis=0)
    transfer = expm(generator)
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

    if n == 0:
        return stokes_in

    def step(stokes, cell):
        return _propagate_cell(*cell, stokes), None

    stokes_out, _ = lax.scan(step, stokes_in, (K, j, ds))
    return stokes_out


def _formal_solve_rays(K, emissivity, ds, stokes_in):
    """Propagate broadcast Stokes coefficients along their final sample axis."""
    ds = jnp.asarray(ds)
    sample_shape = jnp.broadcast_shapes(emissivity.shape[:-1], ds.shape) or (1,)
    depth = sample_shape[-1]

    incident = (
        jnp.zeros(4, dtype=emissivity.dtype) if stokes_in is None else jnp.asarray(stokes_in)
    )
    if incident.shape[-1:] != (4,):
        raise ValueError("stokes_in must have a final Stokes axis of size 4")
    batch_shape = jnp.broadcast_shapes(sample_shape[:-1], incident.shape[:-1])
    batch_size = prod(batch_shape)
    ray_shape = (*batch_shape, depth)
    stokes_shape = (*batch_shape, 4)

    K = jnp.broadcast_to(K, (*ray_shape, 4, 4)).reshape(batch_size, depth, 4, 4)
    emissivity = jnp.broadcast_to(emissivity, (*ray_shape, 4)).reshape(batch_size, depth, 4)
    ds = jnp.broadcast_to(ds, ray_shape).reshape(batch_size, depth)
    incident = jnp.broadcast_to(incident, stokes_shape).reshape(batch_size, 4)
    return vmap(formal_solve)(K, emissivity, ds, incident).reshape(stokes_shape)
