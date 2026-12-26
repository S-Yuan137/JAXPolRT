"""Unresolved world-frame velocity second moments in m²/s²."""

from jax import lax
from jax.core import Tracer
import jax.numpy as jnp
import numpy as np


def _valid(matrix, xp):
    # Normalize each matrix separately. Never let a broad cell hide an
    # indefinite narrow one. Scaling also protects the symmetric eigensolve.
    scale = xp.max(xp.abs(matrix), axis=(-2, -1), keepdims=True)
    unit = matrix / xp.where(scale > 0, scale, 1)
    transpose = unit.swapaxes(-1, -2)
    tolerance = 32 * xp.finfo(matrix.dtype).eps
    symmetric = xp.all(xp.abs(unit - transpose) <= tolerance)
    smallest = xp.linalg.eigvalsh((unit + transpose) * .5)[..., 0]
    return symmetric & xp.all(smallest >= -tolerance) & xp.all(xp.diagonal(unit, axis1=-2, axis2=-1) >= 0)


def check_covariance(matrix, shape):
    """Check an unbroadcast host field before tracing a forward workflow."""
    matrix = np.asarray(matrix)
    try:
        compatible = np.broadcast_shapes(matrix.shape[:-2], shape) == tuple(shape)
    except ValueError:
        compatible = False
    if matrix.shape[-2:] != (3, 3) or not compatible:
        raise ValueError("velocity_covariance_m2_s2 must broadcast to the grid with final axes (3, 3)")
    if matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all():
        raise ValueError("velocity_covariance_m2_s2 must be finite and real")
    dtype = np.float32 if matrix.dtype.kind == "f" and matrix.itemsize <= 4 else np.float64
    if not _valid(matrix.astype(dtype, copy=False), np):
        raise ValueError("velocity_covariance_m2_s2 must be symmetric positive semidefinite")


def covariance_field(value, shape, dtype):
    matrix = jnp.asarray(value)
    if matrix.shape[-2:] != (3, 3) or matrix.dtype.kind not in "fiu":
        raise ValueError("velocity_covariance_m2_s2 must be real with final axes (3, 3)")
    matrix = matrix.astype(dtype)
    if isinstance(matrix, Tracer):
        # Validation is not part of the differentiated projection. In
        # particular repeated eigenvalues at isotropy need no eigenvectors.
        fixed = lax.stop_gradient(matrix)
        finite = jnp.all(jnp.isfinite(fixed))
        valid = finite & _valid(jnp.where(finite, fixed, 0), jnp)
        matrix = jnp.where(valid, matrix, jnp.nan)
    else:
        check_covariance(matrix, shape)
    return jnp.broadcast_to(matrix, (*shape, 3, 3))


def diagonal_variance(variance):
    """Forward fields are uniform XYZ vectors, grid vectors or grid tensors."""
    return jnp.diagonal(variance, axis1=-2, axis2=-1) if variance.ndim == 5 else variance


def projected_variance(variance, direction, *, full):
    if not full:
        return variance @ direction**2
    # Only roundoff at a null direction can be negative after validation.
    projected = jnp.einsum("...ij,j->...i", variance, direction, precision=lax.Precision.HIGHEST)
    value = jnp.sum(projected * direction, axis=-1)
    # Correct only the primal roundoff. maximum(value, 0) halves the
    # derivative at zero, even for perturbations into the PSD cone.
    return value - lax.stop_gradient(jnp.minimum(value, 0))
