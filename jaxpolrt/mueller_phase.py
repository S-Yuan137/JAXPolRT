"""Angle-dependent Mueller scattering in Cartesian Stokes bases."""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike


def _unit(vector):
    scale = jnp.max(jnp.abs(vector), axis=-1, keepdims=True)
    scaled = vector / jnp.where(scale > 0, scale, 1)
    return scaled / jnp.linalg.norm(scaled, axis=-1, keepdims=True)


def _floating_dtype(*arrays):
    dtype = jnp.promote_types(jnp.result_type(*(array for array in arrays if array is not None), 0.0), jnp.float32)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("directions, sky references and Mueller phase tables must be real")
    return dtype


def _sky_x(direction, reference):
    # A double cross product avoids cancellation when the reference vector
    # is almost parallel to the direction.
    if reference is None:
        x, y, _ = jnp.eye(3, dtype=direction.dtype)
        first = jnp.cross(jnp.cross(direction, x), direction)
        fallback = jnp.cross(jnp.cross(direction, y), direction)
        first = jnp.where(jnp.any(first != 0, axis=-1, keepdims=True), first, fallback)
    else:
        first = jnp.cross(jnp.cross(direction, reference), direction)
    return _unit(first)


def mueller_sky_x(direction: ArrayLike, reference: ArrayLike | None = None) -> Array:
    """Return the positive-Q axis of the sky basis for each photon direction.

    Directions and optional reference vectors are broadcastable and end in
    world XYZ. Directions are unit vectors. Project world +x by default,
    falling back to +y if parallel to +x. A supplied reference vector
    must have a nonzero projection into the sky plane. The second sky axis
    is direction cross sky_x.
    """
    direction = jnp.asarray(direction)
    reference = None if reference is None else jnp.asarray(reference)
    if direction.shape[-1:] != (3,) or (reference is not None and reference.shape[-1:] != (3,)):
        raise ValueError("direction and reference must end in XYZ")
    dtype = _floating_dtype(direction, reference)
    return _sky_x(direction.astype(dtype), None if reference is None else reference.astype(dtype))


def _table_value(cosine, nodes, values):
    # Use a common bracket for the whole matrix, including exactly sampled
    # endpoints. A convex blend preserves physical mixtures of the nodes.
    # Enforce the same cosine domain as validate_mueller_table under jit.
    valid = (nodes[0] == -1) & (nodes[-1] == 1) & jnp.all(nodes[1:] > nodes[:-1])
    left = jnp.clip(jnp.searchsorted(nodes, cosine, side="right") - 1, 0, nodes.size - 2)
    right = left + 1
    fraction = (cosine - nodes[left]) / jnp.where(valid, nodes[right] - nodes[left], 1)
    fraction = fraction.reshape((*fraction.shape, *((1,) * (values.ndim - 1))))
    return ((1 - fraction) * values[left] + fraction * values[right]) * jnp.where(valid, 1, jnp.nan)


def _double_angles(direction, sky_x, normal):
    cosine = jnp.sum(sky_x * normal, axis=-1)
    sine = jnp.sum(jnp.cross(direction, sky_x) * normal, axis=-1)
    return cosine**2 - sine**2, 2 * cosine * sine


def _mix_qu(values, cosine, sine, axis):
    i, q, u, v = jnp.moveaxis(values, axis, 0)
    rotated = jnp.broadcast_arrays(i, cosine * q - sine * u, sine * q + cosine * u, v)
    return jnp.stack(rotated, axis=axis)


def _sample_phase(incoming, outgoing, nodes, table, incoming_x, outgoing_x, *, unpolarized):
    incoming, outgoing, nodes, table = map(jnp.asarray, (incoming, outgoing, nodes, table))
    incoming_x = None if incoming_x is None else jnp.asarray(incoming_x)
    outgoing_x = None if outgoing_x is None else jnp.asarray(outgoing_x)
    vectors = (incoming, outgoing, incoming_x, outgoing_x)
    if any(value is not None and value.shape[-1:] != (3,) for value in vectors):
        raise ValueError("directions and sky references must end in XYZ")
    if nodes.ndim != 1 or nodes.size < 2 or table.shape != (nodes.size, 4, 4):
        raise ValueError("scattering_cosine must be a vector and mueller_matrix must have shape (angle, 4, 4)")
    dtype = _floating_dtype(*vectors, nodes, table)
    incoming, outgoing, nodes, table = (value.astype(dtype) for value in (incoming, outgoing, nodes, table))
    out_x = _sky_x(outgoing, None if outgoing_x is None else outgoing_x.astype(dtype))
    in_x = None if unpolarized else _sky_x(incoming, None if incoming_x is None else incoming_x.astype(dtype))

    normal = jnp.cross(incoming, outgoing)
    # The collinear plane is arbitrary. Select a transverse reference even
    # if roundoff in the cross product leaves a few nonzero bits.
    noncollinear = jnp.max(jnp.abs(normal), axis=-1, keepdims=True) > 8 * jnp.finfo(dtype).eps
    normal = _unit(jnp.where(noncollinear, normal, out_x if unpolarized else in_x))
    cosine = jnp.sum(incoming * outgoing, axis=-1)
    cosine = jnp.where(noncollinear[..., 0], jnp.clip(cosine, -1, 1), jnp.where(cosine >= 0, 1, -1))
    c_out, s_out = _double_angles(outgoing, out_x, normal)
    if unpolarized:
        return _mix_qu(_table_value(cosine, nodes, table[..., 0]), c_out, s_out, -1)

    c_in, s_in = _double_angles(incoming, in_x, normal)
    scattering = _table_value(cosine, nodes, table)
    # Right multiply by the rotation into the plane, then left multiply
    # by the inverse rotation from the plane to the outgoing sky.
    scattering = _mix_qu(scattering, c_in[..., None], s_in[..., None], -1)
    return _mix_qu(scattering, c_out[..., None], s_out[..., None], -2)


def mueller_phase_matrix(
    incoming_direction: ArrayLike,
    outgoing_direction: ArrayLike,
    scattering_cosine: ArrayLike,
    mueller_matrix: ArrayLike,
    *,
    incoming_sky_x: ArrayLike | None = None,
    outgoing_sky_x: ArrayLike | None = None,
) -> Array:
    """Interpolate and rotate a phase matrix between the two sky bases.

    The incoming and outgoing unit photon vectors broadcast over their
    leading axes. Supply ascending cosines from -1 to +1 and a one-band
    table of shape (angle, 4, 4). Missing endpoints or non-increasing
    nodes give NaNs. Both table bases have positive Q along
    the normal to the scattering plane, with second axes defined by their
    respective propagation directions. At collinear endpoints the table
    must be covariant under arbitrary rotations of the plane. The returned
    dimensionless phase matrix maps incoming IQUV to outgoing IQUV before
    angular quadrature and the scattering coefficient are applied.

    See Hovenier, van der Mee & Domke (2004), ch. 2 (DOI
    10.1007/978-1-4020-2856-4_2), and the basis convention above.
    """
    return _sample_phase(
        incoming_direction, outgoing_direction, scattering_cosine, mueller_matrix,
        incoming_sky_x, outgoing_sky_x, unpolarized=False,
    )


def mueller_unpolarized_phase(
    incoming_direction: ArrayLike,
    outgoing_direction: ArrayLike,
    scattering_cosine: ArrayLike,
    mueller_matrix: ArrayLike,
    *,
    outgoing_sky_x: ArrayLike | None = None,
) -> Array:
    """Evaluate only the phase column for unpolarized input, ending in IQUV.

    Use the same table convention as ``mueller_phase_matrix``. This form
    avoids storing full matrices for the many directions of direct point
    source beams sampled across a Cartesian cloud.
    """
    return _sample_phase(
        incoming_direction, outgoing_direction, scattering_cosine, mueller_matrix,
        None, outgoing_sky_x, unpolarized=True,
    )
