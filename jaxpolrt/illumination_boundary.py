"""Sampling geometry for spatially varying Cartesian boundary illumination."""

from dataclasses import dataclass
from functools import partial
from math import prod
from operator import index

import jax.numpy as jnp
from jax.tree_util import register_dataclass
import numpy as np

from .cartesian_rays import _grid
from .oblique import _ray_entries, _subpixel_planes


@partial(register_dataclass, data_fields=("indices", "weights"), meta_fields=("face_shape",))
@dataclass(frozen=True, eq=False)
class BoundarySamples:
    """Fixed bilinear gather stencils for an array of boundary rays."""

    indices: np.ndarray
    weights: np.ndarray
    face_shape: tuple[int, int]


def prepare_boundary_samples(shape, cell_size_m, origins, directions, face_shape, *, valid=None):
    """Trace backward from grid-local targets to the corresponding upstream faces.

    Origins are inside the box or on its faces, in metres measured from its
    lower corner. Directions point from the upstream boundary to the targets.
    The two XYZ arrays broadcast along their leading ray axes. ``face_shape``
    has the map dimensions ``(nu, nv)``. Each face spans normalized coordinates
    from 0 to 1, with axes in XYZ order after excluding its normal. Face order
    is -x, +x, -y, +y, -z, +z. A corner tie uses the first hit axis in XYZ order.
    An optional false entry in ``valid`` marks a ray with zero boundary input.
    Prepare these geometry arrays outside JIT.
    """
    shape, spacing = _grid(shape, cell_size_m)
    extent = np.asarray(shape) * spacing
    if not np.isfinite(extent).all():
        raise ValueError("grid extent must be finite")
    face_shape = tuple(index(size) for size in face_shape)
    if len(face_shape) != 2 or min(face_shape) < 1:
        raise ValueError("face_shape must contain two positive sizes")

    origins = np.asarray(origins, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    if origins.shape[-1:] != (3,) or directions.shape[-1:] != (3,):
        raise ValueError("origins and directions must end in three XYZ components")
    origins, directions = np.broadcast_arrays(origins, directions)
    tolerance = 8 * np.finfo(np.float64).eps * extent
    if not np.all(np.isfinite(origins) & (origins >= -tolerance) & (origins - extent <= tolerance)):
        raise ValueError("origins must be inside or on the Cartesian grid")
    scale = np.max(np.abs(directions), axis=-1, keepdims=True)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("directions must be finite and nonzero")
    direction = directions / scale
    origin = np.clip(origins, 0, extent)
    upstream = np.where(direction > 0, 0, extent)
    times = np.full(origin.shape, np.inf)
    with np.errstate(over="ignore"):
        np.divide(origin - upstream, direction, where=(direction != 0), out=times)
    axis = np.argmin(times, axis=-1)
    face_direction = np.take_along_axis(direction, axis[..., None], axis=-1)[..., 0]
    face = 2 * axis + (face_direction < 0)
    entry = np.clip(origin - times.min(axis=-1)[..., None] * direction, 0, extent)
    uv_axes = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    uv = np.take_along_axis(entry / extent, uv_axes, axis=-1)

    final_node = np.asarray(face_shape) - 1
    node = uv * final_node
    lower = np.floor(node).astype(np.intp)
    upper = np.minimum(lower + 1, final_node)
    frac_u, frac_v = np.moveaxis(node - lower, -1, 0)
    low_u, low_v = np.moveaxis(lower, -1, 0)
    high_u, high_v = np.moveaxis(upper, -1, 0)
    nu, nv = face_shape
    base = face * (nu * nv)
    indices = base[..., None] + np.stack((
        low_u * nv + low_v, low_u * nv + high_v, high_u * nv + low_v, high_u * nv + high_v,
    ), axis=-1)
    weights = np.stack((
        (1 - frac_u) * (1 - frac_v), (1 - frac_u) * frac_v,
        frac_u * (1 - frac_v), frac_u * frac_v,
    ), axis=-1)
    if valid is not None:
        weights = np.where(np.broadcast_to(np.asarray(valid, dtype=bool), face.shape)[..., None], weights, 0)
    if 6 * prod(face_shape) <= np.iinfo(np.int32).max:
        indices = indices.astype(np.int32)
    return BoundarySamples(indices, weights, face_shape)


def prepare_volume_boundary_samples(shape, cell_size_m, directions, face_shape):
    """Prepare one upstream face sample per angle and C-order cell centre."""
    shape, spacing = _grid(shape, cell_size_m)
    directions = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    if directions.ndim != 2 or directions.shape[-1] != 3:
        raise ValueError("directions must have shape (n_angles, 3)")
    centres = (np.indices(shape, dtype=np.float64).reshape(3, -1).T + 0.5) * spacing
    return prepare_boundary_samples(shape, spacing, centres[None, ...], directions[:, None, :], face_shape)


def prepare_camera_boundary_samples(camera, face_shape):
    """Prepare one far-side face sample per orthographic camera subpixel.

    Camera rays that miss the cloud have zero boundary input because the face
    model describes only the box. Output ray axes match ``camera.paths``.
    """
    plane = _subpixel_planes(
        camera.x_edges_m, camera.y_edges_m, camera.pixel_size_m, camera.subpixels, camera.basis,
    )
    extent = np.asarray(camera.grid_shape) * camera.cell_size_m
    photon = camera.basis[2]
    hit, far_entries = _ray_entries(plane, extent / 2, photon)
    origins = np.zeros_like(plane)
    origins[hit] = far_entries
    ray_shape = camera.paths.length.shape[:-1]
    valid = hit.reshape(ray_shape) & (camera.paths.length[..., 0] > 0)
    return prepare_boundary_samples(
        camera.grid_shape, camera.cell_size_m, origins.reshape(*ray_shape, 3), photon, face_shape, valid=valid,
    )


def sample_boundary_intensity(face_intensity, samples: BoundarySamples):
    """Gather ray intensities from (..., 6, nu, nv) face maps with JAX AD.

    Leading axes such as frequency are preserved before the ray axes. Spatial
    samples are bilinear, with endpoint nodes and singleton axes constant.
    Maps prescribe direction-independent unpolarized specific intensity at
    each point into the local inward hemisphere.
    """
    face_intensity = jnp.asarray(face_intensity)
    if face_intensity.shape[-3:] != (6, *samples.face_shape):
        raise ValueError("face_intensity must end in the prepared (6, nu, nv) axes")
    weights = jnp.asarray(samples.weights, dtype=jnp.result_type(face_intensity, 0.0))
    flat = face_intensity.reshape(*face_intensity.shape[:-3], -1)
    return jnp.sum(flat[..., samples.indices] * weights, axis=-1)
