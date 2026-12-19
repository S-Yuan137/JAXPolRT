"""Conservative orthographic columns for cell-constant Cartesian fields."""

from itertools import product
from math import prod
from typing import NamedTuple

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .oblique import ObliqueCamera


class ConservativeProjection(NamedTuple):
    """Sparse voxel/pixel intersections, with volume divided by pixel area."""

    grid_shape: tuple[int, int, int]
    image_shape: tuple[int, int]
    cell_index: np.ndarray
    pixel_index: np.ndarray
    weights_m: np.ndarray


def _oriented_faces(spacing, basis):
    faces = []
    for axis in range(3):
        tangents = [(axis + 1) % 3, (axis + 2) % 3]
        for sign in (-1, 1):
            face = np.empty((4, 3))
            face[:, axis] = sign
            face[:, tangents] = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
            if sign < 0:
                face = face[::-1]
            faces.append((0.5 * face * spacing) @ basis.T)
    return faces


def _clip_polygon(vertices, count, axis, bound, sign):
    """Clip ordered faces against one pixel edge, carrying depth at each vertex.

    Sutherland & Hodgman (1974), doi:10.1145/360767.360802.
    """
    rows = np.arange(count.size)[:, None]
    column = np.arange(vertices.shape[1])[None, :]
    last = column == count[:, None] - 1
    next_column = np.where(last, 0, np.minimum(column + 1, vertices.shape[1] - 1))
    next_vertex = vertices[rows, next_column]
    distance = sign * (vertices[..., axis] - bound[:, None])
    next_distance = sign * (next_vertex[..., axis] - bound[:, None])
    valid = column < count[:, None]
    inside = valid & (distance >= 0)
    crossing = valid & ((distance >= 0) != (next_distance >= 0))
    offsets = np.cumsum(inside.astype(np.intp) + crossing, axis=-1)
    out = np.zeros_like(vertices)
    inside_row, inside_column = np.nonzero(inside)
    out[inside_row, offsets[inside] - 1 - crossing[inside]] = vertices[inside_row, inside_column]
    start, end = vertices[crossing], next_vertex[crossing]
    fraction = distance[crossing] / (distance[crossing] - next_distance[crossing])
    cut = start + fraction[:, None] * (end - start)
    cutting_row, _ = np.nonzero(crossing)
    cut[:, axis] = bound[cutting_row]
    out[cutting_row, offsets[crossing] - 1] = cut
    return out, offsets[:, -1]


def _intersection_volumes(faces, lower, upper):
    volume = np.zeros(lower.shape[0])
    for face in faces:
        # An exactly edge-on face has zero projected area.
        tangent = face[1:] - face[0]
        if tangent[0, 0] * tangent[1, 1] == tangent[0, 1] * tangent[1, 0]:
            continue
        vertices = np.zeros((lower.shape[0], 8, 3))
        vertices[:, :4] = face
        count = np.full(lower.shape[0], 4, dtype=np.intp)
        for axis, sign in product(range(2), (1, -1)):
            bound = lower[:, axis] if sign > 0 else upper[:, axis]
            vertices, count = _clip_polygon(vertices, count, axis, bound, sign)

        # Integrate affine voxel-local depth over a triangle fan in the
        # projected plane. Orientation supplies the sign of each face.
        anchor = vertices[:, :1]
        edges = vertices - anchor
        left, right = edges[:, 1:-1], edges[:, 2:]
        twice_area = left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]
        mean_z = (anchor[..., 2] + vertices[:, 1:-1, 2] + vertices[:, 2:, 2]) / 3
        triangles = np.arange(left.shape[1])[None, :] < count[:, None] - 2
        volume += 0.5 * np.sum(np.where(triangles, twice_area * mean_z, 0), axis=-1)
    # Removing roundoff-negative slivers also keeps the map a positive
    # linear operator. No normalization is applied to individual voxels.
    return np.maximum(volume, 0)


def prepare_conservative_projection(camera: ObliqueCamera) -> ConservativeProjection:
    """Compute exact voxel volumes inside each orthographic pixel prism.

    This host calculation uses the outward-oriented faces of each voxel.
    The volume in a pixel prism is its boundary integral of z n_z, with
    z along the camera's photon direction. The prism faces parallel to z
    contribute zero. Each remaining face projects to a polygon with affine
    z, clipped to the pixel bounds, and its integral is exact up to rounding.

    Geometry is evaluated in FP64 in voxel-local coordinates. A camera
    covering the whole projected grid partitions its full volume. With a
    cropped camera only the actual intersected volume contributes. Prepare
    once outside JIT and reuse the weights with changing material fields.
    """
    grid_shape, image_shape = camera.grid_shape, camera.image_shape
    spacing = np.asarray(camera.cell_size_m, dtype=np.float64)
    basis = np.asarray(camera.basis, dtype=np.float64)
    x_edges, y_edges = camera.x_edges_m, camera.y_edges_m
    n_cells, n_pixels = prod(grid_shape), prod(image_shape)
    scale = np.max(spacing)
    faces = _oriented_faces(spacing / scale, basis)
    half_width = 0.5 * (np.abs(basis[:2]) @ spacing)
    cell_ids, pixel_ids, values = [], [], []
    index_type = np.int32 if max(n_cells, n_pixels) <= np.iinfo(np.int32).max else np.int64

    for begin in range(0, n_cells, 4096):
        flat = np.arange(begin, min(begin + 4096, n_cells))
        indices = np.stack(np.unravel_index(flat, grid_shape), axis=-1)
        centre = ((indices + 0.5 - 0.5 * np.asarray(grid_shape)) * spacing) @ basis[:2].T
        first = np.stack([
            np.searchsorted(edges, centre[:, axis] - half_width[axis], side="right") - 1
            for axis, edges in enumerate((x_edges, y_edges))
        ], axis=-1)
        last = np.stack([
            np.searchsorted(edges, centre[:, axis] + half_width[axis], side="left")
            for axis, edges in enumerate((x_edges, y_edges))
        ], axis=-1)
        first = np.clip(first, 0, image_shape)
        last = np.clip(last, 0, image_shape)
        counts = last - first
        pair_counts = counts[:, 0] * counts[:, 1]
        ends = np.cumsum(pair_counts)
        starts = ends - pair_counts
        for pair_begin in range(0, ends[-1], 4096):
            pairs = np.arange(pair_begin, min(pair_begin + 4096, ends[-1]))
            cells = np.searchsorted(ends, pairs, side="right")
            px, py = np.divmod(pairs - starts[cells], counts[cells, 1])
            px += first[cells, 0]
            py += first[cells, 1]
            lo = np.column_stack((x_edges[px], y_edges[py]))
            hi = np.column_stack((x_edges[px + 1], y_edges[py + 1]))
            volume = _intersection_volumes(faces, (lo - centre[cells]) / scale, (hi - centre[cells]) / scale)
            area = np.prod((hi - lo) / scale, axis=-1)
            valid = volume > 0
            cell_ids.append(flat[cells[valid]].astype(index_type))
            pixel_ids.append((px[valid] * image_shape[1] + py[valid]).astype(index_type))
            values.append(scale * (volume[valid] / area[valid]))

    projection = ConservativeProjection(
        grid_shape, image_shape,
        np.concatenate(cell_ids) if cell_ids else np.empty(0, dtype=index_type),
        np.concatenate(pixel_ids) if pixel_ids else np.empty(0, dtype=index_type),
        np.concatenate(values) if values else np.empty(0, dtype=np.float64),
    )
    for array in (projection.cell_index, projection.pixel_index, projection.weights_m):
        array.setflags(write=False)
    return projection


def project_column(field: ArrayLike, projection: ConservativeProjection) -> Array:
    """Integrate a scalar field per pixel and divide by the pixel area.

    The field broadcasts to the Cartesian grid. Density in kg/m³ yields an
    image in kg/m². The operator differentiates with respect to the field
    at fixed projection geometry and supports JIT when the geometry is
    closed over by the traced function.
    """
    field = jnp.broadcast_to(jnp.asarray(field), projection.grid_shape).reshape(-1)
    # Keep intersections in host FP64 until the field sets the working precision.
    dtype = jnp.promote_types(jnp.result_type(field, 0.0), jnp.float32)
    weights = jnp.asarray(projection.weights_m, dtype=dtype)
    contribution = field[projection.cell_index] * weights
    image = jnp.zeros(prod(projection.image_shape), dtype=contribution.dtype)
    return image.at[projection.pixel_index].add(contribution).reshape(projection.image_shape)
