"""Static routes from XYZ slabs to complete camera rays."""
from dataclasses import dataclass, field

from jax import lax, make_array_from_callback, tree_util
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from ._parallel import pixel_tiles


@dataclass(frozen=True, eq=False)
class _Layout:
    """Retain static metadata only. The original host path tables can be freed."""
    grid_shape: tuple
    cell_size_m: np.ndarray
    basis: np.ndarray
    image_shape: tuple
    pixel_size_m: np.ndarray
    x_edges_m: np.ndarray
    y_edges_m: np.ndarray
    settings: object
    split: int
    inverse: np.ndarray | None


@tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SlabCamera:
    routes: tuple
    geometry: _Layout = field(metadata={"static": True})
    mesh: object = field(metadata={"static": True})
    axis: int = field(metadata={"static": True})


def prepare_slabs(geometry, mesh, dtype):
    camera = geometry.camera
    shape = camera.grid_shape
    axis = int(np.argmax(np.abs(camera.basis[2]) / camera.cell_size_m))
    devices = mesh.devices.shape[-1]
    width = (shape[axis] + devices - 1) // devices
    stride = int(np.prod(shape[axis+1:]))
    if np.prod(shape, dtype=object) // shape[axis] * width > np.iinfo(np.int32).max:
        raise ValueError("local slab exceeds 32-bit cell indexing")
    layout = NamedSharding(mesh, P(mesh.axis_names[-1]))

    def place(a):
        return make_array_from_callback(a.shape, layout, a.__getitem__)

    def group(paths):
        nsub, depth = paths.length.shape[-2:]
        size = paths.length.size // (nsub*depth)
        batch, padding = pixel_tiles(size, min(size, geometry.settings.ray_batch_size), mesh)
        steps = (size + padding) // (devices*batch)
        dims = (devices, steps, batch, nsub, depth)

        def tiles(x, dtype):
            value = np.zeros(dims, dtype=dtype)
            value.reshape(-1, nsub, depth)[:size] = x.reshape(size, nsub, depth)[..., ::-1]
            return value

        # Requests include the original zero-length slots, so the same
        # padding cells are checked as in the unpartitioned camera.
        ids = tiles(paths.cell_index, np.int64)

        def owner(cells):
            return cells // stride % shape[axis] // width

        # Bound the size of each source/destination pair separately from
        # the physical path depth. Repeated cells are sent once per tile.
        cap = max(np.bincount(owner(np.unique(tile))).max() for row in ids for tile in row)
        if devices * cap > np.iinfo(np.int32).max:
            raise ValueError("reduce ray_batch_size for 32-bit tile indexing")
        send = np.zeros((devices, steps, devices, cap), dtype=np.int32)
        lookup = np.empty(dims, dtype=np.int32)
        for dst, row in enumerate(ids):
            for step, tile in enumerate(row):
                cells, inverse = np.unique(tile.ravel(), return_inverse=True)
                owners = owner(cells)
                # Remove the slab offset and replace the global stride
                # in dimensions preceding the partitioned axis.
                prefix, suffix = np.divmod(cells, stride*shape[axis])
                local = (prefix - owners)*width*stride + suffix
                order = np.argsort(owners, kind="stable")
                counts = np.bincount(owners)
                offsets = np.cumsum(counts) - counts
                slot = np.empty_like(order)
                slot[order] = np.arange(len(order)) - offsets[owners[order]]
                send[owners, step, dst, slot] = local
                lookup[dst, step] = (owners*cap + slot)[inverse].reshape(tile.shape)
        return place(send), place(lookup), place(tiles(paths.length, dtype))

    groups = (camera.paths,) if geometry.depth_groups is None else geometry.depth_groups[:2]
    split, inverse = (0, None) if geometry.depth_groups is None else (
        groups[0].length.shape[0], geometry.depth_groups[2],
    )
    metadata = _Layout(shape, camera.cell_size_m, camera.basis, camera.image_shape, camera.pixel_size_m,
                       camera.x_edges_m, camera.y_edges_m, geometry.settings, split, inverse)
    return SlabCamera(tuple(map(group, groups)), metadata, mesh, axis)


def route_field(value, send, lookup, rt):
    if value.ndim == 0:
        return value
    outgoing = value.reshape(-1)[send]
    incoming = lax.all_to_all(outgoing, rt, split_axis=0, concat_axis=0)
    return incoming.reshape(-1)[lookup]
