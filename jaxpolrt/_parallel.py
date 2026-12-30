"""JAX reductions over directions and independent whole-pixel maps."""
from jax import checkpoint, lax, shard_map, tree
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P


def angular_sum(step, zero, weights, samples, mesh):
    """Sum globally weighted terms with complete, valid per-angle geometry.

    Each step receives (weight, sample), with scalar or tensor weights.
    The input rule is already validated and normalized by the caller.
    """
    def accumulate(data):
        return lax.scan(checkpoint(step), zero, data)[0]

    if mesh is None:
        return accumulate((weights, samples))
    if not isinstance(mesh, Mesh) or len(mesh.axis_names) != 1:
        raise ValueError("angle_mesh requires a one-dimensional JAX Mesh")
    missing = (-weights.shape[0]) % mesh.size
    if missing:
        def extend(a):
            return jnp.concatenate((a, jnp.repeat(a[-1:], missing, axis=0)))

        samples = tree.map(extend, samples)
        weights = jnp.pad(weights, [(0, missing)] + [(0, 0)] * (weights.ndim - 1))
    axis = mesh.axis_names[0]
    # Scans start with replicated zero and accumulate varying carries.
    # Only the explicit global sum is exported as replicated.
    return shard_map(
        lambda data: lax.psum(accumulate(data), axis),
        mesh=mesh, in_specs=(P(axis),), out_specs=P(), check_vma=False,
    )((weights, samples))


def pixel_tiles(size, cap, mesh):
    """Balance complete pixels under the per-device batch cap."""
    if mesh is None:
        return cap, (-size) % cap
    local = (size + mesh.size - 1) // mesh.size
    steps = (local + cap - 1) // cap
    batch = (local + steps - 1) // steps
    return batch, (-size) % (mesh.size * batch)


def map_pixels(render, inputs, mesh):
    """Partition the leading tile axis, keeping all subrays and layers."""
    def tiles(data):
        return lax.map(checkpoint(render), data)

    if mesh is None:
        return tiles(inputs)
    spec = P(mesh.axis_names[0])
    # Incident light starts replicated, scan carries can vary. All outputs
    # are partitioned and no manual collectives occur in the tile body.
    return shard_map(tiles, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False)(inputs)
