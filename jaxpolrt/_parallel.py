"""JAX reductions over directions and independent whole-pixel maps."""
from jax import checkpoint, lax, shard_map, tree
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P


def transport_mesh(mesh):
    """Only RT is manual. Let XLA partition the outer vmapped scene axis."""
    return isinstance(mesh, Mesh) and (len(mesh.axis_names) == 1 or mesh.axis_names == ("data", "rt"))


def angular_sum(step, zero, weights, samples, mesh):
    """Sum globally weighted terms with complete, valid per-angle geometry.

    Each step receives (weight, sample), with scalar or tensor weights.
    The input rule is already validated and normalized by the caller.
    """
    def accumulate(data):
        return lax.scan(checkpoint(step), zero, data)[0]

    return angular_blocks(accumulate, weights, samples, mesh)


def angular_blocks(accumulate, weights, samples, mesh):
    """Sum independent local angular blocks with globally normalized weights."""
    if mesh is None:
        return accumulate((weights, samples))
    if not transport_mesh(mesh):
        raise ValueError("angle_mesh requires a 1D mesh or a (data, rt) mesh")
    missing = (-weights.shape[0]) % mesh.devices.shape[-1]
    if missing:
        def extend(a):
            return jnp.concatenate((a, jnp.repeat(a[-1:], missing, axis=0)))

        samples = tree.map(extend, samples)
        weights = jnp.pad(weights, [(0, missing)] + [(0, 0)] * (weights.ndim - 1))
    axis = mesh.axis_names[-1]
    # Scans start with replicated zero and accumulate varying carries.
    # Only the explicit global sum is exported as replicated.
    return shard_map(
        lambda data: lax.psum(accumulate(data), axis),
        mesh=mesh, axis_names={axis}, in_specs=(P(axis),), out_specs=P(), check_vma=False,
    )((weights, samples))


def pixel_tiles(size, cap, mesh):
    """Balance complete pixels under the per-device batch cap."""
    if mesh is None:
        return cap, (-size) % cap
    local = (size + mesh.devices.shape[-1] - 1) // mesh.devices.shape[-1]
    steps = (local + cap - 1) // cap
    batch = (local + steps - 1) // steps
    return batch, (-size) % (mesh.devices.shape[-1] * batch)


def map_tiles(render, inputs, mesh):
    """Partition independent tiles, keeping all upstream dependencies."""
    def tiles(data):
        return lax.map(checkpoint(render), data)

    if mesh is None:
        return tiles(inputs)
    spec = P(mesh.axis_names[-1])
    # Incident light starts replicated, scan carries can vary. All outputs
    # are partitioned and no manual collectives occur in the tile body.
    return shard_map(
        tiles, mesh=mesh, axis_names={mesh.axis_names[-1]}, in_specs=(spec,), out_specs=spec, check_vma=False,
    )(inputs)


def map_ordinates(render, inputs, mesh):
    """Partition outgoing sweeps, dropping duplicate outputs before reuse."""
    if mesh is None:
        return map_tiles(render, inputs, None)
    count = inputs[0].shape[0]
    missing = -count % mesh.devices.shape[-1]
    if missing:
        inputs = tree.map(lambda x: jnp.concatenate((x, jnp.repeat(x[-1:], missing, axis=0))), inputs)
    return map_tiles(render, inputs, mesh)[:count]
