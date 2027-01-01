"""One pooled, checked CO abundance update across independent 3D clouds."""
import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from nonlocal_mesh import prepare


def samples(n):
    rng = np.random.default_rng(41)
    # Same geometry, distinct densities and receding velocities.
    batch = {"density": rng.uniform(2e-18, 6e-18, (5, n, n, n)),
             "velocity": rng.uniform(-80., 80., (5, n, n, n, 3))}
    target = np.broadcast_to(np.array([.12, .21])[None, :, None, None, None], (5, 2, 3, 5, 3))
    weights = rng.uniform(.1, 1., target.shape)
    weights[1, :, :, :4] = 0.
    return batch, target, weights


def objective(predict, mesh):
    def scene(params, fields, target, weight):
        image, valid = predict(params, dict(fields, gas_temperature_k=10.), mesh)
        return jnp.sum(weight * (image - target)**2), valid

    def pooled(params, data):
        terms, valid = jax.vmap(scene, in_axes=(None, 0, 0, 0))(params, *data)
        return terms.sum() / data[2].sum(), valid

    return pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--size", type=int, default=3)
    parser.add_argument("--channels", type=int, default=33, help="excitation frequencies")
    parser.add_argument("--spectral-batch-size", type=int, default=64)
    parser.add_argument("--rt", type=int, default=1, help="devices per scene")
    parser.add_argument("--rt-placement", choices=("default", "local", "cross"), default="default",
                        help="group RT devices within or across processes (use one process per host)")
    parser.add_argument("--distributed", action="store_true", help="initialize JAX from the cluster environment")
    args = parser.parse_args()
    if args.distributed:
        jax.distributed.initialize()
    if args.size < 1:
        parser.error("--size must be positive")
    digest = hashlib.sha256(args.catalog.read_bytes()).hexdigest()
    if digest != "dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9":
        parser.error("expected the pinned molecule_co.inp")
    data = samples(args.size)
    predict = prepare(args.catalog, data[0]["density"][0], restart=8, collider="2",
                      channels=args.channels, spectral_batch_size=args.spectral_batch_size)
    if args.rt < 1 or jax.device_count() % args.rt:
        parser.error("--rt must divide the global device count")
    devices = np.array(jax.devices())
    if args.rt_placement != "default":
        groups = [[d for d in devices if d.process_index == i] for i in range(jax.process_count())]
        if len({len(group) for group in groups}) != 1:
            parser.error("explicit placement needs equal device counts on all processes")
        devices = np.array(groups)
        if args.rt_placement == "local":
            if devices.shape[1] % args.rt:
                parser.error("local RT groups must divide the per-process device count")
        else:
            if len(groups) < 2 or args.rt < 2:
                parser.error("cross RT groups need multiple processes and --rt >= 2")
            devices = devices.T
    mesh = Mesh(devices.reshape(-1, args.rt), ("data", "rt"))
    if jax.process_index() == 0:
        print("RT rows of (process, device)", [[(d.process_index, d.id) for d in row] for row in mesh.devices])
    missing = -len(data[1]) % mesh.shape["data"]

    def pad(x):
        return np.concatenate((x, np.repeat(x[-1:], missing, axis=0)))

    clouds, target, weights = jax.tree.map(pad, data)
    weights[len(data[1]):] = 0.
    layout = NamedSharding(mesh, P("data"))
    # Identical small host fixtures on each process. For large data, read
    # just the requested global slices from storage in the callback.
    dtype = np.float64 if jax.config.x64_enabled else np.float32

    def place(x):
        return jax.make_array_from_callback(x.shape, layout, lambda i: x[i].astype(dtype))

    batch = jax.tree.map(place, (clouds, target, weights))
    local = batch[0]["density"].addressable_shards
    print("process", jax.process_index(), "local density slices", [(s.device.id, s.index[0]) for s in local],
          flush=True)
    rep = NamedSharding(mesh, P())
    params = {"log_abundance": jax.make_array_from_process_local_data(rep, np.array(0., dtype=dtype))}
    evaluate = jax.value_and_grad(objective(predict, mesh if args.rt > 1 else None), has_aux=True)

    def step(p, scenes):
        (value, valid), gradient = evaluate(p, scenes)
        proposal = jax.tree.map(lambda x, g: x - .5*g, p, gradient)
        ok = valid.all() & jnp.isfinite(value) & jnp.isfinite(proposal["log_abundance"])
        return ok, value, gradient, proposal

    ok, value, gradient, updated = jax.jit(step, out_shardings=rep)(params, batch)
    if not ok.addressable_data(0):
        raise RuntimeError("reject invalid batch or gradient")
    if jax.process_index() == 0:
        print(mesh, jax.tree.map(lambda a: a.addressable_data(0), (value, gradient, updated)))


if __name__ == "__main__":
    main()
