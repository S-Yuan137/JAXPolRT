"""Whole-column OH and dust training without a full-volume device copy."""
import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from jaxpolrt import (
    config_from_mapping, observer_axes,
    prepare_line_catalogs, render_forward,
)


def columns(shape, axis, mesh, read):
    """Read only local XYZ slabs. The callback accepts a tuple of slices."""
    layout = NamedSharding(mesh, P(*([None]*axis + ["rt"])))
    width = shape[axis]
    padded = list(shape)
    padded[axis] += -width % mesh.shape["rt"]

    def load(index):
        region = list(index)
        start, stop, _ = index[axis].indices(padded[axis])
        # Even an entirely padded shard receives valid material.
        region[axis] = slice(min(start, width-1), min(stop, width))
        slab = read(tuple(region))
        extra = stop-start-slab.shape[axis]
        if extra:
            widths = [(0, 0)]*slab.ndim
            widths[axis] = (0, extra)
            slab = np.pad(slab, widths, mode="edge")
        return np.asarray(slab, dtype=np.float64 if jax.config.x64_enabled else np.float32)

    return jax.make_array_from_callback(tuple(padded), layout, load)


def model(directory, los, size, mesh=None, prescribed=False):
    line = dict(mode="zeeman_populations" if prescribed else "zeeman",
                catalog="gas.dat", zeeman_catalog="splitting.dat", transitions=[3], micro_sigma_m_s=50.)
    if not prescribed:
        line["abundance_per_h2"] = 2e-6
    config = config_from_mapping({
        "input": {"cell_size_m": 5e14/size},
        "dust": {"kappa_i_m2_kg": 2., "kappa_p_m2_kg": .25},
        "lines": {"oh": line},
        "observation": {"los_axis": los, "dust_frequencies_hz": [230e9, 353e9],
                        "output_contrast": True, "beam_fwhm_arcsec": 5., "distance_m": 4e18, "beam_half_width": 2, "receiver_velocity_edges_m_s": [-300., -60., 60., 300.],
                        "receiver_gauss_order": 4},
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32", "channel_batch_size": 4},
    }, base_dir=directory)
    catalogs = prepare_line_catalogs(config)

    def predict(params, cloud):
        fields = dict(cloud, density=cloud["density"]*jnp.exp(params[0]),
                      magnetic_field=cloud["magnetic_field"]*jnp.exp(params[1]))
        result = render_forward(config, fields, line_catalogs=catalogs, column_mesh=mesh,
                                column_count=size if mesh is not None else None)
        return (result["line_oh_contrast_iquv"]*1e20, result["line_oh_receiver_iquv"]*1e20,
                result["dust_contrast_iquv"]*1e18)

    return predict


def synthetic(size, los, mesh):
    # Replace each callback with a memory-mapped SI field's __getitem__.
    axis = "xyz".index(observer_axes(los_axis=los)[1][1])
    shape = (size,)*3

    def field(fn, components=()):
        dims = shape + components

        def read(index):
            xyz = np.ix_(*(np.arange(size)[i] / size for i in index[:3]))
            return fn(*np.broadcast_arrays(*xyz))

        return columns(dims, axis, mesh, read)

    return dict(
        density=field(lambda x, y, z: 2e-18*(1+x+y+z)),
        gas_temperature_k=field(lambda x, y, z: 10.+x+2*z),
        dust_temperature_k=field(lambda x, y, z: 14.+y),
        velocity=field(lambda x, y, z: np.stack((80*y, 60*z, 120*x-40), -1), (3,)),
        magnetic_field=field(lambda x, y, z: 1e-8*np.stack((1+y, .4+z, .1+x), -1), (3,)),
    )


def loss(predict, params, cloud):
    _, receiver, dust = predict(params, cloud)
    return jnp.mean(receiver**2) + jnp.mean(dust**2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output from oh_nonlocal_scene.py")
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--los", default="+z")
    parser.add_argument("--auto", action="store_true", help="compare automatic partitioning on divisible grids")
    args = parser.parse_args()
    if args.size < 1 or (args.auto and args.size % jax.device_count()):
        parser.error("use a positive size, divisible by device count for --auto")
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    cloud = synthetic(args.size, args.los, mesh)
    predict = model(args.directory, args.los, args.size, None if args.auto else mesh)
    rep = NamedSharding(mesh, P())
    params = jax.device_put(jnp.zeros(2), rep)
    objective = jax.value_and_grad(lambda p, c: loss(predict, p, c), argnums=(0, 1))
    layouts = jax.tree.map(lambda x: x.sharding, cloud)
    start = time.perf_counter()
    step = jax.jit(objective, out_shardings=(rep, (rep, layouts))).lower(params, cloud).compile()
    print(mesh, params.dtype, "compile_s", time.perf_counter()-start)
    print(step.memory_analysis())
    for line in step.as_text().splitlines():
        if any(op in line for op in (" all-gather(", " all-reduce(", " all-to-all(")):
            print(line.split("metadata=")[0][:160])
    for _ in range(3):
        start = time.perf_counter()
        value, (grad, fields) = jax.block_until_ready(step(params, cloud))
        print("seconds", time.perf_counter()-start)
    print("loss", value, "gradient", grad)
    assert jnp.isfinite(value) and jnp.isfinite(grad).all()
    for key, field in fields.items():
        print(key, field.addressable_shards[0].data.shape)
        assert jnp.isfinite(field).all()
