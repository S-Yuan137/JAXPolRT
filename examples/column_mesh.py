"""Distributed OH and dust training without a full-volume device copy."""
import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from jaxpolrt import (
    config_from_mapping, observer_axes,
    prepare_forward_camera, prepare_line_catalogs, render_forward,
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


def model(directory, los, size, mesh=None, prescribed=False, *, oblique=None, rays=None,
          tile_rows=None, depth=None, depth_block=None, mixed=False):
    spacing = 5e14/size if depth is None else [5e14/size, 5e14/size, 5e14/depth]
    view = {"los_axis": los} if oblique is None else {"oblique": oblique}
    line = dict(mode="zeeman_populations" if prescribed else "zeeman",
                catalog="gas.dat", zeeman_catalog="splitting.dat", transitions=[3], micro_sigma_m_s=50.)
    if depth_block is not None:
        line["axial_depth_block"] = depth_block
    if mixed:
        line.update(dust_kappa_i_m2_kg=2., dust_kappa_p_m2_kg=.2)
    if not prescribed:
        line["abundance_per_h2"] = 2e-6
    config = config_from_mapping({
        "input": {"cell_size_m": spacing},
        "dust": {"kappa_i_m2_kg": 2., "kappa_p_m2_kg": .25},
        "lines": {"oh": line},
        "observation": {**view, "dust_frequencies_hz": [230e9, 353e9],
                        "output_contrast": True, "beam_fwhm_arcsec": 5., "distance_m": 4e18, "beam_half_width": 2, "receiver_velocity_edges_m_s": [-300., -60., 60., 300.],
                        "receiver_gauss_order": 4},
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32", "channel_batch_size": 4,
                "axial_tile_rows": tile_rows},
    }, base_dir=directory)
    catalogs = prepare_line_catalogs(config)

    def predict(params, cloud, camera=None):
        fields = dict(cloud, density=cloud["density"]*jnp.exp(params[0]),
                      magnetic_field=cloud["magnetic_field"]*jnp.exp(params[1]))
        result = render_forward(config, fields, line_catalogs=catalogs, column_mesh=mesh,
                                camera=camera, ray_mesh=rays,
                                column_count=size if mesh is not None and camera is None else None)
        return (result["line_oh_contrast_iquv"]*1e20, result["line_oh_receiver_iquv"]*1e20,
                result["dust_contrast_iquv"]*1e18)

    if oblique is not None:
        shape = {"density": jax.ShapeDtypeStruct((size,)*3, jnp.float32)}
        return predict, prepare_forward_camera(config, shape, column_mesh=mesh)
    return predict


def synthetic(size, los, mesh, axis=None, *, depth=None):
    # Replace each callback with a memory-mapped SI field's __getitem__.
    if axis is None:
        axis = "xyz".index(observer_axes(los_axis=los)[1][1])
    shape = (size, size, depth or size)

    def field(fn, components=()):
        dims = shape + components

        def read(index):
            xyz = np.ix_(*(np.arange(n)[i] / n for n, i in zip(shape, index[:3], strict=True)))
            return fn(*np.broadcast_arrays(*xyz))

        return columns(dims, axis, mesh, read)

    return dict(
        density=field(lambda x, y, z: 2e-18*(1+x+y+z)),
        gas_temperature_k=field(lambda x, y, z: 10.+x+2*z),
        dust_temperature_k=field(lambda x, y, z: 14.+y),
        velocity=field(lambda x, y, z: np.stack((80*y, 60*z, 120*x-40), -1), (3,)),
        magnetic_field=field(lambda x, y, z: 1e-8*np.stack((1+y, .4+z, .1+x), -1), (3,)),
    )


def loss(predict, params, cloud, camera=None):
    _, receiver, dust = predict(params, cloud, camera)
    return jnp.mean(receiver**2) + jnp.mean(dust**2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output from oh_nonlocal_scene.py")
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--los", default="+z")
    parser.add_argument("--auto", action="store_true", help="compare automatic partitioning on divisible grids")
    parser.add_argument("--oblique", action="store_true", help="tilted LOS, --auto compares replicated ray_mesh")
    args = parser.parse_args()
    if args.size < 1 or (args.auto and args.size % jax.device_count()):
        parser.error("use a positive size, divisible by device count for --auto")
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    rep = NamedSharding(mesh, P())
    params = jax.device_put(jnp.zeros(2), rep)
    columns_mesh = None if args.auto else mesh
    camera = fixed = None
    start = time.perf_counter()
    if args.oblique:
        view = dict(los_direction=[1., -2., 3.], image_shape=[16, 16], pixel_size_m=4e13,
                    ray_batch_size=8, subpixels=1)
        predict, prepared = model(args.directory, args.los, args.size, columns_mesh, oblique=view,
                                  rays=mesh if args.auto else None)
        if args.auto:
            fixed = prepared
        else:
            camera = prepared
            print("local route shapes", [a.addressable_shards[0].data.shape for a in jax.tree.leaves(camera)])
        cloud = synthetic(args.size, args.los, mesh, axis=2 if args.auto else camera.axis)
        if args.auto:
            cloud = jax.device_put(cloud, rep)
    else:
        cloud = synthetic(args.size, args.los, mesh)
        predict = model(args.directory, args.los, args.size, columns_mesh)
    jax.block_until_ready((camera, cloud))
    print("prepare_s", time.perf_counter()-start)
    objective = jax.value_and_grad(lambda p, c, cam: loss(predict, p, c, fixed if cam is None else cam),
                                   argnums=(0, 1))
    layouts = jax.tree.map(lambda x: x.sharding, cloud)
    start = time.perf_counter()
    step = jax.jit(objective, out_shardings=(rep, (rep, layouts))).lower(params, cloud, camera).compile()
    print(mesh, params.dtype, "compile_s", time.perf_counter()-start)
    print(step.memory_analysis())
    for line in step.as_text().splitlines():
        if any(op in line for op in (" all-gather(", " all-reduce(", " all-to-all(")):
            print(line.split("metadata=")[0][:160])
    for _ in range(3):
        start = time.perf_counter()
        value, (grad, fields) = jax.block_until_ready(step(params, cloud, camera))
        print("seconds", time.perf_counter()-start)
    print("loss", value, "gradient", grad)
    assert jnp.isfinite(value) and jnp.isfinite(grad).all()
    for key, field in fields.items():
        print(key, field.addressable_shards[0].data.shape)
        assert jnp.isfinite(field).all()
