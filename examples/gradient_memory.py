"""Measure three scalar-loss signatures on the same camera and cloud."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

import column_mesh
import nonlocal_mesh
from oh_nonlocal_scene import make_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--nonlocal-line", action="store_true")
    mode.add_argument("--mixed", action="store_true", help="prescribed OH, polarized boundary and mixed dust")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--depth-block", type=int)
    parser.add_argument("--depth", type=int, help="Z layers at fixed physical thickness (+z camera)")
    parser.add_argument("--tile-rows", type=int)
    parser.add_argument("--residuals", action="store_true")
    parser.add_argument("--signature", choices=("forward", "shared", "material"))
    args = parser.parse_args()
    tiled = args.tile_rows is not None or args.depth_block is not None
    if args.cells < 1 or (args.nonlocal_line and (tiled or args.cells % jax.device_count())):
        parser.error("positive cells required; nonlocal uses an oblique camera and needs divisible cells")
    if args.depth is not None and (args.depth < 1 or args.nonlocal_line):
        parser.error("--depth requires a positive axial depth")
    n = args.cells
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    print(jax.__version__, mesh, jax.default_backend(), "x64", jax.config.x64_enabled)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        if args.nonlocal_line:
            catalog = root / "demo.dat"
            catalog.write_text(nonlocal_mesh.LADDER)
            density = np.linspace(2e-18, 6e-18, n**3).reshape((n,)*3)
            predict, plan = nonlocal_mesh.prepare(catalog, density, restart=8, cell_mesh=mesh)
            cloud = jax.device_put(density, NamedSharding(mesh, P("rt")))
            params = jnp.zeros(())

            def loss(p, c, camera):
                image, (valid, _, _) = predict({"log_abundance": p}, {
                    "density": c, "gas_temperature_k": 10., "velocity": np.array([60., 0., 15.])
                }, None, camera)
                return jnp.where(valid, jnp.mean(image**2), jnp.nan)
        else:
            make_scene(root)
            predict = column_mesh.model(root, "+z", n, mesh, tile_rows=args.tile_rows,
                                        depth=args.depth, depth_block=args.depth_block,
                                        prescribed=args.mixed, mixed=args.mixed)
            cloud = column_mesh.synthetic(n, "+z", mesh, depth=args.depth)
            if args.mixed:
                # Independent material inputs after initialization. The
                # shared density scale changes dust at fixed OH populations.
                cloud["oh_populations_m3"] = (cloud["density"] * 1e18)[..., None] * jnp.array([200., 190.])
                cloud["oh_boundary_iquv"] = jnp.array([1., .03, -.02, .001]) * 1e-21
            params, plan = jnp.zeros(2), None

            def loss(p, c, camera):
                _, receiver, dust = predict(p, c, camera)
                # Weight physical sky rows after trimming and instrument response.
                w = jnp.linspace(.5, 1.5, n).reshape(1, n, 1, 1)

                def mse(cube):
                    weights = jnp.broadcast_to(w, cube.shape)
                    return jnp.sum(weights * cube**2) / jnp.sum(weights)

                return mse(receiver) + mse(dust)

    inputs = jax.device_put(params, NamedSharding(mesh, P())), cloud, plan
    jax.block_until_ready(inputs)
    if args.residuals:
        # Abstract pullback leaves include captured inputs. XLA may
        # alias or eliminate them, so these are not live allocation sizes.
        for name, index in (("shared", 0), ("material", 1)):
            def pullback(p, c, camera):
                if index == 0:
                    return jax.vjp(lambda x: loss(x, c, camera), p)[1]
                return jax.vjp(lambda x: loss(p, x, camera), c)[1]

            leaves = jax.tree.leaves(jax.eval_shape(pullback, *inputs))
            print(name, "pullback", Counter((str(x.dtype), x.shape) for x in leaves))
    for label, fn in (("forward", loss), ("shared", jax.value_and_grad(loss)),
                      ("material", jax.value_and_grad(loss, 1))):
        if args.signature and label != args.signature:
            continue
        start = perf_counter()
        compiled = jax.jit(fn).lower(*inputs).compile()
        stats = compiled.memory_analysis()
        print(label, "compile", perf_counter()-start, "args/temp/output/alias",
              stats.argument_size_in_bytes, stats.temp_size_in_bytes,
              stats.output_size_in_bytes, stats.alias_size_in_bytes, flush=True)
        if not args.compile_only:
            elapsed = []
            for _ in range(4):
                start = perf_counter()
                result = jax.block_until_ready(compiled(*inputs))
                elapsed.append(perf_counter()-start)
            if not all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(result)):
                raise RuntimeError("invalid loss or derivative")
            print("loss", jax.tree.leaves(result)[0], "first/warm", elapsed, flush=True)
            if label == "shared":
                print("shared gradient", result[1])
            if label == "material":
                print("peak |gradient|", jax.tree.map(lambda x: float(jnp.max(jnp.abs(x))), result[1]))


if __name__ == "__main__":
    main()
