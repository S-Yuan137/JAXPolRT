"""Two receiver windows, one three-level population solve and one global loss."""
import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_line_catalogs
from jaxpolrt import prepare_nonlocal_geometry, render_forward


# Illustrative LAMDA-format ladder. The rates are for exercise only.
LADDER = """Demo
28
3
1 0 1
2 4 3
3 12 5
2
1 2 1 7e-8 119.9169832
2 3 2 7e-7 239.8339664
1
1 H2
3
1
10
1 2 1 3e-11
2 3 1 1e-11
3 3 2 5e-11
"""


def prepare(catalog, density, restart=None, *, shard_basis=False, collider="1", channels=33, spectral_batch_size=64,
            cell_mesh=None, oblique_rule=False, chord_order=1):
    """Prepare only static inputs. Supply the actual material at each step."""
    axes = np.eye(3)
    if oblique_rule:
        axes = np.array([[1., .4, -.6], [.8, -1., .3], [.2, .1, 1.]])
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    rule = dict(chord_order=chord_order, chord_layout="grouped" if chord_order > 1 else "compact",
                velocity_min_m_s=-800., velocity_max_m_s=800., channels=channels,
                spectral_batch_size=spectral_batch_size,
                directions=np.concatenate((axes, -axes)).tolist(),
                weights_sr=[4 * np.pi / 6] * 6, ray_batch_size=16)
    if restart is not None:
        rule["krylov_restart"] = restart
    config = config_from_mapping({
        "input": {"cell_size_m": 1e14},
        "lines": {"demo": {
            "catalog": str(catalog), "levels": 3, "mode": "nonlocal", "transitions": [1, 2],
            "abundance_per_h2": 1e-5, "micro_sigma_m_s": 80.,
            "collider_fractions": {collider: 1.}, "nonlocal_excitation": rule,
        }},
        "observation": {
            "oblique": {"image_shape": [5, 3], "los_direction": [1, 0, 2], "ray_batch_size": 4},
            "line_velocity_min_m_s": -400., "line_velocity_max_m_s": 400., "line_channels": 9,
            "receiver_velocity_edges_m_s": [-350., -70., 60., 350.],
            "beam_fwhm_arcsec": 9., "beam_half_width": 1, "distance_m": 4e18,
        },
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32"},
    })
    grid = {"density": density}
    camera = prepare_forward_camera(config, grid, column_mesh=cell_mesh)
    geometry = prepare_nonlocal_geometry(config, grid)
    catalogs = prepare_line_catalogs(config)

    def predict(params, fields, mesh, plan=None):
        output = render_forward(
            config, fields, camera=camera if plan is None else plan, line_catalogs=catalogs, nonlocal_geometry=geometry,
            parameters={"lines": {"demo": {"abundance_per_h2": 1e-5 * jnp.exp(params["log_abundance"])}}},
            angle_mesh=mesh, ray_mesh=mesh, shard_krylov_basis=shard_basis, column_mesh=cell_mesh,
        )
        # Transition, receiver, x, y. Scale before squaring in single precision.
        image = output["line_demo_receiver_iquv"][..., 0] * 1e17
        valid = output["line_demo_excitation_converged"]
        if plan is not None:
            return image, (valid, output["line_demo_population_fraction"], output["line_demo_excitation_relative_balance_error"])
        return image, valid

    return predict if cell_mesh is None else (predict, camera)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-basis", action="store_true", help="use distributed row GMRES with restart 8")
    parser.add_argument("--cells", type=int, help="spatially shard an N cubed grid over a 1D mesh")
    parser.add_argument("--oblique-rule", action="store_true", help="use six non-axial excitation directions")
    parser.add_argument("--chord-order", type=int, default=1, help="within-cell quadrature order (1 to 6)")
    args = parser.parse_args()
    shard = args.shard_basis
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    replicated = NamedSharding(mesh, P())
    if args.cells is not None:
        n = args.cells
        if n < 1 or n % mesh.size or shard:
            parser.error("--cells requires a positive multiple of device count and includes basis sharding")
        shape = (n,)*3
    else:
        shape = (3, 2, 4)
    fields = {"density": np.linspace(2e-18, 6e-18, np.prod(shape)).reshape(shape),
              "gas_temperature_k": 10., "velocity": np.array([60., 0., 15.])}
    with TemporaryDirectory() as folder:
        catalog = Path(folder) / "demo.dat"
        catalog.write_text(LADDER, encoding="utf-8")
        options = dict(oblique_rule=args.oblique_rule, chord_order=args.chord_order)
        if args.cells:
            predict, camera = prepare(catalog, fields["density"], restart=8, cell_mesh=mesh, **options)
        else:
            predict = prepare(catalog, fields["density"], restart=8 if shard else None, shard_basis=shard, **options)

    if args.cells:
        cells = NamedSharding(mesh, P("rt"))

        def objective(log_abundance, density, plan):
            inputs = {"density": density, "gas_temperature_k": 10., "velocity": np.array([60., 0., 15.])}
            image, aux = predict({"log_abundance": log_abundance}, inputs, None, plan)
            return jnp.mean(image**2), aux

        inputs = (jax.device_put(0., replicated), jax.device_put(fields["density"], cells), camera)
        layouts = ((replicated, (replicated, cells, cells)), (replicated, cells))
        start = time.perf_counter()
        step = jax.jit(jax.value_and_grad(objective, (0, 1), has_aux=True),
                       out_shardings=layouts).lower(*inputs).compile()
        print("compile_s", time.perf_counter()-start, step.memory_analysis())
        hlo = step.as_text()
        print("all_gather_sites", hlo.count(" all-gather("), "all_to_all_sites", hlo.count(" all-to-all("))
        for _ in range(3):
            start = time.perf_counter()
            (value, (ok, levels, error)), (gradient, grad_rho) = jax.block_until_ready(step(*inputs))
            print("seconds", time.perf_counter()-start)
        if not ok or not jnp.isfinite(value+gradient) or not jnp.isfinite(grad_rho).all():
            raise RuntimeError("reject invalid solution or gradient")
        print("loss", value, "gradient", gradient, "balance", error.max())
        print("local shapes", [x.addressable_shards[0].data.shape for x in (inputs[1], levels, error, grad_rho)])
        return

    def loss(params, material, target):
        image, valid = predict(params, material, mesh)
        return jnp.mean((image - target)**2), valid

    step = jax.jit(jax.value_and_grad(loss, has_aux=True), out_shardings=replicated)
    inputs = ({"log_abundance": 0.}, fields, np.zeros((2, 3, 5, 3)))
    (value, valid), gradient = step(*jax.device_put(inputs, replicated))
    if not valid or not jnp.isfinite(value) or not jnp.isfinite(gradient["log_abundance"]):
        raise RuntimeError("reject step: invalid excitation, loss or derivative")
    print(mesh, value, gradient)


if __name__ == "__main__":
    main()
