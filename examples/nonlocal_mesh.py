"""Two receiver windows, one three-level population solve and one global loss."""
import argparse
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


def prepare(catalog, density, restart=None, *, shard_basis=False, collider="1", channels=33, spectral_batch_size=64):
    """Prepare only static inputs. Supply the actual material at each step."""
    rule = dict(velocity_min_m_s=-800., velocity_max_m_s=800., channels=channels,
                spectral_batch_size=spectral_batch_size,
                directions=np.concatenate((np.eye(3), -np.eye(3))).tolist(),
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
    camera = prepare_forward_camera(config, grid)
    geometry = prepare_nonlocal_geometry(config, grid)
    catalogs = prepare_line_catalogs(config)

    def predict(params, fields, mesh):
        output = render_forward(
            config, fields, camera=camera, line_catalogs=catalogs, nonlocal_geometry=geometry,
            parameters={"lines": {"demo": {"abundance_per_h2": 1e-5 * jnp.exp(params["log_abundance"])}}},
            angle_mesh=mesh, ray_mesh=mesh, shard_krylov_basis=shard_basis,
        )
        # Transition, receiver, x, y. Scale before squaring in single precision.
        return output["line_demo_receiver_iquv"][..., 0] * 1e17, output["line_demo_excitation_converged"]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-basis", action="store_true", help="use distributed row GMRES with restart 8")
    shard = parser.parse_args().shard_basis
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    replicated = NamedSharding(mesh, P())
    fields = {"density": np.linspace(2e-18, 6e-18, 24).reshape(3, 2, 4),
              "gas_temperature_k": 10., "velocity": np.array([60., 0., 15.])}
    with TemporaryDirectory() as folder:
        catalog = Path(folder) / "demo.dat"
        catalog.write_text(LADDER, encoding="utf-8")
        predict = prepare(catalog, fields["density"], restart=8 if shard else None, shard_basis=shard)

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
