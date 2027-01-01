"""Non-grey temperature to polarized beam loss on one RT mesh."""
import argparse
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from jaxpolrt import (
    cell_center_ray_paths, config_from_mapping, planck_nu, prepare_forward_camera,
    render_forward, solve_dust_equilibrium,
)


def scene(n):
    shape, spacing = (n,)*3, 1e14/n
    rho = np.linspace(1e-15, 4e-15, n**3).reshape(shape)
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    paths = cell_center_ray_paths(shape, spacing, directions)
    bands = np.arange(1, 9)*230e9
    cfg = config_from_mapping({
        "input": {"cell_size_m": spacing},
        "dust": {"kappa_i_m2_kg": 1., "kappa_p_m2_kg": .15},
        "observation": {
            "dust_frequencies_hz": bands[:4].tolist(), "output_contrast": True,
            "beam_fwhm_arcsec": 1., "beam_half_width": 1, "distance_m": 4e18,
            "oblique": {"los_direction": [1, 2, 3], "image_shape": [5, 5],
                        "pixel_size_m": 2e13, "ray_batch_size": 3},
        },
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32"},
    })
    camera = prepare_forward_camera(cfg, {"density": rho})
    tol = 1e-9 if jax.config.x64_enabled else 5e-6

    def observe(params, mesh):
        density = rho*jnp.exp(params[0])
        bath = planck_nu(bands[:, None], jnp.linspace(10., 16., 6)*jnp.exp(params[1]))
        solution = solve_dust_equilibrium(
            bands, np.full(8, 230e9), (bands/1e12)**1.5, density, [1., 2., 3.]*2, paths, bath,
            heating_w_kg=.001*jnp.exp(params[2]), angle_mesh=mesh, tolerance=tol, linear_tolerance=tol,
        )
        fields = {"density": density, "dust_temperature_k": solution.temperature_k,
                  "magnetic_field": np.array([1., -.5, .3])*1e-8}
        out = render_forward(cfg, fields, camera=camera, ray_mesh=mesh)
        image = out["dust_beam_iquv"]*1e16
        return jnp.mean(image**2), (solution.converged, solution.relative_energy_error.max(),
                                    out["dust_iquv"]*1e16, image)

    return observe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=16)
    args = parser.parse_args()
    observe = scene(args.size)
    devices = np.array(jax.devices())
    mesh = Mesh(devices, ("rt",))
    for layout in (None, mesh):
        placement = NamedSharding(mesh, P()) if layout else jax.sharding.make_single_device_sharding(devices[0])
        p = jax.device_put(jnp.zeros(3), placement)
        start = time.perf_counter()
        step = jax.jit(jax.value_and_grad(lambda x: observe(x, layout), has_aux=True),
                       in_shardings=placement, out_shardings=placement).lower(p).compile()
        print(layout, p.dtype, "compile_s", time.perf_counter()-start,
              "temp_bytes", step.memory_analysis().temp_size_in_bytes,
              "all_reduce_sites", step.as_text().count(" all-reduce("))
        for _ in range(3):
            start = time.perf_counter()
            ((loss, (ok, error, native, beam)), grad) = jax.block_until_ready(step(p))
            print("seconds", time.perf_counter()-start)
        print("loss", loss, "gradient", grad, "energy error", error)
        assert ok and np.isfinite(grad).all()
        if layout is None:
            reference = loss, grad, native, beam
        else:
            for value, expected in zip((loss, grad, native, beam), reference):
                np.testing.assert_allclose(value, expected, rtol=2e-7 if jax.config.x64_enabled else 5e-4, atol=1e-10)
