"""One differentiable observation on a device mesh. See docs/parallel.md."""
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from jaxpolrt import config_from_mapping, prepare_forward_camera, render_forward


def scene(image=(8, 5), grouped=False):
    cfg = config_from_mapping({
        "input": {"cell_size_m": 1e14},
        "dust": {"kappa_i_m2_kg": 2., "kappa_p_m2_kg": .25, "temperature_k": 14.},
        "zeeman": {"rest_frequency_hz": 1.667359e9, "coefficient_hz_per_t": 9.81e9,
                   "sigma_velocity_m_s": 95., "integrated_extinction_hz_m2_kg": 5e4},
        "observation": {
            "dust_frequencies_hz": [230e9, 300e9, 353e9, 420e9], "output_contrast": True,
            "line_velocity_min_m_s": -400., "line_velocity_max_m_s": 400., "line_channels": 7,
            "receiver_velocity_edges_m_s": [-350., -120., 50., 350.],
            "beam_fwhm_arcsec": 9., "beam_half_width": 1, "distance_m": 4e18,
            "oblique": {"los_direction": [1, 0, 2], "image_shape": image,
                        "subpixels": 2, "ray_batch_size": 3, "group_by_depth": grouped},
        },
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32", "channel_batch_size": 3},
    })
    rho = np.linspace(1e-16, 2e-16, 48).reshape(4, 4, 3)
    camera = prepare_forward_camera(cfg, {"density": rho})

    def observe(params, mesh):
        fields = {"density": rho * jnp.exp(params["log_density"]), "gas_temperature_k": 16.,
                  "velocity": np.array([20., -15., 60.]),
                  "magnetic_field": jnp.array([.4, .8, -1.]) * params["field"] * 1e-8}
        return render_forward(cfg, fields, camera=camera, ray_mesh=mesh)

    return observe


if __name__ == "__main__":
    mesh = Mesh(np.array(jax.devices()), ("ray",))
    replicated = NamedSharding(mesh, P())
    observe = scene()
    params = jax.device_put({"field": 1., "log_density": 0.}, replicated)

    def loss(p, target):
        # Scale SI specific intensity before squaring in FP32.
        signal = observe(p, mesh)["zeeman_receiver_iquv"] * 1e20
        return jnp.mean(jnp.square(signal - target))

    target = jax.device_put(jnp.zeros((3, 8, 5, 4)), replicated)
    step = jax.jit(jax.value_and_grad(loss), out_shardings=replicated)
    value, grad = step(params, target)
    print(mesh, value, grad)
