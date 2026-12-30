"""Global gradients through nonlocal excitation, polarized rays and two instruments."""
import os
from pathlib import Path
import subprocess
import sys


def test_global_loss(tmp_path):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_distributed_forward.py', run_name='__main__')",
         str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64="1"),
    )


if __name__ == "__main__":
    import runpy

    import jax
    import jax.numpy as jnp
    import numpy as np
    import pytest

    from jaxpolrt import (
        config_from_mapping, prepare_forward_camera, prepare_forward_illumination,
        prepare_line_catalogs, prepare_nonlocal_geometry, render_forward,
    )

    assert jax.default_backend() == "cpu" and jax.device_count() == 4 and jax.config.x64_enabled
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("rt",))
    files = runpy.run_path("tests/test_nonlte_zeeman.py")
    root = Path(sys.argv[1])
    oh = files["_OH"]
    files["_write_catalogs"](root, "OH", 17, (0., oh[0].frequency_hz / 29979245800.), (5, 5), oh)
    with (root / "gas.dat").open("a", encoding="utf-8") as stream:
        stream.write("1\n1 H2\n1\n1\n10\n1 2 1 3e-12\n")

    rule = dict(directions=np.concatenate((np.eye(3), -np.eye(3))).tolist(), weights_sr=[2*np.pi/3]*6)
    config = config_from_mapping({
        "input": {"cell_size_m": 1e14},
        "lines": {"oh": {
            "mode": "zeeman_nonlocal", "catalog": "gas.dat", "zeeman_catalog": "splitting.dat",
            "levels": 2, "transitions": [3], "temperature_k": 11., "abundance_per_h2": 1.5e-5,
            "micro_sigma_m_s": 42., "collider_fractions": {"1": 1.},
            "nonlocal_excitation": dict(rule, velocity_min_m_s=-700., velocity_max_m_s=700., channels=31, spectral_batch_size=12, krylov_restart=5),
        }},
        "illumination": dict(rule, frequencies_hz=[353e9], temperature_k=13., kappa_abs_m2_kg=1000.,
                             kappa_sca_m2_kg=600., krylov_restart=6),
        "observation": {
            "beam_fwhm_arcsec": 9., "beam_half_width": 1, "distance_m": 4e18,
            "receiver_gauss_order": 4, "receiver_velocity_edges_m_s": [-310., -70., 20., 244.],
            "oblique": {"image_shape": [3, 1], "pixel_size_m": [1e14, 1e14],
                        "los_direction": [1, 0, 2], "ray_batch_size": 2},
        },
    }, base_dir=root)
    fields = dict(density=np.arange(1, 5).reshape(2, 1, 2)*1e-18, velocity=np.zeros(3),
                  magnetic_field=np.array([2., 3., 4.])*1e-9)
    camera = prepare_forward_camera(config, fields)
    light = prepare_forward_illumination(config, fields, camera=camera)
    catalogs = prepare_line_catalogs(config)
    geometry = prepare_nonlocal_geometry(config, fields)

    with pytest.raises(ValueError, match="same mesh"):
        render_forward(config, fields, camera=camera, illumination=light, line_catalogs=catalogs,
                       nonlocal_geometry=geometry, ray_mesh=mesh,
                       angle_mesh=jax.sharding.Mesh(np.array(jax.devices()), ("other",)))

    with pytest.raises(ValueError, match="requires angle_mesh"):
        render_forward(config, fields, camera=camera, line_catalogs=catalogs, illumination=light,
                       nonlocal_geometry=geometry, shard_krylov_basis=True)

    def predict(x, devices):
        params = {"lines": {"oh": {"abundance_per_h2": 1.5e-5*x[0]}},
                  "illumination": {"kappa_sca_m2_kg": 600*x[1]}}
        result = render_forward(config, dict(fields, density=fields["density"]*x[2]), parameters=params,
                                illumination=light, camera=camera, line_catalogs=catalogs,
                                nonlocal_geometry=geometry, ray_mesh=devices, angle_mesh=devices,
                                shard_krylov_basis=devices is not None)
        return (result["line_oh_receiver_iquv"]*1e20, result["illumination_beam_iquv"]*1e16,
                result["line_oh_beam_iquv"]*1e20)

    def loss(outputs):
        line, continuum, _ = outputs
        return jnp.mean(line**2) + .01*jnp.mean(continuum**2)

    def objective(x):
        outputs = predict(x, mesh)
        return loss(outputs), outputs

    x = jnp.ones(3)
    (_, (line, continuum, beam)), grad = jax.jit(jax.value_and_grad(objective, has_aux=True))(x)
    single = jax.jit(lambda p: predict(p, None))
    for got, expected in zip((line, continuum, beam), single(x), strict=True):
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-13)
    weights = np.polynomial.legendre.leggauss(4)[1]/2
    assert np.all(np.max(np.abs(line), axis=(0, 1, 2)) > 0)
    np.testing.assert_allclose(line, np.einsum("q,bqxyi->bxyi", weights, beam.reshape(3, 4, 3, 1, 4)))
    h = 1e-4
    fd = [(loss(single(x+h*v))-loss(single(x-h*v)))/(2*h) for v in np.eye(3)]
    assert np.all(np.isfinite(grad)) and np.all(np.abs(grad) > 1e-8)
    np.testing.assert_allclose(grad, fd, rtol=1e-5)
