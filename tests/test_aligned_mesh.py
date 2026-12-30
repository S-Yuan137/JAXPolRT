"""Two stellar scenes with independently solved complex coherencies."""
import os
from pathlib import Path
import subprocess
import sys


def test_aligned_mesh():
    subprocess.run(
        [sys.executable, "-c", "import runpy, sys; sys.path.append('tests'); "
         "runpy.run_path('tests/test_aligned_mesh.py', run_name='__main__')"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64="1"),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_forward_illumination, render_forward
    from test_aligned_star import _fields, _reference, _POINT, _T

    assert jax.default_backend() == "cpu" and jax.device_count() == 4 and jax.config.x64_enabled
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "rt"))
    fields = _fields()
    # Split one ordinate unequally to exercise padding without changing the dyad.
    directions = np.vstack([np.eye(3), -np.eye(3), np.eye(3)[0]])
    weights = np.array([.25, 1., 1., 1., 1., 1., .75])/6
    config = config_from_mapping({
        "input": {"cell_size_m": 1.},
        "illumination": {"phase_function": "aligned_dipole", "frequencies_hz": [1e12],
                         "temperature_k": 0., "ray_batch_size": 1, "directions": directions.tolist(),
                         "weights_sr": (weights*4*np.pi).tolist()},
        "observation": {"oblique": {"image_shape": [1, 1], "pixel_size_m": 1., "subpixels": 1,
                                    "los_direction": [-2, -1, -3], "sky_up": [0, 1, 0]}},
    })
    camera = prepare_forward_camera(config, fields)
    illumination = prepare_forward_illumination(config, fields, camera=camera)

    def scene(scale, light):
        inputs = dict(fields, illumination_scattering_jones_real_sqrt_m2_kg=scale*_T.real[None],
                      illumination_scattering_jones_imag_sqrt_m2_kg=scale*_T.imag[None],
                      illumination_source_luminosity_w_hz=light*fields["illumination_source_luminosity_w_hz"])
        output = render_forward(config, inputs, camera=camera, illumination=illumination,
                                angle_mesh=mesh, ray_mesh=mesh, shard_krylov_basis=True)
        return jnp.stack([output[key].ravel() for key in ("illumination_direct_iquv", "illumination_diffuse_iquv")])

    lights = np.array([.7, 1.3])
    batch = jax.device_put(lights, NamedSharding(mesh, P("data")))
    images = jax.vmap(scene, in_axes=(None, 0))

    def reference(scale):
        return np.stack([_reference([_POINT[0], scale, light], directions, weights) for light in lights])

    h = 1e-4
    fd = (reference(1+h) - reference(1-h))/(2*h)
    value, tangent = jax.jit(lambda s, b: jax.jvp(lambda x: images(x, b), (s,), (1.,)))(1., batch)
    np.testing.assert_allclose(value, reference(1.), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(tangent, fd, rtol=3e-6, atol=1e-10)
    grad = jax.jit(jax.grad(lambda s, b: jnp.sum(images(s, b)**2)))(1., batch)
    np.testing.assert_allclose(grad, 2*np.sum(reference(1.)*fd), rtol=1e-6)

    # Oblique thermal equilibrium fixes the absolute 4pi normalization.
    from jaxpolrt import prepare_aligned_material, solve_aligned_cartesian

    def equilibrium(density, iterations):
        material = prepare_aligned_material(
            density, fields["illumination_absorption_tensor_m2_kg"],
            fields["illumination_retardance_tensor_rad_m2_kg"], _T[None],
        )
        corners = (2*np.indices((2, 2, 2)).reshape(3, -1).T-1)/np.sqrt(3.)
        return solve_aligned_cartesian(
            material, 1., corners, np.full(8, np.pi/2), 1., incident_stokes=[1., 0., 0., 0.],
            angle_mesh=Mesh(np.array(jax.devices()), ("rt",)), maxiter=iterations,
        )

    density = np.array([.6, 1.3]).reshape(2, 1, 1)
    solve = jax.jit(equilibrium, static_argnums=1)
    result = solve(density, 8)
    assert result.converged and result.relative_residual <= 1e-10
    np.testing.assert_allclose(result.moments, np.broadcast_to(np.eye(3)/3, result.moments.shape), atol=1e-10)
    failed = solve(density, 0)
    assert not failed.converged and np.isnan(failed.moments).all()
