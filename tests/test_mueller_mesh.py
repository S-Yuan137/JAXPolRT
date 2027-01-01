"""All incoming Stokes beams must reach each outgoing RT shard."""
import os
from pathlib import Path
import subprocess
import sys


def test_mueller_mesh():
    subprocess.run(
        [sys.executable, "-c", "import runpy, sys; sys.path.append('tests'); "
         "runpy.run_path('tests/test_mueller_mesh.py', run_name='__main__')"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64="1"),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_forward_illumination, render_forward
    from test_mueller_grid import _NODES, _TABLE, _RANDOM, _reference

    assert jax.default_backend() == "cpu" and jax.device_count() == 4 and jax.config.x64_enabled
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "rt"))
    fields = dict(density=np.ones((1, 1, 1)), illumination_scattering_cosine=_NODES,
                  illumination_mueller_matrix=.8*_TABLE + .2*_RANDOM,
                  illumination_boundary_intensity=np.eye(6)[0][None, :, None, None])
    config = config_from_mapping({
        "input": {"cell_size_m": 1.},
        "illumination": {"phase_function": "mueller", "frequencies_hz": [1e12],
                         "temperature_k": 0., "kappa_abs_m2_kg": .25, "kappa_sca_m2_kg": .8},
        "observation": {"oblique": {"image_shape": [1, 1], "pixel_size_m": 1., "subpixels": 1,
                                    "los_direction": [-2, -1, -3], "sky_up": [0, 1, 0]}},
    })
    camera = prepare_forward_camera(config, fields)
    illumination = prepare_forward_illumination(config, fields, camera=camera)

    def scene(mix, scattering):
        inputs = dict(fields, illumination_mueller_matrix=mix*_TABLE + (1-mix)*_RANDOM)
        out = render_forward(config, inputs, camera=camera, illumination=illumination, angle_mesh=mesh,
                             ray_mesh=mesh, shard_krylov_basis=True,
                             parameters={"illumination": {"kappa_sca_m2_kg": scattering}})
        return out["illumination_iquv"].ravel()

    scales = np.array([.55, .8])
    batch = jax.device_put(scales, NamedSharding(mesh, P("data")))
    images = jax.vmap(scene, in_axes=(None, 0))

    def reference(mix):
        return np.stack([_reference(mix, s) for s in scales])

    h = 1e-4
    fd = (reference(.8+h) - reference(.8-h))/(2*h)
    value, tangent = jax.jit(lambda s, b: jax.jvp(lambda x: images(x, b), (s,), (1.,)))(.8, batch)
    np.testing.assert_allclose(value, reference(.8), rtol=1e-8)
    np.testing.assert_allclose(tangent, fd, rtol=3e-6)
    grad = jax.jit(jax.grad(lambda s, b: jnp.sum(images(s, b)**2)))(.8, batch)
    np.testing.assert_allclose(grad, 2*np.sum(reference(.8)*fd), rtol=1e-6)

    # Compare every swept Stokes vector against explicit ordered paths.
    from jaxpolrt import cell_center_ray_paths, solve_mueller_cartesian

    rt = Mesh(np.array(jax.devices()), ("rt",))
    directions = (2*np.indices((2, 2, 2)).reshape(3, -1).T - 1)/np.sqrt(3.)
    density = np.linspace(.3, 1., 6).reshape(3, 2, 1)
    paths = cell_center_ray_paths(density.shape, 1., directions)
    boundary = np.eye(8, 1)*np.array([1., .04, .01, .03])

    def solve(s, **options):
        return solve_mueller_cartesian(
            density, s*density, .3, directions, np.full(8, np.pi/2), scattering_cosine=_NODES,
            mueller_matrix=_TABLE, incident_stokes=boundary, krylov_restart=8, **options,
        )

    def sweep(s):
        result = solve(s, angle_mesh=rt, shard_krylov_basis=True, cell_size_m=1., oblique_sweep=True)
        return result.intensity, result.relative_residual

    out = NamedSharding(rt, P("rt")), NamedSharding(rt, P())
    full, residual = jax.jit(sweep, out_shardings=out)(.6)
    assert residual <= 1e-10
    assert all(shard.data.shape == (2, 3, 2, 1, 4) for shard in full.addressable_shards)
    serial = jax.jit(lambda s: solve(s, paths=paths))
    reference_field = serial(.6)
    assert reference_field.converged and reference_field.angular_conservation_error < 1e-12
    np.testing.assert_allclose(full, reference_field.intensity, rtol=1e-8, atol=1e-12)
    short = jax.jit(lambda s: solve(s, paths=paths, angle_mesh=rt, maxiter=0))(.6)
    assert not short.converged and np.isnan(short.intensity).all()

    # Uneven directions and nonuniform weights in the reduced GMRES solve.
    axes = np.vstack([np.eye(3), -np.eye(3)])
    rho = np.linspace(.25, 1.1, 6).reshape(3, 2, 1)
    chords = cell_center_ray_paths(rho.shape, .4, axes)

    def reduced(s, capacity):
        options = {} if capacity is None else dict(
            angle_mesh=rt, shard_krylov_basis=True, mueller_active_cells=capacity, mueller_angular_rank=10,
        )
        solution = solve_mueller_cartesian(
            .25*rho, s*rho*(rho > .5), .1, axes, np.tile([1., 2., 3.], 2)*np.pi/3,
            chords, _NODES, _TABLE, incident_stokes=boundary[:6], krylov_restart=8, **options,
        )
        return jnp.mean(solution.intensity**2)

    check = jax.jit(jax.value_and_grad(reduced), static_argnums=1)
    np.testing.assert_allclose(check(.6, 4), check(.6, None), rtol=1e-7)
    assert np.isnan(check(.6, 3)).all()
