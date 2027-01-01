"""Whole-ray transport from distributed XYZ material."""
import os
from pathlib import Path
import subprocess
import sys


def test_slab_mesh(tmp_path):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_slab_mesh.py', run_name='__main__')",
         str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64="1"),
    )


if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import pytest

    from examples.column_mesh import model, synthetic
    from examples.oh_nonlocal_scene import make_scene
    from jaxpolrt import config_from_mapping, prepare_forward_camera, render_forward

    assert jax.device_count() == 4 and jax.default_backend() == "cpu" and jax.config.x64_enabled
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    shape = (4, 5, 3)
    rho = np.linspace(.05, 4., np.prod(shape)).reshape(shape)
    temperature = np.linspace(9., 30., rho.size).reshape(shape)
    layout = NamedSharding(mesh, P(None, "rt"))

    def padded(x):
        return jax.device_put(np.pad(x, ((0, 0), (0, 3), (0, 0)), mode="edge"), layout)

    def planck(t):
        return 2*6.62607015e-34*1e36/299792458.**2/np.expm1(6.62607015e-22/(1.380649e-23*t))

    for sign in (-1, 1):
        cfg = config_from_mapping({
            "input": {"cell_size_m": 1.}, "dust": {"kappa_i_m2_kg": 3., "background_temperature_k": 7.},
            "observation": {"dust_frequencies_hz": [1e12], "output_contrast": True,
                            "oblique": {"los_direction": [sign, 3*sign, -sign], "image_shape": [7, 5],
                                        "subpixels": 2, "ray_batch_size": 2, "pixel_size_m": 1.5,
                                        "group_by_depth": True}},
        })
        original = prepare_forward_camera(cfg, {"density": rho})
        cam = prepare_forward_camera(cfg, {"density": rho}, column_mesh=mesh)
        assert cam.axis == 1 and len(cam.routes) == 2
        assert all(x.addressable_shards[0].data.shape[0] == 1 for x in jax.tree.leaves(cam))
        indices, length = original.camera.paths
        assert np.any(length.sum(-1) == 0)

        # Direct far-to-near formal integral, including an external bath.
        def reference(density):
            tau = 3.*density.ravel()[indices]*length
            source = planck(temperature.ravel()[indices])
            intensity = planck(7.)
            for k in reversed(range(tau.shape[-1])):
                intensity = intensity*np.exp(-tau[..., k]) - source[..., k]*np.expm1(-tau[..., k])
            return intensity.mean(-1)*1e16

        def image(d, t, camera):
            out = render_forward(cfg, {"density": d, "dust_temperature_k": t}, camera=camera, column_mesh=mesh)
            return out["dust_iquv"][0, ..., 0]*1e16

        direction = np.sin(rho)
        weights = np.cos(np.arange(35)).reshape(7, 5)

        @jax.jit
        def check(d, t, camera, delta):
            value, slope = jax.jvp(lambda x: image(x, t, camera), (d,), (delta,))
            grad = jax.grad(lambda x: (image(x, t, camera)*weights).sum())(d)
            return value, slope, grad

        value, tangent, grad = check(padded(rho), padded(temperature), cam, padded(direction))
        h = 1e-5
        fd = (reference(rho+h*direction)-reference(rho-h*direction))/(2*h)
        np.testing.assert_allclose(value, reference(rho), rtol=1e-12)
        np.testing.assert_allclose(tangent, fd, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(np.sum(weights*fd), np.sum(grad[:, :5]*direction), rtol=1e-7)
        np.testing.assert_array_equal(grad[:, 5:], 0.)
        with pytest.raises(ValueError, match="padded slab"):
            image(jnp.ones((4, 12, 3)), 10., cam)

    # Noncommuting OH layers, polarized incident radiation, beam and finite bins.
    directory = Path(sys.argv[-1])
    make_scene(directory)
    view = dict(los_direction=[1, -3, 2], image_shape=[4, 3], pixel_size_m=2e14,
                ray_batch_size=2, subpixels=2)
    predict, cam = model(directory, None, 5, mesh, prescribed=True, oblique=view)
    baseline, original = model(directory, None, 5, prescribed=True, oblique=view)
    cloud = synthetic(5, None, mesh, axis=cam.axis)
    scale = cloud["density"]*1e18
    cloud["oh_populations_m3"] = jnp.stack((300*scale, 170*scale), axis=-1)
    reference_cloud = jax.tree.map(lambda x: np.asarray(x)[:, :5], cloud)
    for fields in (cloud, reference_cloud):
        fields["oh_boundary_iquv"] = np.array([1., .08, -.02, .03])*1e-21
    p = jnp.array([.1, .2])
    dp = jnp.array([.15, -.23])

    @jax.jit
    def evaluate(params, data, camera):
        return jax.jvp(lambda x: predict(x, data, camera), (params,), (dp,))

    outputs, slopes = evaluate(p, cloud, cam)
    serial = jax.jit(lambda x: baseline(x, reference_cloud, original))
    h = 1e-4
    for actual, slope, ref, plus, minus in zip(
        outputs, slopes, serial(p), serial(p+h*dp), serial(p-h*dp), strict=True,
    ):
        peak = np.max(np.abs(ref), axis=(0, 1, 2))
        unit = np.where(peak > 0, peak, 1.)
        np.testing.assert_allclose(actual/unit, ref/unit, atol=1e-10)
        np.testing.assert_allclose(slope/unit, (plus-minus)/(2*h)/unit, atol=1e-7)
