"""Discrete Rayleigh multiple scattering with a star and a resolved diffuse field."""

import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, load_config, prepare_forward_camera, prepare_forward_illumination, render_forward
from jaxpolrt.workflow import main


_DX = 1e14
_UNIT = 1e-16
_POWER = 4 * np.pi * _UNIT * _DX**2
_STAR = np.array([.69, .73, .71])
_SKY = np.array([[3., 0., -2.], [-2., 13., -3.], [2., 1., 3.]]) / np.sqrt([[13], [182], [14]])
_FACES = np.array([.7, .3, .1, .8, .2, .5])


def _segment_lengths(delta):
    """Lengths in cell units from the embedded source to a point in the box."""
    start = np.indices((2, 2, 2)).reshape(3, -1).T - _STAR
    a, b = start / delta, (start + 1) / delta
    entry = np.maximum(0., np.minimum(a, b).max(axis=1))
    exit_ = np.minimum(1., np.maximum(a, b).min(axis=1))
    return np.maximum(exit_ - entry, 0.) * np.linalg.norm(delta)


def _reference(rho, temperature, absorption, scattering, power, faces):
    # Use all nine entries of the world coherency tensor per cell. The
    # volume quadrature is six axial directions with equal solid angles.
    identity = np.eye(3)
    chi = (absorption + scattering) * rho.ravel()
    nu = 1.e12
    thermal = (2 * 6.62607015e-34 * nu**3 / 299792458.**2 / _UNIT
               / np.expm1(6.62607015e-34 * nu / (1.380649e-23 * temperature.ravel())))
    rhs = np.zeros((8, 3, 3))
    feedback = np.zeros((8, 9, 8, 9))
    for i, cell in enumerate(np.ndindex(rho.shape)):
        delta = np.array(cell) + .5 - _STAR
        n = delta / np.linalg.norm(delta)
        flux = power * np.exp(-_segment_lengths(delta) @ chi) / (delta @ delta)
        rhs[i] = flux * (identity - np.outer(n, n)) / (8 * np.pi)
        for face, light in enumerate(faces):
            axis = face // 2
            projector = identity - np.outer(identity[axis], identity[axis])
            # The centre sees half its own cell, then at most one full neighbour.
            segments = [(i, .5)]
            if cell[axis] != face % 2:
                upstream = list(cell)
                upstream[axis] = face % 2
                segments.append((np.ravel_multi_index(upstream, rho.shape), 1.))
            transmission = 1.
            for j, length in segments:
                depth = chi[j] * length
                integral = -np.expm1(-depth) / chi[j] if chi[j] else length
                factor = transmission * integral * rho.ravel()[j] / 6
                rhs[i] += factor * absorption * thermal[j] * projector / 2
                feedback[i, :, j] += factor * 1.5 * scattering * np.kron(projector, projector)
                transmission *= np.exp(-depth)
            rhs[i] += transmission * light * projector / 12
    moments = np.linalg.solve(np.eye(72) - feedback.reshape(72, 72), rhs.ravel()).reshape(8, 3, 3)

    # The central camera ray enters at -z and crosses the central corner.
    sky = _SKY[:2]
    beam = faces[4] * np.eye(2) / 2
    length = 1 / _SKY[2, 2]
    for j in (0, 7):
        depth = chi[j] * length
        integral = -np.expm1(-depth) / chi[j] if chi[j] else length
        source = absorption * thermal[j] * np.eye(2) / 2 + 1.5 * scattering * sky @ moments[j] @ sky.T
        beam = np.exp(-depth) * beam + rho.ravel()[j] * integral * source
    # The actual stellar ray differs from the central camera ray.
    delta = _SKY[2] * np.min((2 - _STAR) / _SKY[2])
    direct = power * np.exp(-_segment_lengths(delta) @ chi)
    return np.array([np.trace(beam), beam[0, 0] - beam[1, 1], 2 * beam[0, 1], direct])


def test_oblique_rayleigh_star(tmp_path):
    x, y, z = np.indices((2, 2, 2))
    rho = .6 + .3 * x + .15 * y + .4 * z
    temperature = 12. + 2 * x + 4 * y - z
    fields = {
        "density": rho / _DX, "illumination_temperature_k": temperature,
        # Coincident sources are equivalent to one star of the summed power.
        "illumination_source_positions_m": np.tile(_STAR * _DX, (2, 1)),
        "illumination_source_luminosity_w_hz": _POWER * np.array([[.75, .25]]),
        "illumination_boundary_intensity": _UNIT * _FACES[None, :, None, None],
    }
    np.savez(tmp_path / "scene.npz", **fields)
    path = tmp_path / "model.toml"
    path.write_text("""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = 1e14
[illumination]
frequencies_hz = [1e12]
kappa_abs_m2_kg = 0.25
kappa_sca_m2_kg = 0.8
volume_geometry = "streamed"
ray_batch_size = 3
[observation]
output_contrast = true
[observation.oblique]
los_direction = [-2, -1, -3]
sky_up = [0, 1, 0]
image_shape = [1, 1]
pixel_size_m = 1e14
subpixels = 1
[run]
precision = "float64"
output = "result.npz"
""", encoding="utf-8")
    main(["forward", "--config", str(path)])
    expected = _reference(rho, temperature, .25, .8, 1., _FACES)
    diffuse = np.r_[expected[:3], 0.]
    direct = np.array([expected[3], 0., 0., 0.])
    with np.load(tmp_path / "result.npz") as archive:
        assert archive["illumination_converged"][0]
        assert archive["illumination_relative_residual"][0] < 1e-9
        for key, value in (("diffuse_iquv", diffuse), ("direct_iquv", direct), ("iquv", diffuse + direct),
                           ("contrast_iquv", diffuse + direct - [_FACES[4], 0., 0., 0.])):
            actual = archive["illumination_" + key][0, 0, 0] / _UNIT
            np.testing.assert_allclose(actual, value, rtol=2e-9, atol=1e-11)

    config = load_config(path)
    camera = prepare_forward_camera(config, fields)
    geometry = prepare_forward_illumination(config, fields, camera=camera)

    def observe(p):
        a, s, power, boundary, column, heat = p
        scene = dict(fields, density=fields["density"] * (1 + column * (x == 0)),
                     illumination_temperature_k=temperature + heat * (1 + y),
                     illumination_source_luminosity_w_hz=_POWER * jnp.array([[.75, power]]),
                     illumination_boundary_intensity=boundary * fields["illumination_boundary_intensity"])
        products = render_forward(config, scene, illumination=geometry, camera=camera, parameters={
            "illumination": {"kappa_abs_m2_kg": a, "kappa_sca_m2_kg": s},
        })
        diffuse = products["illumination_diffuse_iquv"][0, 0, 0, :3]
        direct = products["illumination_direct_iquv"][0, 0, 0, :1]
        return jnp.concatenate((diffuse, direct)) / _UNIT, products["illumination_converged"][0]

    def reference(p):
        a, s, power, boundary, column, heat = np.asarray(p)
        return _reference(rho * (1 + column * (x == 0)), temperature + heat * (1 + y),
                          a, s, .75 + power, boundary * _FACES)

    point = jnp.array([.25, .8, .25, 1., 0., 0.])
    run = jax.jit(observe)
    tangent = jax.jit(lambda p, d: jax.jvp(lambda q: observe(q)[0], (p,), (d,))[1])
    probe = jnp.array([.7, -.2, .4, .31])
    adjoint = jax.jit(jax.grad(lambda p: observe(p)[0] @ probe))
    gradient = adjoint(point)
    for direction, reverse in zip(np.eye(6), gradient, strict=True):
        slope = tangent(point, direction)
        np.testing.assert_allclose(slope @ probe, reverse, rtol=2e-8, atol=1e-10)
        step = 1e-5 * direction
        independent = (reference(point + step) - reference(point - step)) / 2e-5
        np.testing.assert_allclose(slope, independent, rtol=3e-7, atol=5e-10)
        for h in (.001, .0005):
            left, ok1 = run(point - h * direction)
            right, ok2 = run(point + h * direction)
            assert ok1 and ok2
            np.testing.assert_allclose((right - left) / (2 * h), slope, rtol=2e-5, atol=2e-9)

    # Vacuum, pure absorption, pure scattering and an unlit second star.
    # Use one-sided differences to stay inside the physical domain.
    for p, index in (
        (point.at[:2].set(0.), 1),
        (point.at[1].set(0.), 1),
        (point.at[0].set(0.), 1),
        (point.at[2].set(0.), 2),
    ):
        image, ok = run(p)
        assert ok
        np.testing.assert_allclose(image, reference(p), rtol=2e-8, atol=1e-10)
        direction = np.eye(6)[index]
        step = 1e-5 * direction
        right = (-3 * reference(p) + 4 * reference(p + step) - reference(p + 2 * step)) / 2e-5
        slope = tangent(p, direction)
        np.testing.assert_allclose(slope, right, rtol=1e-6, atol=2e-9)
        np.testing.assert_allclose(slope @ probe, adjoint(p)[index], rtol=2e-8, atol=1e-10)

    # Negative power hidden by the other star, then numerically trapped
    # pure scattering. The direct beam does not need the diffuse solve.
    for p, index in ((point.at[2].set(-.25), 2), (point.at[:2].set(jnp.array([0., 1e4])), 1)):
        image, ok = run(p)
        assert not ok
        assert np.isnan(image[:3]).all()
        assert np.isnan(tangent(p, np.eye(6)[index])[:3]).all()
        assert np.isnan(adjoint(p)[index])


@pytest.mark.parametrize("double", [False, True])
def test_spatial_illumination(double):
    subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path('tests/test_rayleigh_workflow.py')['_spatial']()"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="4", JAX_ENABLE_X64=str(int(double))),
    )


def _spatial():
    double = os.environ["JAX_ENABLE_X64"] == "1"
    assert jax.default_backend() == "cpu" and jax.device_count() == 4 and jax.config.x64_enabled == double
    mesh = Mesh(np.array(jax.devices()), ("ray",))

    shape = (4, 4, 3)
    dx = 1e14
    density = np.linspace(.2, 1., np.prod(shape)).reshape(shape)
    inputs = dict(density=density/dx, illumination_boundary_intensity=np.arange(6.).reshape(1,6,1,1)*1e-17)
    model = dict(frequencies_hz=[1e12], temperature_k=14., kappa_abs_m2_kg=.16, kappa_sca_m2_kg=.14,
                 krylov_restart=8, ray_batch_size=13)
    if double:
        directions = (2*np.indices((2, 2, 2)).reshape(3, -1).T-1)/np.sqrt(3.)
        model.update(directions=directions.tolist(), weights_sr=[np.pi/2]*8)
        inputs.update(illumination_source_positions_m=np.array([[.9, 1.45, 1.21]])*dx,
                      illumination_source_luminosity_w_hz=np.array([[1.e14]]))
    cfg = config_from_mapping(dict(
        input=dict(cell_size_m=dx), illumination=model,
        observation=dict(oblique=dict(image_shape=[5, 4], los_direction=[1, -2, 3], ray_batch_size=4),
                         output_contrast=True, beam_fwhm_arcsec=7., beam_half_width=1, distance_m=4e18),
        run=dict(precision="float64" if double else "float32"),
    ))
    cam = prepare_forward_camera(cfg, inputs)
    plan = prepare_forward_illumination(cfg, inputs, camera=cam)

    def render(x, **options):
        scene = dict(inputs, density=x/dx)
        if double:
            # Tie luminosity to density to exercise both stellar derivatives.
            scene["illumination_source_luminosity_w_hz"] = inputs["illumination_source_luminosity_w_hz"] * x.mean()
        output = render_forward(cfg, scene, camera=cam, illumination=plan, **options)
        bands = jnp.stack([output["illumination_" + k] for k in (
            "iquv", "beam_iquv", "direct_iquv", "diffuse_iquv", "contrast_iquv",
        )]) * 1e15
        return jnp.mean(bands[1]**2), bands

    sharding = NamedSharding(mesh, P("ray"))
    x = jax.device_put(density, sharding)
    dx_rho = jax.device_put(np.cos(density * 3), sharding)
    reference = jax.jit(render)
    spatial = jax.jit(lambda y: render(y, column_mesh=mesh))
    loss, bands = spatial(x)
    expected = reference(jnp.asarray(density))[1]
    tol = 2e-8 if double else 1e-4
    assert jnp.isfinite(loss)
    for actual, target in zip(bands, expected):
        for a, b in zip(jnp.moveaxis(actual, -1, 0), jnp.moveaxis(target, -1, 0)):
            np.testing.assert_allclose(a, b, atol=tol * float(jnp.abs(b).max()))
    np.testing.assert_allclose(bands[0], bands[2] + bands[3], rtol=tol)
    if double:
        assert bands[2].max() > 0

    def objective(y):
        return spatial(y)[0]

    tangent = jax.jvp(objective, (x,), (dx_rho,))[1]
    gradient = jax.grad(objective)(x)
    assert gradient.addressable_shards[0].data.shape == (1, 4, 3)
    np.testing.assert_allclose(jnp.vdot(gradient, dx_rho), tangent, rtol=tol)
    h = 1e-4 if double else .005
    step = h*np.asarray(dx_rho)
    fd = (reference(density+step)[0] - reference(density-step)[0])/(2*h)
    np.testing.assert_allclose(tangent, fd, rtol=2e-6 if double else .003)
    if double:
        # Singleton-band FFT on a pixel mesh must see complete planes
        # during both the primal and transpose.
        old = jax.jit(jax.value_and_grad(
            lambda y: render(y, ray_mesh=mesh, angle_mesh=mesh, shard_krylov_basis=True)[0]
        ))
        value, grad = old(jnp.asarray(density))
        np.testing.assert_allclose(value, loss, rtol=tol)
        np.testing.assert_allclose(grad, gradient, atol=tol * float(jnp.abs(gradient).max()))
    else:
        with pytest.raises(ValueError, match="float64"):
            scene = dict(inputs, illumination_source_positions_m=np.array([[dx, dx, dx]]),
                         illumination_source_luminosity_w_hz=np.array([[1e14]]))
            prepared = prepare_forward_illumination(cfg, scene, camera=cam)
            render_forward(cfg, scene, camera=cam, illumination=prepared, column_mesh=mesh)
    assert jnp.isnan(spatial(x.at[0].set(-1.))[0])

    # Each edge pixel has two hits with different face intensities and
    # optical depths, plus two misses. All four have equal area.
    from jaxpolrt import planck_nu

    edge = config_from_mapping(dict(
        input=dict(cell_size_m=1.),
        illumination=dict(frequencies_hz=[1e12], temperature_k=14., kappa_abs_m2_kg=1., kappa_sca_m2_kg=0.),
        observation=dict(output_contrast=True, oblique=dict(
            image_shape=[2, 1], pixel_size_m=4., subpixels=2, los_direction=[0., 0., -1.], sky_up=[0., 1., 0.],
        )),
        run=dict(precision="float64" if double else "float32"),
    ))
    unit = float(planck_nu(1e12, 14.)) / 2
    faces = np.zeros((1, 6, 1, 2))
    faces[0, 4, 0, 1] = 4 * unit
    rho = np.broadcast_to(np.array([.2, .2, .7, .7])[None, :, None], (4, 4, 1))
    fields = dict(density=rho, illumination_boundary_intensity=faces)
    camera = prepare_forward_camera(edge, fields)
    lighting = prepare_forward_illumination(edge, fields, camera=camera)

    def pixel(scale):
        out = render_forward(edge, dict(fields, density=rho*scale), camera=camera,
                             illumination=lighting, column_mesh=mesh)
        return jnp.stack([out[key][0, :, 0, 0] for key in (
            "illumination_boundary_iquv", "illumination_iquv", "illumination_contrast_iquv",
        )]) / unit

    values, slopes = jax.jvp(jax.jit(pixel), (1.,), (1.,))
    contrast = (np.exp(-.7) - np.exp(-.2)) / 4
    slope = (.2*np.exp(-.2) - .7*np.exp(-.7)) / 4
    for col in range(2):
        np.testing.assert_allclose(values[:, col], [1., 1.+contrast, contrast], rtol=tol)
        np.testing.assert_allclose(slopes[:, col], [0., slope, slope], rtol=tol)
