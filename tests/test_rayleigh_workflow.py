"""Discrete Rayleigh multiple scattering with a star and a resolved diffuse field."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import load_config, prepare_forward_camera, prepare_forward_illumination, render_forward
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
