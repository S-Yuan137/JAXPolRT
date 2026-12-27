"""Oblique aligned-grain starlight, with separate direct and scattered Stokes."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from jaxpolrt import load_config, prepare_forward_camera, prepare_forward_illumination, render_forward
from jaxpolrt.workflow import main


_N = np.array([2., 1., 3.]) / np.sqrt(14)
_SKY = np.array([[3., 0., -2.], [-2., 13., -3.]]) / np.sqrt([[13], [182]])
_STAR = .5 - .95 * _N + .13 * _SKY[0]
_A = np.diag([.18, .61, .32])
_H = np.diag([.7, -.6, .2])
_T = np.diag([.86, .31 + .25j, -.23 + .51j])
_POINT = np.array([.41, 1., 1.])


def _frame(angle, xp):
    c, s = xp.cos(angle), xp.sin(angle)
    return xp.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _fields():
    return dict(
        density=np.ones((1, 1, 1)), cell_size_m=np.ones(3),
        illumination_absorption_tensor_m2_kg=_A,
        illumination_retardance_tensor_rad_m2_kg=_H,
        illumination_scattering_jones_real_sqrt_m2_kg=_T.real[None],
        illumination_scattering_jones_imag_sqrt_m2_kg=_T.imag[None],
        illumination_grain_frame=_frame(_POINT[0], np),
        illumination_source_positions_m=_STAR[None],
        illumination_source_luminosity_w_hz=np.array([[4 * np.pi]]),
    )


def _reference(point, directions, weights):
    # One cubic cell. Work entirely in world coordinates until detection.
    angle, scale, light = point
    frame = _frame(angle, np)
    channel = scale * frame @ _T @ frame.T
    loss = channel.conj().T @ channel
    generator = frame @ (-.5 * _A + 1j * _H) @ frame.T - .5 * loss
    eye = np.eye(3)

    def beam(n, length):
        screen = eye - np.outer(n, n)
        amplitude = expm(length * screen @ generator @ screen) @ screen
        return light * amplitude @ amplitude.conj().T / 2

    def deposit(n, length):
        # Integral of exp(Gs) J exp(Gs)* in row-major vectorization.
        screen = eye - np.outer(n, n)
        g = screen @ generator @ screen
        block = np.zeros((18, 18), complex)
        block[:9, :9] = np.kron(g, eye) + np.kron(eye, g.conj())
        jones = screen @ channel
        block[:9, 9:] = 1.5 * np.kron(jones, jones.conj())
        return expm(length * block)[:9, 9:]

    # The stellar rays enter through low z, with different paths to the
    # centre (diluted mean) and observer (unit physical pixel area).
    offset = .5 - _STAR
    distance = np.linalg.norm(offset)
    ray = offset / distance
    incident = beam(ray, .5 / ray[2]) / (4 * np.pi * distance**2)
    feedback = sum(w * deposit(n, .5 / np.max(abs(n))) for n, w in zip(directions, weights, strict=True))
    mean = np.linalg.solve(np.eye(9) - feedback, incident.ravel())
    direct = beam(_N, 1 / _N[2])
    diffuse = (deposit(_N, 1 / _N[2]) @ mean).reshape(3, 3)

    def stokes(tensor):
        j = _SKY @ tensor @ _SKY.T
        return np.array([j.trace().real, (j[0, 0] - j[1, 1]).real, 2 * j[0, 1].real, -2 * j[0, 1].imag])

    return np.stack([stokes(direct), stokes(diffuse)])


def test_aligned_star(tmp_path):
    fields = _fields()
    np.savez(tmp_path / "scene.npz", **fields)
    path = tmp_path / "model.toml"
    path.write_text("""
[input]
format = "npz"
path = "scene.npz"
[illumination]
phase_function = "aligned_dipole"
frequencies_hz = [1e12]
temperature_k = 0.0
ray_batch_size = 1
[observation.oblique]
los_direction = [-2, -1, -3]
sky_up = [0, 1, 0]
image_shape = [1, 1]
pixel_size_m = 1.0
subpixels = 1
[run]
precision = "float64"
output = "result.npz"
""", encoding="utf-8")
    main(["forward", "--config", str(path)])
    config = load_config(path)
    camera = prepare_forward_camera(config, fields)
    geometry = prepare_forward_illumination(config, fields, camera=camera)
    # Geometry and the fallback frame must survive caller-side array edits.
    fields["cell_size_m"][0] = 1.2
    fields["illumination_grain_frame"][:] = 0.
    np.testing.assert_array_equal(geometry.spacing, np.ones(3))
    np.testing.assert_array_equal(geometry.grain_frame, _frame(_POINT[0], np))
    fields = _fields()
    keys = ("illumination_direct_iquv", "illumination_diffuse_iquv")

    def reference(p):
        return _reference(p, np.vstack([np.eye(3), -np.eye(3)]), np.full(6, 1 / 6))

    with np.load(tmp_path / "result.npz") as output:
        actual = np.stack([output[key].ravel() for key in keys])
        assert output["illumination_converged"][0]
        assert output["illumination_angular_conservation_error"][0] < 1e-12
        assert np.min(abs(actual)) > 1e-4
        np.testing.assert_allclose(output["illumination_iquv"].ravel(), actual.sum(axis=0))
        np.testing.assert_allclose(actual, reference(_POINT), rtol=1e-8, atol=1e-12)

    def observe(point, positions, width, axes):
        angle, scale, light = point
        scene = dict(fields, cell_size_m=width, illumination_source_positions_m=positions,
                     illumination_grain_frame=_frame(angle, jnp) * axes,
                     illumination_scattering_jones_real_sqrt_m2_kg=scale * _T.real[None],
                     illumination_scattering_jones_imag_sqrt_m2_kg=scale * _T.imag[None],
                     illumination_source_luminosity_w_hz=light * fields["illumination_source_luminosity_w_hz"])
        result = render_forward(config, scene, camera=camera, illumination=geometry)
        return jnp.stack([result[key].ravel() for key in keys]), result["illumination_converged"][0]

    run = jax.jit(observe)
    probe = jnp.array([[.2, -.1, .4, .6], [.4, .8, -.7, .5]])
    tangent = jax.jit(lambda p, d, *args: jax.jvp(lambda q: observe(q, *args)[0], (p,), (d,))[1])
    reverse = jax.jit(jax.grad(lambda p, *args: jnp.sum(observe(p, *args)[0] * probe)))
    args = (_STAR[None], 1., np.ones(3))
    grad = reverse(_POINT, *args)
    for direction, adjoint in zip(np.eye(3), grad, strict=True):
        slope = tangent(_POINT, direction, *args)
        np.testing.assert_allclose(np.sum(slope * probe), adjoint, rtol=1e-8)
        for h in (5e-4, 2.5e-4):
            plus, minus = _POINT + direction * h, _POINT - direction * h
            high, ok1 = run(plus, *args)
            low, ok2 = run(minus, *args)
            assert ok1 and ok2
            independent = (reference(plus) - reference(minus)) / (2 * h)
            np.testing.assert_allclose((high - low) / (2 * h), independent, rtol=1e-7, atol=1e-11)
            np.testing.assert_allclose(slope, independent, rtol=5e-6, atol=2e-10)

    # Reversing two principal axes leaves all diagonal tensors unchanged.
    flipped, ok = run(_POINT, _STAR[None], 1., np.array([-1., 1., -1.]))
    assert ok
    np.testing.assert_allclose(flipped, actual, rtol=1e-9)
    # With no Jones amplitude, the cold cloud only attenuates the direct beam.
    cold = np.array([0., 0., 1.])
    image, ok = run(cold, *args)
    assert ok
    np.testing.assert_allclose(image, reference(cold), atol=1e-13)
    np.testing.assert_allclose(tangent(cold, np.eye(3)[1], *args), 0., atol=1e-13)

    for invalid in (
        (_STAR[None] + .04, 1., np.ones(3)),
        (_STAR[None], 1.2, np.ones(3)),
        (_STAR[None], 1., np.zeros(3)),
        (_STAR[None], 1., np.array([-1., 1., 1.])),
    ):
        image, ok = run(_POINT, *invalid)
        assert not ok and np.isnan(image).all()
        assert np.isnan(tangent(_POINT, np.eye(3)[0], *invalid)).all()
        assert np.isnan(reverse(_POINT, *invalid)).all()
