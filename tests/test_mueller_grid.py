"""Check the fixed phase grid and circular polarization against Jones transport."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import load_config, prepare_forward_camera, prepare_forward_illumination, render_forward
from jaxpolrt.workflow import main


_NODES = np.array([-1., 0., .5, 1.])
_TABLE = np.array([
    np.diag([1., 1., -1., -1.]),
    [[1., .6, 0., 0.], [.6, 1., 0., 0.], [0., 0., .48, .64], [0., 0., -.64, .48]],
    [[1., .6, 0., 0.], [.6, 1., 0., 0.], [0., 0., .48, -.64], [0., 0., .64, .48]],
    np.eye(4),
])
_RANDOM = np.diag([1., 0., 0., 0.])


def _reference(mix, scattering):
    # World coherencies in six beams. A Jones map at each node acts on
    # both sides of J. Interpolate the resulting coherencies, not amplitudes.
    axes = np.vstack((np.eye(3), -np.eye(3)))
    chi = .25 + scattering

    def source(beams, out):
        transverse = np.eye(3) - np.outer(out, out)
        total = np.zeros((3, 3), complex)
        for ray, beam in zip(axes, beams, strict=True):
            mu = ray @ out
            normal = np.cross(ray, out)
            if abs(mu) == 1:
                mapped = beam
            else:
                normal /= np.linalg.norm(normal)
                perp = np.outer(normal, normal)
                parallel = np.outer(np.cross(out, normal), np.cross(ray, normal))
                centre = np.sqrt(1.6) * perp + np.sqrt(.4) * (.6 - .8j) * parallel
                end = perp + np.sign(mu) * parallel
                # Opposite relative phases at mu=0 and mu=1/2 prevent
                # cancellation of circular polarization from opposite rays.
                weights = np.interp(mu, _NODES, np.eye(4)[1]), np.interp(mu, _NODES, np.eye(4)[2])
                mapped = (weights[0] * centre @ beam @ centre.conj().T
                          + weights[1] * centre.conj() @ beam @ centre.T
                          + (1 - sum(weights)) * end @ beam @ end.T)
            total += mix * mapped + (1 - mix) * np.trace(beam) * transverse / 2
        return total * scattering / (6 * chi)

    # Unit unpolarized illumination from the low-x face, no thermal source.
    # Count scattering orders until the geometric tail is negligible.
    beams = np.zeros((6, 3, 3), complex)
    beams[0] = np.diag([0., .5, .5]) * np.exp(-chi / 2)
    total = beams.copy()
    for _ in range(60):
        beams = -np.expm1(-chi / 2) * np.array([source(beams, ray) for ray in axes])
        total += beams
        if np.max(abs(beams)) < 1e-16:
            break
    else:
        raise AssertionError("scattering series did not converge")
    out = np.array([2., 1., 3.]) / np.sqrt(14)
    sky = np.array([[3., 0., -2.], [-2., 13., -3.]]) / np.sqrt([[13], [182]])
    j = -np.expm1(-chi / out[2]) * sky @ source(total, out) @ sky.T
    return np.array([j.trace().real, (j[0, 0] - j[1, 1]).real, 2 * j[0, 1].real, -2 * j[0, 1].imag])


def test_mueller_fixed_grid(tmp_path):
    fields = dict(
        density=np.ones((1, 1, 1)),
        illumination_scattering_cosine=_NODES.copy(),
        illumination_mueller_matrix=.8 * _TABLE + .2 * _RANDOM,
        illumination_boundary_intensity=np.eye(6)[0][None, :, None, None],
    )
    np.savez(tmp_path / "scene.npz", **fields)
    path = tmp_path / "model.toml"
    path.write_text("""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = 1.0
[illumination]
phase_function = "mueller"
frequencies_hz = [1e12]
kappa_abs_m2_kg = 0.25
kappa_sca_m2_kg = 0.8
temperature_k = 0.0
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
    with np.load(tmp_path / "result.npz") as archive:
        expected = _reference(.8, .8)
        assert np.min(abs(expected)) > 1e-4
        assert archive["illumination_converged"][0]
        np.testing.assert_allclose(archive["illumination_iquv"].ravel(), expected, rtol=1e-8, atol=1e-12)

    config = load_config(path)
    camera = prepare_forward_camera(config, fields)
    geometry = prepare_forward_illumination(config, fields, camera=camera)

    def observe(p, nodes):
        mix, scattering = p
        scene = dict(fields, illumination_scattering_cosine=nodes,
                     illumination_mueller_matrix=mix * _TABLE + (1 - mix) * _RANDOM)
        products = render_forward(config, scene, illumination=geometry, camera=camera, parameters={
            "illumination": {"kappa_sca_m2_kg": scattering},
        })
        return products["illumination_iquv"].ravel(), products["illumination_converged"][0]

    run = jax.jit(observe)
    probe = jnp.array([.3, -.2, .5, .8])
    tangent = jax.jit(lambda p, d, n: jax.jvp(lambda q: observe(q, n)[0], (p,), (d,))[1])
    adjoint = jax.jit(jax.grad(lambda p, n: observe(p, n)[0] @ probe))
    point = jnp.array([.8, .8])
    gradient = adjoint(point, _NODES)
    for direction, reverse in zip(np.eye(2), gradient, strict=True):
        slope = tangent(point, direction, _NODES)
        assert np.min(abs(slope)) > 1e-5
        np.testing.assert_allclose(slope @ probe, reverse, rtol=1e-8)
        for h in (1e-3, 5e-4):
            plus, minus = point + h * direction, point - h * direction
            high, ok_high = run(plus, _NODES)
            low, ok_low = run(minus, _NODES)
            assert ok_high and ok_low
            independent = (_reference(*np.asarray(plus)) - _reference(*np.asarray(minus))) / (2 * h)
            np.testing.assert_allclose((high - low) / (2 * h), independent, rtol=1e-7)
            np.testing.assert_allclose(slope, independent, rtol=5e-6)

    # The new nodes are legal but require a new preparation. Changing the
    # caller's array must not also change the prepared grid.
    changed = fields["illumination_scattering_cosine"]
    changed[1] = .3
    with pytest.raises(ValueError, match="rebuild illumination geometry"):
        observe(point, changed)
    image, ok = run(point, changed)
    assert not ok and np.isnan(image).all()
    assert np.isnan(tangent(point, np.eye(2)[0], changed)).all()
    assert np.isnan(adjoint(point, changed)).all()
