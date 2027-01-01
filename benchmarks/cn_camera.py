"""Four prescribed CN lines on one analytically intersected oblique camera ray."""

import argparse
import json
import os
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from anomalous_reference import _sky_dipole_stokes
from cats_camera_cost import measure
from polaris_branch_audit import dipoles
from scipy.constants import c, h, k
from scipy.linalg import expm
from scipy.special import wofz

from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)
from jaxpolrt.catalogs import load_lamda_catalog

# Same geometry as test_oblique_oh_with_aligned_dust. Photon moves toward +z.
CELLS = ([0, 1, 1, 1, 1, 2], [0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2])
DS = np.array([0.75, 0.25, 0.5, 0.5, 0.25, 0.75]) * 1e14 * np.sqrt(14) / 3
BASIS = np.array([[3, 0, -2], [-2, 13, -3], [2, 1, 3]]) / np.sqrt([[13], [182], [14]])
BOUNDARY = np.array([0.8, 0.011, -0.008, 0.0])
NAMES = ("column", "upper6", "velocity", "temperature", "field", "tilt")


def cloud(p, xp):
    # Six physical directions and a final switch for incident Q,U.
    x, y, z = xp.indices((3, 2, 3), dtype=p.dtype)
    n = (1 + 0.4 * x + 0.2 * y + 0.1 * z) * xp.exp(p[0])
    levels = xp.stack(
        (4 * n, 2 * n, 0 * n, 0 * n, (3 + x) * n, (2 + 0.45 * z) * n * xp.exp(p[1]), (1.4 - 0.6 * y) * n),
        axis=-1,
    )
    return {
        "density": n * 1e-15,
        "gas_temperature_k": (35 + 25 * x + 60 * z) * xp.exp(p[3]),
        "cn_populations_m3": xp.pad(levels * 1e4, ((0, 0),) * 3 + ((0, 409),)),
        "velocity": xp.stack((500 * y, 900 * x, 7200 * (z - 1) + 1200 * p[2] * (1 - 2 * y)), axis=-1),
        "magnetic_field": xp.stack((1.5 - x + p[5], 1 + 0.4 * z, 1.2 - 2 * y), axis=-1) * 1e-6 * xp.exp(p[4]),
        "cn_boundary_iquv": xp.stack((0 * p[6] + 0.8, 0.011 * p[6], -0.008 * p[6], 0 * p[6])) * 1e-17,
    }


def reference(p, dispersion=True, *, velocity=None, dust_opacity=0., cells=CELLS, ds=DS):
    """Independent Einstein coefficients, dipole projector, Voigt and affine exponential."""
    data = cloud(p, np)
    pop = data["cn_populations_m3"][cells]
    field = data["magnetic_field"][cells] @ BASIS.T
    toward = data["velocity"][cells] @ BASIS[2]
    width = np.sqrt(2200**2 + k * data["gas_temperature_k"][cells] / (26 * 1.66053906892e-27))
    if velocity is None:
        velocity = np.linspace(-63000, 9000, 73)
    depths = []
    moment = np.zeros((len(ds), len(velocity), 4), complex)
    emission = np.zeros_like(moment.real)
    # ID 14..17, one-based levels, GHz, A, upper/lower Landé factors.
    lines = [
        (6, 2, 113.488142, 6.734e-6, 22 / 45, -2 / 3),
        (5, 1, 113.490985, 1.192e-5, 2 / 5, 2 / 3),
        (7, 2, 113.499643, 1.063e-5, 10 / 9, -2 / 3),
        (6, 1, 113.508934, 5.191e-6, 22 / 45, 2 / 3),
    ]
    g = [0, 4, 2, 2, 4, 6, 4, 2]
    for u, l, ghz, a, gu, gl in lines:
        rest = ghz * 1e9
        sigma = width[:, None] * rest / c
        gamma = {5: 1.192e-5, 6: 1.1925e-5, 7: 1.1929e-5}[u] / (4 * np.pi)
        delta = (113.488142e9 - rest) - (113.488142e9 * velocity + rest * toward[:, None]) / c
        profile = np.zeros_like(moment)
        for q, weights in dipoles(g[u], g[l]).items():
            ml = np.arange(g[l]) - (g[l] - 1) / 2
            ml = ml[abs(ml + q) <= (g[u] - 1) / 2]
            shifts = (gu * (ml + q) - gl * ml) * 9.2740100657e-24 / h
            offset = delta[..., None] - np.linalg.norm(field, axis=1)[:, None, None] * shifts
            voigt = wofz((offset + 1j * gamma) / (np.sqrt(2) * sigma[..., None])) @ (3 * weights)
            sky = _sky_dipole_stokes(field)[:, (0, 1, -1).index(q)]
            profile += (voigt / (sigma * np.sqrt(2 * np.pi)))[..., None] * sky[:, None]
        upper = pop[:, u - 1]
        tau = ds * a * (c / rest) ** 2 / (8 * np.pi) * (g[u] / g[l] * pop[:, l - 1] - upper)
        depths.append((tau[:, None] * profile.real[..., 0]).sum(0))
        moment += tau[:, None, None] * profile
        emission += (ds * h * rest * a * upper / (4 * np.pi * 1e-17))[:, None, None] * profile.real

    if dust_opacity:
        nu = 113.488142e9 * (1 - velocity / c)
        planck = 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * 22.))
        dust = ds * data["density"][cells] * dust_opacity
        moment[..., 0] += dust[:, None]
        emission[..., 0] += dust[:, None] * planck / 1e-17

    generator = np.zeros((*moment.shape[:2], 5, 5))
    generator[..., :4, :4] = -moment.real[..., 0, None, None] * np.eye(4)
    generator[..., 0, 1:4] = generator[..., 1:4, 0] = -moment.real[..., 1:]
    if dispersion:
        for i, j, m in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):
            generator[..., i, j] = -moment.imag[..., m]
            generator[..., j, i] = moment.imag[..., m]
    generator[..., :4, 4] = emission
    incident = BOUNDARY * [1, p[6], p[6], 1]
    state = np.r_[incident, 1.0]
    for layer in generator:
        state = (expm(layer) @ state[..., None])[..., 0]
    return np.stack((state[:, :4], state[:, :4] - incident)), np.array(depths)


def setup(root, gas, zeeman):
    path = root / "scene.toml"
    path.write_text(f"""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = 1e14
[observation]
output_contrast = true
[observation.oblique]
los_direction = [-2, -1, -3]
sky_up = [0, 1, 0]
image_shape = [1, 1]
subpixels = 1
[lines.cn]
mode = "zeeman_populations"
catalog = {json.dumps(str(gas))}
zeeman_catalog = {json.dumps(str(zeeman))}
transitions = [14, 15, 16, 17]
micro_sigma_m_s = 2200.0
dispersion = true
damping = "natural"
line_velocity_min_m_s = -63000.0
line_velocity_max_m_s = 9000.0
line_channels = 73
[run]
precision = "{"float64" if jax.config.x64_enabled else "float32"}"
channel_batch_size = 8
output = "out.npz"
""")
    config = load_config(path)
    fields = cloud(np.r_[np.zeros(6), 1.0], np)
    np.savez(root / "scene.npz", **fields)
    camera = prepare_forward_camera(config, fields)
    catalogs = prepare_line_catalogs(config)

    def forward(p):
        out = render_forward(config, cloud(p, jnp), camera=camera, line_catalogs=catalogs)
        return jnp.stack([out["line_cn_iquv"], out["line_cn_contrast_iquv"]])[:, :, 0, 0] / 1e-17

    return forward


def peak(a):
    return np.max(abs(a), axis=(0, 1))


def centered(p, direction, step):
    delta = step * direction
    return (reference(p + delta)[0] - reference(p - delta)[0]) / (2 * step)


def run(root, gas, zeeman):
    assert (
        sha256(gas.read_bytes()).hexdigest()
        == "8c12dede498e00619074a30b38b2e945ee8dcae2e071fc60760e856cb0544179"
    )
    assert (
        sha256(zeeman.read_bytes()).hexdigest()
        == "69a2c6a054f7243cd1ca4eb9b9d302e6093e4e96e07933956f59554e3c1cd818"
    )
    assert not load_lamda_catalog(gas).partners
    forward = setup(root, gas, zeeman)
    subprocess.run(
        ["jaxpolrt", "forward", "--config", "scene.toml"],
        cwd=root,
        check=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    baseline = jnp.asarray([0.0] * 6 + [1.0])
    with np.load(root / "out.npz") as out:
        cli = np.stack([out["line_cn_iquv"], out["line_cn_contrast_iquv"]])[:, :, 0, 0]
        assert cli.dtype == baseline.dtype
    single = baseline.dtype == np.float32
    forward_limit = 3e-5 if single else 2e-8
    print(jax.__version__, jax.default_backend(), baseline.dtype)
    fwd, result = measure("forward", forward, (baseline,), 5)
    jvp, _ = measure("jvp", lambda p, d: jax.jvp(forward, (p,), (d,))[1], (baseline, baseline), 5)
    vjp, _ = measure("vjp", lambda p, w: jax.vjp(forward, p)[1](w)[0], (baseline, result), 5)
    for label, p in [
        ("thick", np.r_[np.zeros(6), 1.0]),
        ("thin", np.r_[np.log([0.01, 1, 1, 1, 0.1, 1]), 0.0]),
    ]:
        exact, depths = reference(p)
        tau = depths.sum(0).max()
        overlap = np.minimum(depths[0], depths[1]).max()
        print("peak depths", depths.max(1), "common depth 14/15", overlap)
        assert overlap > 0.01 * tau
        scale = peak(exact[1:])
        x = jnp.asarray(p)
        print(
            label,
            "tau",
            tau,
            "contrast peak",
            scale,
            "dispersion",
            peak(exact - reference(p, False)[0]) / scale,
        )
        forward_error = peak(exact - np.asarray(fwd(x))) / scale
        print("forward", forward_error)
        assert forward_error.max() < forward_limit
        if label == "thick":
            cli_error = peak(exact - cli / 1e-17) / scale
            print("CLI", cli_error)
            assert cli_error.max() < forward_limit
        w = jnp.asarray(np.random.default_rng(18).normal(size=exact.shape) / scale)
        gradients = np.stack([np.asarray(vjp(x, w * mask)) for mask in jnp.eye(4)])
        for i, direction in enumerate(np.eye(6, 7)):
            step = 0.01 if i in (3, 4, 5) else 0.001
            fd = (4 * centered(p, direction, step) - centered(p, direction, 2 * step)) / 3
            tangent = np.asarray(jvp(x, jnp.asarray(direction)))
            products = tangent * np.asarray(w)
            adjoint = abs(gradients[:, i] - products.sum((0, 1))) / abs(products).sum((0, 1))
            error = peak(tangent - fd) / peak(fd)
            print(NAMES[i], "JVP", error, "adjoint", adjoint)
            assert error.max() < (1e-3 if single else 5e-6)
            assert adjoint.max() < (1e-4 if single else 1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    base = parser.parse_args().directory.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), base / "cn.dat", base / "cn_zeeman.dat")
