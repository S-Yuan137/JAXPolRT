"""Finite OH channels after ordered LTE transfer through a CATS subvolume."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k

from benchmarks.anomalous_reference import reference_anomalous_spectrum
from benchmarks.cats_camera_cost import measure
from benchmarks.oh_pair import LINES, check_tables
from examples.cats_data import CATS_CROP, CELL_LENGTH, load_crop
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)
from jaxpolrt.catalogs import load_anomalous_catalog

EDGES = np.array([-600.0, -360.0, -200.0, 0.0, 200.0, 335.0, 600.0])
LOS = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
X = np.cross([0, 0, 1], -LOS)
X /= np.linalg.norm(X)
BASIS = np.stack([X, np.cross(-LOS, X), -LOS])
ABUNDANCE = 2e-5


def cloud():
    rho, b, v = (a[5:11, 5:11, 5:11].astype(float) for a in load_crop(CATS_CROP))
    v -= v[2, 2, 2].copy()
    return rho, b, v, 7 + 5 * rho / rho.max()


def scene(root, gas, split, step, data, *, order=None, pixels=1, local=False):
    rho, b, v, t = data
    np.savez(root / "cloud.npz", density=rho, magnetic_field=b, velocity=v, gas_temperature_k=t)
    path = root / "scene.toml"
    sampling = f"receiver_gauss_order={order}" if order else f"""
line_velocity_min_m_s={-600 + step / 2}
line_velocity_max_m_s={600 - step / 2}
line_channels={int(1200 / step)}"""
    model = 'mode="zeeman"' if not local else """
mode="zeeman_escape_probability"
levels=8
escape_length_m=8e14
collider_fractions={"2"=0.95,"3"=0.05}"""
    abundance = 3e-7 if local else ABUNDANCE
    text = f"""
[input]
format="npz"
path="cloud.npz"
cell_size_m={CELL_LENGTH}
[observation]
{sampling}
output_contrast=true
receiver_velocity_edges_m_s={EDGES.tolist()}
[observation.oblique]
los_direction=[1,2,3]
sky_up=[0,0,1]
image_shape=[{pixels},{pixels}]
subpixels=1
[run]
channel_batch_size=8
precision="{"float64" if jax.config.x64_enabled else "float32"}"
output="result.npz"
"""
    for name, line in LINES.items():
        text += f"""
[lines.{name}]
{model}
catalog={json.dumps(str(gas))}
zeeman_catalog={json.dumps(str(split))}
transitions=[{line}]
abundance_per_h2={abundance}
micro_sigma_m_s=15.0
dispersion=true
damping="natural"
background_temperature_k=2.725
"""
    path.write_text(text)
    cfg = load_config(path)
    cats = prepare_line_catalogs(cfg)
    cam = prepare_forward_camera(cfg, {"density": rho})
    np.testing.assert_allclose(cam.camera.basis, BASIS, atol=1e-14)

    def render(p):
        fields = {
            "density": rho,
            "magnetic_field": b * jnp.exp(p[0]),
            "velocity": v + LOS * 70 * p[1],
            "gas_temperature_k": t * jnp.exp(p[2]),
        }
        params = {name: {"abundance_per_h2": abundance * jnp.exp(p[3])} for name in LINES}
        out = render_forward(cfg, fields, camera=cam, line_catalogs=cats, parameters={"lines": params})
        cubes = jnp.stack([out[f"line_{name}_receiver_iquv"] for name in LINES]) / 1e-21
        return cubes[:, :, 0, 0] if pixels == 1 else cubes

    return render


def reference(data, cat, p, order, *, edges=False):
    # Exact central intersections in cell units, far to near.
    cuts = np.unique(np.concatenate([np.arange(-i, i + 1) / i for i in (1, 2, 3)]))
    mid = (cuts[1:] + cuts[:-1]) / 2
    cells = tuple(np.floor(3 - mid[:, None] * [1, 2, 3]).astype(int).T)
    ds = np.diff(cuts) * np.sqrt(14) * CELL_LENGTH
    rho, b, v, t = (a[cells] for a in data)
    b = b @ BASIS.T * np.exp(p[0])
    velocity = v @ LOS + 70 * p[1]
    t = t * np.exp(p[2])
    density = rho * (ABUNDANCE * np.exp(p[3]) / (2.8 * 1.6735575e-27))
    z = np.sum(cat.weights * np.exp(-cat.energies_k / t[:, None]), axis=1)
    x, w = np.polynomial.legendre.leggauss(order)
    channels = (EDGES[:-1, None] + np.diff(EDGES)[:, None] * (1 + x) / 2).ravel()
    if edges:
        channels = EDGES
    outputs = []
    for line in cat.transitions:
        nu = line.frequency_hz
        freq = nu * (1 - channels / c)
        incident = np.zeros((len(freq), 4))
        incident[:, 0] = 2 * h * freq**3 / c**2 / np.expm1(h * freq / (k * 2.725))
        sigma = nu / c * np.sqrt(k * t / cat.mass_kg + 15**2)
        strength = density * cat.weights[line.upper] * np.exp(-cat.energies_k[line.lower] / t) / z
        strength *= line.einstein_a_s * (c / nu) ** 2 / (8 * np.pi) * -np.expm1(-h * nu / (k * t))
        stokes, tau = reference_anomalous_spectrum(
            freq,
            (nu * (1 - velocity / c))[:, None],
            sigma[:, None],
            line.radiative_hwhm_hz,
            strength[:, None],
            b,
            line.component_shifts_hz_t[None],
            line.component_weights[None],
            t,
            ds,
            stokes_in=incident,
        )
        if not p.any():
            print("peak tau", line.catalog_index, tau.max())
        outputs.append(stokes - incident if edges else np.einsum("bqi,q->bi", (stokes - incident).reshape(-1, order, 4), w / 2))
    return np.stack(outputs) / 1e-21


def error(x, y):
    return np.max(abs(x - y), axis=1) / np.max(abs(y), axis=1)


def run(root, folder):
    gas = folder / "oh@hfs.dat"
    split = folder / "oh@hfs_zeeman.dat"
    check_tables(gas, split)
    cat = load_anomalous_catalog(gas, split, (2, 3))
    data = cloud()
    zero = jnp.zeros(4)

    def ref(p, order=32):
        return reference(data, cat, p, order)

    exact = ref(np.zeros(4))
    assert error(ref(np.zeros(4), 16), exact).max() < 1e-7
    for step in (200.0, 25.0, 6.25):
        render = scene(root, gas, split, step, data)
        exe, y = measure(str(step), render, (zero,), 4)
        print("error", error(np.asarray(y), exact))
    assert error(np.asarray(y), exact).max() < 0.003
    subprocess.run(["jaxpolrt", "forward", "--config", "scene.toml"], check=True, cwd=root)
    with np.load(root / "result.npz") as out:
        for i, name in enumerate(LINES):
            prefix = f"line_{name}_"
            native = out[prefix + "contrast_iquv"][:, 0, 0]
            receiver = out[prefix + "receiver_iquv"][:, 0, 0]
            assert receiver.dtype == zero.dtype
            np.testing.assert_allclose(
                out[prefix + "velocity_receding_m_s"], np.arange(-600 + step / 2, 600, step), atol=0.0002
            )
            # Directly integrate the piecewise constant bins using an antiderivative.
            cumulative = np.vstack((np.zeros(4), np.cumsum(native.astype(float) * step, axis=0)))
            values = np.stack(
                [np.interp(EDGES, np.linspace(-600, 600, len(cumulative)), col) for col in cumulative.T],
                axis=1,
            )
            manual = np.diff(values, axis=0) / np.diff(EDGES)[:, None]
            diff = error(receiver[None], manual[None])
            print("CLI overlap", name, diff)
            assert diff.max() < 2e-5
            assert error(receiver[None] / 1e-21, exact[i : i + 1]).max() < 0.003

    jvp, _ = measure("jvp", lambda p, d: jax.jvp(render, (p,), (d,))[1], (zero, zero), 3)
    weights = jnp.asarray(
        np.random.default_rng(43).normal(size=y.shape) / np.max(abs(exact), axis=1, keepdims=True)
    )
    _, adj = measure("vjp", lambda p, w: jax.vjp(render, p)[1](w)[0], (zero, weights), 3)
    for i, d in enumerate(np.eye(4)):
        tangent = np.asarray(jvp(zero, jnp.asarray(d)))
        step = 1e-4 if jax.config.x64_enabled else 0.005
        fd = (np.asarray(exe(zero + step * d)) - np.asarray(exe(zero - step * d))) / (2 * step)
        if i == 0 and not jax.config.x64_enabled:
            print("small-step field FD", error(tangent, fd))

            def slope(delta, direction=d):
                return (
                    np.asarray(exe(zero + delta * direction)) - np.asarray(exe(zero - delta * direction))
                ) / (2 * delta)

            fd = (4 * slope(0.05) - slope(0.1)) / 3
        fine = (ref(d * 1e-4) - ref(-d * 1e-4)) / 2e-4
        products = tangent * np.asarray(weights)
        gap = abs(adj[i] - products.sum()) / abs(products).sum()
        print(
            ("B", "velocity", "temperature", "abundance")[i],
            "fixed FD",
            error(tangent, fd).max(),
            "adj",
            float(gap),
            "integrated FD",
            error(tangent, fine),
        )
        assert error(tangent, fine).max() < 0.003
        assert gap < (1e-9 if jax.config.x64_enabled else 3e-5)
        assert error(tangent, fd).max() < (1e-6 if jax.config.x64_enabled else 0.03)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), parser.parse_args().folder.resolve())
