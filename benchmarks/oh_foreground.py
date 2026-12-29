"""Finite-channel OH emission behind foreground absorption. See oh_foreground.md."""

import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k
from scipy.special import voigt_profile

from benchmarks.oh_pair import LINES, check_tables
from jaxpolrt import load_config, prepare_line_catalogs, render_forward, weak_zeeman_fit
from jaxpolrt.catalogs import load_anomalous_catalog

EDGES = np.arange(-1250.0, 1251.0, 100.0)
C = np.array([1.16828926744, 0.700973560462]) * 9.2740100657e-24 / h
DS = 1e14
X = 1e-8
TEMP = np.array([8.0, 24.0])
COLUMN = np.array([5.65e16, 1.71e17])
BASE = np.array([5.0, 1.0, 0.0, 8.0, 0.0, 14.0])
NAMES = (
    "front_uG",
    "rear_uG",
    "front_velocity",
    "front_K",
    "ln_abundance",
    "background_K",
)


def scene(root, gas, split, edges):
    sampling = (
        "line_velocity_min_m_s=-1250.0\nline_velocity_max_m_s=1250.0\nline_channels=26"
        if edges
        else f"receiver_velocity_edges_m_s={EDGES.tolist()}\nreceiver_gauss_order=8"
    )
    stem = "edges" if edges else "bands"
    text = f"""
[input]
format="npz"
path="cloud.npz"
cell_size_m={DS}
[observation]
los_axis="+z"
distance_m={DS * 648000 / np.pi / 10}
beam_fwhm_arcsec=[20.0,20.0]
beam_half_width=1
output_contrast=true
{sampling}
[run]
output="{stem}.npz"
precision="{"float64" if jax.config.x64_enabled else "float32"}"
channel_batch_size=8
"""
    for key, i in LINES.items():
        text += f"""
[lines.{key}]
mode="zeeman"
catalog={json.dumps(str(gas))}
zeeman_catalog={json.dumps(str(split))}
transitions=[{i}]
abundance_per_h2={X}
background_temperature_k=14.0
micro_sigma_m_s=200.0
dispersion=true
damping="natural"
"""
    path = root / f"{stem}.toml"
    path.write_text(text)
    return load_config(path)


def fields(p, micro, swap, xp):
    # World z=0 is nearest the observer. Reverse materials together.
    order = xp.where(swap, xp.asarray([1, 0]), xp.asarray([0, 1]))

    def layers(a):
        return xp.broadcast_to(xp.asarray(a)[order], (3, 3, 2))

    z = xp.asarray([0.0, 0.0, 1.0])
    velocity = (
        layers(xp.stack([p[2], p[2] * 0]))
        + xp.asarray([-80.0, 0.0, 80.0])[None, :, None]
    )
    result = {
        "density": layers(COLUMN * 2.8 * 1.6735575e-27 / (DS * X)),
        "gas_temperature_k": layers(xp.stack([p[3], p[3] * 0 + 24])),
        "velocity": velocity[..., None] * z,
        "magnetic_field": layers(p[:2])[..., None] * 1e-10 * z,
    }
    for name in LINES:
        result[name + "_micro_sigma_m_s"] = layers(micro)
    return result


def reference(cat, micro, p, swap=False, order=32):
    # Front and rear in material order. Work entirely with frequency offsets.
    t = np.array([p[3], 24.0])
    pop = cat.weights * np.exp(-cat.energies_k / t[:, None])
    pop /= pop.sum(1)[:, None]
    assert np.all(pop >= 0)
    np.testing.assert_allclose(pop.sum(1), 1.0)
    z, w = np.polynomial.legendre.leggauss(order)
    nodes = (EDGES[:-1, None] + 50 * (1 + z)).ravel()
    speed = np.r_[nodes, EDGES]
    results = []
    for idx, line in enumerate(cat.transitions):
        nu = line.frequency_hz
        freq = nu * (1 - speed / c)

        def planck(temp, f=freq):
            return 2 * h * f**3 / c**2 / np.expm1(h * f / (k * temp))

        strength = (
            pop[:, line.lower] * cat.weights[line.upper] / cat.weights[line.lower]
        )
        strength *= (
            line.einstein_a_s
            * (c / nu) ** 2
            / (8 * np.pi)
            * -np.expm1(-h * nu / (k * t))
        )
        sigma = nu / c * np.sqrt(micro**2 + k * t / cat.mass_kg)
        modes = np.zeros((2, 3, len(speed)))
        for j in [0, 1] if swap else [1, 0]:
            offset = (
                nu
                / c
                * (
                    np.array([-80.0, 0.0, 80.0])[:, None]
                    + (p[2] if j == 0 else 0)
                    - speed
                )
            )
            shift = np.array([1.0, -1.0])[:, None, None] * C[idx] * p[j] * 1e-10
            tau = (
                COLUMN[j]
                * np.exp(p[4])
                * strength[j]
                * voigt_profile(offset + shift, sigma[j], line.radiative_hwhm_hz)
            )
            assert np.all(tau >= 0)
            if np.array_equal(p, BASE) and not swap and order == 32:
                print("peak tau", line.catalog_index, j, tau.max())
            modes += (planck(t[j]) - planck(p[5]) - modes) * (-np.expm1(-tau))
        iv = np.stack([modes.mean(0), (modes[0] - modes[1]) / 2], -1)
        beam = np.einsum("r,rfi->fi", [0.25, 0.5, 0.25], iv)
        band = np.einsum("bqi,q->bi", beam[: len(nodes)].reshape(-1, order, 2), w / 2)
        edge = beam[len(nodes) :, 0]
        d = np.diff(edge) / np.diff(-EDGES * nu / c)
        design = np.column_stack([band[:, 0], d * C[idx] * 1e-10])
        coef, _, rank, _ = np.linalg.lstsq(design, band[:, 1], rcond=None)
        assert rank == 2
        results.append((iv[1, : len(nodes)], band, edge, coef[1]))
    return tuple(np.stack(a) for a in zip(*results))


def cli(root, raw, y, edge, b):
    for stem in ("bands", "edges"):
        subprocess.run(
            ["jaxpolrt", "forward", "--config", stem + ".toml"], cwd=root, check=True
        )
    with np.load(root / "bands.npz") as bands, np.load(root / "edges.npz") as edges:
        np.testing.assert_array_equal(
            bands["receiver_velocity_edges_receding_m_s"], EDGES
        )
        for n, key in enumerate(LINES):
            prefix = "line_" + key + "_"
            native = bands[prefix + "contrast_iquv"][:, 1, 1]
            observed = bands[prefix + "receiver_iquv"][:, 1, 1]
            boundary = bands[prefix + "boundary_iquv"]
            axis = edges[prefix + "frequency_offset_hz"]
            i = edges[prefix + "beam_iquv"][:, 1, 1, 0]
            assert native.dtype == (
                np.float64 if jax.config.x64_enabled else np.float32
            )
            assert np.all(boundary[:, 0] > 0) and np.all(np.diff(axis) < 0)
            assert np.all(native[:, 1:3] == 0)
            for a, expected in [
                (native[:, [0, 3]], raw[n]),
                (observed[:, [0, 3]], y[n]),
                (i, edge[n]),
            ]:
                assert np.all(abs(a - expected).max(0) <= 3e-5 * abs(expected).max(0))
            fit = weak_zeeman_fit(
                (axis[1:] + axis[:-1]) / 2,
                observed,
                C[n],
                derivative_template=np.diff(i) / np.diff(axis),
            )
            assert fit.valid
            np.testing.assert_allclose(float(fit.b_los_t) * 1e10, b[n], rtol=3e-5)
            print(
                key,
                "CLI fit, fractional residual",
                float(fit.b_los_t) * 1e10,
                float(fit.residual_rms)
                / np.sqrt(np.mean(observed[:, 3].astype(float) ** 2)),
            )


def boundary_control(cfg, cats, micro, root, forward):
    # Replay an installed CLI blackbody as an explicit sampled boundary.
    # An independently supplied dB_nu/dT must recover the thermal JVP.
    key = next(iter(LINES))
    prefix = "line_" + key + "_"
    with np.load(root / "bands.npz") as f:
        nu = f[prefix + "frequency_hz"].astype(float)
        incident = f[prefix + "boundary_iquv"]
    x = h * nu / (14 * k)
    slope = incident.astype(float) * (x / (-np.expm1(-x) * 14))[:, None]
    material = fields(jnp.asarray(BASE), micro, False, jnp)

    def render(params):
        t, shift = params
        scene = {
            **material,
            key + "_boundary_iquv": jnp.asarray(incident) + shift * jnp.asarray(slope),
        }
        out = render_forward(
            cfg,
            scene,
            line_catalogs=cats,
            parameters={"lines": {key: {"background_temperature_k": t}}},
        )
        return out[prefix + "receiver_iquv"][:, 1, 1][:, (0, 3)]

    base = jnp.asarray([14.0, 0.0])
    tangent = jax.jit(lambda d: jax.jvp(render, (base,), (d,)))
    value, off = tangent(jnp.asarray([1.0, 0.0]))
    _, on = tangent(jnp.asarray([0.0, 1.0]))
    assert np.all(np.asarray(off) == 0.0)
    step = 0.01
    a, b = [
        np.asarray(forward(jnp.asarray(np.r_[BASE[:5], 14.0 + s]), False)[1][0], float)
        for s in (step, -step)
    ]
    for result, expected in [
        (value, forward(jnp.asarray(BASE), False)[1][0]),
        (on, (a - b) / (2 * step)),
    ]:
        ref = np.asarray(expected, float)
        error = abs(np.asarray(result) - ref).max(0) / abs(ref).max(0)
        print("boundary relative", error)
        assert error.max() < (1e-6 if jax.config.x64_enabled else 0.002)


def gradients(model, forward, cat, micro):
    def observe(p):
        _, band, _, fit = model(p, False)
        return band, fit

    p = jnp.asarray(BASE)
    jvp = jax.jit(lambda x, d: jax.jvp(observe, (x,), (d,))[1])
    seed = jnp.asarray([0.7, -0.2])
    pull = jax.jit(lambda x: jax.vjp(lambda z: observe(z)[1], x)[1](seed)[0])
    single = not jax.config.x64_enabled
    adj = np.asarray(pull(p))
    print("adjoint", adj)
    for idx, name in enumerate(NAMES):
        direction = np.eye(len(BASE))[idx]
        ds, db = map(np.asarray, jvp(p, jnp.asarray(direction)))

        def diff(fn, step, d=direction):
            a = fn(BASE + step * d)
            b = fn(BASE - step * d)
            return tuple(
                (np.asarray(a[i], float) - np.asarray(b[i], float)) / (2 * step)
                for i in (1, 3)
            )

        rs, rb = diff(lambda a: reference(cat, micro, a), 0.001 if idx == 2 else 0.0001)
        step = (
            [0.2, 0.2, 1.0, 0.02, 0.02, 0.02][idx]
            if not jax.config.x64_enabled
            else (0.001 if idx == 2 else 0.0001)
        )
        fs, fb = diff(lambda a: forward(jnp.asarray(a), False), step)
        scale = abs(rs).max(1)

        def error(a, ref=rs, amp=scale):
            return abs(a - ref).max(1) / np.where(amp > 0, amp, 1.0)

        print(
            name,
            "fit JVP, SciPy FD, native FD",
            db,
            rb,
            fb,
            "spectral JVP/FD errors",
            error(ds),
            error(fs),
        )
        print("dot", adj[idx], seed @ db)
        assert error(ds).max() < (5e-5 if single else 4e-6)
        # FP32 I differences cannot resolve the tiny quadratic magnetic change.
        assert error(fs)[:, 1 if single and idx < 2 else 0 :].max() < (
            0.002 if single else 4e-6
        )
        np.testing.assert_allclose(
            db, rb, rtol=2e-5 if single else 1e-7, atol=4e-8 if single else 2e-10
        )
        np.testing.assert_allclose(
            fb, rb, rtol=0.002 if single else 1e-7, atol=1e-6 if single else 2e-10
        )
        np.testing.assert_allclose(
            adj[idx], float(seed @ db), atol=4e-6 if single else 1e-10, rtol=0
        )
    # Break the velocity symmetry before testing relative sensitivity.
    moved = p.at[2].set(50.0)
    direction = np.eye(6)[2]
    _, db = jvp(moved, jnp.asarray(direction))
    plus, minus = [
        reference(cat, micro, np.asarray(moved, float) + s * direction)[-1]
        for s in (0.001, -0.001)
    ]
    print("offset velocity", db, (plus - minus) / 0.002)
    np.testing.assert_allclose(
        db, (plus - minus) / 0.002, rtol=1e-4 if single else 1e-7
    )
    np.testing.assert_allclose(pull(moved)[2], seed @ db, rtol=1e-4 if single else 1e-7)
    zero = p.at[:2].set(0.0)
    unit = jvp(zero, jnp.asarray([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))[1]
    np.testing.assert_allclose(unit, 1.0, atol=3e-6)
    np.testing.assert_allclose(pull(zero)[:2].sum(), seed.sum(), atol=3e-6)
    print("uniform at zero", unit, pull(zero))


def run(folder, root):
    gas = folder / "oh@hfs.dat"
    split = folder / "oh@hfs_zeeman.dat"
    check_tables(gas, split)
    cat = load_anomalous_catalog(gas, split, (2, 3))
    micro = np.sqrt(250**2 - k * TEMP / cat.mass_kg)
    print("micro", micro)
    np.savez(root / "cloud.npz", **fields(BASE, micro, False, np))
    cfg, edgecfg = [scene(root, gas, split, x) for x in (False, True)]
    cats = prepare_line_catalogs(cfg)
    hz = jnp.asarray(np.stack([-EDGES * l.frequency_hz / c for l in cat.transitions]))

    def model(p, swap):
        pars = {
            "lines": {
                name: {
                    "abundance_per_h2": X * jnp.exp(p[4]),
                    "background_temperature_k": p[5],
                }
                for name in LINES
            }
        }
        material = fields(p, micro, swap, jnp)

        def render(config):
            return render_forward(config, material, line_catalogs=cats, parameters=pars)

        out = render(cfg)
        edges = render(edgecfg)

        def center(product, kind):
            return jnp.stack(
                [product[f"line_{key}_{kind}_iquv"][:, 1, 1] for key in LINES]
            )

        y = center(out, "receiver")
        edge = center(edges, "beam")[..., 0]

        def fit(x, s, i, coeff):
            return weak_zeeman_fit(
                (x[1:] + x[:-1]) / 2,
                s,
                coeff,
                derivative_template=jnp.diff(i) / jnp.diff(x),
            )

        result = jax.vmap(fit)(hz, y, edge, jnp.asarray(C))
        return (
            center(out, "contrast")[..., (0, 3)],
            y[..., (0, 3)],
            edge,
            jnp.where(result.valid, result.b_los_t * 1e10, jnp.nan),
        )

    forward = jax.jit(model)

    for name, p, swap in [
        ("base", BASE, False),
        ("swap", BASE, True),
        ("100x column", np.r_[BASE[:4], np.log(100.0), 14.0], False),
        ("100x swap", np.r_[BASE[:4], np.log(100.0), 14.0], True),
        ("cold sky", np.r_[BASE[:5], 2.725], False),
        ("negative", np.r_[-BASE[:2], BASE[2:]], False),
        ("zero", np.r_[0.0, 0.0, BASE[2:]], False),
        ("uniform", np.r_[1.0, 1.0, BASE[2:]], False),
        ("offset", np.r_[5.0, 1.0, 50.0, BASE[3:]], False),
    ]:
        got = tuple(map(np.asarray, forward(jnp.asarray(p), swap)))
        raw, y, edge, b = [a.astype(float) for a in got]
        if name == "base":
            cli(root, raw, y, edge, b)
            assert np.all(b < 0)
        ref = reference(cat, micro, p, swap)
        exp = reference(cat, micro, p, swap, 8)
        print(name, "fit", b, "ref", ref[-1], "peak I,V SI", abs(y).max(1))
        for a, target in zip(got, (exp[0], *ref[1:])):
            scale = (
                abs(target).max(axis=1, keepdims=True) if a.ndim > 1 else abs(target)
            )
            error = np.max(abs(a - target) / np.where(scale > 0, scale, 1))
            print("error", error)
            assert error < (3e-7 if jax.config.x64_enabled else 2e-4)
        for idx, nu in enumerate(np.asarray(hz)):
            if np.any(p[:2]):
                design = np.column_stack(
                    [y[idx, :, 0], np.diff(edge[idx]) / np.diff(nu)]
                )
                v = y[idx, :, 1]
                print(
                    "residual",
                    np.linalg.norm(
                        v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
                    )
                    / np.linalg.norm(v),
                )
    boundary_control(cfg, cats, micro, root, forward)
    gradients(model, forward, cat, micro)


if __name__ == "__main__":
    folder, root = [Path(a).resolve() for a in sys.argv[1:]]
    root.mkdir(exist_ok=False)
    run(folder, root)
