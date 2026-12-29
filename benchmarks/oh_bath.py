"""Separate OH excitation radiation and camera boundary. See oh_bath.md."""

import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.oh_pair import LINES, check_tables, ref
from jaxpolrt import load_config, prepare_line_catalogs, render_forward
from jaxpolrt.catalogs import load_lamda_catalog

LENGTH = 154283879074568.38
EDGES = np.array([-850.0, -350.0, -100.0, 100.0, 350.0, 850.0])
Z, W = np.polynomial.legendre.leggauss(8)
CHANNEL = (EDGES[:-1, None] + np.diff(EDGES)[:, None] * (1 + Z) / 2).ravel()
SINGLE = not jax.config.x64_enabled
KEYS = (
    "population_fraction",
    "boundary_iquv",
    "receiver_iquv",
    "excitation_relative_balance_error",
)


def planck(nu, t, xp):
    # Evaluate constants on the host before casting, including the FIR rows.
    x = xp.asarray(ref.H * nu / ref.K) / xp.where(t == 0, 1.0, t)
    return xp.where(
        t == 0,
        0.0,
        xp.asarray(2 * ref.H * nu**3 / ref.C**2) * xp.exp(-x) / (-xp.expm1(-x)),
    )


def incident():
    nu = 1.665402e9 * (1 - CHANNEL / ref.C)
    intensity = planck(nu, 7.0, np) * (1 + 0.1 * CHANNEL / 850)
    return intensity[:, None] * np.column_stack(
        [
            np.ones_like(CHANNEL),
            0.02 * np.ones_like(CHANNEL),
            -0.01 * np.ones_like(CHANNEL),
            0.005 * CHANNEL / 850,
        ]
    )


def radiation(nu, p, n, xp):
    j = planck(nu, p[n], xp)
    if n == 0:
        # Depth-dependent perturbation of just catalog row 5 (far IR).
        j = j * (
            1
            + p[4]
            * xp.asarray(np.linspace(0.25, 1, 4)[:, None] * (np.arange(len(nu)) == 4))
        )
    return j


def setup(scene, root, prescribed):
    source = load_config(scene / "scene.toml").lines[0]
    gas, split = source.catalog, source.zeeman_catalog
    check_tables(gas, split)
    full = load_lamda_catalog(gas)
    table = load_lamda_catalog(gas, levels=8)
    assert table.transition_ids[4] == 5
    with np.load(scene / "cloud.npz") as f:
        data = {
            k: f[k][15:17, 15:17, 14:18].copy()
            for k in ("density", "velocity", "magnetic_field")
        }
    data["gas_temperature_k"] = np.full((2, 2, 4), 18.0)
    stem = "explicit" if prescribed else "thermal"
    path = root / f"{stem}.toml"
    text = f"""
[input]
format="npz"
path="{stem}.npz"
cell_size_m={LENGTH}
[observation]
los_axis="+z"
receiver_velocity_edges_m_s={EDGES.tolist()}
receiver_gauss_order=8
[run]
output="{stem}_out.npz"
precision="{"float32" if SINGLE else "float64"}"
channel_batch_size=8
"""
    for name, tid in LINES.items():
        text += f"""
[lines.{name}]
mode="zeeman_escape_probability"
excitation_radiation="{"prescribed" if prescribed else "blackbody"}"
background_temperature_k=10.0
catalog={json.dumps(str(gas))}
zeeman_catalog={json.dumps(str(split))}
transitions=[{tid}]
levels=8
escape_length_m={LENGTH}
abundance_per_h2=1e-7
micro_sigma_m_s=70.0
collider_fractions={{"2"=0.95,"3"=0.05}}
dispersion=true
damping="natural"
"""
    path.write_text(text)
    cfg = load_config(path)
    cats = prepare_line_catalogs(cfg)

    def material(p, xp):
        fields = dict(data, oh1665_boundary_iquv=xp.asarray(incident()) * p[2])
        if prescribed:
            for n, key in enumerate(LINES):
                fields[key + "_excitation_mean_intensity"] = radiation(
                    table.frequency_hz, p, n, xp
                )
        return fields

    def model(p):
        baths = (p[3], p[3]) if prescribed else (p[0], p[1])
        params = {
            "lines": {
                key: {"background_temperature_k": t} for key, t in zip(LINES, baths)
            }
        }
        out = render_forward(
            cfg, material(p, jnp), line_catalogs=cats, parameters=params
        )

        def stack(key):
            return jnp.stack([out[f"line_{name}_{key}"] for name in LINES])

        return tuple(stack(key) for key in KEYS) + (stack("excitation_converged"),)

    base = np.array(
        [10.0, 2.725 if prescribed else 10.0, 1.0, 10.0, 0.02 if prescribed else 0.0]
    )
    np.savez(root / f"{stem}.npz", **material(base, np))
    return model, base, data, table, full, stem


def independent(p, data, table, full, prescribed):
    hydrogen = data["density"] / ref.MASS_PER_H2
    result = []
    for n, tid in enumerate(LINES.values()):
        j = np.broadcast_to(
            radiation(table.frequency_hz, p, n, np), (*hydrogen.shape, 14)
        )
        j = j.reshape(-1, 14).T
        pop, depth, _ = ref.reference_populations(
            table,
            j,
            np.zeros_like(j),
            bands=table.frequency_hz,
            hydrogen=hydrogen.ravel(),
            temperatures=np.full(hydrogen.size, 18.0),
            abundance=1e-7,
            colliders={"2": 0.95, "3": 0.05},
            micro_width=70,
            escape_length=LENGTH,
        )
        assert (depth >= 0).all() and (pop >= 0).all()
        pop = pop.reshape(2, 2, 4, 8)
        ray = (
            incident() * p[2]
            if n == 0
            else np.column_stack(
                [
                    planck(
                        1.667359e9 * (1 - CHANNEL / ref.C),
                        p[3] if prescribed else p[1],
                        np,
                    ),
                    np.zeros((len(CHANNEL), 3)),
                ]
            )
        )
        # Camera pixel (0,0) looks through world (1,0), from -z.
        stokes = ref.reference_stokes(
            pop[1, 0],
            full,
            transition=tid,
            temperatures=np.full(4, 18.0),
            abundance=1e-7,
            magnetic=data["magnetic_field"][1, 0] * [-1, 1, -1],
            velocity=data["velocity"][1, 0, :, 2],
            length=LENGTH,
            channels=CHANNEL,
            hydrogen=hydrogen[1, 0],
            micro_width=70,
            boundary=ray,
        )
        band = np.einsum("bqi,q->bi", (stokes - ray).reshape(-1, 8, 4), W / 2)
        result.append((pop, ray, band))
    return tuple(np.stack(a) for a in zip(*result))


def installed(root, stem, out, table):
    command = ["jaxpolrt", "forward", "--config", stem + ".toml"]
    subprocess.run(command, cwd=root, check=True)
    with np.load(root / (stem + "_out.npz")) as got:
        for n, key in enumerate(LINES):
            prefix = f"line_{key}_"
            np.testing.assert_array_equal(
                got[prefix + "excitation_transition_ids"], table.transition_ids
            )
            np.testing.assert_allclose(
                got[prefix + "excitation_rest_frequency_hz"],
                table.frequency_hz,
                rtol=1e-7,
            )
            assert got[prefix + "excitation_converged"].all()
            for suffix, a in zip(KEYS[:3], out[:3]):
                v = got[prefix + suffix]
                assert v.dtype == (np.float32 if SINGLE else np.float64)
                peak = abs(a[n]).reshape(-1, v.shape[-1]).max(0)
                delta = abs(a[n] - v).reshape(-1, v.shape[-1]).max(0)
                print("CLI", key, suffix, delta / np.where(peak > 0, peak, 1))
                assert np.all(delta <= (0.005 if SINGLE else 1e-8) * peak)
    if stem == "explicit":
        with np.load(root / (stem + ".npz")) as source:
            bad = dict(source)
        for tag, value in [("short", np.ones(2)), ("negative", -1.0e-22)]:
            bad["oh1665_excitation_mean_intensity"] = value
            np.savez(root / (tag + ".npz"), **bad)
            res = subprocess.run(
                command
                + [
                    "--set",
                    f'input.path="{tag}.npz"',
                    "--set",
                    f'run.output="{tag}_out.npz"',
                ],
                cwd=root,
                check=False,
                text=True,
                capture_output=True,
            )
            print(res.stderr.splitlines()[-1])
            assert res.returncode and "oh1665_excitation_mean_intensity" in res.stderr
            assert not (root / (tag + "_out.npz")).exists()


def cross(probes):
    # The tied direction moves both baths and the second camera together.

    for t in [10.0, 2.725, 1.0, 0.0]:
        x = jnp.asarray([t, t, 1.0, t, 0.0])
        results = [tuple(map(np.asarray, f(x))) for f, _ in probes]
        for pop, incident_light, _, balance, valid in results:
            assert valid.all()
            np.testing.assert_allclose(pop[0], pop[1], rtol=3e-5 if SINGLE else 1e-10)
            assert np.isfinite(balance).all()
            if t == 0:
                assert not incident_light[1].any()
        for actual, expected in zip(results[0][:3], results[1][:3]):
            delta = abs(actual.astype(float) - expected)
            scale = abs(expected).max(
                axis=tuple(range(1, delta.ndim - 1)), keepdims=True
            )
            error = (delta / np.where(scale > 0, scale, 1)).max()
            print("equivalent", t, error)
            assert error < (0.003 if SINGLE else 1e-8)
        if t in (10.0, 0.0):
            tangents = [
                jvp(x, jnp.asarray([1.0, 1.0, 0.0, 1.0, 0.0])) for _, jvp in probes
            ]
            for actual, expected in zip(*tangents):
                aa, bb = np.asarray(actual, float), np.asarray(expected, float)
                if t == 0:
                    assert not aa.any() and not bb.any()
                else:
                    diff = np.linalg.norm(aa - bb) / np.linalg.norm(aa)
                    print("tied derivative", diff)
                    assert diff < (0.01 if SINGLE else 1e-7)


def probe(scene, root, prescribed):
    model, base, data, table, full, stem = setup(scene, root, prescribed)
    print(stem)

    def refcalc(p):
        return independent(p, data, table, full, prescribed)

    def select(out):
        return out[0], out[1], out[2][:, :, 0, 0]

    def numeric(p):
        return select(model(p))

    def err(a, b):
        scale = abs(b).max(axis=tuple(range(1, b.ndim - 1)), keepdims=True)
        return (abs(np.asarray(a, float) - b) / np.where(scale > 0, scale, 1)).max(
            axis=tuple(range(1, b.ndim - 1))
        )

    f = jax.jit(model)
    p = jnp.asarray(base)
    out = tuple(map(np.asarray, f(p)))
    print("balance", out[3].max(), "converged", out[4].sum())
    assert out[4].all()
    for a, b in zip(select(out), refcalc(base)):
        print("reference", err(a, b))
        assert err(a, b).max() < (0.001 if SINGLE else 1e-8)
    installed(root, stem, out, table)
    dark = f(p.at[2].set(0.0))
    for idx in (0, 3, 4):
        np.testing.assert_array_equal(out[idx], dark[idx])
    assert not dark[1][0].any()
    assert not np.array_equal(out[2][0], dark[2][0])
    np.testing.assert_array_equal(out[2][1], dark[2][1])
    if prescribed:
        assert not np.array_equal(*out[0])
    else:
        np.testing.assert_array_equal(*out[0])
        separate = f(p.at[0].set(2.725))
        assert not np.array_equal(*separate[0])
        np.testing.assert_array_equal(out[1], separate[1])
        np.testing.assert_array_equal(out[0][1], separate[0][1])
    jvp = jax.jit(lambda x, d: jax.jvp(numeric, (x,), (d,))[1])
    seed = jnp.asarray(np.random.default_rng(43).normal(size=(2, 5, 4)))

    def objective(p):
        pop, _, band = numeric(p)
        return (
            jnp.sum(seed * (band / 1e-21))
            + pop[0, 0, 0, 0, 4] * 1e5
            + pop[1, 0, 0, 0, 3]
        )

    grad = jax.jit(jax.grad(objective))(p)
    print("VJP", grad)
    for i, d in enumerate(np.eye(5 if prescribed else 3, 5)):
        dp, di, dy = map(np.asarray, jvp(p, jnp.asarray(d)))
        h = 0.0001
        plus, minus = [refcalc(base + sign * h * d) for sign in (1, -1)]
        fd = [(a - b) / (2 * h) for a, b in zip(plus, minus)]
        dot = (
            np.sum(np.asarray(seed) * dy / 1e-21)
            + dp[0, 0, 0, 0, 4] * 1e5
            + dp[1, 0, 0, 0, 3]
        )
        print(
            i,
            "pop",
            abs(dp).max((1, 2, 3, 4)),
            "incident",
            abs(di).max((1, 2)),
            "VJP vs JVP",
            grad[i],
            dot,
        )
        print("spectra", err(dy, fd[2]), "dp abs", abs(dp - fd[0]).max())
        active = 0 if i in (0, 2, 4) else 1
        assert not dy[1 - active].any() and dy[active].any()
        if i in (2, 3):
            assert not dp.any()
        else:
            assert dp[active].any() and not dp[1 - active].any()
        if i in (2, 3) or (not prescribed and i == 1):
            assert di[active].any() and not di[1 - active].any()
        else:
            assert not di.any()
        assert err(di, fd[1]).max() < (1e-5 if SINGLE else 1e-8)
        print(
            "relative pop tangent",
            np.linalg.norm(dp - fd[0]) / max(1e-30, np.linalg.norm(fd[0])),
        )
        assert err(dy, fd[2]).max() < (0.005 if SINGLE else 5e-5)
        assert abs(dp - fd[0]).max() < (1e-7 if SINGLE else 1e-9)
        np.testing.assert_allclose(
            grad[i], dot, rtol=1e-4 if SINGLE else 1e-9, atol=1e-10
        )
    return f, jvp


if __name__ == "__main__":
    scene, root = [Path(a).resolve() for a in sys.argv[1:]]
    root.mkdir()
    cross([probe(scene, root, mode) for mode in (False, True)])
