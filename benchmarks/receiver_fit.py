"""Compare weak-field diagnostics for channel means of model contrast."""

import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np
from scipy.constants import c

from benchmarks import oh_receiver as oh
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
    weak_zeeman_fit,
)


def fit(y, edge, nu, C):
    hz = -oh.EDGES * nu / c
    d = np.diff(edge, axis=0) / np.diff(hz).reshape((-1,) + (1,) * (edge.ndim - 1))
    return [weak_zeeman_fit((hz[1:] + hz[:-1]) / 2, y, C, derivative_template=t) for t in (None, d)]


def run(root):
    cfg = load_config(root / "scene.toml")
    gas = cfg.lines[0].catalog
    split = cfg.lines[0].zeeman_catalog
    oh.check_tables(gas, split)
    cat = oh.load_anomalous_catalog(gas, split, transition_ids=(2, 3))
    coeff = np.array([1.16828926744, 0.700973560462]) * 9.2740100657e-24 / 6.62607015e-34
    r = np.full((6,) * 3, 1e-18)
    b = np.broadcast_to(oh.LOS * 1e-10, r.shape + (3,))
    for center in (100.0, 0.0):
        data = (r, b, np.broadcast_to(oh.LOS * center, b.shape), np.full_like(r, 6.0))
        with TemporaryDirectory() as tmp:
            y = np.asarray(jax.jit(oh.scene(Path(tmp), gas, split, None, data, order=16))(np.zeros(4)))
        ref = oh.reference(data, cat, np.zeros(4), 48)
        edge = oh.reference(data, cat, np.zeros(4), 8, edges=True)
        for i, line in enumerate(cat.transitions):
            print("reference", abs(y[i] - ref[i]).max(0)[[0, 3]] / abs(ref[i]).max(0)[[0, 3]])
            a = y[i].copy() * 1e-21
            a[:, 3] += 0.003 * a[:, 0]
            fits = fit(a, edge[i, :, 0] * 1e-21, line.frequency_hz, coeff[i])
            assert all(f.valid for f in fits)
            np.testing.assert_allclose(fits[1].b_los_t * 1e10, 1., rtol=1e-5)
            np.testing.assert_allclose(fits[1].leakage, .003, atol=5e-9)
            assert np.max(abs(y[i] - ref[i]).max(0)[[0, 3]] / abs(ref[i]).max(0)[[0, 3]]) < 1e-7
            print(
                center,
                i,
                [
                    (float(f.b_los_t * 1e10), float(f.leakage), float(f.residual_rms / a[:, 0].max()))
                    for f in fits
                ],
            )
    obs = replace(cfg.observation, receiver_gauss_order=None, receiver_velocity_edges_m_s=None)
    lines = tuple(
        replace(
            l,
            line_velocity_min_m_s=-600.0,
            line_velocity_max_m_s=600.0,
            line_channels=241,
            abundance_per_h2=1e-7,
        )
        for l in cfg.lines
    )
    cfg = replace(cfg, observation=obs, lines=lines)
    fields = dict(np.load(root / "cloud.npz"))
    fields["gas_temperature_k"][:] = 18.0
    cam = prepare_forward_camera(cfg, fields)
    cats = prepare_line_catalogs(cfg)
    out = jax.jit(lambda f: render_forward(cfg, f, camera=cam, line_catalogs=cats))(fields)
    with np.load(root / "p16_res_0_32_1_8_float64.npz") as obs:
        for i, k in enumerate(oh.LINES):
            y = obs[f"line_{k}_receiver_iquv"][:, 6:10, 6:10]
            edge = np.asarray(out[f"line_{k}_beam_iquv"])[((oh.EDGES + 600) / 5).astype(int), 6:10, 6:10, 0]
            for f in fit(y, edge, cat.transitions[i].frequency_hz, coeff[i]):
                print(
                    k,
                    f.valid.sum(),
                    np.median(f.b_los_t) * 1e10,
                    np.median(f.residual_rms / np.sqrt(np.mean(y[..., 3] ** 2, 0))),
                )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
