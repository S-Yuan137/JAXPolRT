"""Local OH response to receding fields, in microgauss, at fixed excitation."""

import itertools
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k
from scipy.special import wofz

from benchmarks import oh_receiver as oh
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
    weak_zeeman_fit,
)


def project(i, d, weights):
    p = d - i * ((weights * i) @ d) / ((weights * i) @ i)
    return weights * p / ((weights * p) @ p)


def cloud(root):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    opts = [
        "observation.oblique.image_shape=[3,3]",
        "observation.oblique.ray_batch_size=9",
        f'run.precision="{dtype.__name__}"',
    ] + [f"lines.{name}.abundance_per_h2=1e-7" for name in oh.LINES]
    cfg = load_config(root / "scene.toml", opts)
    assert cfg.observation.oblique.pixel_size_m == (404995182570742.0,) * 2
    np.testing.assert_array_equal(cfg.observation.receiver_velocity_edges_m_s, oh.EDGES)
    np.testing.assert_allclose(cfg.observation.oblique.los_direction, [1, 2, 3])
    gas, split = cfg.lines[0].catalog, cfg.lines[0].zeeman_catalog
    oh.check_tables(gas, split)
    cat = oh.load_anomalous_catalog(gas, split, (2, 3))
    data = {key: a.astype(dtype) for key, a in np.load(root / "cloud.npz").items()}
    data["gas_temperature_k"][:] = 18
    cam = prepare_forward_camera(cfg, data)
    cats = prepare_line_catalogs(cfg)
    b = (data.pop("magnetic_field") @ oh.LOS * 1e10).astype(dtype)
    zero = jnp.zeros_like(b)

    def render(field):
        fields = dict(
            data, magnetic_field=field[..., None] * jnp.asarray(oh.LOS * 1e-10)
        )
        out = render_forward(cfg, fields, camera=cam, line_catalogs=cats)
        return (
            jnp.stack([out[f"line_{name}_receiver_iquv"][:, 1, 1] for name in oh.LINES])
            / 1e-21
        )

    forward = jax.jit(render)

    def circular(x):
        return render(x)[..., 3]

    base = np.asarray(forward(zero))
    tangent = jax.jit(lambda x: jax.jvp(circular, (zero,), (x,))[1])
    pull = jax.jit(lambda y: jax.vjp(circular, zero)[1](y)[0])
    unit = np.asarray(tangent(jnp.ones_like(zero)))
    print(dtype, "uniform JVP", unit)
    direction = b / 20
    dv = np.asarray(tangent(direction))
    fd = np.asarray((forward(direction) - forward(-direction))[..., 3]) / 2
    y = np.asarray(forward(b))
    weights = np.array([1.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    maps = []
    tol = 3e-5 if dtype == np.float32 else 1e-8
    np.testing.assert_allclose(base[..., 3], 0, atol=1e-9)
    central = cam.camera.paths
    on_axis = central.cell_index[1, 1][central.length[1, 1] > 0]
    for n, line in enumerate(cat.transitions):
        coeff = [1.16828926744, 0.700973560462][n] * 9.2740100657e-24 / h * 1e-10
        hz = -oh.EDGES * line.frequency_hz / c
        i, edge, kernels = reference(cam.camera.paths, data, cat, line)
        d = np.diff(edge) / np.diff(hz)
        q = project(base[n, :, 0].astype(float), d, weights) / coeff
        seed = np.zeros_like(unit)
        seed[n] = q
        w = np.asarray(pull(seed))
        expected = (q * coeff) @ kernels
        # Probe the strongest cell outside the central pencil beam as well.
        off = abs(expected).copy()
        off[on_axis] = 0
        j = np.argmax(off)
        probe = np.zeros_like(b)
        probe.flat[j] = 1
        local = np.asarray(tangent(probe))[n]

        def check(actual, target, limit=tol):
            assert np.linalg.norm(actual - target) < limit * np.linalg.norm(target)

        check(local, coeff * kernels[:, j])
        check(unit[n], coeff * kernels.sum(axis=1))
        # Edge slopes also differentiate the smooth Planck contrast.
        print(
            "uniform vs edge", np.linalg.norm(unit[n] / coeff - d) / np.linalg.norm(d)
        )
        check(unit[n], coeff * d, 1e-5)
        check(dv[n], coeff * kernels @ direction.ravel())
        check(fd[n], dv[n], 3e-5)
        check(base[n, :, 0], i)
        assert np.linalg.norm(expected - w.ravel(), 1) < tol
        np.testing.assert_allclose(q @ dv[n], np.sum(w * direction), atol=tol)
        np.testing.assert_allclose(w.sum(), 1.0, atol=tol)
        print(
            "off-axis weight",
            w.flat[j],
            "central sum",
            w.ravel()[on_axis].sum(),
            "negative field cells",
            np.sum((w != 0) & (b < 0)),
        )
        maps.append(w.ravel())
        print(
            "I, kernel, fd, adjoint",
            np.max(abs(i - base[n, :, 0])) / i.max(),
            np.linalg.norm(expected - w.ravel(), 1),
            np.linalg.norm(fd[n] - dv[n]) / np.linalg.norm(dv[n]),
            q @ dv[n] - np.sum(w * direction),
        )
        fit = weak_zeeman_fit(
            (hz[1:] + hz[:-1]) / 2,
            y[n],
            coeff * 1e10,
            weights=weights,
            derivative_template=d,
        )
        assert fit.valid
        np.testing.assert_allclose(
            float(fit.b_los_t) * 1e10, q @ y[n, :, 3], atol=0.0002
        )
        np.testing.assert_allclose((w * b).sum(), q @ y[n, :, 3], rtol=0.001)
        print(
            line.catalog_index,
            "sum, negative, +/− contributions, prediction, fixed, refit, rms/V, valid",
            w.sum(),
            w[w < 0].sum(),
            (w * b)[w * b > 0].sum(),
            (w * b)[w * b < 0].sum(),
            (w * b).sum(),
            q @ y[n, :, 3],
            float(fit.b_los_t) * 1e10,
            float(fit.residual_rms) / np.sqrt(np.mean(y[n, :, 3] ** 2)),
            fit.valid,
        )
    print("L1 separation", np.linalg.norm(maps[0] - maps[1], 1), "box mean", b.mean())


def reference(paths, data, cat, line):
    # Shared chords, independent beam and GL32 ordered Voigt response per Hz.
    x, y = np.mgrid[-5:6, -5:6] * (404995182570742 / 4.32e18 * 648000 / np.pi)
    a = np.deg2rad(27)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    beam = np.exp(-4 * np.log(2) * ((u / 45) ** 2 + (v / 32) ** 2))
    beam = (beam / beam.sum())[4:7, 4:7]
    z, weight = np.polynomial.legendre.leggauss(32)
    channels = oh.EDGES[:-1, None] + np.diff(oh.EDGES)[:, None] * (1 + z) / 2
    nu = line.frequency_hz
    offset = -nu * np.r_[channels.ravel(), oh.EDGES] / c
    f = nu + offset

    def planck(t):
        return 2 * h * f**3 / c**2 / np.expm1(h * f / (k * t)) / 1e-21

    source = planck(18) - planck(2.725)
    sigma = nu / c * np.sqrt(k * 18 / cat.mass_kg + 70**2)
    strength = (
        cat.weights[line.upper]
        * np.exp(-cat.energies_k[line.lower] / 18)
        / np.sum(cat.weights * np.exp(-cat.energies_k / 18))
    )
    strength *= (
        line.einstein_a_s * (c / nu) ** 2 / (8 * np.pi) * -np.expm1(-h * nu / (k * 18))
    )
    density = data["density"].astype(float).ravel() * 1e-7 / (2.8 * 1.6735575e-27)
    velocity = data["velocity"].reshape(-1, 3) @ oh.LOS
    result = np.zeros_like(f)
    kernels = np.zeros((6, density.size))
    for pixel in np.ndindex(3, 3):
        ds = np.asarray(paths.length[pixel]).ravel()
        ids = np.asarray(paths.cell_index[pixel]).ravel()[ds > 0]
        scale = (
            strength
            * density[ids, None]
            * ds[ds > 0, None]
            / (sigma * np.sqrt(2 * np.pi))
        )
        arg = (offset + nu / c * velocity[ids, None] + 1j * line.radiative_hwhm_hz) / (
            sigma * np.sqrt(2)
        )
        profile = wofz(arg)
        tau = scale * profile.real
        dt = (
            scale
            * (-2 * arg * profile + 2j / np.sqrt(np.pi)).real
            / (sigma * np.sqrt(2))
        )
        # Constant source: foreground transmission times local source minus
        # incoming contrast times local transmission collapses to S exp(-sum tau).
        total = tau.sum(0)
        result += beam[pixel] * source * (-np.expm1(-total))
        response = beam[pixel] * source * np.exp(-total) * dt
        kernels[:, ids] += (response[:, :-7].reshape(-1, 6, 32) @ (weight / 2)).T
    return result[:-7].reshape(6, 32) @ (weight / 2), result[-7:], kernels


def slabs():
    """Manufactured dimensionless foreground and rear layer, fixed sources."""
    from scipy.integrate import quad_vec

    edges = 0.4 * (np.arange(26) - 12.5)
    centers = (edges[:-1] + edges[1:]) / 2
    field = np.array([1.0, 0.2])
    for alpha, bg, split, expected in [
        (0.001, 1.0, 0.005, -1.40649041),
        (0.01, 1.0, 0.005, -1.46625947),
        (0.001 * 5 / 9, 1.0, 0.005 * 5 / 3, -1.403575),
        (0.001, 0.1, 0.005, 0.235988),
        (0.001 * 5 / 9, 0.1, 0.005 * 5 / 3, 0.236154),
    ]:

        def transmission(x, alpha=alpha):
            return np.exp(-alpha * np.exp(-x * x / 2))

        def ordered(x, bg=bg, split=split):
            front, rear = transmission(x + np.outer([-1.0, 1.0], split * field)).T
            incident = bg * rear + 2.2 * (1 - rear)
            return incident * front + 0.2 * (1 - front) - bg

        modes = np.array(
            [
                quad_vec(ordered, a, b, epsabs=1e-14)[0] / (b - a)
                for a, b in itertools.pairwise(edges)
            ]
        )
        t = transmission(edges)
        rear = (bg - 2.2) * t * t / 2
        kernels = np.diff(np.stack([2 * t + rear, rear]), axis=1).T / 0.4
        d = kernels.sum(1)
        spectrum = np.zeros((len(d), 4))
        spectrum[:, 0] = modes.mean(1)
        spectrum[:, 3] = (modes[:, 1] - modes[:, 0]) / 2
        w = project(spectrum[:, 0], d, np.ones_like(d)) @ kernels
        fit = weak_zeeman_fit(centers, spectrum, split, derivative_template=d)
        rms = float(fit.residual_rms) / np.sqrt(np.mean(spectrum[:, 3] ** 2))
        print("layers", alpha, bg, w, w @ field, float(fit.b_los_t), rms)
        assert fit.valid
        np.testing.assert_allclose(fit.b_los_t, expected, atol=2e-6)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)
        if bg == 1 and split == 0.005:
            np.testing.assert_allclose(
                w[0], -2.00812828 if alpha == 0.001 else -2.08284002, atol=1e-7
            )


if __name__ == "__main__":
    slabs()
    cloud(Path(sys.argv[1]))
