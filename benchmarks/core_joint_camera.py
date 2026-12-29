"""Joint CoreFinder OH and dust camera. Run each configuration in a fresh CPU process."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import convolve2d

from benchmarks import oh_receiver as oh
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)
from jaxpolrt.corefinder import load_corefinder


def verify(root, catalogs, camera, keys, y, pixel, beam, los):
    """Independent sky intersection, LTE Voigt ODE and discrete beam/channel tests."""
    from scipy.constants import c, h, k

    from jaxpolrt.instrument import convolve_stokes_beam
    from jaxpolrt.molecular import lte_line_integrated_extinction

    products = dict(zip(keys, map(np.asarray, y), strict=True))
    single = y[0].dtype == jnp.float32
    n = y[0].shape[1]
    x = np.cross([0.0, 0.0, 1.0], -los)
    x /= np.linalg.norm(x)
    basis = np.stack([x, np.cross(-los, x), -los])
    np.testing.assert_allclose(camera.camera.basis, basis, atol=1e-14)
    i, j = n // 2, n // 2 - 1
    origin = pixel * (basis[0] * (i + 0.5 - n / 2) + basis[1] * (j + 0.5 - n / 2))
    cell = pixel * n / 42
    cuts = ((np.arange(-16, 17)[:, None] * cell - origin) / los).ravel()
    cuts = np.unique(cuts)[::-1]
    mid = (cuts[:-1] + cuts[1:]) / 2
    index = np.floor(16 + (origin + mid[:, None] * los) / cell).astype(int)
    valid = ((index >= 0) & (index < 32)).all(axis=1)
    ds = -np.diff(cuts)[valid]
    cells = tuple(index[valid].T)
    with np.load(root / "cloud.npz") as cloud:
        b = cloud["magnetic_field"][cells] @ basis.T
        velocity = cloud["velocity"][cells] @ los
        rho = cloud["density"]
        t = cloud["gas_temperature_k"]
    nodes, weights = np.polynomial.legendre.leggauss(8)
    channels = (oh.EDGES[:-1, None] + np.diff(oh.EDGES)[:, None] * (nodes + 1) / 2).ravel()
    fine, fine_weights = np.polynomial.legendre.leggauss(24)
    fine_channels = (oh.EDGES[:-1, None] + np.diff(oh.EDGES)[:, None] * (fine + 1) / 2).ravel()
    angle = np.deg2rad(27.0)
    xx, yy = np.mgrid[-5:6, -5:6] * pixel / 4.32e18
    major, minor = np.deg2rad(np.asarray(beam) / 3600) / np.sqrt(8 * np.log(2))
    u = (xx * np.cos(angle) + yy * np.sin(angle)) / major
    v = (yy * np.cos(angle) - xx * np.sin(angle)) / minor
    kernel = np.exp(-0.5 * (u * u + v * v))
    kernel /= kernel.sum()

    def check(label, actual, expected, tol):
        peak = abs(expected).max(axis=tuple(range(expected.ndim - 1)))
        err = abs(actual - expected).max(axis=tuple(range(expected.ndim - 1))) / np.where(peak > 0, peak, 1.0)
        print(label, err)
        assert err.max() < tol

    for name, prepared in zip(oh.LINES, catalogs, strict=True):
        cat = prepared.catalog
        (line,) = cat.transitions
        nu = line.frequency_hz
        freq = nu * (1 - np.r_[channels, fine_channels] / c)
        incident = np.zeros((len(freq), 4))
        incident[:, 0] = 2 * h * freq**3 / c**2 / np.expm1(h * freq / (k * 2.725))
        density = rho[cells] * 3e-7 / (2.8 * 1.6735575e-27)
        z = np.sum(cat.weights * np.exp(-cat.energies_k / 10))
        strength = density * cat.weights[line.upper] * np.exp(-cat.energies_k[line.lower] / 10) / z
        strength *= line.einstein_a_s * (c / nu) ** 2 / (8 * np.pi) * -np.expm1(-h * nu / (k * 10))
        sigma = nu / c * np.sqrt(k * t[cells] / cat.mass_kg + 70**2)
        stokes, tau = oh.reference_anomalous_spectrum(
            freq,
            (nu * (1 - velocity / c))[:, None],
            sigma[:, None],
            line.radiative_hwhm_hz,
            strength[:, None],
            b,
            line.component_shifts_hz_t[None],
            line.component_weights[None],
            t[cells],
            ds,
            stokes_in=incident,
        )
        print(name, "peak tau", tau.max(), "receding B range", (-b[:, 2]).min(), (-b[:, 2]).max())
        raw = products[f"line_{name}_contrast_iquv"][:, i, j]
        native, fine_raw = np.split(stokes - incident, [len(channels)])
        check(
            name + " channel refinement",
            np.einsum("q,bqk->bk", weights / 2, raw.reshape(-1, 8, 4)),
            np.einsum("q,bqk->bk", fine_weights / 2, fine_raw.reshape(-1, 24, 4)),
            0.005 if single else 1e-4,
        )
        check(
            name,
            raw,
            native,
            0.005 if single else 1e-6,
        )

    stems = ["line_" + name for name in oh.LINES] + ["dust"]
    for stem in stems:
        raw = products[stem + "_contrast_iquv"]
        expected = np.stack(
            [
                np.stack([convolve2d(a, kernel, mode="same") for a in band], axis=-1)
                for band in raw.transpose(0, 3, 1, 2)
            ]
        )
        check(stem + " beam", products[stem + "_beam_iquv"], expected, 2e-6 if single else 1e-12)
        if stem != "dust":
            avg = np.einsum("q,bq...->b...", weights / 2, expected.reshape(-1, 8, n, n, 4))
            check(stem + " receiver", products[stem + "_receiver_iquv"], avg, 2e-6 if single else 1e-12)
            print(
                stem,
                "aperture Jy km/s",
                np.einsum("bxyk,b->k", avg, np.diff(oh.EDGES)) * (pixel / 4.32e18) ** 2 * 1e23,
            )

    def opacity(r, temperature):
        return tuple(
            lte_line_integrated_extinction(
                r * (3e-7 / (2.8 * 1.6735575e-27)),
                temperature,
                jnp.asarray(a.catalog.energies_k),
                jnp.asarray(a.catalog.weights),
                a.upper[0],
                a.lower[0],
                a.rest_hz[0],
                a.einstein_a_s[0],
            )
            for a in catalogs
        )

    def observe(cubes, stencil):
        return tuple(convolve_stokes_beam(a, stencil) for a in cubes)

    def reduce_channels(cubes, w):
        return tuple(jnp.einsum("q,bq...->b...", w, a.reshape(-1, 8, n, n, 4)) for a in cubes)

    dtype = y[0].dtype
    oh.measure("LTE extinction", opacity, (jnp.asarray(rho, dtype), jnp.asarray(t, dtype)), 5)
    _, beams = oh.measure("beam", observe, ((y[1], y[5], y[9]), jnp.asarray(kernel, dtype)), 5)
    oh.measure("channel", reduce_channels, (beams[:2], jnp.asarray(weights / 2, dtype)), 5)


def dust_check(camera, root, y, dy):
    """Complex-step the full isothermal 3x3 dust solution on the prepared paths."""
    from scipy.constants import c, h, k
    from scipy.linalg import expm

    with np.load(root / "cloud.npz") as data:
        field = data["magnetic_field"].reshape(-1, 3) @ camera.camera.basis.T
        rho = data["density"].ravel()
    index, ds = camera.camera.paths
    active = ds > 0
    ids = index[active]
    x, u, z = field[ids].T
    column = rho[ids] * ds[active]
    # The other three perturbations leave dust invariant, including scaling B.
    step = 1e-8
    p = -0.003 * 0.8 * np.exp(0.6j * step) * column / (x * x + u * u + z * z)
    tau = (0.02 * column[:, None, None] * np.eye(3)).astype(complex)
    tau[:, 0, 1] = tau[:, 1, 0] = p * (x * x - u * u)
    tau[:, 0, 2] = tau[:, 2, 0] = p * 2 * x * u
    matrices = np.broadcast_to(np.eye(3, dtype=complex), (*ds.shape, 3, 3)).copy()
    matrices[active] = expm(-tau)
    e = np.array([1.0, 0.0, 0.0])
    state = e[:, None]
    for layer in np.moveaxis(matrices, -3, 0)[::-1]:
        state = layer @ state
    nu = 3.52697e11
    source = 2 * h * nu**3 / c**2 * (1 / np.expm1(h * nu / (k * 12)) - 1 / np.expm1(h * nu / (k * 2.725)))
    contrast = source * (e - state[..., 0].mean(axis=2))
    for actual, expected in ((y[9], contrast.real), (dy[9], contrast.imag / step)):
        err = abs(np.asarray(actual)[0, ..., :3] - expected).max((0, 1)) / abs(expected).max((0, 1))
        print("dust IQU complex step", err)
        assert err.max() < (2e-4 if actual.dtype == jnp.float32 else 1e-8)
        np.testing.assert_array_equal(actual[..., 3], 0.0)


def run(args):
    root = args.output
    root.mkdir(exist_ok=True)
    if (
        sha256(args.snapshot.read_bytes()).hexdigest()
        != "cdf19d42f962c032ca03e00bc0194311f5e5835f1907d1003a34e1aea642e1ef"
    ):
        raise ValueError("expected the pinned CoreFinder tutorial cube")
    data = load_corefinder(args.snapshot, magnetic_field_unit_t=2.854321383108998e-10)
    cell = data["cell_size_m"]
    rho, field, vel = (
        data[k][43:75, 87:119, 30:62].copy() for k in ("density", "magnetic_field", "velocity")
    )
    vel -= np.median(vel, axis=(0, 1, 2))
    temp = np.full_like(rho, 10.0)
    gas = args.folder.resolve() / "oh@hfs.dat"
    split = gas.with_name("oh@hfs_zeeman.dat")
    oh.check_tables(gas, split)
    n = args.pixels
    path = root / "scene.toml"
    pixel = 42 * cell / n
    los = [-2, 3, 1] if args.second else [1, 2, 3]
    if args.axis_crop:
        pixel, los = cell, [0, 0, 1]
    beam = [28.0, 19.0] if args.second else [45.0, 32.0]
    np.savez(root / "cloud.npz", density=rho, magnetic_field=field, velocity=vel, gas_temperature_k=temp)
    text = f"""
[input]
format="npz"
path="cloud.npz"
cell_size_m={cell}
[dust]
temperature_k=12.0
alignment=0.8
kappa_i_m2_kg=0.02
kappa_p_m2_kg=0.003
background_temperature_k=2.725
[observation]
distance_m=4.32e18
dust_frequencies_hz=[3.52697e11]
beam_fwhm_arcsec={beam}
beam_position_angle_deg=27.0
beam_half_width=5
receiver_gauss_order=8
output_contrast=true
receiver_velocity_edges_m_s={oh.EDGES.tolist()}
[observation.oblique]
los_direction={los}
sky_up={[0,1,0] if args.axis_crop else [0,0,1]}
image_shape=[{n},{n}]
subpixels=1
pixel_size_m={pixel}
ray_batch_size=32
group_by_depth={str(args.group_by_depth).lower()}
[run]
channel_batch_size=8
precision="{"float64" if jax.config.x64_enabled else "float32"}"
output="result.npz"
"""
    for name, line in oh.LINES.items():
        text += f"""
[lines.{name}]
mode="zeeman"
catalog={json.dumps(str(gas))}
zeeman_catalog={json.dumps(str(split))}
transitions=[{line}]
abundance_per_h2=3e-7
micro_sigma_m_s=70.0
dispersion=true
damping="natural"
background_temperature_k=2.725
"""
    path.write_text(text)
    if args.prepare_only:
        return
    cfg = load_config(path)
    start = perf_counter()
    camera = prepare_forward_camera(cfg, {"density": rho})
    paths = camera.camera.paths
    print(
        "geometry",
        perf_counter() - start,
        paths.length.shape,
        np.count_nonzero(paths.length),
        sum(a.nbytes for a in paths),
        camera.camera.basis,
        flush=True,
    )
    if camera.depth_groups is not None:
        short, long, inverse = camera.depth_groups
        extra = sum(a.nbytes for a in (*short, *long, inverse))
        print("depth groups", short.length.shape, long.length.shape, "extra host bytes", extra)
    catalogs = prepare_line_catalogs(cfg)
    if args.expanded:
        # Replay the complete input table without changing the transition IDs.
        catalogs = tuple(
            replace(
                t,
                shifts_hz_t=np.stack([line.component_shifts_hz_t for line in t.catalog.transitions]),
                weights=np.stack([line.component_weights for line in t.catalog.transitions]),
            )
            for t in catalogs
        )
    print("components", [t.weights.shape for t in catalogs], flush=True)
    keys = [
        f"line_{name}_{kind}iquv" for name in oh.LINES for kind in ("", "contrast_", "beam_", "receiver_")
    ]
    keys += ["dust_iquv", "dust_contrast_iquv", "dust_beam_iquv"]
    los = np.array(los) / np.linalg.norm(los)

    def render(p):
        fields = {
            "density": rho,
            "velocity": vel + 70 * los * p[1],
            "gas_temperature_k": temp,
            "magnetic_field": field * jnp.exp(p[0]),
            "dust_alignment": 0.8 * jnp.exp(p[3]),
        }
        lines = {k: {"abundance_per_h2": 3e-7 * jnp.exp(p[2])} for k in oh.LINES}
        out = render_forward(cfg, fields, camera=camera, line_catalogs=catalogs, parameters={"lines": lines})
        return tuple(out[k] for k in keys)

    p = jnp.zeros(4)
    d = jnp.array([0.5, -0.4, 0.3, 0.6])
    exe, y = oh.measure("forward", render, (p,), args.repeats)
    _, dy = oh.measure("jvp", lambda x, v: jax.jvp(render, (x,), (v,))[1], (p, d), args.repeats)
    rng = np.random.default_rng(19)
    weights = tuple(
        jnp.asarray(rng.normal(size=a.shape), a.dtype) / jnp.where(s > 0, s, 1)
        for a in y
        for s in [abs(a).max((0, 1, 2))]
    )
    _, grad = oh.measure("vjp", lambda x, w: jax.vjp(render, x)[1](w)[0], (p, weights), args.repeats)
    h = 0.01 if p.dtype == jnp.float32 else 0.0001
    plus, minus = exe(h * d), exe(-h * d)
    products = []
    for k, a, b, t, w in zip(keys, plus, minus, dy, weights, strict=True):
        fd = (np.asarray(a, float) - np.asarray(b, float)) / (2 * h)
        peak = abs(fd).max((0, 1, 2))
        err = abs(fd - np.asarray(t)).max((0, 1, 2)) / np.where(peak > 0, peak, 1)
        print(k, "FD", err)
        if k.startswith("line_"):
            assert err.max() < (0.01 if p.dtype == jnp.float32 else 1e-5)
        # Dust I's tiny alignment derivative is checked by complex step below.
        products.append(np.asarray(t, float) * np.asarray(w, float))
    adjoint = abs(sum(a.sum() for a in products) - np.asarray(grad, float) @ np.asarray(d)) / sum(
        abs(a).sum() for a in products
    )
    print("gradient", grad, "adjoint", adjoint)
    assert adjoint < (1e-4 if p.dtype == jnp.float32 else 1e-10)
    if p.dtype == jnp.float64:
        for index, unit in enumerate(jnp.eye(4)):
            a, b = exe(h * unit), exe(-h * unit)
            slope = sum(
                np.sum((np.asarray(x) - np.asarray(z)) * np.asarray(w))
                for x, z, w in zip(a, b, weights, strict=True)
            ) / (2 * h)
            print("parameter", index, "FD", slope)
            np.testing.assert_allclose(slope, grad[index], rtol=1e-5, atol=2e-6)
    dust_check(camera, root, y, dy)
    if args.axis_crop:
        assert np.all(paths.length > 0) and paths.length.shape[-1] == 32
    else:
        verify(root, catalogs, camera, keys, y, pixel, beam, los)
    np.savez(root / "audit.npz", **dict(zip(keys, y)), **dict(zip(["d_" + k for k in keys], dy)), grad=grad)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pixels", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--second", action="store_true")
    parser.add_argument("--group-by-depth", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="write the pinned scene without rendering")
    parser.add_argument("--axis-crop", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments())
