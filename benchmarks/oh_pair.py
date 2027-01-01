"""Two catalog-backed OH windows sharing scalar escape-probability physics."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import nonlte_oh_illumination as ref
from jaxpolrt import load_config, prepare_forward_camera, prepare_line_catalogs, render_forward
from jaxpolrt.catalogs import load_anomalous_catalog, load_lamda_catalog

LINES = {"oh1665": 2, "oh1667": 3}
LOS = np.array([1., 2., 8.]) / np.sqrt(69.)
UP = np.array([-2., 1., 0.]) / np.sqrt(5.)
BASIS = np.stack((np.cross(UP, -LOS), UP, -LOS))
NAMES = ("temperature", "abundance", "ortho_fraction", "velocity", "field")


def material(p, xp):
    t = xp.asarray([24., 36.]) + p[0] * xp.asarray([4., -6.])
    abundance = 3e-7 * xp.exp(p[1])
    ortho = .05 + .05 * p[2]
    velocity = xp.asarray([[-60., 40., 80.], [100., -25., -120.]])
    velocity = velocity + p[3] * xp.asarray([[0., 0., 90.], [0., 0., -40.]])
    field = xp.asarray(ref.MAGNETIC_FIELD) + p[4] * xp.asarray([3., 2., -4.]) * 1e-9
    return t, abundance, {"2": 1 - ortho, "3": ortho}, velocity, field


def scene(directory, gas, splitting):
    """Use identical TOML and baseline material for the CLI and differentiated camera."""
    t, abundance, fractions, v, b = material(np.zeros(5), np)
    np.savez(directory / "cloud.npz", density=ref.DENSITY.reshape(ref.GRID_SHAPE),
             gas_temperature_k=t[None, None], velocity=v[None, None], magnetic_field=b)
    text = f"""
[input]
format = "npz"
path = "cloud.npz"
cell_size_m = {ref.CELL_SIZE.tolist()}

[observation.oblique]
los_direction = {LOS.tolist()}
sky_up = {UP.tolist()}
image_shape = [1, 1]
subpixels = 1
"""
    for name, number in LINES.items():
        text += f"""
[lines.{name}]
mode = "zeeman_escape_probability"
catalog = {json.dumps(str(gas.resolve()))}
zeeman_catalog = {json.dumps(str(splitting.resolve()))}
transitions = [{number}]
levels = 8
escape_length_m = {ref.ESCAPE_LENGTH}
micro_sigma_m_s = {ref.MICRO_WIDTH}
abundance_per_h2 = {abundance}
collider_fractions = {{ "2" = {fractions["2"]}, "3" = {fractions["3"]} }}
background_temperature_k = {ref.CAMERA_TEMPERATURE}
dispersion = true
damping = "natural"
line_velocity_min_m_s = -700.0
line_velocity_max_m_s = 700.0
line_channels = 13
"""
    path = directory / "scene.toml"
    path.write_text(text)
    return path


def installed(path, exact):
    for precision, limit in (("float32", 3e-4), ("float64", 2e-8)):
        subprocess.run([
            "jaxpolrt", "forward", "--config", path.name, "--set", f'run.precision="{precision}"',
            "--set", f'run.output="{precision}.npz"',
        ], cwd=path.parent, check=True)
        with np.load(path.with_name(precision + ".npz"), allow_pickle=False) as products:
            actual = np.stack([products[f"line_{name}_iquv"][:, 0, 0] for name in LINES])
            assert actual.dtype == np.dtype(precision)
            assert all(products[f"line_{name}_excitation_converged"].all() for name in LINES)
        error = np.max(abs(actual - exact), axis=1) / np.max(abs(exact), axis=1)
        print("installed", precision, "IQUV errors", error)
        assert np.max(error) < limit


def setup(path):
    config = load_config(path, () if jax.config.x64_enabled else ('run.precision="float32"',))
    density = ref.DENSITY.reshape(ref.GRID_SHAPE)
    camera = prepare_forward_camera(config, {"density": density})
    np.testing.assert_allclose(camera.camera.basis, BASIS, atol=1e-15)
    catalogs = prepare_line_catalogs(config)

    @jax.jit
    def forward(p, second_mix=None):
        t, a, mix, v, b = material(p, jnp)
        fields = {"density": density, "gas_temperature_k": t[None, None],
                  "velocity": v[None, None], "magnetic_field": b}
        params = {name: {"abundance_per_h2": a, "collider_fractions": mix} for name in LINES}
        if second_mix is not None:
            params["oh1667"]["collider_fractions"] = second_mix
        out = render_forward(config, fields, camera=camera, line_catalogs=catalogs,
                             parameters={"lines": params})

        def pair(key):
            return jnp.stack([out[f"line_{name}_{key}"] for name in LINES])

        return (pair("iquv")[:, :, 0, 0], pair("population_fraction")[:, 0, 0],
                pair("excitation_converged"), pair("rest_frequency_hz"))

    return forward


def reference(gas, *, channels=ref.CHANNELS, length=ref.CELL_SIZE[2] / LOS[2]):
    retained = load_lamda_catalog(gas, levels=8)
    full = load_lamda_catalog(gas)
    nu = retained.frequency_hz
    bath = 2 * ref.H * nu**3 / ref.C**2 / np.expm1(ref.H * nu / (ref.K * ref.CAMERA_TEMPERATURE))
    radiation = np.stack((bath, bath), axis=1)

    def solve(p, *, depths_only=False):
        t, a, mix, v, b = material(p, np)
        populations, depth, _ = ref.reference_populations(
            retained, radiation, np.zeros_like(radiation), bands=nu, temperatures=t, abundance=a, colliders=mix,
        )
        if depths_only:
            return depth
        assert np.all(depth >= 0)
        spectra = np.stack([
            ref.reference_stokes(populations, full, transition=number, temperatures=t, abundance=a,
                                 magnetic=BASIS @ b, velocity=v @ LOS, length=length, channels=channels)
            for number in LINES.values()
        ])
        return spectra, populations, depth[:, 1:3]

    return solve


def check_tables(gas, splitting):
    report = Path(__file__).parent / "results" / "nonlte_oh_illumination_report.json"
    record = json.loads(report.read_text())
    for key, path in (("gas", gas), ("zeeman", splitting)):
        if ref.sha256(path) != record[key + "_catalog_sha256"]:
            raise ValueError(f"unexpected pinned {key} file")
    catalog = load_anomalous_catalog(gas, splitting, transition_ids=(2, 3))
    for line, g in zip(catalog.transitions, (1.16828926744, .700973560462), strict=True):
        w = line.component_weights
        np.testing.assert_allclose(w.sum(axis=1), 1., rtol=0, atol=1e-15)
        # For F -> F the unnormalized squares are m² and F(F+1)-m(m±1).
        f = line.catalog_index - 1
        m = np.arange(-f, f + 1)
        sigma = f * (f + 1) - m[:-1] * (m[:-1] + 1)
        for actual, expected in zip(w, (m**2, sigma, sigma[::-1]), strict=True):
            padded = np.pad(expected / expected.sum(), (0, actual.size - expected.size))
            np.testing.assert_allclose(actual, padded, rtol=1e-13)
        shifts = np.array([0., 1., -1.]) * g * 9.2740100657e-24 / ref.H
        np.testing.assert_allclose(w * line.component_shifts_hz_t, w * shifts[:, None], rtol=1e-12)


def check(gas, splitting):
    check_tables(gas, splitting)
    single = not jax.config.x64_enabled
    solve = reference(gas)
    zero = np.zeros(5)
    exact, populations, depth = solve(zero)
    with TemporaryDirectory() as tmp:
        path = scene(Path(tmp), gas, splitting)
        if not single:
            installed(path, exact)
        forward = setup(path)
    y, fractions, converged, rest = forward(zero)
    assert converged.all() and y.dtype == (np.float32 if single else np.float64)
    np.testing.assert_allclose(rest.ravel(), [1.665402e9, 1.667359e9], rtol=1e-7 if single else 1e-14)
    np.testing.assert_allclose(fractions[0], fractions[1], rtol=1e-13)
    np.testing.assert_allclose(fractions[0], populations, rtol=1e-5 if single else 2e-8)
    peak = np.max(abs(exact), axis=1)
    error = np.max(abs(np.asarray(y) - exact), axis=1) / peak
    print("fractions", populations, "escape depths", depth, "IQUV errors", error)
    assert np.max(error) < (3e-4 if single else 2e-8)
    ratios = populations[:, :2] / populations[:, 2:4]
    print("main-line excitation temperatures K", ref.H * np.asarray(rest).ravel() / (ref.K * np.log(ratios)))

    # At 10% ortho-H2 only transition 13 in the rear cell inverts. Neither
    # observed line inverts, but neither window can use that scalar solution.
    inverted = np.array([0., 0., 1., 0., 0.])
    depths = solve(inverted, depths_only=True)
    np.testing.assert_array_equal(np.argwhere(depths < 0), [[1, 12]])
    bad, _, flags, _ = forward(inverted)
    np.testing.assert_array_equal(np.asarray(flags).reshape(2, 2), [[True, False]] * 2)
    assert np.isnan(bad).all()
    print("rejected rear transition 13 depth", depths[1, 12])

    # Only the second window now sees the inverted collider mixture.
    split, _, flags, _ = forward(zero, material(inverted, np)[2])
    np.testing.assert_array_equal(np.asarray(flags).reshape(2, 2), [[True, True], [True, False]])
    np.testing.assert_allclose(split[0], y[0], atol=0, rtol=1e-5 if single else 2e-8)
    assert np.isnan(split[1]).all()

    def spectra(p):
        return forward(p)[0]

    tangent = jax.jit(lambda d: jax.jvp(lambda p: forward(p)[:2], (zero,), (d,))[1])
    jac, dp = (np.stack(values) for values in zip(*(tangent(d) for d in np.eye(5)), strict=True))
    print("maximum |sum dp|", np.max(abs(dp.sum(axis=-1))))
    np.testing.assert_allclose(dp.sum(axis=-1), 0, atol=2e-8 if single else 1e-14)
    for h in (4e-4, 2e-4):
        pairs = [(solve(d), solve(-d)) for d in h * np.eye(5)]
        fd, df = (np.stack([(a[k] - b[k]) / (2 * h) for a, b in pairs]) for k in (0, 1))
        for window in range(2):
            np.testing.assert_allclose(dp[:, window], df, atol=1e-7 if single else 1e-9, rtol=0)
        errors = np.max(abs(jac - fd), axis=2) / np.max(abs(fd), axis=2)
        print("FD", h, dict(zip(NAMES, errors.max(axis=(1, 2)).tolist(), strict=True)))
        assert np.max(errors) < (2e-4 if single else 2e-6)
    # Probe each window independently and give Q,U,V their own scales.
    pull = jax.jit(lambda w: jax.vjp(spectra, zero)[1](w)[0])
    for i in range(2):
        probe = np.zeros_like(exact)
        probe[i] = np.sin(np.arange(52).reshape(13, 4) + .3) / peak[i]
        np.testing.assert_allclose(pull(probe), (jac * probe).sum(axis=(1, 2, 3)),
                                   rtol=5e-4 if single else 2e-6, atol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    check(args.directory / "oh@hfs.dat", args.directory / "oh@hfs_zeeman.dat")
