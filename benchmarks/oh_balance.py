"""Thermal null for the two OH main lines with four retained levels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.oh_pair import LINES, check_tables
from benchmarks.nonlte_oh_illumination import C, H, K, MASS_PER_H2, MICRO_WIDTH
from jaxpolrt import config_from_mapping, prepare_line_catalogs, render_forward
from jaxpolrt.catalogs import load_lamda_catalog

T = 15.
LENGTH = 8e14


def matched_fixture(gas, target):
    # Edit only the four retained energies in a disposable input. The full
    # transition table still supplies natural widths to the camera.
    rows = gas.read_text().splitlines()
    data = [i for i, line in enumerate(rows) if line.split("!")[0].strip()]
    for i, mhz in zip(data[3:7], (0., 53.171, 1665.402, 1720.530), strict=True):
        fields = rows[i].split()
        fields[1] = str(mhz * 1e6 / (100 * C))
        rows[i] = " ".join(fields)
    target.write_text("\n".join(rows) + "\n")


def check(gas, splitting):
    cat = load_lamda_catalog(gas, levels=4)
    f = cat.weights * np.exp(-cat.energies_k / T)
    f /= f.sum()
    upper, lower = cat.upper[1:3], cat.lower[1:3]
    nu = cat.frequency_hz[1:3]
    gap = cat.energies_k[upper] - cat.energies_k[lower]
    width = nu / C * np.sqrt(K * T / cat.mass_kg + MICRO_WIDTH**2)
    cross = cat.einstein_a_s[1:3] * (C / nu)**2 / (8 * np.pi * np.sqrt(2 * np.pi) * width)
    # Choose independent columns giving unit Gaussian peak depth in the
    # collision-dominated limit. Keep each OH column fixed across H2 densities.
    number = 1 / (LENGTH * cross * (f[lower] - f[upper]))
    hydrogen = np.array([1e9, 1e9, 1e18]).reshape(3, 1, 1)
    mix = np.array([0., 1., 1.]).reshape(3, 1, 1)
    settings = dict(mode="zeeman_escape_probability", catalog=str(gas), zeeman_catalog=str(splitting),
                    levels=4, escape_length_m=LENGTH, micro_sigma_m_s=MICRO_WIDTH,
                    abundance_per_h2=1e-7, collider_fractions={"2": 1.}, background_temperature_k=T)
    cfg = config_from_mapping({
        "input": {"cell_size_m": LENGTH},
        "lines": {key: dict(settings, transitions=[i]) for key, i in LINES.items()},
        "observation": {"los_axis": "-z", "line_channels": 3, "line_velocity_min_m_s": -100.,
                        "line_velocity_max_m_s": 100., "output_contrast": True},
    })
    catalogs = prepare_line_catalogs(cfg)
    fields = {"density": hydrogen * MASS_PER_H2, "velocity": np.zeros((3, 1, 1, 3)),
              "magnetic_field": np.zeros(3), "gas_temperature_k": T}

    @jax.jit
    def camera(p):
        params = {name: {"abundance_per_h2": n * jnp.exp(p) / hydrogen, "collider_fractions": {"2": mix}}
                  for name, n in zip(LINES, number, strict=True)}
        out = render_forward(cfg, fields, line_catalogs=catalogs, parameters={"lines": params})
        intensity = jnp.stack([out[f"line_{name}_contrast_iquv"][1, :, 0, 0] for name in LINES])
        return intensity * (1e3 * C**2 / (2 * K * nu**2))[:, None]

    value, slope = jax.jvp(camera, (0.,), (1.,))
    x = H * nu / K
    mismatch = 1e3 * x * (1 / np.expm1(gap / T) - 1 / np.expm1(x / T))
    print("gap MHz", gap * K / H / 1e6, "RJ mK", value, "log-column JVP", slope)
    np.testing.assert_allclose(value[:, 0], 0., atol=1e-6)
    np.testing.assert_allclose(value[:, 2], mismatch * -np.expm1(-1.), atol=1e-5)
    np.testing.assert_allclose(slope[:, 2], mismatch / np.e, atol=1e-5)
    fd = (camera(.001) - camera(-.001)) / .002
    np.testing.assert_allclose(slope, fd, atol=1e-4)
    return value, slope


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    if not __debug__ or not jax.config.x64_enabled:
        parser.error("enable assertions and JAX_ENABLE_X64=1")
    original, magnetic = root / "oh@hfs.dat", root / "oh@hfs_zeeman.dat"
    check_tables(original, magnetic)
    raw, _ = check(original, magnetic)
    assert np.all(np.abs(raw[:, 1]) > .01)
    with TemporaryDirectory() as directory:
        fixture = Path(directory) / "matched.dat"
        matched_fixture(original, fixture)
        np.testing.assert_allclose(check(fixture, magnetic), 0., atol=1e-6)
