"""Whole-workflow checks for observer conventions and array archives."""

import json

import jax
import numpy as np

from jaxpolrt import (
    config_from_mapping, config_to_mapping, linear_polarization,
    observer_projection, render_forward, weak_zeeman_fit,
)
from jaxpolrt.workflow import main


_C = 299792458.0
_H = 6.62607015e-34
_K = 1.380649e-23


def test_forward_zeeman_matches_circular_modes_from_opposite_views():
    rest, coefficient, sigma_v, opacity, length = 1.667359e9, 9.81e9, 95.0, 5e5, 1e14
    density = np.array([[[1.4e-16, 2e-16]]])
    temperature = np.array([[[11.0, 23.0]]])
    velocity = np.array([[[[0., 0., -220.], [0., 0., 135.]]]])
    field = np.array([[[[0., 0., -2.4e-8], [0., 0., 1.1e-8]]]])
    for sign, los_axis in ((1, "+z"), (-1, "-z")):
        config = config_from_mapping({
            "input": {"cell_size_m": length},
            "zeeman": {
                "rest_frequency_hz": rest, "coefficient_hz_per_t": coefficient,
                "sigma_velocity_m_s": sigma_v, "integrated_extinction_hz_m2_kg": opacity,
            },
            "observation": {
                "los_axis": los_axis, "line_velocity_min_m_s": -650.0,
                "line_velocity_max_m_s": 650.0, "line_channels": 65,
            },
            "run": {"channel_batch_size": 3},
        })
        resolved = config_to_mapping(config)
        assert resolved["observation"]["los_axis"] == los_axis
        legacy = resolved["observation"].copy()
        legacy["view"] = "-z" if legacy.pop("los_axis") == "+z" else "+z"
        assert config_from_mapping({**resolved, "observation": legacy}) == config
        assert config_from_mapping(resolved) == config
        products = jax.jit(lambda arrays: render_forward(config, arrays))({
            "density": density, "gas_temperature_k": temperature,
            "velocity": velocity, "magnetic_field": field,
        })
        frequency = np.asarray(products["line_frequency_hz"])
        np.testing.assert_allclose(frequency, rest * (1 - np.linspace(-650, 650, 65) / _C), rtol=2e-16)
        np.testing.assert_array_equal(observer_projection(velocity, los_axis=los_axis), sign * velocity[..., 2])
        np.testing.assert_array_equal(observer_projection(field, los_axis=los_axis), sign * field[..., 2])

        def planck(t):
            return 2 * _H * frequency**3 / (_C**2 * np.expm1(_H * frequency / (_K * t)))

        modes = np.stack((planck(2.725), planck(2.725)))
        width = rest * sigma_v / _C
        order = reversed(range(2)) if sign > 0 else range(2)
        for index in order:
            center = rest * (1 - sign * velocity[0, 0, index, 2] / _C)
            receding_field = sign * field[0, 0, index, 2]
            centers = center + np.array([-1, 1]) * coefficient * receding_field
            profile = np.exp(-0.5 * ((frequency[None, :] - centers[:, None]) / width)**2)
            tau = opacity * density[0, 0, index] * length * profile / (np.sqrt(2 * np.pi) * width)
            modes = modes * np.exp(-tau) - planck(temperature[0, 0, index]) * np.expm1(-tau)
        expected = np.stack(((modes[0] + modes[1]) / 2, (modes[0] - modes[1]) / 2), axis=-1)
        actual = np.asarray(products["zeeman_iquv"])[:, 0, 0, [0, 3]]
        peak = np.max(np.abs(expected), axis=0)
        np.testing.assert_allclose(actual / peak, expected / peak, rtol=0, atol=1e-9)


def test_toml_and_cli_override_write_native_array_archive(tmp_path):
    np.savez(tmp_path / "model.npz", density=np.full((2, 3, 4), 2e-16))
    config = tmp_path / "model.toml"
    config.write_text("""
[input]
format = "npz"
path = "model.npz"
cell_size_m = [1e14, 2e14, 3e14]
[dust]
temperature_k = 15.0
kappa_i_m2_kg = 0.01
[observation]
dust_frequencies_hz = [350e9]
[run]
output = "image.npz"
""", encoding="utf-8")
    main(["forward", "--config", str(config), "--set", 'observation.los_axis="+y"'])
    with np.load(tmp_path / "image.npz", allow_pickle=False) as product:
        metadata = json.loads(product["metadata_json"].item())
        assert metadata["schema_version"] == 1 and metadata["positive_los"] == "away_from_observer"
        assert metadata["los_axis"] == "+y" and metadata["observer_side"] == "-y"
        assert metadata["config"]["observation"]["los_axis"] == "+y"
        assert metadata["camera_axes_in_world"] == ["-z", "+x", "-y"]
        assert metadata["config"]["input"]["path"] == str(tmp_path / "model.npz")
        assert metadata["products"]["dust_iquv"]["axes"] == ["frequency", "x", "y", "stokes"]
        assert product["dust_iquv"].shape == (1, 4, 2, 4)
        np.testing.assert_array_equal(product["pixel_size_m"], [3e14, 1e14])


def test_sky_basis_and_linear_dust_polarization_for_opposite_views():
    frequency, gas_density, ds = 350e9, 2e-16, 2e16
    for los_axis, sign in (("+z", 1), ("-z", -1)):
        config = config_from_mapping({
            "input": {"cell_size_m": ds},
            "dust": {"temperature_k": 15.0, "kappa_i_m2_kg": 0.1, "kappa_p_m2_kg": 0.03},
            "observation": {"los_axis": los_axis, "dust_frequencies_hz": [frequency]},
        })
        product = render_forward(config, {
            "density": np.full((1, 1, 1), gas_density),
            "magnetic_field": np.array([1e-9, 1e-9, 0.0]),
        })
        stokes = np.asarray(product["dust_iquv"])[0, 0, 0]
        source = 2 * _H * frequency**3 / (_C**2 * np.expm1(_H * frequency / (_K * 15)))
        modes = -source * np.expm1(-gas_density * ds * np.array([0.1 + 0.03, 0.1 - 0.03]))
        expected = [modes.mean(), 0, sign * (modes[0] - modes[1]) / 2, 0]
        np.testing.assert_allclose(stokes / source, np.array(expected) / source, atol=2e-15)
        fraction, angle = linear_polarization(stokes)
        np.testing.assert_allclose([fraction, angle], [abs(stokes[2]) / stokes[0], sign * np.pi / 4])


def test_weak_zeeman_fit_recovers_signed_field_on_descending_si_spectra():
    frequency = 1.667359e9 + np.array([640.0, 240.0, 0.0, -360.0, -750.0])
    x = frequency - frequency[2]
    coefficient = 9.81e9
    field = np.array([2.2e-9, -1.6e-9])
    leakage = np.array([0.002, -0.001])
    intensity = 2e-22 * (1 + (x / 640)**2)
    slope = 4e-22 * x / 640**2
    stokes = np.zeros((frequency.size, field.size, 4))
    stokes[..., 0] = intensity[:, None]
    stokes[..., 3] = coefficient * slope[:, None] * field + intensity[:, None] * leakage
    result = jax.jit(weak_zeeman_fit)(
        frequency, stokes, coefficient, weights=np.array([0, 1, 1, 1, 0]),
    )
    assert np.all(result.valid)
    np.testing.assert_allclose(result.b_los_t, field, rtol=2e-14)
    np.testing.assert_allclose(result.leakage, leakage, rtol=2e-14)
