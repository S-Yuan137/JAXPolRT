"""Whole-workflow checks for observer conventions and array archives."""

import hashlib
from importlib import metadata as import_metadata
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import (
    config_from_mapping, config_to_mapping, linear_polarization, load_config,
    observer_projection, prepare_forward_camera, prepare_line_catalogs, render_forward, run_forward,
    trace_cartesian_rays, weak_zeeman_fit,
)
from jaxpolrt.workflow import main
from jaxpolrt import workflow


_C = 299792458.0
_H = 6.62607015e-34
_K = 1.380649e-23


def test_corefinder_override_at_zero_keeps_magnetic_field(tmp_path, monkeypatch):
    def load_fixture(path, *, include_magnetic_field, **_):
        fields = {"density": np.full((1, 1, 2), 1e-15), "cell_size_m": 1e14}
        if include_magnetic_field:
            fields["magnetic_field"] = np.array([2., 1., 0.]) * 1e-9
        return fields

    monkeypatch.setattr(workflow, "load_corefinder", load_fixture)
    settings = {
        "input": {"format": "corefinder", "path": str(tmp_path / "core.pickle")},
        "dust": {"temperature_k": 12., "kappa_i_m2_kg": 1.},
        "observation": {"los_axis": "+z", "dust_frequencies_hz": [300e9]},
    }
    config = config_from_mapping(settings)

    def polarization(opacity):
        return run_forward(config, parameters={"dust": {"kappa_p_m2_kg": opacity}})["dust_iquv"][..., 1:3]

    static = config_from_mapping({**settings, "dust": {**settings["dust"], "kappa_p_m2_kg": 0.2}})
    expected = run_forward(static)["dust_iquv"][..., 1:3]
    assert np.max(np.abs(expected)) > 0
    np.testing.assert_allclose(polarization(0.2), expected, rtol=5e-14)
    _, tangent = jax.jvp(polarization, (0.,), (1.,))
    step = 1e-4
    difference = (polarization(step) - polarization(-step)) / (2 * step)
    np.testing.assert_allclose(tangent, difference, rtol=1e-8)
    assert np.max(np.abs(tangent)) > 0


def test_illumination_cannot_alias_a_line_temperature_and_options_roundtrip():
    with pytest.raises(ValueError, match="line name 'illumination' is reserved"):
        config_from_mapping({"lines": {"illumination": {"mode": "lte", "catalog": "cloud.dat", "transitions": [1]}}})
    for options in ({}, {"phase_function": "mueller", "mueller_active_cells": 1,
                         "mueller_camera_only": True, "krylov_restart": 8, "volume_geometry": "streamed"}):
        config = config_from_mapping({"illumination": {"frequencies_hz": [230e9], **options}})
        assert config_from_mapping(config_to_mapping(config)) == config


@pytest.mark.parametrize("other", ("co_excitation", "co_excitation_rest"))
def test_conflicting_line_names_refused(other):
    specification = {"mode": "lte", "catalog": "co.dat", "transitions": [1]}
    excited = {
        **specification, "mode": "escape_probability", "excitation_radiation": "prescribed",
        "escape_length_m": 1e14, "collider_fractions": {"1": 1.},
    }
    settings = {"observation": {"line_velocity_min_m_s": -100., "line_velocity_max_m_s": 100., "line_channels": 3}}
    with pytest.raises(ValueError, match="produce the same output key"):
        config_from_mapping({**settings, "lines": {"co": excited, other: specification}})
    assert len(config_from_mapping({**settings, "lines": {"co": specification, other: specification}}).lines) == 2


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
        np.testing.assert_allclose(products["line_frequency_offset_hz"], -np.linspace(-650, 650, 65) * rest / _C)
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


def test_narrow_channels_preserve_finite_depth_zeeman_spectrum_and_velocity_derivative():
    rest, coefficient, sigma_v, length = 1.667359e9, 9.81e9, 2.5, 1e14
    temperature, b_los = 12.0, 1.44e-9
    config = config_from_mapping({
        "input": {"cell_size_m": length},
        "zeeman": {
            "temperature_k": temperature, "rest_frequency_hz": rest, "coefficient_hz_per_t": coefficient,
            "sigma_velocity_m_s": sigma_v, "integrated_extinction_hz_m2_kg": 1250.0,
            "background_temperature_k": 0.0,
        },
        "observation": {
            "los_axis": "+z", "line_velocity_min_m_s": -16.0, "line_velocity_max_m_s": 16.0, "line_channels": 65,
        },
        "run": {"precision": "float32"},
    })

    @jax.jit
    def render(speed):
        cube = render_forward(config, {
            "density": jnp.full((1, 1, 1), 1e-15),
            "velocity": jnp.stack((0.0, 0.0, speed)),
            "magnetic_field": jnp.array([0.0, 0.0, b_los]),
        })
        return cube["line_frequency_offset_hz"], cube["zeeman_iquv"][:, 0, 0, 3]

    speed = jnp.float32(1.5)
    (offset, actual), (_, derivative) = jax.jvp(render, (speed,), (jnp.float32(1.0),))
    channel_offset = -np.linspace(-16.0, 16.0, 65) * (rest / _C)
    assert np.spacing(np.float32(rest)) > np.max(np.abs(np.diff(channel_offset)))
    np.testing.assert_allclose(offset, channel_offset, rtol=3e-7)
    nu = rest + channel_offset
    source = 2 * _H * nu**3 / (_C**2 * np.expm1(_H * nu / (_K * temperature)))
    sigma = rest * sigma_v / _C
    z = (channel_offset + (rest / _C) * float(speed) + np.array([[1], [-1]]) * coefficient * b_los) / sigma
    tau = 1250.0 * 1e-15 * length * np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * sigma)
    modes = -source * np.expm1(-tau)
    mode_derivative = -source * np.exp(-tau) * tau * z / sigma_v
    for found, exact in (
        (actual, (modes[0] - modes[1]) / 2),
        (derivative, (mode_derivative[0] - mode_derivative[1]) / 2),
    ):
        peak = np.max(np.abs(exact))
        np.testing.assert_allclose(found / peak, exact / peak, atol=3e-6, rtol=0)


def test_coupled_line_and_dust_preserve_circular_modes_down_to_weak_contrast():
    rest, c_z, width, ds = 1.667359e9, 9.81e9, 85.0, 1e15
    kappa_line, kappa_dust, bath = 1800.0, 1.2, 13.0
    channel_velocity = np.linspace(-300.0, 300.0, 9)
    config = config_from_mapping({
        "input": {"cell_size_m": ds},
        "dust": {},
        "zeeman": {
            "rest_frequency_hz": rest, "coefficient_hz_per_t": c_z, "sigma_velocity_m_s": width,
            "integrated_extinction_hz_m2_kg": kappa_line, "dust_kappa_i_m2_kg": kappa_dust,
            "background_temperature_k": bath,
        },
        "observation": {
            "los_axis": "+z", "line_velocity_min_m_s": -300.0,
            "line_velocity_max_m_s": 300.0, "line_channels": 9,
        },
    })
    density = np.array([1e-15, 1.8e-15])
    gas_t, dust_t = np.array([16.0, 8.0]), np.array([7.0, 20.0])
    velocity, magnetic = np.array([-35.0, 110.0]), np.array([2.0e-9, -1.7e-9])
    frequency = rest - (rest / _C) * channel_velocity
    source_prefactor = 2 * _H * frequency**3 / _C**2

    def blackbody(t):
        return source_prefactor / np.expm1((_H / _K) * frequency / t)

    @jax.jit
    def render(scale):
        return render_forward(config, {
            "density": scale * density[None, None, :],
            "gas_temperature_k": gas_t[None, None, :],
            "dust_temperature_k": dust_t[None, None, :],
            "velocity": np.zeros((1, 1, 2, 3)) + velocity[None, None, :, None] * np.array([0, 0, 1]),
            "magnetic_field": np.zeros((1, 1, 2, 3)) + magnetic[None, None, :, None] * np.array([0, 0, 1]),
        })

    sigma = width * rest / _C
    for scale in (1.0, 1e-18):
        mode_contrast = np.zeros((2, frequency.size))
        for index in (1, 0):
            detuning = (rest / _C) * (velocity[index] - channel_velocity)
            offset = (detuning + np.array([[1], [-1]]) * c_z * magnetic[index]) / sigma
            column = density[index] * ds * scale
            dust_tau = kappa_dust * column
            line_tau = kappa_line * column * np.exp(-0.5 * offset**2) / (np.sqrt(2 * np.pi) * sigma)
            tau = dust_tau + line_tau
            source = (
                dust_tau * (blackbody(dust_t[index]) - blackbody(bath))
                + line_tau * (blackbody(gas_t[index]) - blackbody(bath))
            )
            mode_contrast = mode_contrast * np.exp(-tau) - source * np.expm1(-tau) / tau
        expected = np.stack((mode_contrast.mean(axis=0), (mode_contrast[0] - mode_contrast[1]) / 2), axis=-1)
        products = render(scale)
        direct = np.asarray(products["zeeman_contrast_iquv"])[:, 0, 0, [0, 3]]
        peak = np.max(np.abs(expected), axis=0)
        np.testing.assert_allclose(direct / peak, expected / peak, atol=2e-13, rtol=0)
        if scale < 1:
            np.testing.assert_array_equal(products["zeeman_iquv"][:, 0, 0, 0], products["zeeman_boundary_iquv"][:, 0])


def test_toml_and_cli_override_write_native_array_archive(tmp_path):
    np.savez(
        tmp_path / "model.npz", density=np.full((2, 3, 4), 2e-16),
        velocity=np.zeros(3), magnetic_field=np.zeros(3),
    )
    config = tmp_path / "model.toml"
    config.write_text("""
[input]
format = "npz"
path = "model.npz"
cell_size_m = [1e14, 2e14, 3e14]
[dust]
temperature_k = 15.0
kappa_i_m2_kg = 0.01
[zeeman]
temperature_k = 10.0
rest_frequency_hz = 1.667359e9
coefficient_hz_per_t = 9.81e9
sigma_velocity_m_s = 100.0
integrated_extinction_hz_m2_kg = 1e5
[observation]
dust_frequencies_hz = [350e9]
line_velocity_min_m_s = -10
line_velocity_max_m_s = 10
line_channels = 3
[run]
output = "image.npz"
""", encoding="utf-8")
    main(["forward", "--config", str(config), "--set", 'observation.los_axis="+y"'])
    with np.load(tmp_path / "image.npz", allow_pickle=False) as product:
        metadata = json.loads(product["metadata_json"].item())
        assert metadata["schema_version"] == 1 and metadata["positive_los"] == "away_from_observer"
        assert metadata["jaxpolrt_version"] == import_metadata.version("JAXPolRT")
        source_sha256 = workflow._package_source_sha256(Path(workflow.__file__).resolve().parent)
        assert metadata["jaxpolrt_source_sha256"] == source_sha256
        assert metadata["los_axis"] == "+y" and metadata["observer_side"] == "-y"
        assert metadata["config"]["observation"]["los_axis"] == "+y"
        assert metadata["camera_axes_in_world"] == ["-z", "+x", "-y"]
        assert metadata["config"]["input"]["path"] == str(tmp_path / "model.npz")
        assert metadata["products"]["dust_iquv"]["axes"] == ["frequency", "x", "y", "stokes"]
        assert metadata["products"]["line_frequency_offset_hz"] == {"axes": ["channel"], "unit": "Hz"}
        np.testing.assert_allclose(product["line_frequency_offset_hz"], -np.array([-10, 0, 10]) * 1.667359e9 / _C)
        assert product["dust_iquv"].shape == (1, 4, 2, 4)
        np.testing.assert_array_equal(product["pixel_size_m"], [3e14, 1e14])


def test_package_source_identity_tracks_source_bytes_not_install_location(tmp_path):
    checkout, installed = (tmp_path / root for root in ("checkout", "installed"))
    for package in (checkout, installed):
        package.mkdir()
        (package / "solver.py").write_text("answer = 1\n", encoding="utf-8")
        (package / "__init__.py").write_text("", encoding="utf-8")
    (installed / "solver.pyc").write_bytes(b"cache")
    digest = workflow._package_source_sha256(checkout)
    assert workflow._package_source_sha256(installed) == digest
    (installed / "solver.py").write_text("answer = 2\n", encoding="utf-8")
    assert workflow._package_source_sha256(installed) != digest


def test_parallel_camera_cli_preserves_axis_transport_and_oblique_mass(tmp_path):
    shape = (2, 3, 4)
    cell_size = np.array([1e14, 2e14, 3e14])
    indices = np.arange(np.prod(shape)).reshape(shape)
    density = 1e-16 * (0.5 + indices / 20)
    fields = {
        "density": density, "temperature_k": 10 + indices / 3,
        "velocity": np.array([30.0, -40.0, 50.0]) + indices[..., None] * np.array([1.0, 2.0, -3.0]),
        "magnetic_field": np.array([1.1e-9, 0.7e-9, 2.5e-9]),
    }
    np.savez(tmp_path / "model.npz", **fields)
    source = tmp_path / "model.toml"
    source.write_text("""
[input]
format = "npz"
path = "model.npz"
cell_size_m = [1e14, 2e14, 3e14]
[dust]
kappa_i_m2_kg = 0.8
kappa_p_m2_kg = 0.2
[zeeman]
rest_frequency_hz = 1.667359e9
coefficient_hz_per_t = 9.81e9
sigma_velocity_m_s = 75.0
integrated_extinction_hz_m2_kg = 1e5
[observation]
dust_frequencies_hz = [350e9]
line_velocity_min_m_s = -200
line_velocity_max_m_s = 200
line_channels = 7
[observation.oblique]
los_direction = [1, 0, 1]
sky_up = [0, 1, 0]
pixel_size_m = [1e14, 2e14]
subpixels = 2
ray_batch_size = 7
column_density = true
[run]
channel_batch_size = 3
output = "image.npz"
""", encoding="utf-8")
    aligned = load_config(source, overrides=("observation.oblique.los_direction=[0, 0, 3]",))
    axis_mapping = config_to_mapping(aligned)
    axis_mapping["observation"].pop("oblique")
    axis_mapping["observation"]["los_axis"] = "+z"
    axis_products = run_forward(config_from_mapping(axis_mapping), fields=fields)
    aligned_camera = prepare_forward_camera(aligned, fields)
    aligned_products = jax.jit(lambda arrays: render_forward(aligned, arrays, camera=aligned_camera))(fields)

    for key in ("dust_iquv", "zeeman_iquv"):
        peak = np.max(np.abs(axis_products[key]), axis=(0, 1, 2))
        active = peak > 0
        np.testing.assert_allclose(
            np.asarray(aligned_products[key])[..., active] / peak[active],
            np.asarray(axis_products[key])[..., active] / peak[active], atol=2e-13, rtol=0,
        )
        np.testing.assert_array_equal(np.asarray(aligned_products[key])[..., ~active], 0)
    assert np.max(np.abs(axis_products["zeeman_iquv"][..., 3])) > 0
    np.testing.assert_allclose(aligned_products["column_density_kg_m2"], density.sum(axis=-1)[::-1, :] * cell_size[2])

    tilted = load_config(source)
    camera = prepare_forward_camera(tilted, fields)
    tilted_products = jax.jit(lambda arrays: render_forward(tilted, arrays, camera=camera))(fields)
    main(["forward", "--config", str(source)])
    with np.load(tmp_path / "image.npz", allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
        root_two = np.sqrt(2)
        direction = np.array([1, 0, 1]) / root_two
        basis = np.array([[-1.0, 0.0, 1.0], [0.0, root_two, 0.0], [-1.0, 0.0, -1.0]]) / root_two
        assert metadata["positive_los"] == "away_from_observer"
        np.testing.assert_allclose(metadata["los_direction"], direction)
        np.testing.assert_allclose(metadata["camera_axes_in_world"], basis)
        assert config_from_mapping(metadata["config"]) == tilted
        assert metadata["products"]["column_density_kg_m2"] == {"axes": ["x", "y"], "unit": "kg m^-2"}
        assert archive["dust_iquv"].shape == (1, 10, 3, 4)
        assert archive["zeeman_iquv"].shape == (7, 10, 3, 4)
        for key in ("dust_iquv", "zeeman_iquv", "column_density_kg_m2"):
            peak = np.max(np.abs(archive[key]))
            np.testing.assert_allclose(tilted_products[key] / peak, archive[key] / peak, atol=2e-13, rtol=0)
        np.testing.assert_array_equal(archive["pixel_x_edges_m"], np.arange(-5, 6) * cell_size[0])
        np.testing.assert_array_equal(archive["pixel_y_edges_m"], np.arange(-1.5, 2) * cell_size[1])
        pixel_area = np.diff(archive["pixel_x_edges_m"])[:, None] * np.diff(archive["pixel_y_edges_m"])
        mass_projected = np.sum(archive["column_density_kg_m2"] * pixel_area)
        np.testing.assert_allclose(mass_projected, density.sum() * cell_size.prod(), rtol=3e-14)

    cropped = load_config(source, overrides=(
        "observation.oblique.los_direction=[0,0,1]", "observation.oblique.image_shape=[1,3]",
    ))
    cropped_camera = prepare_forward_camera(cropped, fields)

    def enclosed_mass(rho):
        products = render_forward(cropped, {**fields, "density": rho}, camera=cropped_camera)
        return jnp.sum(products["column_density_kg_m2"]) * jnp.prod(products["pixel_size_m"])

    mass, sensitivity = jax.jit(jax.value_and_grad(enclosed_mass))(density)
    # The central pixel strip intersects exactly half of each x column.
    np.testing.assert_allclose(mass, 0.5 * density.sum() * cell_size.prod(), rtol=3e-14)
    np.testing.assert_allclose(sensitivity, 0.5 * cell_size.prod(), rtol=3e-14)


def test_diagonal_ray_at_physical_cloud_scale_stops_at_the_outer_face():
    # This CoreFinder camera ray put the accumulated outer crossing slightly
    # before the independently rounded box exit and stepped outside the grid.
    grid = (61, 110, 42)
    spacing = 154283879074568.38
    entry = np.array([8949903144772220.0, 1.665728455846928e16, 0.0])
    paths = trace_cartesian_rays(grid, spacing, entry, (-1, -1, -1))
    assert np.all((paths.cell_index >= 0) & (paths.cell_index < np.prod(grid)))
    np.testing.assert_allclose(paths.length.sum(), np.min(np.asarray(grid) * spacing - entry) * np.sqrt(3), rtol=2e-15)


def test_named_molecular_cameras_match_ordered_slabs_in_python_and_npz(tmp_path):
    catalog = tmp_path / "lamda.dat"
    catalog.write_text("Test molecule\n28\n2\n1 0 1\n2 4 3\n1\n1 2 1 7e-8 119.9169832\n0\n", encoding="utf-8")
    rest, einstein_a, micro, background = 119.9169832e9, 7e-8, 32.0, 4.0
    cell_size = (1.6e14, 1e14, 2.1e14)
    density = 1e-17 * np.array([[[1.3, 0.8]], [[0.7, 2.4]]])
    temperature = np.array([[[10., 12.]], [[20., 8.]]])
    abundance = 1e-5 * np.array([[[2.5, 4.0]], [[6.2, 2.0]]])
    velocity = np.array([[[[30., 0., -40.], [-50., 0., 60.]]], [[[40., 0., -80.], [25., 0., 20.]]]])
    ratio = 3 * np.exp(-_H * rest / (_K * temperature))
    lower = density * abundance / (2.8 * 1.6735575e-27) / (1 + ratio)
    upper = ratio * lower
    fields = {
        "density": density, "gas_temperature_k": temperature, "velocity": velocity,
        "demo_abundance_per_h2": abundance, "given_populations_m3": np.stack((lower, upper), axis=-1),
    }
    np.savez(tmp_path / "scene.npz", **fields)
    source = tmp_path / "scene.toml"
    source.write_text("""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = [1.6e14, 1e14, 2.1e14]
[observation]
los_axes = ["+z", "-x"]
line_velocity_min_m_s = -160
line_velocity_max_m_s = 160
line_channels = 5
receiver_velocity_edges_m_s = [-200, -40, 200]
[lines.demo]
mode = "lte"
catalog = "lamda.dat"
transitions = [1]
background_temperature_k = 4.0
[lines.given]
mode = "populations"
catalog = "lamda.dat"
transitions = [1]
background_temperature_k = 4.0
micro_sigma_m_s = 32.0
[run]
channel_batch_size = 2
output = "result.npz"
""", encoding="utf-8")
    override = "lines.demo.micro_sigma_m_s=32.0"
    config = load_config(source, overrides=(override,))
    direct = run_forward(config, fields=fields)
    main(["forward", "--config", str(source), "--set", override])

    channel_velocity = np.linspace(-160, 160, 5)
    offset = -(rest / _C) * channel_velocity
    frequency = rest + offset

    def planck(nu, t):
        return 2 * _H * nu**3 / (_C**2 * np.expm1(_H * nu / (_K * t)))

    incident = planck(frequency, background)
    opacity_integrated = einstein_a * (_C / rest)**2 / (8 * np.pi) * (3 * lower - upper)
    # Ordered path lists describe the sky pixels from the far side to the observer.
    cameras = (
        ("view_pz__", "+z", 2, 1, (2, 1), [[(x, 0, 1), (x, 0, 0)] for x in (1, 0)]),
        ("view_mx__", "-x", 0, -1, (1, 2), [[(0, 0, z), (1, 0, z)] for z in (0, 1)]),
    )
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
        assert config_from_mapping(metadata["config"]) == config
        assert metadata["catalogs"]["demo"]["catalog"]["sha256"] == hashlib.sha256(catalog.read_bytes()).hexdigest()
        assert [(view["product_prefix"], view["los_axis"]) for view in metadata["views"]] == [
            (camera[0], camera[1]) for camera in cameras
        ]
        for prefix, axis, component, sign, plane, paths in cameras:
            for name in ("demo", "given"):
                stem = prefix + "line_" + name
                expected = []
                peak_depth = 0.0
                for path in paths:
                    intensity = incident.copy()
                    optical_depth = np.zeros_like(intensity)
                    for voxel in path:
                        t, v = temperature[voxel], sign * velocity[voxel][component]
                        sigma = (rest / _C) * np.sqrt(_K * t / (28 * 1.66053906892e-27) + micro**2)
                        detuning = (rest / _C) * (v - channel_velocity)
                        profile = np.exp(-0.5 * (detuning / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
                        tau = opacity_integrated[voxel] * cell_size[component] * profile
                        optical_depth += tau
                        thermal = planck(frequency if name == "demo" else rest, t)
                        intensity += -np.expm1(-tau) * (thermal - intensity)
                    expected.append(intensity)
                    peak_depth = max(peak_depth, optical_depth.max())
                assert peak_depth > 3
                expected = np.stack(expected, axis=-1).reshape(5, *plane)
                key = stem + "_iquv"
                found = archive[key]
                assert found.shape == (1, 5, *plane, 4)
                assert metadata["products"][key]["axes"] == ["transition", "channel", "x", "y", "stokes"]
                assert metadata["products"][key]["los_axis"] == axis
                np.testing.assert_allclose(found, direct[key], rtol=2e-14, atol=0)
                np.testing.assert_allclose(found[0, ..., 0], expected, rtol=2e-14, atol=0)
                np.testing.assert_array_equal(found[..., 1:], 0)
                np.testing.assert_allclose(archive[stem + "_frequency_offset_hz"][0], offset, rtol=2e-14, atol=0)
                contrast = expected - incident[:, None, None]
                receiver = stem + "_receiver_iquv"
                assert metadata["products"][receiver]["intensity_datum"] == "boundary_subtracted"
                np.testing.assert_allclose(
                    archive[receiver][0, ..., 0],
                    np.stack((contrast[:2].mean(axis=0), contrast[2:].mean(axis=0))),
                    rtol=2e-14, atol=0,
                )


def test_named_escape_probability_transmits_through_empty_cells_with_disconnected_levels(tmp_path):
    catalog = tmp_path / "metastable.dat"
    # The third level reaches the others only by collision. Its radiative
    # equilibrium is underdetermined where the gas density is exactly zero.
    catalog.write_text(
        "Test molecule\n28\n3\n1 0 1\n2 4 3\n3 7 5\n1\n1 2 1 7e-8 119.9169832\n"
        "1\n1\n2\n1\n10\n1 2 1 8e-11\n2 3 1 1e-10\n",
        encoding="utf-8",
    )
    config = config_from_mapping({
        "input": {"cell_size_m": 2e14},
        "observation": {
            "los_axis": "+z", "line_velocity_min_m_s": -160, "line_velocity_max_m_s": 160, "line_channels": 9,
        },
        "lines": {"mol": {
            "mode": "escape_probability", "catalog": str(catalog), "transitions": [1],
            "temperature_k": 15.0, "micro_sigma_m_s": 32.0, "abundance_per_h2": 2e-5,
            "escape_length_m": 2e14, "collider_fractions": {"1": 1.0},
        }},
        "run": {"channel_batch_size": 4},
    })
    catalogs = prepare_line_catalogs(config)
    with_vacuum = jnp.array([[[0.0, 1e-17]]])
    material_only = with_vacuum[..., 1:]

    @jax.jit
    def render(scale, density):
        return render_forward(config, {
            "density": scale * density,
            "velocity": jnp.zeros(3),
        }, line_catalogs=catalogs)

    def spectrum(scale, density):
        return render(scale, density)["line_mol_iquv"][0, :, 0, 0, 0]

    scale = jnp.asarray(1.0)
    tangent = jnp.asarray(1.0)
    with_empty, with_empty_response = jax.jvp(lambda x: spectrum(x, with_vacuum), (scale,), (tangent,))
    filled, filled_response = jax.jvp(lambda x: spectrum(x, material_only), (scale,), (tangent,))
    peak = np.max(np.abs(filled))
    assert peak > 0 and np.max(np.abs(filled_response)) / peak > 1e-3
    np.testing.assert_allclose(with_empty / peak, filled / peak, atol=2e-13, rtol=0)
    np.testing.assert_allclose(with_empty_response / peak, filled_response / peak, atol=2e-13, rtol=0)
    reverse = jax.grad(lambda x: jnp.sum(spectrum(x, with_vacuum) / peak))(scale)
    np.testing.assert_allclose(reverse, np.sum(filled_response / peak), rtol=2e-12, atol=0)

    diagnostics = render(scale, with_vacuum)
    np.testing.assert_array_equal(diagnostics["line_mol_excitation_converged"], True)
    np.testing.assert_array_equal(diagnostics["line_mol_population_fraction"][0, 0, 0], 0)
    assert diagnostics["line_mol_excitation_iterations"][0, 0, 0] == 0
    assert diagnostics["line_mol_excitation_relative_balance_error"][0, 0, 0] == 0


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
