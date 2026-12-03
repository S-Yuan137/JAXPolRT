"""Run the aligned-dipole tutorial and check the ordered stellar transfer."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest
from scipy.linalg import expm

from jaxpolrt import config_from_mapping, config_to_mapping, load_config, prepare_forward_illumination, run_forward
from jaxpolrt.workflow import load_forward_fields, main


def _stellar_reference(scene, tables, source):
    density = scene["density"]
    spacing = scene["cell_size_m"]
    position = np.asarray(source.position_m)
    x, y = np.floor(position[:2] / spacing[:2]).astype(int)
    depth = np.clip(position[2] - spacing[2] * np.arange(density.shape[2]), 0, spacing[2])
    basis = np.array([[-1., 0.], [0., 1.], [0., 0.]])
    jones = tables["scattering_jones_real_sqrt_m2_kg"] + 1j * tables["scattering_jones_imag_sqrt_m2_kg"]
    answer = np.zeros((len(jones), *density.shape[:2], 4))
    for band, luminosity in enumerate(source.spectral_luminosity_w_hz):
        flux = luminosity / (4 * np.pi * np.prod(spacing[:2]))
        coherency = (flux / 2) * np.eye(2)
        loss = tables["absorption_tensor_m2_kg"][band].astype(complex)
        for amplitude in jones[band]:
            loss += amplitude.conj().T @ amplitude
        generator = -0.5 * loss + 1j * tables["retardance_tensor_rad_m2_kg"][band]
        for z in range(density.shape[2] - 1, -1, -1):
            body_basis = scene["illumination_grain_frame"][x, y, z].T @ basis
            segment = expm((body_basis.T @ generator @ body_basis) * (density[x, y, z] * depth[z]))
            coherency = segment @ coherency @ segment.conj().T
        a, b = coherency.diagonal().real
        cross = coherency[0, 1]
        answer[band, density.shape[0] - 1 - x, y] = [a + b, a - b, 2 * cross.real, -2 * cross.imag]
    return answer


def test_cli_refuses_nonfinite_camera_with_converged_volume(tmp_path, capsys):
    np.savez(tmp_path / "cloud.npz", density=np.full((1, 1, 1), 1e-6), cell_size_m=[1e12, 1e12, 1e13])
    np.savez(
        tmp_path / "optics.npz", frequency_hz=[230e9],
        absorption_tensor_m2_kg=[0.15 * np.eye(3)],
        scattering_jones_real_sqrt_m2_kg=np.zeros((1, 1, 3, 3)),
    )
    config = tmp_path / "run.toml"
    config.write_text("""
[input]
format = "npz"
path = "cloud.npz"
[illumination]
phase_function = "aligned_dipole"
frequencies_hz = [2.3e11]
optical_model = "optics.npz"
temperature_k = 10.0
[observation]
los_axes = ["+x", "+z"]
[run]
output = "products.npz"
""")
    result = run_forward(load_config(config))
    np.testing.assert_array_equal(result["illumination_converged"], [True])
    np.testing.assert_array_equal(result["view_px__illumination_camera_valid"], [True])
    np.testing.assert_array_equal(result["view_pz__illumination_camera_valid"], [False])
    assert np.isfinite(result["view_px__illumination_iquv"]).all()
    assert not np.isfinite(result["view_pz__illumination_iquv"]).all()
    with pytest.raises(SystemExit) as error:
        main(["forward", "--config", str(config)])
    assert error.value.code == 2
    assert "illumination camera produced non-finite Stokes values for view +z at 2.3e+11 Hz" in capsys.readouterr().err
    assert not (tmp_path / "products.npz").exists()


def test_aligned_tutorial_file_and_native_inputs(tmp_path, capsys):
    examples = Path(__file__).resolve().parents[1] / "examples"
    runpy.run_path(str(examples / "aligned_dipole_scene.py"))["make_scene"](tmp_path)
    path = examples / "aligned_dipole.toml"
    optical_model = tmp_path / "optical_model.npz"
    output = tmp_path / "products.npz"
    input_setting = f"input.path={json.dumps(str(tmp_path / 'cloud.npz'))}"
    optical_setting = f"illumination.optical_model={json.dumps(str(optical_model))}"
    main([
        "forward", "--config", str(path), "--set", input_setting, "--set", optical_setting,
        "--set", f"run.output={json.dumps(str(output))}",
    ])
    config = load_config(path, (input_setting, optical_setting))
    scene = load_forward_fields(config)
    prepared = prepare_forward_illumination(config, scene)
    assert prepared.paths is None and prepared.stars is None
    assert len(prepared.positions) == 1
    with np.load(optical_model, allow_pickle=False) as optical:
        tables = {key: optical[key] for key in optical.files}
    expected_direct = _stellar_reference(scene, tables, config.illumination.sources[0])
    with np.load(output, allow_pickle=False) as archive:
        absolute = archive["illumination_iquv"]
        diffuse = archive["illumination_diffuse_iquv"]
        direct = archive["illumination_direct_iquv"]
        assert absolute.shape == (2, 3, 3, 4)
        assert np.all(archive["illumination_converged"])
        assert np.all(archive["illumination_camera_valid"])
        assert np.max(archive["illumination_relative_residual"]) <= 1e-10
        assert np.max(archive["illumination_angular_conservation_error"]) < 1e-14
        assert np.isfinite(absolute).all()
        assert np.all(np.max(np.abs(diffuse[..., 1:]), axis=(1, 2)) > 1e-8 * diffuse[..., 0].max())
        assert np.all(np.max(np.abs(expected_direct[..., 1:]), axis=(1, 2)) > 1e-8 * expected_direct[..., 0].max())
        np.testing.assert_allclose(direct, expected_direct, rtol=2e-13, atol=2e-15 * expected_direct[..., 0].max())
        np.testing.assert_allclose(absolute, diffuse + direct, rtol=2e-15)
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["camera_axes_in_world"] == ["-x", "+y", "-z"]
        assert metadata["config"]["illumination"]["phase_function"] == "aligned_dipole"
        assert metadata["config"]["illumination"]["ray_batch_size"] == 8
        assert metadata["products"]["illumination_camera_valid"]["axes"] == ["frequency"]
        assert str(optical_model) in metadata["illumination_files"]

    mapping = config_to_mapping(config)
    mapping["illumination"].pop("optical_model")
    native_fields = {**scene, **{f"illumination_{key}": value for key, value in tables.items() if key != "frequency_hz"}}
    from_arrays = run_forward(config_from_mapping(mapping), fields=native_fields)["illumination_iquv"]
    np.testing.assert_allclose(from_arrays, absolute, rtol=0, atol=5e-13 * absolute[..., 0].max())

    invalid_model = tmp_path / "invalid.npz"
    invalid_outputs = tmp_path / "refused.npz"
    nonpassive = tables["absorption_tensor_m2_kg"].copy()
    nonpassive[0, 1, 1] = -2e-7 * nonpassive[0].max()
    np.savez(invalid_model, **{**tables, "absorption_tensor_m2_kg": nonpassive})
    with pytest.raises(SystemExit) as error:
        main([
            "forward", "--config", str(path), "--set", input_setting,
            "--set", f"illumination.optical_model={json.dumps(str(invalid_model))}",
            "--set", f"run.output={json.dumps(str(invalid_outputs))}",
        ])
    assert error.value.code == 2
    assert "positive semidefinite" in capsys.readouterr().err
    assert not invalid_outputs.exists()
