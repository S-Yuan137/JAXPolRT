"""Exercise the tabulated scattering tutorial through the shared forward entry point."""

import json
from pathlib import Path
import runpy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import (
    cell_center_ray_paths,
    config_from_mapping,
    config_to_mapping,
    load_config,
    render_mueller_cartesian,
    run_forward,
    solve_mueller_cartesian,
    validate_mueller_table,
)
from jaxpolrt.workflow import load_forward_fields, main


@pytest.mark.parametrize("solver,geometry", [
    ("bicgstab", "streamed"), ("source_iteration", "streamed"), ("bicgstab", "sweep"), ("gmres", "sweep"),
])
def test_mueller_tutorial_uses_model_file_and_matches_native_table(tmp_path, capsys, monkeypatch, solver, geometry):
    examples = Path(__file__).resolve().parents[1] / "examples"
    runpy.run_path(str(examples / "mueller_scattering_scene.py"))["make_scene"](tmp_path)
    path = examples / "mueller_scattering.toml"
    optical_model = tmp_path / "optical_model.npz"
    output = tmp_path / "products.npz"
    overrides = (
        f"input.path={json.dumps(str(tmp_path / 'cloud.npz'))}",
        f"illumination.sources.compact.spectrum={json.dumps(str(tmp_path / 'compact_source.npz'))}",
    )
    if geometry == "sweep":
        directions = (2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1) / np.sqrt(3.)
        overrides += (
            f"illumination.directions={json.dumps(directions.tolist())}",
            f"illumination.weights_sr={json.dumps([np.pi / 2] * 8)}",
        )
    model_override = f"illumination.optical_model={json.dumps(str(optical_model))}"
    solver_overrides = (f'illumination.linear_solver="{solver}"', "illumination.krylov_restart=8")
    if solver == "gmres":
        # One vacuum layer leaves 18 nonzero scattering cells per band.
        with np.load(tmp_path / "cloud.npz") as data:
            fields = dict(data)
        fields["density"][1] = 0.
        np.savez(tmp_path / "cloud.npz", **fields)
        solver_overrides += ("illumination.mueller_active_cells=18", 'illumination.mueller_preconditioner="isotropic"')
    cli = [
        "forward", "--config", str(path), *(arg for key in overrides for arg in ("--set", key)),
        "--set", model_override, "--set", f'illumination.volume_geometry="{geometry}"',
        *(arg for key in solver_overrides for arg in ("--set", key)),
    ]

    def reject_volume_table(*args, **kwargs):
        pytest.fail(f"{geometry} unexpectedly built a full volume path table")

    # Correct images alone cannot detect a fallback to O(N^4) volume storage.
    # Keep camera rays and the explicit reference below unrestricted.
    compact_path = tmp_path / "camera-only.npz"
    with monkeypatch.context() as guard:
        guard.setattr("jaxpolrt.illumination_forward.cell_center_ray_paths", reject_volume_table)
        guard.setattr("jaxpolrt.illumination_forward.prepare_point_source_paths", reject_volume_table)
        main([*cli, "--set", f"run.output={json.dumps(str(output))}"])
        if solver == "gmres":
            main([
                *cli, "--set", "illumination.mueller_camera_only=true",
                "--set", f"run.output={json.dumps(str(compact_path))}",
            ])

    config = load_config(path, (*overrides, model_override, *solver_overrides))
    with np.load(optical_model, allow_pickle=False) as optical:
        tables = {key: optical[key] for key in optical.files}
    scene = load_forward_fields(config)
    with np.load(output, allow_pickle=False) as archive:
        absolute = archive["illumination_iquv"]
        assert absolute.shape == (2, 3, 3, 4)
        assert np.all(archive["illumination_converged"])
        assert np.max(archive["illumination_relative_residual"]) <= 1e-10
        assert np.isfinite(archive["illumination_angular_conservation_error"]).all()
        assert np.any(np.abs(archive["illumination_diffuse_iquv"][..., 1:3]) > 0)
        assert np.all(absolute[..., 3] == 0)
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["config"]["illumination"]["phase_function"] == "mueller"
        assert metadata["config"]["illumination"]["volume_geometry"] == geometry
        assert metadata["config"]["illumination"].get("linear_solver", "gmres") == solver
        if solver == "gmres":
            assert metadata["config"]["illumination"]["mueller_preconditioner"] == "isotropic"
            assert metadata["config"]["illumination"]["mueller_active_cells"] == 18
        assert metadata["config"]["illumination"]["krylov_restart"] == 8
        assert str(optical_model) in metadata["illumination_files"]

        spacing = scene["cell_size_m"]
        column = scene["density"][0, 1].sum() * spacing[2]
        depth = column * (tables["kappa_abs_m2_kg"] + tables["kappa_sca_m2_kg"])
        with np.load(tmp_path / "compact_source.npz", allow_pickle=False) as source:
            flux = source["spectral_luminosity_w_hz"] * np.exp(-depth) / (4 * np.pi * np.prod(spacing[:2]))
        # The +z depth camera reverses world x. The compact source sits
        # behind world pixel (0, 1) and transmits through the full column.
        direct = np.zeros_like(absolute)
        direct[:, 2, 1, 0] = flux
        np.testing.assert_allclose(archive["illumination_direct_iquv"], direct, rtol=2e-14)

    if solver == "gmres":
        with np.load(output, allow_pickle=False) as full, np.load(compact_path, allow_pickle=False) as compact:
            settings = json.loads(compact["metadata_json"].item())["config"]
            assert config_from_mapping(settings).illumination.mueller_camera_only
            assert compact["illumination_converged"].all() and compact["illumination_camera_valid"].all()
            assert np.max(compact["illumination_relative_residual"]) <= 1e-10
            for name in ("illumination_diffuse_iquv", "illumination_direct_iquv", "illumination_contrast_iquv"):
                expected = full[name]
                np.testing.assert_allclose(
                    compact[name], expected, atol=5e-12 * np.max(abs(expected)), rtol=5e-9, equal_nan=False,
                )

    mapping = config_to_mapping(config)
    mapping["illumination"].pop("optical_model")
    mapping["illumination"]["volume_geometry"] = "explicit"
    for key in ("kappa_abs_m2_kg", "kappa_sca_m2_kg"):
        mapping["illumination"][key] = tables[key]
    native = run_forward(config_from_mapping(mapping), fields={
        **scene, "illumination_scattering_cosine": tables["scattering_cosine"],
        "illumination_mueller_matrix": tables["mueller_matrix"],
    })
    scale = np.max(np.abs(absolute))
    np.testing.assert_allclose(native["illumination_iquv"] / scale, absolute / scale, rtol=0, atol=5e-13)

    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, **{**tables, "mueller_matrix": 1.1 * tables["mueller_matrix"]})
    refused = tmp_path / "refused.npz"
    with pytest.raises(SystemExit) as error:
        main([
            "forward", "--config", str(path), "--set", overrides[0], "--set", overrides[1],
            "--set", f"illumination.optical_model={json.dumps(str(invalid))}",
            "--set", f"run.output={json.dumps(str(refused))}",
        ])
    assert error.value.code == 2
    assert "normalize the sampled phase table" in capsys.readouterr().err.lower()
    assert not refused.exists()


def test_mueller_camera_only_configuration_limits():
    path = Path(__file__).resolve().parents[1] / "examples" / "mueller_scattering.toml"
    enabled = "illumination.mueller_camera_only=true"
    active = "illumination.mueller_active_cells=18"
    for overrides, message in (
        ((), "mueller_active_cells"),
        ((active, "illumination.mueller_angular_rank=9"), "mueller_angular_rank"),
        ((active, 'illumination.mueller_preconditioner="diffusion"'), "mueller_preconditioner"),
        ((active, 'illumination.linear_solver="bicgstab"'), "gmres"),
        ((active, "observation.los_axis=false", 'observation.los_axes=["+x","-x"]'), "one camera"),
    ):
        with pytest.raises(ValueError, match=message):
            load_config(path, (enabled, *overrides))
    config = config_to_mapping(load_config(path, (enabled, active)))
    config["lines"] = {"co": {
        "mode": "escape_probability", "catalog": "co.dat", "transitions": [1],
        "collider_fractions": {"1": 1.}, "escape_length_m": 1e13, "excitation_radiation": "illumination",
        "line_velocity_min_m_s": -500., "line_velocity_max_m_s": 500., "line_channels": 5,
    }}
    with pytest.raises(ValueError, match="excitation_radiation"):
        config_from_mapping(config)


def test_dense_mueller_tutorial_with_angular_and_diffusion_corrections(tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    runpy.run_path(str(examples / "mueller_scattering_scene.py"))["make_scene"](tmp_path)
    source = examples / "mueller_scattering.toml"
    path = tmp_path / "scene.toml"
    path.write_text(source.read_text().replace("../build/mueller_scattering/", ""))
    options = ('illumination.mueller_preconditioner="diffusion"', "illumination.mueller_angular_rank=9")
    output = tmp_path / "products.npz"
    main(["forward", "--config", str(path), "--set", options[0], "--set", options[1]])
    reference = run_forward(load_config(path))
    with np.load(output, allow_pickle=False) as archive:
        config = json.loads(archive["metadata_json"].item())["config"]["illumination"]
        assert config["mueller_angular_rank"] == 9 and config["mueller_preconditioner"] == "diffusion"
        assert archive["illumination_converged"].all()
        full = reference["illumination_diffuse_iquv"]
        np.testing.assert_allclose(
            archive["illumination_diffuse_iquv"], full, atol=5e-12 * np.max(abs(full)), rtol=5e-9, equal_nan=False,
        )
    with pytest.raises(ValueError, match="mueller_angular_rank"):
        load_config(path, ("illumination.mueller_angular_rank=25",))


def test_mueller_camera_vacuum_response_and_invalid_transport():
    shape = (1, 1, 1)
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.full(6, 4 * np.pi / 6)
    paths = cell_center_ray_paths(shape, 1.0, directions)
    camera_paths = cell_center_ray_paths(shape, 1.0, directions[2])
    cosine = np.array([-1.0, 0.9, 1.0])
    isotropic = np.zeros((3, 4, 4))
    isotropic[:, 0, 0] = 1.0
    narrow = isotropic.copy()
    narrow[:, 0, 0] = [0.0, 0.0, 4 / (1 - cosine[-2])]
    validate_mueller_table(cosine, narrow)

    def observe(absorption, scattering, table, incident, maxiter):
        solution = solve_mueller_cartesian(
            jnp.broadcast_to(absorption, shape), scattering, 2.0, directions, weights, paths, cosine, table,
            incident_stokes=incident, maxiter=maxiter,
        )
        image = render_mueller_cartesian(
            jnp.broadcast_to(absorption, shape), scattering, 2.0, solution.intensity, directions, weights, directions[2],
            camera_paths, cosine, table, incident_stokes=incident,
        )
        return image[..., 0].sum(), solution

    vacuum = jax.jit(lambda alpha: observe(alpha, 0.0, isotropic, None, 32)[0])
    primal, tangent = jax.jvp(vacuum, (0.0,), (1.0,))
    assert primal == 0
    np.testing.assert_allclose(tangent, 1.0, rtol=2e-14)  # B * path length = 2 * 0.5
    np.testing.assert_allclose(jax.grad(vacuum)(0.0), tangent, rtol=2e-14)

    def failed(alpha):
        return observe(alpha, 0.7, isotropic, None, 0)[0]

    value, tangent = jax.jvp(failed, (0.1,), (1.0,))
    assert np.isnan(value) and np.isnan(tangent) and np.isnan(jax.grad(failed)(0.1))

    image, solution = observe(0.0, 1.0, narrow, np.array([1.0, 0.0, 0.0, 0.0]), 32)
    assert solution.relative_residual < 1e-10
    assert solution.angular_conservation_error > 5
    assert not solution.converged
    assert np.isnan(image)

    dark, solution = observe(0.0, 1.0, narrow, None, 32)
    assert solution.relative_residual == 0
    assert not solution.converged
    assert np.isnan(dark)


def test_source_iteration_residual_rejects_trapping_and_accepts_resolved_bath():
    """One isotropically scattering cell with unit incident radiation.

    After m updates the normalized residual is (1 - exp(-tau_half))**m.
    The exact converged solution is the incident bath for every depth.
    """
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.full(6, 4 * np.pi / 6)
    phase = np.zeros((2, 4, 4))
    phase[:, 0, 0] = 1
    paths = cell_center_ray_paths((1, 1, 1), 1., directions)

    @jax.jit
    def solve(depth, bath):
        return solve_mueller_cartesian(
            np.zeros((1, 1, 1)), 2 * depth, 0., directions, weights, paths, [-1., 1.], phase,
            incident_stokes=bath * jnp.array([1., 0., 0., 0.]), linear_solver="source_iteration",
            maxiter=4, krylov_restart=8,
        )

    def signal(depth, bath):
        return solve(depth, bath).intensity[..., 0].mean()

    trapped = solve(4., 1.)
    np.testing.assert_allclose(trapped.relative_residual, (-np.expm1(-4.))**32, rtol=1e-12)
    assert not trapped.converged
    assert np.isnan(jax.grad(signal, argnums=1)(4., 1.))
    value, grad = jax.value_and_grad(signal, argnums=1)(0.25, 1.)
    np.testing.assert_allclose([value, grad], 1., rtol=1e-10)
