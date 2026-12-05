"""Run the checked-in M20 tutorial through the shared CLI entry point."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from jaxpolrt.workflow import main


def test_nonlocal_tutorial_archives_two_views_and_rejects_an_unresolved_grid(tmp_path, monkeypatch, capsys):
    examples = Path(__file__).resolve().parents[1] / "examples"
    runpy.run_path(str(examples / "nonlocal_cartesian_scene.py"))["make_scene"](tmp_path)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "products.npz"
    args = [
        "forward", "--config", str(examples / "nonlocal_cartesian.toml"),
        "--set", f"input.path={json.dumps(str(tmp_path / 'cloud.npz'))}",
        "--set", f"lines.co.catalog={json.dumps(str(tmp_path / 'co_tutorial.dat'))}",
        "--set", "lines.co.nonlocal_excitation.spectral_batch_size=23",
    ]
    main([*args, "--set", f"run.output={json.dumps(str(output))}"])
    with np.load(output, allow_pickle=False) as products:
        metadata = json.loads(products["metadata_json"].item())
        assert metadata["config"]["lines"]["co"]["mode"] == "nonlocal"
        assert metadata["config"]["lines"]["co"]["nonlocal_excitation"]["spectral_batch_size"] == 23
        assert metadata["products"]["line_co_excitation_converged"]["axes"] == []
        assert products["view_pz__line_co_iquv"].shape == (1, 65, 3, 2, 4)
        assert products["view_px__line_co_iquv"].shape == (1, 65, 2, 4, 4)
        assert np.isfinite(products["view_pz__line_co_iquv"]).all()
        assert np.isfinite(products["view_px__line_co_iquv"]).all()
        assert products["line_co_excitation_converged"].item()
        assert products["line_co_excitation_relative_balance_error"].max() < 1e-9
        assert products["line_co_excitation_minimum_profile_coverage"].item() >= 0.995
        assert products["line_co_excitation_maximum_profile_coverage"].item() <= 1.005
        np.testing.assert_allclose(products["line_co_population_fraction"].sum(axis=-1), 1, atol=2e-14)

    rejected = tmp_path / "rejected.npz"
    with pytest.raises(SystemExit) as error:
        main([
            *args, "--set", f"run.output={json.dumps(str(rejected))}",
            "--set", "lines.co.nonlocal_excitation.velocity_min_m_s=-40.0",
            "--set", "lines.co.nonlocal_excitation.velocity_max_m_s=40.0",
        ])
    assert error.value.code == 2
    assert "non-local excitation profile integrals" in capsys.readouterr().err
    assert not rejected.exists()
