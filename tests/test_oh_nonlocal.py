"""Exercise M22 through the public CLI and an independently solved OH cloud."""

import json
from pathlib import Path

import numpy as np
import pytest

from jaxpolrt import load_config
from jaxpolrt.workflow import main


def test_oh_nonlocal_zeeman_from_files_to_spectra(tmp_path, capsys, monkeypatch):
    # The benchmark and example live in the checkout, outside the wheel.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.oh_nonlocal import EXAMPLE, benchmark, scene_overrides

    overrides = scene_overrides(tmp_path)
    report, spectra = benchmark(load_config(EXAMPLE, overrides))
    assert all(report["checks"].values()), report

    args = ["forward", "--config", str(EXAMPLE)]
    for override in overrides:
        args.extend(["--set", override])
    output = tmp_path / "products.npz"
    main([*args, "--set", f"run.output={json.dumps(str(output))}"])
    with np.load(output, allow_pickle=False) as products:
        metadata = json.loads(products["metadata_json"].item())
        assert metadata["camera_axes_in_world"] == ["-x", "+y", "-z"]
        assert metadata["positive_los"] == "away_from_observer"
        assert metadata["stokes_order"] == ["I", "Q", "U", "V"]
        assert products["line_oh_excitation_converged"].item()
        np.testing.assert_array_equal(products["line_oh_excitation_transition_ids"], [3])
        contrast = products["line_oh_contrast_iquv"]
        assert contrast.shape == (51, 2, 2, 4)
        reference = spectra["reference"]
        peaks = np.max(np.abs(reference), axis=(0, 1, 2))
        # A small Q, U or V cannot hide behind the I scale.
        assert np.max(np.abs(contrast - reference) / peaks) <= 1e-7
        boundary = products["line_oh_boundary_iquv"][:, None, None, :]
        assert np.max(np.abs(products["line_oh_iquv"] - boundary - contrast) / peaks) <= 1e-10

    rejected = tmp_path / "rejected.npz"
    with pytest.raises(SystemExit) as error:
        main([
            *args, "--set", f"run.output={json.dumps(str(rejected))}",
            "--set", "lines.oh.nonlocal_excitation.max_iterations=1",
        ])
    assert error.value.code == 2
    assert "lines.oh: non-local excitation failed after 1 iteration" in capsys.readouterr().err
    assert not rejected.exists()
