"""Exercise the sweep CLI offline with the bundled two-level CO surrogate."""

import json
from pathlib import Path


def test_compact_sweep(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_sweep import main
    from examples.nonlocal_cartesian_scene import make_scene

    make_scene(tmp_path)
    main(["--catalog", str(tmp_path / "co_tutorial.dat"), "--levels", "2",
          "--size", "8", "--order", "2", "--jvp", "--compare", "--repeats", "1"])
    report = json.loads(capsys.readouterr().out)
    assert report["primary"]["chords"] == report["comparison"]["chords"] > 4
    assert len(report["primary"]["warm_s"]) == 1
    assert set(report["peak_relative_errors"]) == {"transmission", "incident", "d_transmission", "d_incident"}
    assert max(report["peak_relative_errors"].values()) < 1e-10


def test_verify_rejects_mismatched_layout(tmp_path, monkeypatch):
    """Renaming a grouped archive must not qualify it as a compact FD control."""
    import numpy as np
    import pytest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique import _case_name, _load_reference

    case = dict(model="cats", size=8, angles=4, order=1, ray_count=4, compact=True,
                catalog_sha256="catalog", crop_sha256="crop")
    path = tmp_path / (_case_name("cats", 1, 8, 4, True) + ".npz")
    np.savez(path, meta=json.dumps(dict(case, grouped=True)))
    with pytest.raises(ValueError, match="layout mismatch for grouped"):
        _load_reference(path, case, same_layout=True)


def test_grouped_sweep_changes_only_batch_cap(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_sweep import main
    from examples.nonlocal_cartesian_scene import make_scene

    make_scene(tmp_path)
    main(["--catalog", str(tmp_path / "co_tutorial.dat"), "--levels", "2", "--size", "4",
          "--angles", "48", "--grouped", "--jvp", "--ray-batch-size", "19", "--compare-batch", "64",
          "--repeats", "0"])
    result = json.loads(capsys.readouterr().out)
    assert result["primary"]["grouped"] and result["comparison"]["grouped"]
    assert [result[k]["ray_batch_size"] for k in ("primary", "comparison")] == [19, 64]
    assert max(result["peak_relative_errors"].values()) < 1e-10
