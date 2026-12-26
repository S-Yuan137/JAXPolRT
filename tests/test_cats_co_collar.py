"""Offline non-LTE vacuum control with the tutorial surrogate."""

import json
from pathlib import Path


def test_collar_preserves_camera_and_abundance_jvp(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_collar import check_collar, control
    from examples.nonlocal_cartesian_scene import make_scene

    make_scene(tmp_path)
    options = [
        f"lines.co.catalog={json.dumps(str(tmp_path / 'co_tutorial.dat'))}",
        "lines.co.levels=2", "lines.co.transitions=[1]",
        'lines.co.collider_fractions={"1"=1.0}',
        "lines.co.nonlocal_excitation.polar_order=2",
        "lines.co.nonlocal_excitation.azimuth_count=4",
        "lines.co.nonlocal_excitation.channels=65",
        "observation.line_channels=33",
    ]
    check_collar(options, control(options))
