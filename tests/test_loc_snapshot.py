"""Camera comparison preflight with synthetic LOC output. No OpenCL installation needed."""

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.smoke
def test_loc_camera_rejects_periodic_checkpoint_and_preserves_absolute_column(tmp_path, monkeypatch):
    # Load the standalone reference driver with its adjacent helper modules.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from nonlocal_loc import _cloud, _compare, _loc_convergence, _population_column, _read_camera_population

    log = tmp_path / "loc.stdout"
    log.write_text(
        "  ITERATION 24/60\n  SolveCL AVE 7e-5 MAX 2e-4\n... save level populations\n"
        "  ITERATION 25/60\n  SolveCL AVE 3e-5 MAX 1e-4\n",
        encoding="ascii",
    )
    stop = _loc_convergence(log)
    assert stop["last_periodic_checkpoint_iteration"] == 24
    assert stop["iteration"] == 25 and stop["meets_loc_average_update_stop"]

    cloud = _cloud()
    # Exercise the actual comparison entry point. A valid square grid with a
    # stale iteration must fail before any spectra or catalog are needed.
    nz = cloud.temperature_k.size
    snapshot = tmp_path / "camera_populations.npz"
    np.savez(snapshot, iteration=24, shape_xyz=(3, 3, nz), population_cm3=np.ones((9 * nz, 5), np.float32))
    with pytest.raises(ValueError, match="final iteration"):
        _compare(tmp_path, None, cloud, size=3, nside=4, channels=121)

    # For the accepted snapshot use a non-square plane to expose x/y swaps.
    nx, ny = 3, 2
    shape = (nx, ny, nz)
    # Absolute populations are stored fastest in level, then x, y, z.
    values = np.arange(1, 1 + nx * ny * nz * 5, dtype=np.float32).reshape(-1, 5) * 1e-6

    np.savez(snapshot, iteration=25, shape_xyz=shape, population_cm3=values)
    population = _read_camera_population(tmp_path, shape, 5, stop["iteration"])
    central = population[:, ny // 2, nx // 2]
    camera, fractions = _population_column(cloud, central)
    # Reconstruct each level in SI. Renormalizing to the original abundance
    # would silently change the actual populations seen by the LOC camera.
    indices = (np.arange(nz) * ny + ny // 2) * nx + nx // 2
    restored = (camera.hydrogen_m3 * camera.abundance)[:, None] * fractions
    np.testing.assert_allclose(restored, 1e6 * values[indices].astype(float), rtol=2e-15, atol=0)
