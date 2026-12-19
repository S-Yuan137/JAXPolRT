"""Exercise a small CoreCube on disk using the example's magnetic calibration."""

import json
from pathlib import Path
import pickle
import sys
from types import ModuleType

import numpy as np
import pytest

from jaxpolrt import load_config, load_corefinder, load_forward_fields


def _write_snapshot(path, monkeypatch):
    # Serialize only data under CoreFinder's real class name. The reader
    # must reconstruct the state without importing the optional package.
    module = ModuleType("corefinder.core_finder")
    module.CoreCube = type("CoreCube", (), {"__module__": module.__name__})
    cube = module.CoreCube()
    cube.phyinfo = {"value_unit": "Msun/pc^3", "length_unit": "pc", "time_unit": "Myr", "pixel_size": .005}
    shape = (3, 2, 1)
    cube._data = np.arange(1, 7, dtype=np.float32).reshape(shape)
    cube._extra_data = {
        "Vx": cube._data, "Vy": -cube._data, "Vz": np.zeros(shape),
        "Bx": np.zeros(shape), "By": np.zeros(shape), "Bz": np.full(shape, -5.044982),
        "temperature_k": cube._data + 10,
    }
    # The crop crosses the original box's periodic x boundary. Intersect
    # the selected threshold with the ROI on the parent grid.
    cube.original_shape = (8, 8, 8)
    cube.refpoints = {1: (7, 0, 0), 2: (0, 0, 0)}
    cube.masks = {1: np.ones(shape, bool), 2: np.array([[True, False], [True, True]])[..., None]}
    cube._mask = np.ones(shape, bool)
    cube._mask[2, 0, 0] = False
    with monkeypatch.context() as writer:
        writer.setitem(sys.modules, "corefinder", ModuleType("corefinder"))
        writer.setitem(sys.modules, module.__name__, module)
        path.write_bytes(pickle.dumps(cube, protocol=5))


@pytest.mark.smoke
def test_corefinder_periodic_crop_and_si_calibration(tmp_path, monkeypatch):
    path = tmp_path / "core.pickle"
    _write_snapshot(path, monkeypatch)
    with pytest.raises(ValueError, match="magnetic_field_unit_t"):
        load_corefinder(path)  # No magnetic unit can be inferred from the gas units.

    config = load_config(Path(__file__).resolve().parents[1] / "examples/corefinder_forward.toml", (
        f"input.path={json.dumps(str(path))}", "input.core_mask_only=true", "input.core_mask_threshold=2",
    ))
    scene = load_forward_fields(config)
    for name in ("density", "velocity", "magnetic_field", "temperature_k"):
        assert scene[name].dtype == np.float64
    pc, myr, solar_mass = 3.085677581491367e16, 31557600.e6, 1.988409870698051e30
    np.testing.assert_allclose(scene["cell_size_m"], .005 * pc, rtol=1e-14)
    np.testing.assert_array_equal(scene["mask"][..., 0], np.eye(2, dtype=bool))
    np.testing.assert_allclose(scene["density"][..., 0] * pc**3 / solar_mass, [[3, 0], [0, 6]], rtol=1e-14)
    # The mask changes density alone. Retain the signed Cartesian fields.
    cropped = np.array([[3., 4.], [5., 6.]])
    np.testing.assert_array_equal(scene["temperature_k"][..., 0], cropped + 10)
    velocity = cropped[..., None] * np.array([1., -1., 0.]) * (pc / myr)
    np.testing.assert_allclose(scene["velocity"][..., 0, :], velocity, rtol=1e-14)
    np.testing.assert_allclose(scene["magnetic_field"][..., 2], -14.4e-10, rtol=1e-14, atol=0)
