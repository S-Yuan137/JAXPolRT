"""Independent checks on M23 matched-aperture controls."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def refinement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import cats_co_refinement
    return cats_co_refinement


def test_subdivision_preserves_columns_and_order(refinement):
    parent = refinement.scene_fields(4)
    child = refinement.split_fields()
    assert child.pop("cell_size_m") * 2 == parent.pop("cell_size_m")
    for key, value in parent.items():
        for i, j, k in np.ndindex(2, 2, 2):
            np.testing.assert_array_equal(child[key][i::2, j::2, k::2], value)


def test_signed_path_at_worst_pixel(refinement):
    parent = np.ones((2, 3, 2, 4, 4))
    parent[1, 2, 1] = -2
    split = parent.copy()
    split[1, 2, 1, 0, 3] += 1
    trial = parent.copy()
    trial[1, 2, 1, 0, 3] -= .25
    native = parent.copy()
    native[1, 2, 1, 0, 3] -= .125
    native[1, 1, 0, 1, 0] += .05
    row = refinement.spatial_path(parent, split, trial, native)["dw"]
    assert row["index"] == [2, 1, 0, 3]
    assert row["signed"] == [.5, -.625, .0625]
    assert row["net"] == -.0625


def test_cube_symmetry_and_nested_azimuth(refinement):
    rays, weights = refinement.rule(16)
    more, doubled = refinement.rule(32)
    np.testing.assert_allclose(more.reshape(4, 8, 3)[:, ::2].reshape(-1, 3), rays, atol=1e-15)
    np.testing.assert_allclose(doubled[::2] * 2, weights)
    exact = weights @ refinement.directional_volume(rays, 40)
    a = refinement.homogeneous(16, 2, exact)
    b = refinement.homogeneous(16, 2, exact, cycle=True)
    np.testing.assert_allclose(b["angular"], 0, atol=1e-14)
    np.testing.assert_allclose(a["spatial"], b["spatial"], atol=1e-13)


def test_split_archive_cannot_anchor_native_solve(refinement, tmp_path):
    case = dict(model="cats", size=8, angles=16, order=2, ray_count=448,
                catalog_sha256="catalog", crop_sha256="crop")
    path = tmp_path / "renamed.npz"
    np.savez(path, meta=json.dumps(dict(case, control="split")))
    with pytest.raises(ValueError, match="control mismatch"):
        refinement._load_reference(path, case, same_layout=True)


def test_joint_cycle_moves_vector_components_with_positions(refinement):
    native = refinement.scene_fields(8)
    joint = refinement.control_fields("joint")
    for name in ("velocity", "velocity_variance_m2_s2"):
        np.testing.assert_array_equal(joint[name][2, 5, 1], native[name][1, 2, 5, [1, 2, 0]])
    assert joint["density"][2, 5, 1] == native["density"][1, 2, 5]
