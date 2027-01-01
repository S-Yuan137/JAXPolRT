"""Independent moment and homogeneous transmission checks for both CO orientations."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def ladder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import cats_co_angle_ladder
    return cats_co_angle_ladder


def test_positive_antipodal_moments_and_rotation(ladder):
    rotation = None
    for angles in ladder.COUNTS:
        a, weights = ladder.rule(angles)
        b, other = ladder.rule(angles, twice=True)
        assert len(a) == len(b) == angles
        assert np.all(weights > 0)
        np.testing.assert_array_equal(weights, other)
        np.testing.assert_allclose(weights.sum(), 1., atol=1e-15, rtol=0)
        for directions in (a, b):
            np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1., atol=1e-15, rtol=0)
            np.testing.assert_allclose(directions.T @ (weights[:, None] * directions), np.eye(3) / 3,
                                       atol=5e-16, rtol=0)
            distances = np.linalg.norm(directions[:, None] + directions, axis=-1)
            partners = distances.argmin(axis=1)
            assert np.max(distances.min(axis=1)) < 2e-15
            np.testing.assert_array_equal(weights, weights[partners])
        # The second orientation must be the same proper rotation at every order.
        if rotation is None:
            rotation = np.linalg.lstsq(a, b, rcond=None)[0]
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-15, rtol=0)
            assert np.linalg.det(rotation) > 0 and np.max(abs(rotation)) < .99
        np.testing.assert_allclose(a @ rotation, b, atol=2e-15, rtol=0)


def test_directional_survival_integral_and_slope(ladder):
    # Integrate the survival function itself instead of differentiating
    # the cubic to get the path-length density. Independent of hyp1f1.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    for angles in ladder.COUNTS:
        for twice in (False, True):
            rays, angular = ladder.rule(angles, twice=twice)
            cutoff = 1 / abs(rays).max(axis=1)
            distance = cutoff[:, None] * (1 + nodes) / 2
            survival = np.prod(1 - abs(rays[:, None]) * distance[..., None], axis=-1)
            for tau in (1., 10., 40.):
                u = tau * distance
                integral = tau * cutoff[:, None] / 2 * weights * survival * np.exp(-u)
                mean = 1 - integral.sum(axis=1)
                slope = ((u - 1) * integral).sum(axis=1)
                expected = angular @ np.stack((mean, slope), axis=1)
                actual = angular @ ladder.directional_volume(rays, tau)
                np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=0)


def test_equal_integrated_maps_do_not_hide_spectral_change(ladder):
    w = np.ones((3, 2, 4, 4))
    spectra = np.ones((2, *w.shape, len(ladder.VELOCITY)))
    trial = spectra.copy()
    trial[1, 2, 1, :, :, 5:7] += [.1, -.1]
    result = ladder.difference((w, w, spectra, spectra[0]), (w, w, trial, trial[0]), w)
    assert result["common"]["max_response_relative"] == 0
    assert np.max(result["spectra_percent"]["integrated_map"]) < 1e-12
    error = np.asarray(result["spectra_percent"]["native"])
    assert np.count_nonzero(error) == 1
    np.testing.assert_allclose(error[1, 2, 1], 10 * np.sqrt(2 / len(ladder.VELOCITY)))


def test_absorber_cli_separates_chord_and_angular_bias(ladder, capsys):
    import json

    ladder.main(["--absorber-only"])
    result = json.loads(capsys.readouterr().out)
    central = result["size16_order1"]["cases"]
    volume = result["size8_order2"]["cases"]
    assert len(central) == 8 and len(volume) == 4 and "48-B" in volume
    for key, case in volume.items():
        for depth, row in case["absorber"].items():
            np.testing.assert_allclose(row["exact"], central[key]["absorber"][depth]["exact"])
            total = 100 * (np.asarray(row["sampled"]) / result["continuum"][depth] - 1)
            np.testing.assert_allclose(total, np.add(row["angular_percent"], row["spatial_percent"]), atol=1e-12)


def test_grouped_pair_geometry_identity(ladder):
    dx = ladder.scene_fields(8)["cell_size_m"]
    _, a = ladder.prepare_geometry(2, 8, dx, 48, True, grouped=True)
    _, b = ladder.prepare_geometry(2, 8, dx, 48, True, grouped=True, twice=True)
    assert a["ray_count"] == b["ray_count"] == a["chord_slots"] == b["chord_slots"] == 1344
    assert a["angular_weights"] == b["angular_weights"]
    ladder._check_geometry(dict(b, geometry_s=0), b)
    with pytest.raises(ValueError, match="directions"):
        ladder._check_geometry(a, b)
    for key in ("chord_slots", "cell_size_m", "path_bytes"):
        with pytest.raises(ValueError, match=key):
            ladder._check_geometry(dict(b, **{key: 2 * b[key]}), b)


@pytest.mark.parametrize("ok,residual,lo,hi", [
    (False, 0., 1., 1.), (True, np.nan, 1., 1.), (True, 0., .95, 1.), (True, 0., 1., 1.1),
])
def test_unresolved_volume_endpoint_rejected_before_replay(ladder, ok, residual, lo, hi):
    result = ((None, None), (ok, 10, residual, lo, hi))
    with pytest.raises(RuntimeError, match="Unresolved solution"):
        ladder._endpoint_spectrum(None, {}, .998, result)
