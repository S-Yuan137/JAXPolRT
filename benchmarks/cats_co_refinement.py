"""Separate grid subdivision from gas representation in coupled M23 solves."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import jax
import numpy as np

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP
from .cats_co_angular_control import control, directional_volume
from .cats_co_camera import replay
from .cats_co_metrics import area_average, compare
from .cats_co_oblique import _case_name, _evaluate_prepared, _load_reference, prepare_geometry, rule
from .cats_co_oblique_grid import chord_rule, paths_for
from .cats_co_p0_control import ray_average
from .cats_co_spatial import peak_error, unpack
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


def subdivide(array):
    """Copy each parent cell to eight children, preserving trailing components."""
    for axis in range(3):
        array = np.repeat(array, 2, axis=axis)
    return array


def split_fields():
    fields = scene_fields(4)
    dx = fields.pop("cell_size_m")
    return dict({key: subdivide(value) for key, value in fields.items()}, cell_size_m=dx / 2)


def control_fields(case):
    fields = split_fields() if case == "split" else scene_fields(8)
    if case == "joint":
        # x' = y, y' = z, z' = x for coordinates AND velocity components.
        for key, value in fields.items():
            if key in ("velocity", "velocity_variance_m2_s2"):
                fields[key] = value.transpose(1, 2, 0, 3)[..., [1, 2, 0]]
            elif key != "cell_size_m":
                fields[key] = value.transpose(1, 2, 0)
    return fields


def solve(catalog, case, output):
    fields = control_fields(case)
    grid, geometry = prepare_geometry(2, 8, fields.pop("cell_size_m"), 16, True,
                                      grouped=True, cycle_axes=case in ("cycle", "joint"))
    geometry["control"] = case
    args = jax.block_until_ready(jax.device_put((np.float64(1), fields, grid)))
    _evaluate_prepared(catalog, "cats", 2, output, 0, args, geometry, case)


# Grid, directions, chord order, grouped storage. The ordinary cases also
# serve as anchors for the earlier compact transport comparison.
CASES = {
    "parent": (4, 16, 2, False),
    "split": (8, 16, 2, True),
    "native": (8, 16, 2, False),
    "joint": (8, 16, 2, True),
    "cycle": (8, 16, 2, True),
    "azimuth": (8, 32, 2, True),
    "higher": (8, 16, 3, True),
    "center": (8, 16, 1, False),
    "few": (8, 4, 2, False),
    "few_center": (8, 4, 1, False),
    "fine_center": (16, 4, 1, True),
    "fine": (16, 4, 2, True),
}


def read_case(directory, label, catalog, crop_hash):
    n, angles, order, grouped = CASES[label]
    special = label if label in ("split", "cycle", "joint") else None
    path = directory / ((special or _case_name("cats", order, n, angles, True, grouped)) + ".npz")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
    rays, weights = rule(angles)
    if label in ("cycle", "joint"):
        rays = rays[:, [1, 2, 0]]
    count = sum(len(chord_rule(np.ones(3), d, order)[1]) for d in rays)
    expected = dict(model="cats", control=special, size=n, angles=angles, order=order, grouped=grouped, compact=True,
                    catalog_sha256=CO_CATALOG_SHA256, crop_sha256=crop_hash, directions=rays,
                    angular_weights=weights, ray_count=count)
    w, dw, f, df = _load_reference(path, expected, same_layout=True)
    if (f.shape != (n, n, n, 6) or df.shape != f.shape or np.any(f < 0)
            or w.shape != (3, 2, n, n) or dw.shape != w.shape):
        raise ValueError(f"Invalid arrays for {label}")
    for x, total in ((f, 1), (df, 0)):
        np.testing.assert_allclose(x.sum(-1), total, rtol=0, atol=1e-9)
    fields = control_fields(label) if special else scene_fields(n)
    camera = unpack(replay(catalog, fields, f, df), pixels=n)
    error = peak_error(np.stack([w, dw]), camera)
    np.testing.assert_array_less(error, 1e-9)
    keys = ("size", "angles", "order", "ray_count", "jax", "backend", "iterations", "balance", "coverage")
    record = {key: meta[key] for key in keys}
    record.update(grouped=grouped, sha256=sha256(path.read_bytes()).hexdigest(),
                  replay_max=float(error.max()), first_s=meta["case_seconds"]["first_s"],
                  compile_s=meta["case_seconds"]["compile_s"])
    return np.stack([w, dw]), f, df, record


def spatial_path(parent, split, changed_gas, native):
    """Signed contributions at the pixel of largest normalized net change."""
    components = np.diff([parent, split, changed_gas, native], axis=0)
    norm = np.max(np.abs(parent), axis=(-2, -1), keepdims=True)
    total = (native - parent) / norm
    scaled = components / norm
    np.testing.assert_allclose(scaled.sum(axis=0), total, atol=1e-14, rtol=1e-13)
    rows = {}
    for i, key in enumerate(("w", "dw")):
        index = np.unravel_index(np.abs(total[i]).argmax(), total[i].shape)
        rows[key] = dict(index=list(map(int, index)), net=float(total[i][index]),
                         signed=scaled[(slice(None), i, *index)].tolist(),
                         max_abs=np.abs(scaled[:, i]).max(axis=(1, 2, 3, 4)).tolist())
    return rows


def homogeneous(angles, order, continuum, *, cycle=False):
    """Homogeneous cube. Separate angular and spatial errors at side depth 40."""
    rays, weights = rule(angles)
    if cycle:
        rays = rays[:, [1, 2, 0]]
    exact = weights @ directional_volume(rays, 40)
    # Stream explicit paths by direction to bound host memory.
    approx = np.zeros(2)
    for d, weight in zip(rays, weights, strict=True):
        _, p, paths = paths_for((8,) * 3, (1 / 8,) * 3, d[None], [1.], order)
        approx += weight * ray_average(40, paths.length, p, np.full(512, 1 / 512))
    return dict(angular=((exact - continuum) / continuum).tolist(),
                spatial=((approx - exact) / continuum).tolist())


def summarize(catalog, directory):
    crop_hash = sha256(CATS_CROP.read_bytes()).hexdigest()
    runs = {key: read_case(directory, key, catalog, crop_hash) for key in CASES}
    records = {key: run[3] for key, run in runs.items()}
    maps = {key: np.stack([area_average(x, 4) for x in run[0]]) for key, run in runs.items()}

    # Cyclic coordinates preserve the camera's cyclic ordering of sky axes.
    images, f, df, _ = runs["native"]
    joint = runs["joint"]
    covariance = [float(peak_error(images[:, [1, 2, 0]], joint[0]).max())]
    for ref, value in ((f, joint[1]), (df, joint[2])):
        delta = value - ref.transpose(1, 2, 0, 3)
        covariance.append(float(np.max(np.abs(delta)) / np.max(np.abs(ref))))
    if not np.all(np.isfinite(covariance)) or max(covariance) >= 1e-9:
        raise ValueError(f"Joint rotation failed: {covariance}")

    _, f, df, _ = runs["parent"]
    frozen = unpack(replay(catalog, split_fields(), subdivide(f), subdivide(df)))
    error = peak_error(maps["parent"], frozen)
    np.testing.assert_array_less(error, 1e-12)
    _, f, df, _ = runs["split"]
    changed_gas = unpack(replay(catalog, scene_fields(8), f, df))

    # Compare the two spatial increments with a single denominator per map.
    interaction = peak_error(maps["few"], maps["fine"] - maps["fine_center"] + maps["few_center"])
    changes = {}
    for a, b in (("parent", "native"), ("parent", "split"), ("split", "native"),
                 ("few", "native"), ("native", "azimuth"), ("native", "cycle"),
                 ("center", "native"), ("native", "higher"), ("few_center", "fine_center"),
                 ("few", "fine"), ("fine_center", "fine"), ("few_center", "few")):
        first, last = maps[a], maps[b]
        metrics = compare(first[0], last[0], first[1], last[1], anchor=maps["parent"][0])
        changes[f"{a}_to_{b}"] = [metrics[k] for k in
                                 ("max_mean_relative", "max_bright_p95_relative", "max_response_relative")]
    continuum = np.array(control()["side_depths"]["40"]["continuum"])
    absorber = {label: homogeneous(*CASES[label][1:3], continuum, cycle=label == "cycle")
                for label in ("few", "native", "cycle", "azimuth", "center", "higher")}
    return dict(crop_sha256=crop_hash, catalog_sha256=CO_CATALOG_SHA256, cases=records,
                changes_mean_p95_response=changes, frozen_split_max=float(error.max()),
                spatial_path=spatial_path(maps["parent"], maps["split"], changed_gas, maps["native"]),
                spatial_chord_interaction=interaction.max(axis=(1, 2)).tolist(),
                joint_maps_f_df=covariance, continuum=continuum.tolist(), absorber=absorber)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=("split", "cycle", "joint", "report"))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 molecular catalog")
    if args.action == "report":
        report = summarize(catalog, args.directory)
        (args.directory / "refinement.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        solve(catalog, args.action, args.directory)


if __name__ == "__main__":
    main()
