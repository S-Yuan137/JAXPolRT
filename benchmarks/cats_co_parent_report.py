"""Audit projected CO balances with explicit chords and independent NumPy rates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import exprel

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP, HYDROGEN_MASS
from . import nonlocal_cartesian as ref
from .cats_co_camera import replay
from .cats_co_metrics import area_average
from .cats_co_oblique import rule
from .cats_co_oblique_grid import paths_for
from .cats_co_refinement import subdivide
from .cats_co_spatial import peak_error, unpack


def audit(catalog, gas, f, angles):
    """Sum full child flows, without target-source elimination or rate scaling."""
    shape = gas["density"].shape
    dx = np.full(3, gas["cell_size_m"])
    scene = ref.Cloud(dx, gas["density"] / (2.8 * HYDROGEN_MASS), 1e-4, gas["gas_temperature_k"],
                      gas["velocity"], np.full(shape, 85.), gas["velocity_variance_m2_s2"])
    fractions = subdivide(f).reshape(-1, f.shape[-1])
    upper, lower = catalog.upper, catalog.lower
    ratio = catalog.weights[upper] / catalog.weights[lower]
    difference = fractions[:, lower] * ratio - fractions[:, upper]
    source = fractions[:, upper] / difference
    alpha = ref.line_strength(catalog, scene) * difference
    directions, weights, paths = paths_for(shape, dx, *rule(angles), 2)
    channels = np.linspace(-2100., 2100., 65)
    mean = np.zeros_like(alpha)
    for direction, weight, indices, lengths in zip(directions, weights, paths.cell_index, paths.length, strict=True):
        profile = ref.profiles(catalog, scene, channels, direction[None])[0]
        opacity = alpha[..., None] * profile[:, None, :]
        light = ref.background(catalog)[None, :, None]
        for i in range(lengths.shape[1] - 1, 0, -1):
            site = indices[:, i]
            depth = opacity[site] * lengths[:, i, None, None]
            light = light * np.exp(-depth) - source[site, :, None] * np.expm1(-depth)
        beta = exprel(-2 * lengths[:, 0, None, None] * opacity)
        local = source[..., None] + (light - source[..., None]) * beta
        p = profile * ref.spectral_weights(channels)
        mean += weight * np.einsum("clv,cv->cl", local, p / p.sum(axis=1, keepdims=True))
    rates = ref.collision_rates(catalog, scene)
    rates[:, upper, lower] += catalog.einstein_a_s * (1 + mean)
    rates[:, lower, upper] += catalog.einstein_a_s * ratio * mean
    incoming = np.einsum("ci,cij->cj", fractions, rates)
    outgoing = fractions * rates.sum(axis=-1)
    imbalance = incoming - outgoing
    turnover = incoming + outgoing

    def total(x):
        return (x * scene.hydrogen_m3.ravel()[:, None]).reshape((4, 2) * 3 + (-1,)).sum(axis=(1, 3, 5))

    return dict(parent=float(np.max(np.abs(total(imbalance)) / total(turnover))),
                child=float(np.max(np.abs(imbalance) / turnover)))


def report(catalog, directory, angles):
    gas = scene_fields(8)
    result, maps = {}, {}
    for mode in ("coarse", "projected", "fine"):
        path = directory / f"{mode}-{angles}.npz"
        with np.load(path) as archive:
            meta = json.loads(str(archive["meta"]))
            result[mode] = dict(metadata=meta, sha256=sha256(path.read_bytes()).hexdigest())
            if (meta["angles"] != angles or meta["mode"] != mode or meta["catalog_sha256"] != ref.CO_CATALOG_SHA256
                    or meta["crop_sha256"] != sha256(CATS_CROP.read_bytes()).hexdigest()):
                raise ValueError(f"Incompatible run {path}")
            maps[mode] = np.stack([area_average(archive[key], 4) for key in ("w", "dw")])
            if mode == "projected":
                tangent, df = archive["dw"], archive["df"]
                flow = audit(catalog, gas, archive["f"], angles)
                np.testing.assert_array_less(flow["parent"], 1e-9)
                result[mode]["flow"] = flow
            if mode == "fine":
                # Even perfect knowledge of parent molecule totals loses
                # depth-dependent excitation. This diagnostic uses the answer.
                def average(x):
                    mass = gas["density"].reshape((4, 2) * 3 + (1,))
                    return ((x.reshape((4, 2) * 3 + (-1,)) * mass).sum(axis=(1, 3, 5))
                            / mass.sum(axis=(1, 3, 5)))

                frozen = [subdivide(average(archive[key])) for key in ("f", "df")]
                maps["averaged"] = unpack(replay(catalog, gas, *frozen))
    path = directory / f"fd-{angles}.npz"
    with np.load(path) as archive:
        endpoints = json.loads(str(archive["meta"]))
        result["fd"] = dict(metadata=endpoints, sha256=sha256(path.read_bytes()).hexdigest())
        np.testing.assert_allclose([x["scale"] for x in endpoints], [1.002, .998, 1.001, .999])
        for h in (.002, .001):
            dw_error = peak_error(tangent, archive[f"dw_{h}"])
            df_error = np.max(np.abs(df - archive[f"df_{h}"])) / np.max(np.abs(df))
            result["fd"][str(h)] = [float(dw_error.max()), float(df_error)]
            np.testing.assert_array_less(result["fd"][str(h)], 1e-5)
    result["errors"] = {name: peak_error(maps["fine"], value).tolist()
                        for name, value in maps.items() if name != "fine"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--angles", type=int, choices=(4, 16), default=4)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    args = parser.parse_args()
    catalog, source = ref.co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != ref.CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 molecular catalog")
    values = report(catalog, args.directory, args.angles)
    (args.directory / f"parent-{args.angles}.json").write_text(json.dumps(values, allow_nan=False, indent=2) + "\n")
