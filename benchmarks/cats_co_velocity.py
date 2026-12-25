"""M23 diagnostics for averaging velocity structure along and across rays.

Pure NumPy reference experiments. The input velocity distribution is known.
The experiments use frozen population fields or prescribed LTE populations.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.constants import k

from examples.cats_data import CELL_LENGTH, HYDROGEN_MASS, load_crop
from .cats_co_camera import VELOCITY, _boundary, _lte_opacity, _planck, _ray_columns, replay
from .cats_co_depth import options
from .cats_co_depth_report import material, populations
from .cats_co_metrics import compare
from .cats_co_p0_report import METRICS, load
from .cats_co_spatial import peak_error, unpack
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


CROP64 = "7e072e22bbb618dd691c70702c4ff34ab997839708e7dfe1fd6ab7a43b5f7f86"
ORDERS = (2, 4, 6, 8, 12, 16)


def velocity_rule(mass, u, order):
    """Gauss quadrature of a positive discrete velocity measure on the last axis.

    Lanczos on diag(u) with initial vector sqrt(mass / total) constructs the
    Jacobi matrix. In exact arithmetic the rule preserves moments 0..2K-1.
    Require full rank for the selected K in this benchmark.
    """
    total = mass.sum(axis=-1, keepdims=True)
    q = np.sqrt(mass / total)
    previous = 0.
    matrix = np.zeros((*u.shape[:-1], order, order))
    for i in range(order):
        r = q * u - previous
        a = (r * q).sum(axis=-1)
        matrix[..., i, i] = a
        if i + 1 == order:
            break
        r -= q * a[..., None]
        b = np.linalg.norm(r, axis=-1)
        if np.any(b <= 0):
            raise ValueError("too few distinct velocities for the requested order")
        matrix[..., i, i+1] = matrix[..., i+1, i] = b
        previous = q * b[..., None]
        q = r / b[..., None]
    nodes, vectors = np.linalg.eigh(matrix)
    weights = total * vectors[..., 0, :]**2
    # Check moments on a dimensionless interval to avoid powers of SI speeds.
    scale = np.abs(u).max(axis=-1, keepdims=True)
    a, b = u / scale, nodes / scale
    for j in range(2 * order):
        error = ((mass * a**j).sum(axis=-1) - (weights * b**j).sum(axis=-1)) / total[..., 0]
        np.testing.assert_array_less(np.abs(error), 1e-10)
    return weights, nodes


def profile(mass, velocity, sigma):
    """H2 column per velocity. The last axis of the input indexes components."""
    result = np.zeros((*mass.shape[:-1], VELOCITY.size))
    width = np.broadcast_to(sigma, mass.shape)
    for i in range(mass.shape[-1]):
        w = width[..., i, None]
        result += mass[..., i, None] * np.exp(-.5 * ((VELOCITY + velocity[..., i, None]) / w)**2) / w
    return result * (CELL_LENGTH / (2.8 * HYDROGEN_MASS * np.sqrt(2 * np.pi)))


def gaussian(mass, velocity, variance, block, transverse):
    """Moments along the last axis and optionally across a block of sky rays."""
    n = mass.shape[0] // transverse
    shape = (n, transverse, n, transverse, mass.shape[-1] // block, block)

    def mean(values):
        return values.reshape(shape).mean(axis=(1, 3, 5))

    density = mean(mass)
    bulk = mean(mass * velocity) / density
    shifts = velocity.reshape(shape) - bulk[:, None, :, None, :, None]
    subgrid = mean(mass * (variance + shifts.reshape(mass.shape)**2)) / density
    return density, bulk, subgrid


def metrics(reference, test, anchor):
    changes = compare(reference[0], test[0], reference[1], test[1], anchor=anchor)
    return [float(100 * changes[key]) for key in METRICS]


def load_cats64(path):
    with np.load(path, allow_pickle=False) as raw:
        digest = sha256()
        for key in ("density", "velocity", "magnetic_field"):
            digest.update(raw[key].astype("<f4").tobytes())
    if digest.hexdigest() != CROP64:
        raise ValueError("expected the centered native 64³ CATS crop")
    return load_crop(path)


def lte(catalog, path):
    density, _, velocity = load_cats64(path)
    sigma = np.sqrt(k * 10. / catalog.mass_kg + 85.**2)
    nu = catalog.frequency_hz[:2]
    contrast = _planck(nu, 10.)[:, None] - _boundary(nu)
    opacity = _lte_opacity(catalog)
    maps, spectra, peaks = {}, {}, []

    def radiation(column):
        tau = opacity[:, None, None, None] * column
        lines = np.stack([-np.expm1(-tau), tau * np.exp(-tau)]) * contrast[:, None, None, :]
        return lines

    for axis in range(3):
        axes = ((axis + 1) % 3, (axis + 2) % 3, axis)
        mass = density.transpose(axes)
        u = velocity[..., axis].transpose(axes)
        exact = profile(mass, u, sigma)
        peaks.append((opacity * exact.max()).tolist())
        native = radiation(exact)

        def add(name, values):
            integrated = np.trapezoid(values, VELOCITY, axis=-1)
            width = values.shape[-2] // 16
            maps.setdefault(name, []).append(integrated.reshape(2, 2, 16, width, 16, width).mean(axis=(3, 5)))
            if name.startswith("nodes"):
                # Compare the full native sky, no averaging in space or velocity.
                axes = (2, 3, 4)
                err = np.abs(values - native).max(axis=axes) / np.abs(native).max(axis=axes)
                spectra.setdefault(name, []).append(err)

        add("native", native)
        for block in (2, 4):
            for side in (block, 1):
                m, v, var = gaussian(mass, u, 0., block, side)
                label = "voxel" if side == block else "column"
                add(f"{label}_{64//block}", radiation(profile(m * block, v, np.sqrt(sigma**2 + var))))
            b = 64 // block
            merged = exact.reshape(b, block, b, block, -1).mean(axis=(1, 3))
            add(f"mean_tau_{b}", radiation(merged))
            # Jensen inequality for a constant source above the incident background.
            avg = native[0].reshape(2, b, block, b, block, -1).mean(axis=(2, 4))
            np.testing.assert_array_less(avg - radiation(merged)[0], np.max(native[0]) * 1e-12)
        for order in ORDERS:
            weights, nodes = velocity_rule(mass, u, order)
            add(f"nodes_{order}", radiation(profile(weights, nodes, sigma)))

    reference = np.stack(maps.pop("native"), axis=1)
    return dict(crop_sha256=CROP64, peak_tau=peaks,
                errors_percent={key: metrics(reference, np.stack(values, axis=1), reference[0])
                                for key, values in maps.items()},
                native_cube_peak_errors_percent={key: (100 * np.max(values, axis=(0, 2))).tolist()
                                                  for key, values in spectra.items()})


def average_profiles(values, block, transverse):
    """Average a depth group of profiles at fixed sky or across a sky block."""
    n, _, _, channels = values.shape
    shape = (n // block, block, n // transverse, transverse, n // transverse, transverse, channels)
    means = values.reshape(shape).mean(axis=(1, 3, 5))
    return means.repeat(block, axis=0).repeat(transverse, axis=1).repeat(transverse, axis=2)


def frozen_profiles(catalog, coarse, fine, depth_block, axis):
    """Replace the profile only. Keep the same fine grid and ordered population fields."""
    exact = _ray_columns(catalog, fine, axis)
    sky = ((axis + 1) % 3, (axis + 2) % 3, axis)
    rho = fine["density"].transpose(sky)
    velocity = fine["velocity"][..., axis].transpose(sky)
    variance = fine["velocity_variance_m2_s2"][..., axis].transpose(sky)
    m, u, var = gaussian(rho, velocity, variance, depth_block, 1)
    sigma = np.sqrt(k * 10. / catalog.mass_kg + 85.**2 + var)
    col = (m[..., None] / (sigma[..., None] * np.sqrt(2 * np.pi)) *
           np.exp(-.5 * ((VELOCITY + u[..., None]) / sigma[..., None])**2))
    col *= fine["cell_size_m"] / (2.8 * HYDROGEN_MASS)
    return {
        "voxel_gaussian": _ray_columns(catalog, coarse, axis),
        "voxel_mixture": average_profiles(exact, depth_block, depth_block),
        "column_gaussian": col.transpose(2, 0, 1, 3).repeat(depth_block, axis=0),
        "column_mixture": average_profiles(exact, depth_block, 1),
        "fine_profile": exact,
    }


def frozen(catalog, directory):
    result = {}
    for model in ("cats", "smooth"):
        anchor, _ = load(directory, model, "central", rule=options("central")["rule"])
        entries = {}
        for size in (4, 8, 16):
            case = f"gas{size}"
            data, info = load(directory, model, case, rule=options(case)["rule"])
            if info["uniform_material"] != size or info["backend"] != "cpu":
                raise ValueError("expected the M23 CPU fixed-lattice experiment")
            f, df = populations(directory / f"{model}-{case}.npz", data)
            entries[size] = (material(model, size), f, df, np.stack([data["w"], data["dw"]]))
        result[model] = {}
        for old, new in ((4, 8), (8, 16)):
            coarse, f, df, original = entries[old]
            fine, _, _, reference = entries[new]
            profiles = [frozen_profiles(catalog, coarse, fine, 16 // old, axis) for axis in range(3)]
            errors = {}
            for name in profiles[0]:
                replayed = unpack(replay(catalog, coarse, f, df,
                                         profile_at_axis=lambda axis: profiles[axis][name]))
                if name == "voxel_gaussian":
                    np.testing.assert_array_less(peak_error(original, replayed), 1e-10)
                errors[name] = metrics(reference, replayed, anchor["w"])
            result[model][f"{old}_to_{new}"] = errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path, required=True, help="native centered 64³ CATS crop")
    parser.add_argument("--depth-dir", type=Path, required=True, help="M23 central and gas NPZ archives")
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 catalog")
    result = dict(
        catalog=source, velocity_samples=VELOCITY.tolist(),
        los=["-x", "-y", "-z"], lines=["CO(1-0)", "CO(2-1)"],
        metrics_percent=["max_mean_relative", "max_bright_p95_relative", "max_tangent_peak_relative"],
        lte_cube_metrics_percent=["max_intensity_peak_relative", "max_tangent_peak_relative"],
        frozen_population_replay=frozen(catalog, args.depth_dir),
        lte_native_64=lte(catalog, args.crop),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
