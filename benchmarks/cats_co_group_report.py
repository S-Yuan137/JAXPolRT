"""CPU or CUDA audit of M23 ordered transfer and velocity compression."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k

from examples.cats_data import CELL_LENGTH, HYDROGEN_MASS
from jaxpolrt import render_gaussian_spectrum
from .cats_co_camera import VELOCITY, _boundary, _planck, _prefactor
from .cats_co_depth import options
from .cats_co_depth_report import material, populations
from .cats_co_memory import measure
from .cats_co_p0_report import load
from .cats_co_velocity import CROP64, load_cats64, profile, velocity_rule
from .cats_co_velocity_groups import attenuation_bounds, render_velocity_groups, spectrum_bounds
from .nonlocal_cartesian import CO_CATALOG_SHA256, co_catalog


INTERVAL = (.5, 2.)
TARGET = (.01, .03)
SAMPLES = (.5, 1., 2.)


def relative_max(error, reference, *, axes):
    peak = np.max(np.abs(reference), axis=axes)
    error = np.asarray(error)
    if np.any(peak <= 0) or not all(np.isfinite(a).all() for a in (peak, error)):
        raise ValueError("nonfinite comparison or zero-signal reference")
    return np.abs(error).max(axis=axes) / peak


def resident(*inputs):
    return jax.block_until_ready(jax.device_put(inputs))


def reference_spectrum(depth, source, bath, scale):
    """Ordered NumPy contrast and analytic abundance tangent, with stable expm1."""
    contrast, tangent = 0., 0.
    for t, b in zip(np.moveaxis(depth, -2, 0), np.moveaxis(source, -1, 0), strict=True):
        emission = b[..., None] - bath
        transmission = np.exp(-scale * t)
        local = -np.expm1(-scale * t)
        tangent = transmission * (tangent + t * (emission - contrast))
        contrast = transmission * contrast + local * emission
    return np.stack([contrast, tangent])


def setup(catalog, temperatures, density, velocity, axis):
    """Density and LOS velocity along each full ray, grouped into fixed-depth layers."""
    g = len(temperatures)
    axes = ((axis + 1) % 3, (axis + 2) % 3, axis)
    shape = (64, 64, g, 64 // g)
    mass = density.transpose(axes).reshape(shape)
    speed = velocity[..., axis].transpose(axes).reshape(shape)
    temp = np.asarray(temperatures)
    sigma = np.sqrt(k * temp / catalog.mass_kg + 85.**2)
    energy_k = np.r_[0., np.cumsum(h * catalog.frequency_hz / k)]
    levels = catalog.weights * np.exp(-energy_k / temp[:, None])
    levels /= levels.sum(axis=-1, keepdims=True)
    delta = catalog.weights[1:3] / catalog.weights[:2] * levels[:, :2] - levels[:, 1:3]
    alpha = (delta * _prefactor(catalog)).T
    source = _planck(catalog.frequency_hz[:2, None], temp)[..., None, None, :]
    bath = _boundary(catalog.frequency_hz[:2])[:, None, None, :]
    return mass, speed, sigma, alpha, source, bath


def prepare(catalog, density, velocity, temperatures):
    """Select one static node count certified on the full discrete CATS ray set."""
    groups = len(temperatures)
    nodes = 64 // groups
    orders = (4, 6, 8, 12, 16, 24, 32, nodes)
    orders = sorted(set(k for k in orders if k <= nodes))
    setups = [setup(catalog, temperatures, density, velocity, axis) for axis in range(3)]

    def depths(mass, speed, sigma, alpha):
        return alpha[:, None, None, :, None] * profile(mass, speed, sigma[None, None, :, None])

    refs = [depths(*p[:4]) for p in setups]
    reference = [reference_spectrum(t, p[4], p[5], 1.) for t, p in zip(refs, setups, strict=True)]
    tried = {}
    for count in orders:
        mixtures = [(p[0], p[1]) if count == nodes else velocity_rule(*p[:2], count) for p in setups]
        trial = [depths(*q, *p[2:4]) for q, p in zip(mixtures, setups, strict=True)]
        bounds = [relative_max(spectrum_bounds(t, u, *p[4:], INTERVAL), y, axes=(-3, -2, -1))
                  for t, u, p, y in zip(refs, trial, setups, reference, strict=True)]
        worst = np.max(bounds, axis=(0, 2))
        tried[str(count)] = worst.tolist()
        if np.all(worst <= TARGET):
            return setups, refs, mixtures, trial, tried
    raise AssertionError("full velocity rule must satisfy the interval check")


def lte_profile(catalog, density, velocity, temperatures, repeats):
    start = perf_counter()
    setups, refs, mixtures, trial_depths, tried = prepare(catalog, density, velocity, temperatures)
    setup_s = perf_counter() - start

    def inputs(reduced):
        result = []
        for i, (mass, speed, sigma, alpha, source, bath) in enumerate(setups):
            if reduced:
                mass, speed = mixtures[i]
            area = mass[None] * alpha[:, None, None, :, None] * (CELL_LENGTH / (2.8 * HYDROGEN_MASS))
            result.append((-speed, sigma[None, None, :, None], area, source, bath.transpose(3, 0, 1, 2)))
        return tuple(np.stack(x) for x in zip(*result, strict=True))

    def evaluate(s, grid):
        def predict(a):
            def view(x):
                centers, width, area, src, bg = x
                # Input shapes include two lines through the area and source arrays.
                return render_velocity_groups(jnp.asarray(VELOCITY), centers, width, area, src, bg, a)

            return jax.lax.map(jax.checkpoint(view), grid)
        return jax.jvp(predict, (s,), (jnp.ones_like(s),))

    stats = {}
    for label in ("full", "reduced"):
        depths = refs if label == "full" else trial_depths
        args = resident(np.float64(1), inputs(label == "reduced"))
        run = jax.jit(evaluate)
        unit, record = measure(run, args, repeats)
        for s in SAMPLES:
            values = unit if s == 1. else jax.device_get(run(np.float64(s), args[1]))
            # Device (primal/tangent, view, channel, line, ray x, ray y).
            maps = np.asarray(values).transpose(0, 1, 3, 4, 5, 2)
            reference = np.stack([reference_spectrum(t, *p[4:], s)
                                  for t, p in zip(depths, setups, strict=True)], axis=1)
            check = relative_max(maps - reference, reference, axes=(-3, -2, -1))
            np.testing.assert_array_less(check, 5e-12)
            record[f"ordered_reference_error_s={s:g}"] = np.max(check, axis=(1, 2)).tolist()
            if label == "reduced":
                full = np.stack([reference_spectrum(t, *p[4:], s)
                                 for t, p in zip(refs, setups, strict=True)], axis=1)
                # Per-line maxima of actual errors and analytic bounds measured on the same physical cube.
                actual = relative_max(maps - full, full, axes=(-3, -2, -1))
                record[f"compression_error_s={s:g}"] = np.max(actual, axis=(1, 2)).tolist()
                bound = np.stack([spectrum_bounds(t, u, *p[4:], INTERVAL)
                                  for t, u, p in zip(refs, depths, setups, strict=True)], axis=1)
                allowed = relative_max(bound, full, axes=(-3, -2, -1))
                np.testing.assert_array_less(actual, allowed + 5e-12)
        stats[label] = record
    return dict(group_temperatures_k=temperatures, interval=list(INTERVAL), targets=list(TARGET),
                analytic_interval_bounds=tried, nodes_per_group=mixtures[0][0].shape[-1],
                full_nodes_per_group=setups[0][0].shape[-1],
                prepare_and_certify_s=setup_s,
                maximum_ray_optical_depth=[float(t.sum(axis=-2).max()) for t in refs],
                measurements=stats)


def nonlte_source_trials(catalog, population, field):
    """Hold populations fixed and test source averaging on true non-LTE rays.

    Preserve every cell optical depth. Replace the source within each group
    by one opacity-weighted value, using integrated opacity as the weight.
    Bounds enclose the resulting error over the same abundance interval.
    """
    result = {count: [] for count in (2, 4, 8, 16)}
    rho = field["density"]
    rest = catalog.frequency_hz[:2]
    width = np.sqrt(k * 10. / catalog.mass_kg + 85.**2)
    column = rho * field["cell_size_m"] / (2.8 * HYDROGEN_MASS)
    delta = catalog.weights[1:3] / catalog.weights[:2] * population[..., :2] - population[..., 1:3]
    if np.any(delta <= 0):
        raise ValueError("constant-source assessment requires strictly positive net extinction")
    depth_integrated = column[..., None] * _prefactor(catalog) * delta
    source = (2 * h * rest**3 / c**2) * population[..., 1:3] / delta
    bath = _boundary(rest)[:, None, None, :]
    for axis in range(3):
        order = (3, (axis + 1) % 3, (axis + 2) % 3, axis)
        coeff = depth_integrated.transpose(order)
        src = source.transpose(order)
        u = field["velocity"][..., axis].transpose(order[1:])
        shape = np.exp(-.5 * ((VELOCITY + u[..., None]) / width)**2) / (width * np.sqrt(2 * np.pi))
        depth = coeff[..., None] * shape
        downstream = np.pad(np.flip(np.cumsum(np.flip(depth[..., 1:, :], axis=-2), axis=-2), axis=-2),
                            ((0, 0), (0, 0), (0, 0), (0, 1), (0, 0)))
        transmissions = np.stack(attenuation_bounds(downstream, downstream + depth, INTERVAL))
        ref = reference_spectrum(depth, src, bath, 1.)
        for count in result:
            shape = (*coeff.shape[:-1], -1, count)
            mean = ((coeff * src).reshape(shape).sum(-1) / coeff.reshape(shape).sum(-1)).repeat(count, axis=-1)
            actual = reference_spectrum(depth, mean, bath, 1.)
            error = relative_max(actual - ref, ref, axes=(-3, -2, -1))
            bound = relative_max((transmissions * np.abs(mean - src)[..., None]).sum(axis=-2), ref,
                                 axes=(-3, -2, -1))
            np.testing.assert_array_less(error, bound + 1e-14)
            result[count].append((error, bound))
    return {str(count): dict(error_s1=np.max(values, axis=(0, 3))[0].tolist(),
                             bound_interval=np.max(values, axis=(0, 3))[1].tolist()) for count, values in result.items()}


def nonlte_profile(catalog, directory, repeats):
    """Retain all 16 cells along each ray on saved non-LTE CATS populations."""
    from .cats_co_grouped import render_grouped_gaussian_spectrum

    method = "gas16"
    records, _ = load(directory, "cats", method, rule=options(method)["rule"])
    fractions, tangent = populations(directory / "cats-gas16.npz", records)
    field = material("cats", 16)
    hydrogen = field["density"] / (2.8 * HYDROGEN_MASS)
    width = np.sqrt(k * 10. / catalog.mass_kg + 85.**2)
    rest = catalog.frequency_hz[:2]
    incidence = _boundary(rest).T[..., None, None]
    lengths = np.full(16, field["cell_size_m"])

    def profile(solver, group):
        def predict(scale, population, gas, velocity):
            def view(axis):
                camera_axes = ((axis + 1) % 3, (axis + 2) % 3, axis)
                order = (3, *camera_axes)
                strength = gas[..., None] * _prefactor(catalog)
                alpha = strength * (catalog.weights[1:3] / catalog.weights[:2] * population[..., :2]
                                    - population[..., 1:3])
                emitted = strength * (2 * h * rest**3 / c**2) * population[..., 1:3]
                return solver(VELOCITY, -velocity[..., axis].transpose(camera_axes), width,
                              scale * alpha.transpose(order), scale * emitted.transpose(order),
                              lengths, intensity_in=incidence,
                              **({"depth_group": group} if group else {})) - incidence
            return jnp.stack(tuple(view(axis) for axis in range(3)))

        return predict

    args = resident(np.float64(1.), fractions, tangent, hydrogen, field["velocity"])
    stats = {}
    for group in (None, 4, 8):
        name = "ordered" if group is None else f"group_{group}"
        predict = profile(render_gaussian_spectrum if group is None else render_grouped_gaussian_spectrum, group)

        def forward(s, f, df, gas, v):
            return jax.jvp(lambda s, f: predict(s, f, gas, v), (s, f), (jnp.ones_like(s), df))

        def transpose(s, f, df, gas, v):
            value, pullback = jax.vjp(lambda s, f, v: predict(s, f, gas, v), s, f, v)
            cotangent = jnp.sin(jnp.arange(value.size, dtype=value.dtype) * .013).reshape(value.shape)
            return pullback(cotangent)

        y, primal = measure(forward, args, repeats)
        grad, adjoint = measure(transpose, args, repeats)
        native = np.asarray(y).transpose(0, 1, 3, 4, 5, 2)
        if group is None:
            reference, reference_adjoint = native, grad
        err = relative_max(native - reference, reference, axes=(-3, -2, -1))
        adj_err = [float(relative_max(x - y, y, axes=None)) for x, y in zip(grad, reference_adjoint, strict=True)]
        np.testing.assert_array_less(err, 5e-12)
        np.testing.assert_array_less(adj_err, 5e-11)
        sums = np.trapezoid(native, VELOCITY, axis=-1).reshape(2, 3, 2, 4, 4, 4, 4).mean((4, 6))
        replay = relative_max(sums - np.stack([records["w"], records["dw"]]), sums, axes=(-2, -1))
        np.testing.assert_array_less(replay, 5e-12)
        stats[name] = dict(forward_jvp=primal, adjoint=adjoint, native_peak_error=err.max(axis=(1, 2)).tolist(),
                           vjp_error_scale_f_velocity=adj_err, archive_w_dw_error=replay.max(axis=(1, 2)).tolist())
    return dict(measurements=stats, source_trials=nonlte_source_trials(catalog, fractions, field))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", type=Path)
    parser.add_argument("--depth-dir", type=Path, help="saved native gas16 M23 run")
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeat count required")
    if args.crop is None and args.depth_dir is None:
        parser.error("provide --crop, --depth-dir or both")
    jax.config.update("jax_enable_x64", True)
    catalog, source = co_catalog(args.co_catalog, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 catalog")
    report = dict(jax=jax.__version__, backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                  catalog=source)
    if args.crop is not None:
        density, _, velocity = load_cats64(args.crop)
        report.update(crop_sha256=CROP64, samples=list(SAMPLES), lte={})
        for name, temperatures in (("isothermal", [10.]), ("layered", [7., 15., 12., 6.])):
            print("Running", name, flush=True)
            report["lte"][name] = lte_profile(catalog, density, velocity, temperatures, args.repeats)
    if args.depth_dir is not None:
        print("Running ordered non-LTE camera", flush=True)
        report["nonlte_camera"] = nonlte_profile(catalog, args.depth_dir, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
