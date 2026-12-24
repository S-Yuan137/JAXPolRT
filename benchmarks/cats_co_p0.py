"""M23 fixed-material CO experiment. See cats_co_p0.md for the comparison protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k

from examples.cats_co_scene import scene_fields
from examples.cats_data import CATS_CROP, HYDROGEN_MASS
from jaxpolrt import population_line_coefficients, render_gaussian_spectrum
from jaxpolrt.nonlocal_cartesian import solve_nonlocal_cartesian

from .cats_co_camera import _lte_opacity
from .cats_co_p0_grid import paths_for
from .cats_co_tiled_camera import tiled_integral
from .nonlocal_cartesian import Cloud, CO_CATALOG_SHA256, co_catalog, jax_inputs


# Fixed, non-fitted controls. Reference cuts do not use the opacity predictor.
METHODS = {
    "central": (1, ()), "quadrature": (4, ()),
    "surface": (1, None), "combined": (4, None),
    "volume_check": (12, ()), "surface_check": (12, None),
    "ref8": (8, (1/8, 3/8)), "ref10": (8, (1/32, 1/8, 3/8)),
}


def mesh(catalog, fields, cuts, *, optical_depths=None):
    """Prepare fixed face positions in parent-cell units, outside differentiation."""
    knots = np.array([1.]) if optical_depths is None else np.asarray(optical_depths, dtype=float)
    if optical_depths is not None:
        if (cuts is not None or knots.ndim != 1 or not knots.size or not np.isfinite(knots).all()
                or not np.all(knots > 0) or not np.all(np.diff(knots) > 0)):
            raise ValueError("use increasing positive optical depths instead of fractional cuts")
    edges, depths = [], []
    for axis in range(3):
        sigma = np.sqrt(k * fields["gas_temperature_k"] / catalog.mass_kg
                        + 85.**2 + fields["velocity_variance_m2_s2"][..., axis])
        column = fields["density"] * fields["cell_size_m"] / (2.8 * HYDROGEN_MASS)
        tau = column * _lte_opacity(catalog)[1] / (np.sqrt(2 * np.pi) * sigma)
        faces = np.moveaxis(tau, axis, 0)[[0, -1]].max(axis=(1, 2))
        depths.append(faces.tolist())
        positions = list(range(5))
        for face, peak in enumerate(faces):
            # Freeze the face predictor at the nominal abundance. Without an
            # explicit ladder, use the original single unit-depth split.
            fractions = cuts
            if cuts is None:
                fractions = knots[knots < peak] / peak if peak > 2 else []
            positions.extend(4 - x if face else x for x in fractions)
        edges.append(np.sort(positions))
    return edges, depths


def geometry(edges, order, cell_size_m, *, compact=False, material_size=4):
    """Grid in 4³ aperture units. Input lookup and camera averaging may differ."""
    directions, weights, paths = paths_for(edges, order, compact=compact)
    sizes = tuple(np.diff(e) for e in edges)
    pixels = tuple(np.floor(e[:-1]).astype(np.int32) for e in edges)
    average = tuple(np.eye(4)[:, index] * width for index, width in zip(pixels, sizes))
    # A transfer cell must lie entirely within one material cell. Never
    # interpolate across a material boundary or average an optical depth.
    if any(not np.isin(np.linspace(0., 4., material_size + 1), e).all() for e in edges):
        raise ValueError("transport grid must include all material faces")
    parents = tuple(np.floor(e[:-1] * (material_size / 4)).astype(np.int32) for e in edges)
    for matrix in average:
        np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=2e-15, rtol=0)
    lengths = tuple(dx * cell_size_m for dx in sizes)
    return (directions, weights, paths._replace(length=paths.length * cell_size_m),
            parents, lengths, average)


def camera(catalog, scene, molecules, sigma, f, lengths, average, *, ray_batch_size=None):
    """All views, CO(1-0) and CO(2-1). Average emerging W over the original pixels."""
    nu = jnp.asarray(catalog.frequency_hz[:2])
    opacity, emissivity = population_line_coefficients(
        molecules[..., None] * f[..., :2], molecules[..., None] * f[..., 1:3],
        catalog.weights[1:3] / catalog.weights[:2], nu, catalog.einstein_a_s[:2],
    )
    # Render in velocity offsets. Integrated coefficients gain the Jacobian c/nu.
    opacity, emissivity = (x * (c / nu) for x in (opacity, emissivity))
    v = jnp.linspace(-2000., 2000., 129)
    frequency = nu * (1 - v[:, None] / c)
    bath = (2 * h * frequency**3 / c**2 / jnp.expm1(h * frequency / (k * 2.725)))[:, :, None, None]
    maps = []
    for axis in range(3):
        x, y = (axis + 1) % 3, (axis + 2) % 3
        order = (x, y, axis)
        width = jnp.sqrt(sigma**2 + scene.variance_m2_s2[..., axis])
        inputs = (scene.velocity_m_s[..., axis].transpose(order), width.transpose(order),
                  opacity.transpose(3, *order), emissivity.transpose(3, *order), lengths[axis])
        if ray_batch_size is None:
            intensity = render_gaussian_spectrum(-v, *inputs, intensity_in=bath)
            w = jnp.trapezoid(intensity - bath, v, axis=0)
        else:
            w = tiled_integral(v, *inputs, bath, ray_batch_size=ray_batch_size)
        maps.append(jnp.einsum("ix,lxy,jy->lij", average[x], w, average[y],
                               precision=jax.lax.Precision.HIGHEST))
    return jnp.stack(maps)


def forward(catalog, scale, fields, grid, *, keep_layers=False, camera_batch=None, krylov_restart=None):
    directions, weights, paths, parents, lengths, average = grid
    indices = jnp.ix_(*parents)
    density, temperature, velocity, variance = (fields[key][indices] for key in (
        "density", "gas_temperature_k", "velocity", "velocity_variance_m2_s2"))
    scene = Cloud(lengths, density / (2.8 * HYDROGEN_MASS), 1e-4 * scale,
                  temperature, velocity, 85., variance)
    down, molecules, sigma = jax_inputs(catalog, scene)
    result = solve_nonlocal_cartesian(
        catalog.energies_k, catalog.weights, catalog.upper, catalog.lower, catalog.frequency_hz,
        catalog.einstein_a_s, down, molecules, sigma, temperature,
        velocity_m_s=velocity, velocity_variance_m2_s2=variance, channel_velocity_m_s=jnp.linspace(-2100., 2100., 65),
        directions=directions, angle_weights=weights, paths=paths,
        ray_batch_size=64, spectral_batch_size=128, linear_max_iterations=48, krylov_restart=krylov_restart,
    )
    w = camera(catalog, scene, molecules, sigma, result.fractions, lengths, average, ray_batch_size=camera_batch)
    # Volume-average populations over each parent for comparisons between meshes.
    pop = jnp.einsum("ix,jy,kz,xyzl->ijkl", *average, result.fractions, precision=jax.lax.Precision.HIGHEST)
    diag = (result.converged, result.iterations, result.relative_balance_error.max(),
            result.minimum_profile_coverage, result.maximum_profile_coverage)
    values = (w, pop, result.fractions) if keep_layers else (w, pop)
    return values, diag


def _memory():
    # Peak process memory, including compilation, on the Linux benchmark host.
    path = Path("/proc/self/status")
    if path.is_file():
        for row in path.read_text().splitlines():
            if row.startswith("VmHWM:"):
                return int(row.split()[1]) * 1024
    return None


def run(catalog_path, output, model, method, repeats=3, *, verify=False, rule=None,
        optical_depths=None, compact=False, response_only=None, uniform_material=None):
    catalog, source = co_catalog(catalog_path, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 CO catalog")
    order, cuts = METHODS[method] if rule is None else rule
    size = 4 if uniform_material is None else uniform_material
    fields = scene_fields(size, model=model)
    start = perf_counter()
    if uniform_material is None:
        edges, tau = mesh(catalog, fields, cuts, optical_depths=optical_depths)
    else:
        if cuts != () or optical_depths is not None:
            raise ValueError("uniform material controls require an uncut 16³ grid")
        edges, tau = (np.linspace(0., 4., 17),) * 3, None
    grid = geometry(edges, order, fields.pop("cell_size_m") * (size / 4),
                    compact=compact, material_size=size)
    keep_layers = optical_depths is not None or uniform_material is not None
    metadata = dict(model=model, method=method, jax=jax.__version__, backend=jax.default_backend(),
                    device=jax.devices()[0].device_kind, catalog_sha256=CO_CATALOG_SHA256,
                    cats_sha256=sha256(CATS_CROP.read_bytes()).hexdigest(),
                    edges=[x.tolist() for x in edges], face_tau=tau, chords=order,
                    grid_bytes=sum(x.nbytes for x in jax.tree.leaves(grid)), geometry_s=perf_counter() - start)
    if uniform_material is not None:
        metadata["uniform_material"] = size
    if compact:
        paths = grid[2]
        copies = len(edges[0]) - 1
        metadata["full_grid_bytes"] = (metadata["grid_bytes"] - paths.stride.nbytes
                                       + (copies - 1) * (paths.cell_index.nbytes + paths.length.nbytes))
    if optical_depths is not None:
        metadata["optical_depths"] = optical_depths
    args = jax.block_until_ready(jax.device_put((np.float64(1), fields, grid)))

    def prediction(s, material, geometry):
        return forward(catalog, s, material, geometry, keep_layers=keep_layers)

    def response(s, material, geometry):
        return jax.jvp(lambda a: prediction(a, material, geometry), (s,), (jnp.ones_like(s),), has_aux=True)

    def measure(fn, count):
        start = perf_counter()
        lowered = jax.jit(fn).lower(*args)
        traced = perf_counter()
        compiled = lowered.compile()
        ready = perf_counter()
        samples = []
        for _ in range(count + 1):
            t = perf_counter()
            result = jax.block_until_ready(compiled(*args))
            samples.append(perf_counter() - t)
        memory = compiled.memory_analysis()
        info = dict(lower_s=traced - start, compile_s=ready - traced, first_s=samples[0], warm_s=samples[1:],
                    temp_bytes=None if memory is None else memory.temp_size_in_bytes)
        return compiled, jax.device_get(result), info

    print(model, method, "starting", metadata["grid_bytes"], flush=True)
    if response_only is None:
        response_only = method.startswith("ref") or method.endswith("_check")
    if not response_only or verify:
        primal, ((w0, f0, *_), primal_diag), metadata["forward"] = measure(prediction, repeats)
        if not primal_diag[0]:
            raise RuntimeError(f"Unconverged forward {primal_diag}")
    _, (values, tangents, diag), metadata["forward_jvp"] = measure(response, 0 if response_only else repeats)
    w, f = values[:2]
    dw, df = tangents[:2]
    layers = dict(children=values[2], dchildren=tangents[2]) if keep_layers else {}
    if not diag[0] or not all(np.isfinite(x).all() for x in (*values, *tangents)):
        raise RuntimeError(f"Unconverged solve or invalid response {diag}")
    metadata.update(max_rss_bytes=_memory(), iterations=int(diag[1]), balance=float(diag[2]),
                    coverage=[float(diag[3]), float(diag[4])])
    if not response_only or verify:
        for first, second in ((w0, w), (f0, f)):
            np.testing.assert_allclose(first, second, rtol=1e-10, atol=0)
    if verify:
        errors = []
        for step in (0.002, 0.001):
            def shifted(a):
                (value, pop, *_), diagnostics = jax.device_get(primal(np.float64(1 + a), *args[1:]))
                if not diagnostics[0]:
                    raise RuntimeError("Failed perturbed solve")
                return value, pop
            plus, minus = shifted(step), shifted(-step)
            diff = [(x - y) / (2 * step) for x, y in zip(plus, minus)]
            err_w = np.max(abs(dw - diff[0]), axis=(-2, -1)) / np.max(abs(dw), axis=(-2, -1))
            errors.append([float(err_w.max()), float(np.max(abs(df - diff[1])) / np.max(abs(df)))])
        metadata["fd_max_relative_w_population"] = errors
        if not np.max(errors) < 1e-5:
            raise RuntimeError(f"Derivative check failed {errors}")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{model}-{method}.npz", w=w, dw=dw, f=f, df=df, meta=json.dumps(metadata),
                        **layers)
    print(model, method, "completed", metadata["iterations"], metadata["balance"],
          metadata["forward_jvp"]["first_s"], flush=True)


def check_adjoint(catalog_path, directory, model, *, method="combined", rule=None,
                  optical_depths=None, compact=False):
    """Transpose probe on a signed, dimensionless combination of the six maps."""
    catalog, source = co_catalog(catalog_path, levels=6)
    if source["catalog_sha256"] != CO_CATALOG_SHA256:
        raise ValueError("Expected pinned M23 CO catalog")
    fields = scene_fields(4, model=model)
    order, cuts = METHODS[method] if rule is None else rule
    edges, _ = mesh(catalog, fields, cuts, optical_depths=optical_depths)
    grid = geometry(edges, order, fields.pop("cell_size_m"), compact=compact)
    with np.load(directory / f"{model}-{method}.npz", allow_pickle=False) as data:
        w, dw = data["w"], data["dw"]
    cotangent = np.linspace(-0.5, 1., w.size).reshape(w.shape) / (w.size * np.max(abs(w)))

    def functional(scale, material, geometry, probe):
        (maps, _), _diag = forward(catalog, scale, material, geometry)
        return jnp.sum(maps * probe)

    args = jax.block_until_ready(jax.device_put((np.float64(1), fields, grid, cotangent)))
    lowered = jax.jit(jax.value_and_grad(functional)).lower(*args)
    start = perf_counter()
    compiled = lowered.compile()
    ready = perf_counter()
    value, derivative = jax.block_until_ready(compiled(*args))
    first = perf_counter() - ready
    memory = compiled.memory_analysis()
    np.testing.assert_allclose(value, np.sum(w * cotangent), rtol=1e-9, atol=0)
    expected = float(np.sum(dw * cotangent))
    if not np.isfinite(expected) or expected == 0:
        raise RuntimeError("Degenerate transpose probe")
    error = abs(float(derivative) - expected) / abs(expected)
    if not error < 1e-7:
        raise RuntimeError(f"Invalid {method} adjoint: {error}")
    info = dict(model=model, jax=jax.__version__, backend=jax.default_backend(), jvp=expected,
                vjp=float(derivative), relative_error=error, method=method, device=jax.devices()[0].device_kind,
                compile_s=ready - start, first_s=first, max_rss_bytes=_memory(),
                temp_bytes=None if memory is None else memory.temp_size_in_bytes)
    print(info)
    prefix = model if method == "combined" else f"{model}-{method}"
    (directory / f"{prefix}-adjoint.json").write_text(json.dumps(info, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("smooth", "cats"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-p0"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--adjoint", action="store_true", help="check transpose against saved combined case")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("use at least one warm repetition")
    jax.config.update("jax_enable_x64", True)
    if args.adjoint:
        if args.method != "combined":
            parser.error("--adjoint requires --method combined")
        return check_adjoint(args.co_catalog, args.output_dir, args.model)
    run(args.co_catalog, args.output_dir, args.model, args.method, args.repeats,
        verify=args.method in {"central", "surface", "quadrature", "combined"})


if __name__ == "__main__":
    main()
