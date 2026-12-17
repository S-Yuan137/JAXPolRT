"""Measure compilation, execution and process memory for a forward model and its gradient."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import resource
from statistics import median
from subprocess import run
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import k

from jaxpolrt import (
    cell_center_ray_paths,
    config_from_mapping,
    load_lamda_catalog,
    prepare_forward_camera,
    prepare_line_catalogs,
    prepare_oblique_camera,
    render_forward,
    render_mueller_cartesian,
    render_mueller_emissivity,
    render_rayleigh_cartesian,
    solve_mueller_camera,
    solve_mueller_cartesian,
    solve_nonlocal_slab,
    solve_rayleigh_cartesian,
    solve_rayleigh_slab,
    validate_mueller_table,
)
from aligned_cloud_scaling import product_quadrature
from cuda_regression import allocator_environment
from mueller_cartesian import _table_from_jones
from nonlocal_co import BACKGROUND_K, LEVELS, _angles, _cloud, _jax_collisions, _observable, _perturb
from scattering_decimal_audit import extreme_slab_inputs


_CARTESIAN = ("rayleigh-cartesian", "mueller-cartesian")
_PHASES = ("forward", "gradient")


def _co_objective(catalog):
    cloud = _cloud()
    velocities = np.linspace(-1050.0, 1180.0, 151)
    mu, angular = _angles(4)

    def objective(parameters):
        model = _perturb(cloud, parameters, jnp)
        width = jnp.sqrt(k * model.temperature_k / catalog.mass_kg + model.micro_sigma_m_s**2)
        solution = solve_nonlocal_slab(
            catalog.energies_k, catalog.weights, catalog.upper, catalog.lower,
            catalog.frequency_hz, catalog.einstein_a_s, _jax_collisions(catalog, model),
            model.hydrogen_m3 * model.abundance, model.thickness_m, width, model.temperature_k,
            velocity_m_s=model.velocity_z_m_s, channel_velocity_m_s=velocities,
            mu=mu, angle_weights=angular, background_temperature_k=BACKGROUND_K,
        )
        signal = _observable(solution.emergent_contrast, catalog, velocities, jnp)
        return signal, (solution.converged, jnp.max(solution.relative_balance_error))

    return objective


def _rayleigh_objective():
    mu, weights, length, absorption, scattering, thermal, low, high, direction = extreme_slab_inputs()
    flux_weights = (weights * np.abs(mu))[:, None] * np.array([1.0, 0.4])

    def objective(parameters):
        solution = solve_rayleigh_slab(
            mu, weights, length, absorption, scattering + parameters[0] * direction, thermal,
            incident_low=low, incident_high=high,
        )
        return jnp.vdot(solution.emergent, flux_weights), (solution.converged, solution.relative_residual)

    return objective


def _cn_objective(args):
    from anomalous_cn import CATS_CROP, ZERO, _cats_inputs, _cn_scenes, _observations

    catalog, rest, _, _, cats, offsets = _cn_scenes(
        CATS_CROP, args.cn_gas, args.cn_zeeman, args.cats_field_scale,
    )
    predict, _ = _observations(catalog, cats, rest.mean() + offsets, offsets)

    def objective(parameters):
        spectrum = predict(parameters)
        signal = 1e16 * jnp.mean(spectrum @ jnp.array([1.0, -0.8, 0.6, -0.4]))
        return signal, (jnp.all(jnp.isfinite(spectrum)), None, spectrum)

    fixture = {
        "fixture": "Overlapping CN lines 14 and 15 on CATS rays",
        "gas_catalog_sha256": hashlib.sha256(args.cn_gas.read_bytes()).hexdigest(),
        "zeeman_catalog_sha256": hashlib.sha256(args.cn_zeeman.read_bytes()).hexdigest(),
        **_cats_inputs(CATS_CROP, cats, offsets.size, args.cats_field_scale),
    }
    return objective, fixture, ZERO.size


def _coupled_objective(args):
    from cats import CATS_CROP
    from coupled_forward import _scene

    fields, config = _scene(CATS_CROP)
    config = replace(config, run=replace(config.run, channel_batch_size=args.channel_batch_size))
    start = perf_counter()
    camera = prepare_forward_camera(config, fields)
    geometry_time = perf_counter() - start
    shape = fields["density"].shape
    controlled_fields = ("density", "magnetic_field", "gas_temperature_k", "dust_temperature_k")

    def objective(parameters):
        scales, voxel = parameters[:len(controlled_fields)], parameters[len(controlled_fields):].reshape(shape)
        values = dict(fields)
        for name, scale in zip(controlled_fields, scales, strict=True):
            values[name] = fields[name] * jnp.exp(scale + (voxel if name == "density" else 0))
        products = render_forward(config, values, camera=camera)
        absolute, contrast = products["zeeman_iquv"], products["zeeman_contrast_iquv"]
        weights = jnp.array([0.7, -0.5, 0.3, -0.2], dtype=parameters.dtype)
        signal = 1e20 * jnp.mean(contrast @ weights + 0.53 * (absolute @ weights))
        images = jnp.stack((absolute, contrast))
        return signal, (jnp.all(jnp.isfinite(images)), None, images)

    with CATS_CROP.open("rb") as stream:
        crop_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    fixture = {
        "fixture": "Coupled Zeeman line and polarized dust in the CATS oblique camera",
        "cats_crop_sha256": crop_sha256,
        "grid_shape": shape,
        "image_shape": camera.camera.image_shape,
        "subpixels_per_side": camera.camera.subpixels,
        "ray_batch_size": config.observation.oblique.ray_batch_size,
        "channels": config.observation.line_channels,
        "channel_batch_size": args.channel_batch_size,
        "host_geometry_seconds": geometry_time,
        "camera_products": ["absolute", "contrast"],
        "gradient_control_order": [*controlled_fields, "C-order log density in every cell"],
    }
    return objective, fixture, len(controlled_fields) + np.prod(shape)


def _scalar_camera_objective(args):
    shape = (args.size,) * 3
    cell_size = 4.8e13
    channels = 181
    reference_intensity = 3e-18
    x, y, z = (axis / args.size for axis in np.ogrid[:args.size, :args.size, :args.size])
    variation = np.sin(8 * x + 9 * y + 4 * z)
    fields = {
        "density": 5e-17 * np.exp(0.6 * variation),
        "gas_temperature_k": 6 + 4 * np.exp(0.2 * variation),
        "velocity": 346 * np.sin(3 * np.stack(np.broadcast_arrays(x, y, z), axis=-1)),
    }
    observation = {"output_contrast": True}
    if args.scalar_polarized_oblique:
        observation["oblique"] = {
            "los_direction": [0.24, -0.19, 1], "image_shape": [args.size, args.size],
            "ray_batch_size": args.ray_batch_size,
        }
        fields["co_boundary_iquv"] = np.array([3e-18, -1.2e-18, 1.4e-19, 0.5e-19])
    else:
        observation["los_axis"] = "+z"

    config = config_from_mapping({
        "input": {"cell_size_m": cell_size},
        "lines": {"co": {
            "mode": "lte", "transitions": [1, 2], "catalog": str(args.co_catalog),
            "abundance_per_h2": 1e-4, "micro_sigma_m_s": 90.0,
            "line_channels": channels, "line_velocity_min_m_s": -1200.0, "line_velocity_max_m_s": 1200.0,
            "background_temperature_k": 6.0,
        }},
        "observation": observation,
        "run": {"channel_batch_size": args.channel_batch_size},
    })
    line_catalogs = prepare_line_catalogs(config)
    start = perf_counter()
    camera = prepare_forward_camera(config, fields)
    geometry_time = perf_counter() - start

    def objective(parameters):
        values = {**fields, "density": fields["density"] * jnp.exp(parameters.reshape(shape))}
        products = render_forward(config, values, line_catalogs=line_catalogs, camera=camera)
        images = jnp.stack((products["line_co_iquv"], products["line_co_contrast_iquv"]))
        signal = jnp.mean(jnp.sum((images / reference_intensity)**2, axis=0))
        return signal, (jnp.all(jnp.isfinite(images)), None, images)

    with args.co_catalog.open("rb") as stream:
        catalog_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    fixture = {
        "fixture": "Scalar LTE CO(1–0) and CO(2–1) in a nonuniform cloud",
        "catalog_sha256": catalog_sha256,
        "grid_shape": shape,
        "cell_size_m": cell_size,
        "line_transition_ids": [1, 2],
        "line_velocity_range_m_s": [-1200.0, 1200.0],
        "channels_per_transition": channels,
        "channel_batch_size": args.channel_batch_size,
        "ray_batch_size": args.ray_batch_size if camera is not None else None,
        "camera": "oblique with explicit polarized incidence" if camera is not None else "+z with blackbody incidence",
        "host_geometry_seconds": geometry_time,
        "camera_products": ["absolute", "contrast"],
        "objective_intensity_scale": reference_intensity,
        "gradient_control_order": ["C-order log density in every cell"],
    }
    return objective, fixture, np.prod(shape)


def _cartesian_objective(args):
    shape = (args.size,) * 3
    spacing = 1e14 * np.array([0.8, 1.0, 1.2]) / args.size
    if args.cartesian_axes:
        directions = np.concatenate((np.eye(3), -np.eye(3)))
        weights = np.full(6, 4 * np.pi / 6)
    else:
        directions, weights = product_quadrature(args.polar, args.azimuth)
    start = perf_counter()
    camera = prepare_oblique_camera(shape, spacing, (0.24, -0.19, 1), image_shape=(10, 10), subpixels=1)
    camera_direction = camera.basis[2]
    paths = None
    if args.geometry == "explicit":
        paths = cell_center_ray_paths(shape, spacing, directions)
    geometry_seconds = perf_counter() - start
    geometry = (
        {"paths": paths} if paths is not None else
        {"cell_size_m": spacing, "ray_batch_size": args.ray_batch_size}
    )

    if args.geometry == "sweep":
        geometry["oblique_sweep"] = True
    x, y, z = (np.indices(shape) + 0.5) / args.size
    alpha = (0.5 + 0.3 * x + 0.2 * z) * 1e-14
    sigma = (0.9 + 0.3 * y + 0.6 * z) * 1e-14
    active_cells = None
    camera_only = args.scattering_core == "camera"
    if args.scattering_core:
        # Keep the same emitting, absorbing envelope in all three runs.
        sigma *= (x - .5)**2 + (y - .5)**2 + (z - .5)**2 < .30**2
        if args.scattering_core in ("restricted", "camera"):
            active_cells = int(np.count_nonzero(sigma))
    unit_intensity = 1e-16
    thermal = (0.8 + 0.4 * x + 0.7 * z) * unit_intensity
    incident = (0.3 + 0.11 * directions[:, 0]) * unit_intensity
    camera_incident = 0.2 * unit_intensity
    unpolarized = np.array([1., 0., 0., 0.])
    table_is_mueller = args.fixture == "mueller-cartesian"
    if table_is_mueller:
        solve_mueller = solve_mueller_camera if camera_only else solve_mueller_cartesian
        solver_options = (
            {"direction": camera_direction, "sky_x": camera.basis[0]} if camera_only else
            {"mueller_angular_rank": args.mueller_angular_rank}
        )
        cosine = np.linspace(-1., 1., 41)
        jones = np.zeros((cosine.size, 2, 2))
        jones[:, 0, 0], jones[:, 1, 1] = 1, cosine
        matrix = _table_from_jones(jones)
        matrix /= 0.5 * np.trapezoid(matrix[:, 0, 0], x=cosine)

    if args.thick_cloud:
        # An absorbing, scattering 3D cloud in SI. Along y the cell
        # optical depths span 4-8, with albedo near 0.9999.
        cell = np.arange(x.size).reshape(shape)
        extinction = (4 + 4 * ((37 * cell) % x.size) / (x.size - 1)) / spacing[1]
        alpha = extinction * 1e-4 * (1 + 0.4 * np.cos(0.7 * cell))
        sigma = extinction - alpha
        # The six axis rule integrates P11 = 1 + 0.45 mu exactly. At
        # right angles use unequal Jones amplitudes and a phase lag.
        cosine = np.array([-1., 0., 1.])
        jones = np.zeros((3, 2, 2), complex)
        jones[:, 0, 0] = [1, np.sqrt(1.5), 1]
        jones[:, 1, 1] = [-1, np.sqrt(0.5) * np.exp(0.7j), 1]
        matrix = _table_from_jones(jones) * (1 + 0.45 * cosine[:, None, None])
        validate_mueller_table(cosine, matrix)

    boundary = np.array([1., .2, -.1, .05]) if args.thick_cloud else unpolarized

    def objective(parameters):
        absorption, scattering, source = (
            field * jnp.exp(scale) for field, scale in zip((alpha, sigma, thermal), parameters, strict=True)
        )
        if table_is_mueller:
            solution = solve_mueller(
                absorption, scattering, source, directions, weights, scattering_cosine=cosine,
                mueller_matrix=matrix, incident_stokes=incident[:, None] * boundary,
                mueller_active_cells=active_cells, mueller_preconditioner=args.mueller_preconditioner,
                krylov_restart=args.krylov_restart, linear_solver=args.linear_solver, **solver_options, **geometry,
            )
            if camera_only:
                image = render_mueller_emissivity(
                    absorption + scattering, solution.emissivity, camera.paths,
                    incident_stokes=camera_incident * unpolarized,
                )
            else:
                image = render_mueller_cartesian(
                    absorption, scattering, source, solution.intensity, directions, weights,
                    camera_direction, camera.paths, cosine, matrix,
                    incident_stokes=camera_incident * unpolarized, sky_x=camera.basis[0],
                )
        else:
            solution = solve_rayleigh_cartesian(
                absorption, scattering, source, directions, weights, incident_intensity=incident,
                krylov_restart=args.krylov_restart, linear_solver=args.linear_solver, **geometry,
            )
            image = render_rayleigh_cartesian(
                absorption, scattering, source, solution.moments, camera_direction, camera.paths,
                incident_intensity=camera_incident, sky_x=camera.basis[0],
            )
        signal = jnp.mean(image @ jnp.array([1., 0.26, -0.17, 0.12])) / unit_intensity
        return signal, (solution.converged, solution.relative_residual, image)

    fixture = {
        "fixture": f"{args.fixture} in a nonuniform finite-depth cloud with an oblique Stokes camera",
        "grid_shape": shape, "cell_size_m": spacing.tolist(), "angle_count": len(weights), "geometry": args.geometry,
        "quadrature": "six signed axes" if args.cartesian_axes else [args.polar, args.azimuth],
        "ray_batch_size": args.ray_batch_size if args.geometry == "streamed" else None,
        "krylov_restart": args.krylov_restart,
        "linear_solver": args.linear_solver,
        "nominal_camera_peak_optical_depth": float(np.max(
            np.sum((alpha + sigma).ravel()[camera.paths.cell_index] * camera.paths.length, axis=-1),
        )),
        "explicit_volume_path_bytes": 0 if paths is None else paths.cell_index.nbytes + paths.length.nbytes,
        "camera_path_bytes": camera.paths.cell_index.nbytes + camera.paths.length.nbytes,
        "host_geometry_seconds": geometry_seconds,
    }
    if table_is_mueller:
        fixture["mueller_angular_rank"] = args.mueller_angular_rank
        fixture["mueller_preconditioner"] = args.mueller_preconditioner
    if args.thick_cloud:
        fixture["fixture"] += ", optically thick polarized cloud"
        fixture["albedo_range"] = [float(f(sigma / extinction)) for f in (np.min, np.max)]
        fixture["cell_y_tau_range"] = [float(f(extinction * spacing[1])) for f in (np.min, np.max)]
    if args.scattering_core:
        fixture["fixture"] += ", scattering confined to a spherical core"
        fixture["nonzero_scattering_cells"] = int(np.count_nonzero(sigma))
        fixture["mueller_active_cells"] = active_cells
        fixture["mueller_camera_only"] = camera_only
    return objective, fixture


def _timed(function, *args):
    start = perf_counter()
    result = jax.block_until_ready(function(*args))
    return result, perf_counter() - start


def _process_peak():
    return 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _compiler_memory(executable):
    try:
        memory = executable.memory_analysis()
    except NotImplementedError:
        return None
    if memory is None:
        return None
    values = {
        "argument_bytes": memory.argument_size_in_bytes,
        "output_bytes": memory.output_size_in_bytes,
        "alias_bytes": memory.alias_size_in_bytes,
        "temporary_bytes": memory.temp_size_in_bytes,
    }
    for label, attribute in (
        ("host_argument_bytes", "host_argument_size_in_bytes"),
        ("host_output_bytes", "host_output_size_in_bytes"),
        ("host_alias_bytes", "host_alias_size_in_bytes"),
        ("host_temporary_bytes", "host_temp_size_in_bytes"),
    ):
        values[label] = getattr(memory, attribute, None)
    return values


def _allocator_memory(device):
    try:
        stats = device.memory_stats()
    except NotImplementedError:
        return None
    if stats is None:
        return None
    return {
        key: int(stats[key]) for key in (
            "bytes_in_use", "peak_bytes_in_use", "bytes_reserved", "peak_bytes_reserved",
            "pool_bytes", "peak_pool_bytes", "bytes_limit",
        ) if stats.get(key) is not None
    } or None


def _allocator_summary(snapshots):
    """Distinguish a new execution high-water mark from a retained compile peak."""
    peaks = {name: (values or {}).get("peak_bytes_in_use") for name, values in snapshots.items()}
    peak, compiled = peaks["after_warm_executions"], peaks["after_compilation"]
    return {
        "allocator_peak_in_use_bytes": peak,
        "allocator_peak_first_observed_at": next(
            (name for name, value in peaks.items() if peak is not None and value == peak), None,
        ),
        "allocator_peak_grew_during_execution": None if peak is None or compiled is None else peak > compiled,
        "allocator_scope": (
            "Cumulative JAX allocator high-water mark through warm execution. An unchanged peak "
            "does not isolate runtime workspace. Null means unavailable."
        ),
    }


def _measure(args):
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    if args.platform == "cuda":
        jax.config.update("jax_platforms", "cuda")
    try:
        devices = jax.devices(args.platform)
    except (AssertionError, RuntimeError) as error:
        detail = f" ({error})" if str(error) else ""
        raise SystemExit(f"No JAX device is available for {args.platform!r}{detail}") from None
    if args.device_index >= len(devices):
        raise SystemExit(f"{args.platform!r} has {len(devices)} devices, requested index {args.device_index}")
    device = devices[args.device_index]
    process_peak, allocator = {}, {}

    def snapshot(phase):
        process_peak[phase] = _process_peak()
        allocator[phase] = _allocator_memory(device)

    snapshot("before_fixture_setup")
    if args.fixture == "co":
        catalog = load_lamda_catalog(args.co_catalog, levels=LEVELS)
        with args.co_catalog.open("rb") as stream:
            catalog_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        fixture = {
            "fixture": "M17 stratified non-local CO slab, 9 layers, 5 levels, 151 channels, 4 angles per side",
            "catalog_sha256": catalog_sha256,
        }
        function, size, residual_name = _co_objective(catalog), 6, "relative_statistical_balance_error"
    elif args.fixture == "rayleigh":
        fixture = {"fixture": "Rayleigh slab, 9 cells, 8 angles, tau=1e5, albedo=1-1e-10"}
        function, size, residual_name = _rayleigh_objective(), 1, "relative_scattering_balance_error"
    elif args.fixture == "cn-cats":
        function, fixture, size = _cn_objective(args)
        residual_name = None
    elif args.fixture == "coupled-cats":
        function, fixture, size = _coupled_objective(args)
        residual_name = None
    elif args.fixture == "scalar-camera":
        function, fixture, size = _scalar_camera_objective(args)
        residual_name = None
    else:
        function, fixture = _cartesian_objective(args)
        size, residual_name = 3, "relative_scattering_balance_error"
    snapshot("after_fixture_setup")
    if args.operation == "gradient":
        function = jax.value_and_grad(function, has_aux=True)

    with jax.default_device(device):
        parameters = jax.device_put(np.zeros(size, dtype=np.float64), device)
        snapshot("before_tracing")
        start = perf_counter()
        lowered = jax.jit(function).lower(parameters)
        lowering = perf_counter() - start
        snapshot("after_tracing_and_lowering")

        start = perf_counter()
        executable = lowered.compile()
        compilation = perf_counter() - start
        snapshot("after_compilation")

        result, first = _timed(executable, parameters)
        snapshot("after_first_execution")
        warm = []
        for _ in range(args.repeats):
            # Hold one asynchronous execution result per measured call.
            del result
            result, duration = _timed(executable, parameters)
            warm.append(duration)
        snapshot("after_warm_executions")

    if any(array.devices() != {device} for array in jax.tree.leaves(result)):
        raise SystemExit("A measured result did not execute on the requested device")
    gradient = None
    if args.operation == "gradient":
        result, gradient = result
        gradient = np.asarray(gradient)
    signal, (valid, balance, *image) = result
    valid, signal = bool(valid), float(signal)
    camera = np.asarray(image[0]) if image else None
    report = {
        **fixture,
        "jax": jax.__version__,
        "precision": str(parameters.dtype),
        "platform": device.platform,
        "requested_platform": args.platform,
        "device_kind": device.device_kind,
        "device_index": args.device_index,
        "operation": args.operation,
        "tracing_and_lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_execution_seconds": first,
        "warm_execution_seconds": warm,
        "warm_execution_median_seconds": median(warm),
        "process_peak_rss_bytes": process_peak,
        "process_peak_rss_scope": "Linux process-wide cumulative high-water resident set, including imports and JAX runtime",
        **_allocator_summary(allocator),
        "allocator_bytes_by_phase": allocator,
        "allocator_environment": allocator_environment(),
        "compiler_executable_buffer_estimates": _compiler_memory(executable),
        "observable": signal,
        "gradient": None if gradient is None else gradient.tolist(),
    }
    if residual_name is None:
        report["finite"] = valid
    else:
        report.update({"converged": valid, residual_name: float(balance)})
    if args.fixture == "scalar-camera":
        # Transfer and validate the whole cube but keep the resource report compact.
        center = args.size // 2
        report["camera_stokes_shape"] = list(camera.shape)
        report["camera_stokes_center_pixel_iquv"] = camera[..., center, center, :].tolist()
        report["camera_stokes_peak_abs_iquv"] = np.max(np.abs(camera), axis=(2, 3, 4)).tolist()
        report["camera_stokes_sha256"] = hashlib.sha256(camera.tobytes()).hexdigest()
    elif args.fixture == "cn-cats":
        report["camera_stokes_shape"] = list(camera.shape)
        report["camera_stokes_peak_abs_iquv"] = np.max(np.abs(camera), axis=(0, 1, 2)).tolist()
        report["camera_stokes_sha256"] = hashlib.sha256(camera.tobytes()).hexdigest()
    elif camera is not None:
        report["camera_stokes_iquv"] = camera.tolist()
    del result, image
    del parameters
    snapshot("after_result_transfer")
    if not valid or not np.isfinite(signal) or any(
        values is not None and not np.isfinite(values).all() for values in (gradient, camera)
    ):
        raise SystemExit(f"{args.operation} did not produce a valid, finite result")
    if args.arrays is not None:
        # Reuse the host arrays only after all timings and memory snapshots.
        arrays = {"observable": signal, "camera_stokes_iquv": camera, "gradient": gradient}
        args.arrays.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.arrays, **{name: value for name, value in arrays.items() if value is not None})
        report["arrays_file"] = args.arrays.name
    return report


def _worker(args, geometry, operation):
    arrays = []
    if args.arrays is not None:
        label = f"{geometry}-{operation}" if args.geometry == "compare" else operation
        path = args.arrays.with_stem(f"{args.arrays.stem}-{label}")
        if args.report is not None and args.report.resolve() == path.resolve():
            raise SystemExit(f"report would overwrite worker arrays at {path}")
        arrays = ["--arrays", str(path)]
    worker = run(
        [
            sys.executable, str(Path(__file__).resolve()), "--fixture", args.fixture,
            "--platform", args.platform, "--device-index", str(args.device_index), "--repeats", str(args.repeats),
            "--operation", operation, "--geometry", geometry, "--size", str(args.size),
            "--ray-batch-size", str(args.ray_batch_size), "--polar", str(args.polar), "--azimuth", str(args.azimuth),
            "--krylov-restart", str(args.krylov_restart),
            "--linear-solver", args.linear_solver,
            "--channel-batch-size", str(args.channel_batch_size),
            *arrays,
            *(["--co-catalog", str(args.co_catalog)] if args.co_catalog is not None else []),
            *(["--cn-gas", str(args.cn_gas), "--cn-zeeman", str(args.cn_zeeman),
               "--cats-field-scale", str(args.cats_field_scale)] if args.fixture == "cn-cats" else []),
            "--mueller-preconditioner", args.mueller_preconditioner,
            *(["--mueller-angular-rank", str(args.mueller_angular_rank)] if args.mueller_angular_rank else []),
            *(["--thick-cloud"] if args.thick_cloud else []),
            *(["--scattering-core", args.scattering_core] if args.scattering_core else []),
            *(["--cartesian-axes"] if args.cartesian_axes else []),
            *(["--scalar-polarized-oblique"] if args.scalar_polarized_oblique else []),
        ],
        capture_output=True, text=True,
    )
    if worker.returncode:
        raise SystemExit(worker.stderr.strip() or worker.stdout.strip() or f"{geometry} {operation} worker failed")
    return json.loads(worker.stdout)


def _compare_cartesian(explicit, streamed):
    stokes = np.array(explicit["camera_stokes_iquv"])
    axes = tuple(range(stokes.ndim - 1))
    peaks = np.max(np.abs(stokes), axis=axes)
    difference = np.max(np.abs(stokes - streamed["camera_stokes_iquv"]), axis=axes)
    peak = peaks.max()
    camera_rtol, weak_component_floor, gradient_tolerance = 5e-9, 5e-12, 5e-8
    derivative_rtol = None
    if explicit["gradient"] is not None:
        gradient = np.array(explicit["gradient"])
        derivative_rtol = float(np.max(np.abs(gradient - streamed["gradient"])) / np.max(np.abs(gradient)))
    return {
        "camera_iquv_differences_over_peak_i": (difference / peaks[0]).tolist(),
        "max_gradient_difference_over_peak": derivative_rtol,
        "camera_relative_tolerance_per_component": camera_rtol,
        "camera_absolute_tolerance_over_stokes_peak": weak_component_floor,
        "gradient_tolerance": gradient_tolerance,
        "pass": bool(np.all(difference <= camera_rtol * peaks + weak_component_floor * peak)) and (
            derivative_rtol is None or derivative_rtol <= gradient_tolerance
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", choices=("co", "rayleigh", "cn-cats", "coupled-cats", "scalar-camera", *_CARTESIAN), default="co",
    )
    parser.add_argument("--co-catalog", type=Path)
    parser.add_argument("--cn-gas", type=Path, help="POLARIS CN gas catalog")
    parser.add_argument("--cn-zeeman", type=Path, help="POLARIS CN Zeeman catalog")
    parser.add_argument("--cats-field-scale", type=float, help="multiply the dense CN field (10 times the base crop)")
    parser.add_argument("--platform", choices=("cpu", "gpu", "cuda"), default="cpu")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--operation", choices=("both", "forward", "gradient"), default="both")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--geometry", choices=("explicit", "streamed", "sweep", "compare"), default="explicit")
    parser.add_argument("--size", type=int, default=8, help="Cartesian cube side length in cells")
    parser.add_argument("--ray-batch-size", type=int, default=64)
    parser.add_argument("--channel-batch-size", type=int, default=8)
    parser.add_argument("--krylov-restart", type=int, default=24)
    parser.add_argument("--linear-solver", choices=("gmres", "bicgstab", "source_iteration"), default="gmres")
    parser.add_argument("--polar", type=int, default=2, help="Gauss-Legendre polar nodes")
    parser.add_argument("--azimuth", type=int, default=4, help="Uniform azimuthal nodes")
    parser.add_argument("--thick-cloud", action="store_true",
                        help="Nearly conservative Mueller cloud, six signed axes and polarized illumination")
    parser.add_argument("--mueller-angular-rank", type=int, help="Number of GMRES angular modes per cell")
    parser.add_argument("--mueller-preconditioner", choices=("diagonal", "isotropic", "diffusion"), default="diagonal")
    parser.add_argument("--scattering-core", choices=("full", "restricted", "camera"),
                        help="Mueller scattering core with full GMRES, a restricted basis or a camera-only solve")
    parser.add_argument("--cartesian-axes", action="store_true", help="Use the six signed Cartesian axes")
    parser.add_argument(
        "--scalar-polarized-oblique", action="store_true", help="Use polarized incidence and an oblique scalar CO camera",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--arrays", type=Path, metavar="PATH.npz",
        help="save observable and available full camera and gradient arrays after measurement. "
             "Both operations append -OPERATION before .npz, geometry compare appends -GEOMETRY-OPERATION.",
    )
    args = parser.parse_args()
    if args.arrays is not None:
        if args.arrays.suffix != ".npz":
            parser.error("--arrays requires a .npz path")
        if args.report is not None and args.report.resolve() == args.arrays.resolve():
            parser.error("--report and --arrays must be distinct")
    if args.fixture in ("co", "scalar-camera") and args.co_catalog is None:
        parser.error(f"--co-catalog is required for the {args.fixture} fixture")
    if args.fixture == "cn-cats":
        if args.cn_gas is None or args.cn_zeeman is None:
            parser.error("cn-cats requires --cn-gas and --cn-zeeman")
        if args.cats_field_scale is None:
            args.cats_field_scale = 1.0
        if not np.isfinite(args.cats_field_scale):
            parser.error("--cats-field-scale must be finite")
    elif any(option is not None for option in (args.cn_gas, args.cn_zeeman, args.cats_field_scale)):
        parser.error("CN catalog and field options require --fixture cn-cats")
    if args.scalar_polarized_oblique and args.fixture != "scalar-camera":
        parser.error("--scalar-polarized-oblique requires --fixture scalar-camera")
    if args.device_index < 0 or min(args.repeats, args.channel_batch_size) < 1:
        parser.error("device index must be nonnegative and repeats and channel batch size must be positive")
    if args.thick_cloud and (
        args.fixture != "mueller-cartesian" or not args.cartesian_axes or args.scattering_core or args.size < 2
    ):
        parser.error("--thick-cloud requires mueller-cartesian, --cartesian-axes, --size >= 2 and no --scattering-core")
    if args.mueller_preconditioner == "diffusion" and args.linear_solver == "source_iteration":
        parser.error("diffusion requires gmres or bicgstab")
    if args.mueller_angular_rank is not None:
        angles = 6 if args.cartesian_axes else args.polar * args.azimuth
        if args.fixture != "mueller-cartesian" or args.linear_solver != "gmres" or not 1 <= args.mueller_angular_rank <= 4 * angles:
            parser.error("--mueller-angular-rank requires Mueller GMRES and a rank between 1 and 4 times the angle count")
    if args.mueller_preconditioner != "diagonal" and args.fixture != "mueller-cartesian":
        parser.error("--mueller-preconditioner requires mueller-cartesian")
    if args.scattering_core and (args.fixture != "mueller-cartesian" or args.linear_solver != "gmres" or args.size < 3):
        parser.error("--scattering-core requires mueller-cartesian, gmres and --size >= 3")
    if args.scattering_core == "camera" and (
        args.mueller_angular_rank is not None or args.mueller_preconditioner == "diffusion"
    ):
        parser.error("--scattering-core camera requires no angular rank and diagonal or isotropic preconditioning")
    if args.geometry != "explicit" and args.fixture not in _CARTESIAN:
        parser.error("--geometry streamed, sweep or compare requires a Cartesian fixture")
    if args.linear_solver != "gmres" and args.fixture not in _CARTESIAN:
        parser.error("--linear-solver requires a Cartesian fixture")
    if min(args.size, args.ray_batch_size, args.krylov_restart) <= 0 or args.polar < 2 or args.azimuth < 3:
        parser.error("use positive Cartesian size, ray batch and Krylov restart, with at least two polar and three azimuth nodes")
    if not sys.platform.startswith("linux"):
        parser.error("process high-water RSS uses Linux ru_maxrss units")
    success = True
    if args.geometry == "compare":
        operations = _PHASES if args.operation == "both" else (args.operation,)
        report = {mode: {operation: _worker(args, mode, operation) for operation in operations}
                  for mode in ("explicit", "streamed")}
        report["parity"] = {operation: _compare_cartesian(report["explicit"][operation], report["streamed"][operation])
                            for operation in operations}
        success = all(result["pass"] for result in report["parity"].values())
    elif args.operation == "both":
        report = {operation: _worker(args, args.geometry, operation) for operation in _PHASES}
    else:
        report = _measure(args)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    if not success:
        raise SystemExit("Cartesian streamed/explicit Stokes or gradient parity failed")


if __name__ == "__main__":
    main()
