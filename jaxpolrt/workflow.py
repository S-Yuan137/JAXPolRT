"""Shared Python and command-line entry points for array-first forward runs."""

import argparse
import hashlib
from importlib import metadata as import_metadata
import json
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from typing import Mapping

import jax
import numpy as np

from .config import (
    ForwardConfig, _ANOMALOUS_LINE_MODES, _EXCITATION_LINE_MODES, _NONLOCAL_LINE_MODES,
    _has_excitation_transition_axis, config_from_mapping, config_to_mapping, load_config,
)
from .corefinder import load_corefinder
from .forward import (
    _requires_magnetic_field, observer_axes, prepare_forward_camera, prepare_forward_illumination, prepare_nonlocal_geometry,
    render_forward, view_product_prefix,
)
from .illumination_forward import ILLUMINATION_FIELDS
from .illumination_input import ALIGNED_OPTICAL_FIELDS, illumination_file_paths
from .line_model import prepare_line_catalogs


_INPUT_FIELDS = (
    "density", "velocity", "magnetic_field", "cell_size_m", "temperature_k",
    "dust_temperature_k", "gas_temperature_k", "dust_alignment", "velocity_variance_m2_s2",
)
_LINE_INPUT_SUFFIXES = (
    "temperature_k", "abundance_per_h2", "micro_sigma_m_s", "escape_length_m",
    "populations_m3", "boundary_iquv", "excitation_mean_intensity",
)
_INTENSITY_UNIT = "W m^-2 Hz^-1 sr^-1"
_PRODUCTS = {
    "dust_iquv": (("frequency", "x", "y", "stokes"), _INTENSITY_UNIT),
    "dust_frequency_hz": (("frequency",), "Hz"),
    "dust_boundary_iquv": (("frequency", "stokes"), _INTENSITY_UNIT),
    "zeeman_iquv": (("channel", "x", "y", "stokes"), _INTENSITY_UNIT),
    "line_frequency_hz": (("channel",), "Hz"),
    "line_frequency_offset_hz": (("channel",), "Hz"),
    "line_velocity_receding_m_s": (("channel",), "m s^-1"),
    "zeeman_boundary_iquv": (("channel", "stokes"), _INTENSITY_UNIT),
    "pixel_size_m": (("camera_xy",), "m"),
}
_RECEIVER_VELOCITY_EDGES = "receiver_velocity_edges_receding_m_s"


def _validate_boundary(array, name):
    if array.shape[-1:] != (4,) or array.ndim > 3:
        raise ValueError(f"NPZ field {name!r} must end in IQUV and have at most two leading axes")
    values = array.astype(np.result_type(array.dtype, np.float64), copy=False)
    # The polarization cone is invariant under rescaling all four components.
    scale = np.max(np.abs(values), axis=-1, keepdims=True)
    intensity, q, u, v = np.moveaxis(values / np.where(scale > 0, scale, 1), -1, 0)
    tolerance = 8 * np.finfo(array.dtype).eps if array.dtype.kind == "f" else 0.0
    if np.any((intensity < 0) | (np.hypot(np.hypot(q, u), v) > intensity + tolerance)):
        raise ValueError(f"NPZ field {name!r} must satisfy I >= sqrt(Q² + U² + V²)")


def load_forward_fields(config: ForwardConfig, *, parameters=None) -> dict:
    """Read the configured SI NPZ or CoreFinder file into NumPy arrays."""
    inputs = config.input
    line_models = (("zeeman", config.zeeman), *((f"lines.{line.name}", line) for line in config.lines))
    coupled = [
        (section, model) for section, model in line_models
        if model is not None and model.dust_kappa_i_m2_kg is not None
    ]
    standalone_dust = config.dust is not None and config.observation.dust_frequencies_hz is not None
    if inputs.format == "arrays":
        raise ValueError("supply fields= when input.format is arrays")
    if inputs.format == "corefinder":
        return load_corefinder(
            inputs.path,
            density_unit_kg_m3=inputs.density_unit_kg_m3,
            velocity_unit_m_s=inputs.velocity_unit_m_s,
            magnetic_field_unit_t=inputs.magnetic_field_unit_t,
            length_unit_m=inputs.length_unit_m,
            core_mask_only=inputs.core_mask_only,
            core_mask_threshold=inputs.core_mask_threshold,
            include_magnetic_field=_requires_magnetic_field(config, parameters),
        )

    source = np.load(inputs.path, allow_pickle=False)
    if not isinstance(source, np.lib.npyio.NpzFile):
        raise ValueError("input.format=npz requires a NumPy .npz archive")
    line_fields = tuple(f"{line.name}_{suffix}" for line in config.lines for suffix in _LINE_INPUT_SUFFIXES)
    source_fields = ILLUMINATION_FIELDS if config.illumination is not None else ()
    with source:
        fields = {name: source[name] for name in (*_INPUT_FIELDS, *line_fields, *source_fields) if name in source}
    for name, array in fields.items():
        if array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
            raise ValueError(f"NPZ field {name!r} must be finite and real")
        nonnegative = name in ("density", "velocity_variance_m2_s2") or name.endswith(
            ("_abundance_per_h2", "_micro_sigma_m_s", "_populations_m3", "_excitation_mean_intensity"),
        )
        nonnegative = nonnegative or (name in source_fields and name not in (
            "illumination_source_positions_m", "illumination_scattering_cosine", "illumination_mueller_matrix",
            *ALIGNED_OPTICAL_FIELDS,
        ))
        if nonnegative and np.any(array < 0):
            raise ValueError(f"NPZ {name} must be nonnegative")
        positive = name == "cell_size_m" or (
            name != "illumination_temperature_k" and name.endswith(("temperature_k", "_escape_length_m"))
        )
        if positive and np.any(array <= 0):
            raise ValueError(f"NPZ field {name!r} must be positive")
        if name.endswith("_boundary_iquv"):
            _validate_boundary(array, name)
        if name == "dust_alignment" and np.any((array < 0) | (array > 1)):
            raise ValueError("NPZ dust_alignment must be between zero and one")
    if config.dust is not None and "dust_alignment" in fields and fields["dust_alignment"].size:
        maximum_alignment = fields["dust_alignment"].max()
        if standalone_dust:
            aligned = abs(np.asarray(config.dust.kappa_p_m2_kg)) * maximum_alignment
            if np.any(np.asarray(config.dust.kappa_i_m2_kg) < aligned):
                raise ValueError("dust.kappa_i_m2_kg must cover the maximum NPZ aligned polarized opacity")
        for section, model in coupled:
            if model.dust_kappa_i_m2_kg < abs(model.dust_kappa_p_m2_kg) * maximum_alignment:
                raise ValueError(f"{section}.dust_kappa_i_m2_kg must cover the maximum NPZ aligned polarized opacity")
    return fields


def run_forward(config: ForwardConfig | Mapping, *, fields: Mapping | None = None, parameters=None) -> dict[str, jax.Array]:
    """Run the configured forward calculation and return native JAX arrays.

    A mapping config is validated like a TOML file. When fields are supplied,
    they are SI arrays. Otherwise the configured input file is loaded.
    Catalogs and fixed camera geometry are prepared before array processing.
    For repeated traced evaluations, prepare them once and pass them to
    render_forward.
    """
    if not isinstance(config, ForwardConfig):
        config = config_from_mapping(config)
    return _run_scene(config, fields, parameters=parameters)[0]


def _run_scene(config, fields=None, *, parameters=None):
    fields = load_forward_fields(config, parameters=parameters) if fields is None else fields
    camera = prepare_forward_camera(config, fields)
    illumination = prepare_forward_illumination(config, fields, camera=camera)
    products = render_forward(
        config, fields, line_catalogs=prepare_line_catalogs(config), camera=camera, illumination=illumination,
        nonlocal_geometry=prepare_nonlocal_geometry(config, fields), parameters=parameters,
    )
    return products, camera


def _product_metadata(config, axes):
    standalone_dust = config.dust is not None and config.observation.dust_frequencies_hz is not None
    camera_products = {
        key: product for key, product in _PRODUCTS.items() if standalone_dust or not key.startswith("dust_")
    }
    oblique = config.observation.oblique
    if oblique is not None:
        camera_products.update({
            "pixel_x_edges_m": (("x_edge",), "m"),
            "pixel_y_edges_m": (("y_edge",), "m"),
        })
        if oblique.column_density:
            camera_products["column_density_kg_m2"] = (("x", "y"), "kg m^-2")
    scene_products = {}
    observed = {}
    coupled_products = set()
    observation = config.observation
    if config.illumination is not None:
        band = ("frequency",)
        image = ((*band, "x", "y", "stokes"), _INTENSITY_UNIT)
        for component in ("iquv", "direct_iquv", "diffuse_iquv", "boundary_iquv"):
            camera_products[f"illumination_{component}"] = image
        camera_products["illumination_camera_valid"] = (band, "1")
        if observation.output_contrast:
            observed["illumination_contrast_iquv"] = image
        if observation.beam_fwhm_arcsec is not None:
            observed["illumination_beam_iquv"] = image
        scene_products.update({
            "illumination_frequency_hz": (band, "Hz"),
            "illumination_direct_mean_intensity": ((*band, "world_x", "world_y", "world_z"), _INTENSITY_UNIT),
            "illumination_mean_intensity": ((*band, "world_x", "world_y", "world_z"), _INTENSITY_UNIT),
            "illumination_relative_residual": (band, "1"),
            "illumination_converged": (band, "1"),
        })
        if config.illumination.phase_function in ("mueller", "aligned_dipole"):
            scene_products["illumination_angular_conservation_error"] = (band, "1")
    if observation.output_contrast and standalone_dust:
        observed["dust_contrast_iquv"] = camera_products["dust_iquv"]
    coupled_zeeman = config.zeeman is not None and config.zeeman.dust_kappa_i_m2_kg is not None
    if observation.output_contrast or coupled_zeeman:
        observed["zeeman_contrast_iquv"] = camera_products["zeeman_iquv"]
    if coupled_zeeman:
        coupled_products.update(("zeeman_iquv", "zeeman_contrast_iquv", "zeeman_beam_iquv", "zeeman_receiver_iquv"))
    if observation.beam_fwhm_arcsec is not None:
        if standalone_dust:
            observed["dust_beam_iquv"] = camera_products["dust_iquv"]
        observed["zeeman_beam_iquv"] = camera_products["zeeman_iquv"]
    if observation.receiver_velocity_edges_m_s is not None:
        camera_products[_RECEIVER_VELOCITY_EDGES] = (("receiver_edge",), "m s^-1")
        observed["zeeman_receiver_iquv"] = (("receiver_channel", "x", "y", "stokes"), _INTENSITY_UNIT)
    for line in config.lines:
        prefix = f"line_{line.name}_"
        transition = () if line.mode in _ANOMALOUS_LINE_MODES else ("transition",)
        frequency = (*transition, "channel")
        iquv = ((*frequency, "x", "y", "stokes"), _INTENSITY_UNIT)
        camera_products.update({
            prefix + "iquv": iquv,
            prefix + "boundary_iquv": ((*frequency, "stokes"), _INTENSITY_UNIT),
            prefix + "frequency_hz": (frequency, "Hz"),
            prefix + "frequency_offset_hz": (frequency, "Hz"),
            prefix + "velocity_receding_m_s": (("channel",), "m s^-1"),
            prefix + "rest_frequency_hz": (("transition",), "Hz"),
        })
        coupled_line = line.dust_kappa_i_m2_kg is not None
        if observation.output_contrast or coupled_line:
            observed[prefix + "contrast_iquv"] = iquv
        if coupled_line:
            coupled_products.update(prefix + key for key in ("iquv", "contrast_iquv", "beam_iquv", "receiver_iquv"))
        if observation.beam_fwhm_arcsec is not None:
            observed[prefix + "beam_iquv"] = iquv
        if observation.receiver_velocity_edges_m_s is not None:
            observed[prefix + "receiver_iquv"] = (
                (*transition, "receiver_channel", "x", "y", "stokes"), _INTENSITY_UNIT,
            )
        if line.mode in _EXCITATION_LINE_MODES:
            xyz = ("world_x", "world_y", "world_z")
            nonlocal_mode = line.mode in _NONLOCAL_LINE_MODES
            iteration_axes = () if nonlocal_mode else xyz
            scene_products.update({
                prefix + "population_fraction": ((*xyz, "level"), "1"),
                prefix + "excitation_converged": (iteration_axes, "1"),
                prefix + "excitation_iterations": (iteration_axes, "1"),
                prefix + "excitation_relative_balance_error": (xyz, "1"),
            })
            if _has_excitation_transition_axis(line):
                scene_products.update({
                    prefix + "excitation_transition_ids": (("excitation_transition",), "1"),
                    prefix + "excitation_rest_frequency_hz": (("excitation_transition",), "Hz"),
                })
            if nonlocal_mode:
                scene_products.update({
                    prefix + "excitation_mean_photon_occupation": ((*xyz, "excitation_transition"), "1"),
                    prefix + "excitation_minimum_profile_coverage": ((), "1"),
                    prefix + "excitation_maximum_profile_coverage": ((), "1"),
                })
    metadata = {name: {"axes": dims, "unit": unit} for name, (dims, unit) in scene_products.items()}
    camera_products.update(observed)
    for axis in axes:
        prefix = view_product_prefix(axis) if len(axes) > 1 else ""
        for name, (dims, unit) in camera_products.items():
            attributes = {"axes": dims, "unit": unit}
            if len(axes) > 1:
                attributes["los_axis"] = axis
            if name in observed:
                attributes["intensity_datum"] = "boundary_subtracted"
            if name in coupled_products:
                attributes["transfer_components"] = ["thermal_dust", "molecular_line"]
            metadata[prefix + name] = attributes
    return metadata


def _metadata(config, arrays, input_digest, catalogs, camera):
    axes = config.observation.los_axes or (config.observation.los_axis,)
    specifications = _product_metadata(config, axes)
    products = {}
    for name, array in arrays.items():
        spec = specifications[name]
        if array.ndim != len(spec["axes"]):
            raise ValueError(f"product {name!r} has shape {array.shape}, expected axes {spec['axes']}")
        products[name] = spec
    if camera is None:
        observer = {
            "view": config.observation.view,
            "observer_side": config.observation.view,
            "los_axis": config.observation.los_axis,
            "camera_axes_in_world": observer_axes(config.observation.view),
            "views": [
                {
                    "los_axis": axis,
                    "camera_axes_in_world": observer_axes(los_axis=axis),
                    "product_prefix": view_product_prefix(axis) if len(axes) > 1 else "",
                }
                for axis in axes
            ],
        }
    else:
        basis = camera.camera.basis
        view = {"los_direction": (-basis[2]).tolist(), "camera_axes_in_world": basis.tolist()}
        observer = {**view, "views": [{**view, "product_prefix": ""}]}
    try:
        solver_version = import_metadata.version("JAXPolRT")
    except import_metadata.PackageNotFoundError:
        solver_version = None
    metadata = {
        "schema_version": 1,
        "config": config_to_mapping(config),
        **observer,
        "stokes_order": ["I", "Q", "U", "V"],
        "positive_los": "away_from_observer",
        "positive_stokes_q_axis": "camera_x",
        "intensity_datum": "absolute_emergent",
        "products": products,
        "input_sha256": input_digest,
        "catalogs": catalogs,
        "jaxpolrt_version": solver_version,
        "jaxpolrt_source_sha256": _package_source_sha256(Path(__file__).resolve().parent),
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
    }
    if config.illumination is not None:
        metadata["illumination_files"] = {
            str(path): {"path": str(path), "sha256": _file_sha256(path)}
            for path in illumination_file_paths(config.illumination)
        }
    return metadata


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _package_source_sha256(package):
    """Fingerprint the installed Python sources independently of their location."""
    files = {path.relative_to(package).as_posix(): _file_sha256(path) for path in package.rglob("*.py")}
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(manifest).hexdigest()


def _catalog_metadata(config):
    identities = {}
    fingerprints = {}
    for line in config.lines:
        identities[line.name] = {}
        for key in ("catalog", "zeeman_catalog"):
            path = getattr(line, key)
            if path is None:
                continue
            if path not in fingerprints:
                fingerprints[path] = _file_sha256(path)
            identities[line.name][key] = {"path": str(path), "sha256": fingerprints[path]}
    return identities


def _save(path, arrays, metadata, *, overwrite):
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    for name, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"forward product {name!r} contains non-finite values. Check the model and transfer limits.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{path.stem}-", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(
                stream, **arrays,
                metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)),
            )
            stream.close()
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jaxpolrt", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    command = subcommands.add_parser("forward", help="render a finite-depth dust or molecular-line observation")
    command.add_argument("--config", type=Path, help="TOML configuration file")
    command.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE",
                         help="override any configuration key using a TOML value; may be repeated")
    command.add_argument("--print-config", action="store_true", help="print the validated config and exit")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, overrides=args.overrides)
        if args.print_config:
            print(json.dumps(config_to_mapping(config), indent=2))
            return
        output = config.run.output
        if output is None or output.suffix.lower() != ".npz":
            raise ValueError("set run.output to a .npz file for CLI runs")
        if config.input.format == "arrays":
            raise ValueError("CLI runs need input.format set to npz or corefinder")
        resolved_output = output.resolve()
        if resolved_output == config.input.path.resolve():
            raise ValueError("run.output must differ from input.path")
        for line in config.lines:
            paths = (line.catalog, line.zeeman_catalog)
            if any(path is not None and resolved_output == path.resolve() for path in paths):
                raise ValueError(f"run.output must differ from the catalog paths for lines.{line.name}")
        if config.illumination is not None and any(
            resolved_output == path.resolve() for path in illumination_file_paths(config.illumination)
        ):
            raise ValueError("run.output must differ from the illumination model files")
        if output.exists() and not config.run.overwrite:
            raise FileExistsError(f"{output} exists. Set run.overwrite=true to replace it.")
        jax.config.update("jax_enable_x64", config.run.precision == "float64")
        input_digest = _file_sha256(config.input.path)
        catalogs = _catalog_metadata(config)
        products, camera = _run_scene(config)
        if config.illumination is not None:
            failed = np.flatnonzero(~np.asarray(products["illumination_converged"]))
            if failed.size:
                frequency = np.asarray(products["illumination_frequency_hz"])[failed[0]]
                residual = np.asarray(products["illumination_relative_residual"])[failed[0]]
                message = (
                    f"illumination scattering failed in {failed.size} bands. "
                    f"First failure at {frequency:.6g} Hz with relative equation residual {residual:.3g}."
                )
                if config.illumination.phase_function in ("mueller", "aligned_dipole"):
                    angular = np.asarray(products["illumination_angular_conservation_error"])[failed[0]]
                    message += (
                        f" The angular conservation defect is {angular:.3g}. "
                        "Check the optical model and the illumination angular rule."
                    )
                raise ValueError(message)
            axes = config.observation.los_axes or (config.observation.los_axis,)
            for axis in axes:
                prefix = view_product_prefix(axis) if len(axes) > 1 else ""
                failed = np.flatnonzero(~np.asarray(products[prefix + "illumination_camera_valid"]))
                if failed.size:
                    frequency = np.asarray(products["illumination_frequency_hz"])[failed[0]]
                    view = f"view {axis}" if len(axes) > 1 else "the configured view"
                    raise ValueError(f"illumination camera produced non-finite Stokes values for {view} at {frequency:.6g} Hz")
        for line in config.lines:
            if line.mode not in _EXCITATION_LINE_MODES:
                continue
            prefix = f"line_{line.name}_excitation_"
            convergence = np.asarray(products[prefix + "converged"])
            if convergence.all():
                continue
            if line.mode not in _NONLOCAL_LINE_MODES:
                failed = np.count_nonzero(~convergence)
                raise ValueError(f"lines.{line.name} excitation failed in {failed} cells")
            minimum = float(products[prefix + "minimum_profile_coverage"])
            maximum = float(products[prefix + "maximum_profile_coverage"])
            threshold = line.nonlocal_excitation.minimum_profile_coverage
            if not (0 < minimum and threshold <= minimum <= maximum <= 2 - threshold):
                raise ValueError(
                    f"lines.{line.name}: non-local excitation profile integrals range from {minimum:.6g} to {maximum:.6g}. "
                    f"Expected {threshold:.6g} to {2 - threshold:.6g}. Widen the nonlocal_excitation velocity "
                    "range for missing wings or increase its channels to resolve narrow lines."
                )
            residual = float(np.max(np.asarray(products[prefix + "relative_balance_error"])))
            iterations = int(products[prefix + "iterations"])
            raise ValueError(
                f"lines.{line.name}: non-local excitation failed after {iterations} iterations "
                f"(maximum relative balance error {residual:.6g}). Inspect the input and the solver settings."
            )
        metadata = _metadata(config, products, input_digest, catalogs, camera)
        _save(output, products, metadata, overwrite=config.run.overwrite)
        print(f"Wrote {output}")
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as error:
        command.error(str(error))


if __name__ == "__main__":
    main()
