"""Shared Python and command-line entry points for array-first forward runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from typing import Mapping

import jax
import numpy as np

from .config import ForwardConfig, config_from_mapping, config_to_mapping, load_config
from .corefinder import load_corefinder
from .forward import observer_axes, render_forward


_INPUT_FIELDS = (
    "density", "velocity", "magnetic_field", "cell_size_m", "temperature_k",
    "dust_temperature_k", "gas_temperature_k", "dust_alignment",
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


def load_forward_fields(config: ForwardConfig) -> dict:
    """Read the configured SI NPZ or CoreFinder file into NumPy arrays."""
    inputs = config.input
    if inputs.format == "arrays":
        raise ValueError("supply fields= when input.format is arrays")
    if inputs.format == "corefinder":
        polarizing_dust = config.dust is not None and np.any(np.asarray(config.dust.kappa_p_m2_kg) != 0)
        return load_corefinder(
            inputs.path,
            density_unit_kg_m3=inputs.density_unit_kg_m3,
            velocity_unit_m_s=inputs.velocity_unit_m_s,
            magnetic_field_unit_t=inputs.magnetic_field_unit_t,
            length_unit_m=inputs.length_unit_m,
            core_mask_only=inputs.core_mask_only,
            core_mask_threshold=inputs.core_mask_threshold,
            include_magnetic_field=config.zeeman is not None or polarizing_dust,
        )

    source = np.load(inputs.path, allow_pickle=False)
    if not isinstance(source, np.lib.npyio.NpzFile):
        raise ValueError("input.format=npz requires a NumPy .npz archive")
    with source:
        fields = {name: source[name] for name in _INPUT_FIELDS if name in source}
    for name, array in fields.items():
        if array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
            raise ValueError(f"NPZ field {name!r} must be finite and real")
        if name == "density" and np.any(array < 0):
            raise ValueError("NPZ density must be nonnegative")
        if (name.endswith("temperature_k") or name == "cell_size_m") and np.any(array <= 0):
            raise ValueError(f"NPZ field {name!r} must be positive")
        if name == "dust_alignment" and np.any((array < 0) | (array > 1)):
            raise ValueError("NPZ dust_alignment must be between zero and one")
    if config.dust is not None and "dust_alignment" in fields and fields["dust_alignment"].size:
        aligned = abs(np.asarray(config.dust.kappa_p_m2_kg)) * fields["dust_alignment"].max()
        if np.any(np.asarray(config.dust.kappa_i_m2_kg) < aligned):
            raise ValueError("dust.kappa_i_m2_kg must cover the maximum NPZ aligned polarized opacity")
    return fields


def run_forward(config: ForwardConfig | Mapping, *, fields: Mapping | None = None) -> dict[str, jax.Array]:
    """Run the configured forward calculation and return native JAX arrays.

    A mapping config is validated like a TOML file. When fields are supplied,
    they are SI arrays. Otherwise the configured input file is loaded.
    Use render_forward directly when tracing repeated model evaluations.
    """
    if not isinstance(config, ForwardConfig):
        config = config_from_mapping(config)
    return render_forward(config, load_forward_fields(config) if fields is None else fields)


def _metadata(config, arrays, input_digest):
    return {
        "schema_version": 1,
        "config": config_to_mapping(config),
        "view": config.observation.view,
        "observer_side": config.observation.view,
        "los_axis": config.observation.los_axis,
        "camera_axes_in_world": observer_axes(config.observation.view),
        "stokes_order": ["I", "Q", "U", "V"],
        "positive_los": "away_from_observer",
        "positive_stokes_q_axis": "camera_x",
        "intensity_datum": "absolute_emergent",
        "products": {
            name: {"axes": _PRODUCTS[name][0], "unit": _PRODUCTS[name][1]}
            for name in arrays
        },
        "input_sha256": input_digest,
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
    }


def _save(path, arrays, metadata, *, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{path.stem}-", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(
                stream, **{name: np.asarray(value) for name, value in arrays.items()},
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
    command = subcommands.add_parser("forward", help="render a finite-depth dust and/or Zeeman observation")
    command.add_argument("--config", type=Path, help="TOML configuration file")
    command.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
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
        if output.resolve() == config.input.path.resolve():
            raise ValueError("run.output must differ from input.path")
        if output.exists() and not config.run.overwrite:
            raise FileExistsError(f"{output} exists. Set run.overwrite=true to replace it.")
        jax.config.update("jax_enable_x64", config.run.precision == "float64")
        with config.input.path.open("rb") as stream:
            input_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        products = run_forward(config)
        _save(output, products, _metadata(config, products, input_digest), overwrite=config.run.overwrite)
        print(f"Wrote {output}")
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as error:
        command.error(str(error))


if __name__ == "__main__":
    main()
