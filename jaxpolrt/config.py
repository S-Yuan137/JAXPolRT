"""Configuration for the array-first molecular-cloud forward workflow."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import re
import tomllib


_SCHEMA_VERSION = 1
_OVERRIDE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?")
_OBSERVER_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")
ScalarOrVector = float | tuple[float, ...]


def _opposite_axis(axis: str) -> str:
    return ("-" if axis[0] == "+" else "+") + axis[1]


@dataclass(frozen=True)
class InputConfig:
    """Input source, cell spacing and optional CoreFinder conversion overrides."""

    format: str = "arrays"
    path: Path | None = None
    cell_size_m: ScalarOrVector | None = None
    density_unit_kg_m3: float | None = None
    velocity_unit_m_s: float | None = None
    magnetic_field_unit_t: float | None = None
    length_unit_m: float | None = None
    core_mask_only: bool = False
    core_mask_threshold: float | None = None


@dataclass(frozen=True)
class DustConfig:
    """Finite-depth thermal dust parameters with mass opacities in m²/kg."""

    kappa_i_m2_kg: ScalarOrVector
    kappa_p_m2_kg: ScalarOrVector = 0.0
    temperature_k: float | None = None
    alignment: float = 1.0
    background_temperature_k: float = 0.0


@dataclass(frozen=True)
class ZeemanConfig:
    """LTE Zeeman triplet parameters.

    The signed coefficient is defined by V = C B_los dI/dν in the weak-field
    limit, with B_los positive away from the observer.
    """

    rest_frequency_hz: float
    coefficient_hz_per_t: float
    temperature_k: float | None = None
    sigma_velocity_m_s: float | None = None
    micro_sigma_m_s: float | None = None
    molecular_mass_kg: float | None = None
    integrated_extinction_hz_m2_kg: float | None = None
    abundance_per_h2: float | None = None
    einstein_a_s: float | None = None
    level_energies_k: tuple[float, ...] | None = None
    level_weights: tuple[float, ...] | None = None
    upper_level: int | None = None
    lower_level: int | None = None
    background_temperature_k: float = 2.725


@dataclass(frozen=True)
class ObservationConfig:
    """Resolved observer side and positive-receding spectral sampling."""

    view: str = "+z"
    dust_frequencies_hz: tuple[float, ...] | None = None
    line_velocity_min_m_s: float | None = None
    line_velocity_max_m_s: float | None = None
    line_channels: int | None = None

    @property
    def los_axis(self) -> str:
        """World direction of increasing depth from the observer into the cloud."""
        return _opposite_axis(self.view)


@dataclass(frozen=True)
class RunConfig:
    """Floating-point precision, spectral batching and optional array output."""

    precision: str = "float64"
    channel_batch_size: int = 8
    output: Path | None = None
    overwrite: bool = False


@dataclass(frozen=True)
class ForwardConfig:
    """Resolved forward model, observation, and runtime options."""

    input: InputConfig
    dust: DustConfig | None
    zeeman: ZeemanConfig | None
    observation: ObservationConfig
    run: RunConfig
    schema_version: int = _SCHEMA_VERSION


def _table(value, name):
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a table with string keys")
    return dict(value)


def _section(mapping, name, kind, *, extra_keys=()):
    values = _table(mapping.get(name, {}), name)
    unknown = set(values).difference(kind.__dataclass_fields__, extra_keys)
    if unknown:
        raise ValueError(f"unknown configuration key {name}.{min(unknown)}")
    return values


def _number(value, name, *, minimum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _vector(value, name, **constraints):
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{name} must be a numeric vector")
    result = tuple(_number(item, name, **constraints) for item in value)
    if not result:
        raise ValueError(f"{name} must be nonempty")
    return result


def _scalar_or_vector(value, name, **constraints):
    if isinstance(value, Real):
        return _number(value, name, **constraints)
    return _vector(value, name, **constraints)


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _choice(value, name, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")
    return value


def _path(value, name, base):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty path")
    return (base / Path(value).expanduser()).resolve()


def _required(values, section, key):
    if values.get(key) is None:
        raise ValueError(f"{section}.{key} is required")
    return values[key]


def _optional_number(values, section, key, **constraints):
    value = values.get(key)
    return None if value is None else _number(value, f"{section}.{key}", **constraints)


def _input_config(values, base):
    kind = _choice(values.get("format", "arrays"), "input.format", ("arrays", "npz", "corefinder"))
    path = _path(values.get("path"), "input.path", base)
    if kind == "arrays" and path is not None:
        raise ValueError("input.path applies to npz or corefinder input")
    if kind != "arrays" and path is None:
        raise ValueError(f"input.path is required for {kind} input")
    cell_size = values.get("cell_size_m")
    if cell_size is not None:
        cell_size = _scalar_or_vector(cell_size, "input.cell_size_m", positive=True)
        if isinstance(cell_size, tuple) and len(cell_size) != 3:
            raise ValueError("input.cell_size_m must be a scalar or an XYZ triplet")
    units = {
        key: _optional_number(values, "input", key, positive=True)
        for key in ("density_unit_kg_m3", "velocity_unit_m_s", "magnetic_field_unit_t", "length_unit_m")
    }
    mask_only = _boolean(values.get("core_mask_only", False), "input.core_mask_only")
    mask_threshold = _optional_number(values, "input", "core_mask_threshold")
    if kind != "corefinder" and (mask_only or any(value is not None for value in units.values())):
        raise ValueError("input unit overrides and core_mask_only apply to corefinder input")
    if mask_threshold is not None and not mask_only:
        raise ValueError("input.core_mask_threshold requires input.core_mask_only")
    return InputConfig(
        kind, path, cell_size, core_mask_only=mask_only, core_mask_threshold=mask_threshold, **units,
    )


def _dust_config(values, frequencies):
    intensity = _scalar_or_vector(
        _required(values, "dust", "kappa_i_m2_kg"), "dust.kappa_i_m2_kg", minimum=0,
    )
    polarized = _scalar_or_vector(values.get("kappa_p_m2_kg", 0), "dust.kappa_p_m2_kg")
    alignment = _number(values.get("alignment", 1), "dust.alignment", minimum=0)
    if alignment > 1:
        raise ValueError("dust.alignment must be at most 1")
    opacities = []
    for key, opacity in (("kappa_i_m2_kg", intensity), ("kappa_p_m2_kg", polarized)):
        if isinstance(opacity, tuple) and len(opacity) != len(frequencies):
            raise ValueError(f"dust.{key} must be scalar or have one value per dust frequency")
        opacities.append(opacity if isinstance(opacity, tuple) else (opacity,) * len(frequencies))
    if any(kappa_i < abs(kappa_p) * alignment for kappa_i, kappa_p in zip(*opacities, strict=True)):
        raise ValueError("dust.kappa_i_m2_kg must cover the aligned polarized opacity in every band")
    return DustConfig(
        kappa_i_m2_kg=intensity,
        kappa_p_m2_kg=polarized,
        temperature_k=_optional_number(values, "dust", "temperature_k", positive=True),
        alignment=alignment,
        background_temperature_k=_number(
            values.get("background_temperature_k", 0), "dust.background_temperature_k", minimum=0,
        ),
    )


def _zeeman_config(values):
    rest = _number(_required(values, "zeeman", "rest_frequency_hz"), "zeeman.rest_frequency_hz", positive=True)
    coefficient = _number(_required(values, "zeeman", "coefficient_hz_per_t"), "zeeman.coefficient_hz_per_t")
    sigma = _optional_number(values, "zeeman", "sigma_velocity_m_s", positive=True)
    micro = _optional_number(values, "zeeman", "micro_sigma_m_s", minimum=0)
    mass = _optional_number(values, "zeeman", "molecular_mass_kg", positive=True)
    if sigma is None and (micro is None or mass is None):
        raise ValueError("zeeman requires sigma_velocity_m_s or both micro_sigma_m_s and molecular_mass_kg")
    if sigma is not None and micro is not None:
        raise ValueError("choose one Zeeman width: sigma_velocity_m_s or thermal plus micro_sigma_m_s")

    extinction = _optional_number(values, "zeeman", "integrated_extinction_hz_m2_kg", positive=True)
    lte = {}
    lte_keys = ("abundance_per_h2", "einstein_a_s", "level_energies_k", "level_weights", "upper_level", "lower_level")
    if extinction is None:
        for key in lte_keys:
            _required(values, "zeeman", key)
        for key in ("abundance_per_h2", "einstein_a_s"):
            lte[key] = _number(values[key], f"zeeman.{key}", positive=True)
        energies = _vector(values["level_energies_k"], "zeeman.level_energies_k")
        weights = _vector(values["level_weights"], "zeeman.level_weights", positive=True)
        upper = _integer(values["upper_level"], "zeeman.upper_level")
        lower = _integer(values["lower_level"], "zeeman.lower_level")
        if len(energies) != len(weights):
            raise ValueError("Zeeman level energies and weights must describe the same levels")
        if max(upper, lower) >= len(energies) or upper == lower or energies[upper] < energies[lower]:
            raise ValueError("Zeeman upper and lower indices must refer to distinct, ordered energy levels")
        lte.update(level_energies_k=energies, level_weights=weights, upper_level=upper, lower_level=lower)
    elif any(values.get(key) is not None for key in lte_keys):
        raise ValueError("choose one Zeeman opacity: integrated_extinction_hz_m2_kg or LTE spectroscopy")
    return ZeemanConfig(
        rest_frequency_hz=rest,
        coefficient_hz_per_t=coefficient,
        temperature_k=_optional_number(values, "zeeman", "temperature_k", positive=True),
        sigma_velocity_m_s=sigma,
        micro_sigma_m_s=micro,
        molecular_mass_kg=mass,
        integrated_extinction_hz_m2_kg=extinction,
        background_temperature_k=_number(
            values.get("background_temperature_k", 2.725), "zeeman.background_temperature_k", minimum=0,
        ),
        **lte,
    )


def _observation_config(values, dust, zeeman):
    los_axis, legacy_view = values.get("los_axis"), values.get("view")
    if los_axis is not None and legacy_view is not None:
        raise ValueError("choose observation.los_axis or legacy observation.view")
    if los_axis is None:
        # Existing configs expressed the side on which the observer sits.
        view = _choice("+z" if legacy_view is None else legacy_view, "observation.view", _OBSERVER_AXES)
    else:
        view = _opposite_axis(_choice(los_axis, "observation.los_axis", _OBSERVER_AXES))
    dust_frequencies = values.get("dust_frequencies_hz")
    if dust:
        dust_frequencies = _vector(
            _required(values, "observation", "dust_frequencies_hz"), "observation.dust_frequencies_hz", positive=True,
        )
    elif dust_frequencies is not None:
        raise ValueError("observation.dust_frequencies_hz requires a dust section")
    velocity_keys = ("line_velocity_min_m_s", "line_velocity_max_m_s", "line_channels")
    lower = upper = channels = None
    if zeeman:
        for key in velocity_keys:
            _required(values, "observation", key)
        lower = _number(values[velocity_keys[0]], f"observation.{velocity_keys[0]}")
        upper = _number(values[velocity_keys[1]], f"observation.{velocity_keys[1]}")
        channels = _integer(values[velocity_keys[2]], f"observation.{velocity_keys[2]}", minimum=2)
        if not -299_792_458 < lower < upper < 299_792_458:
            raise ValueError("observation line limits must be increasing and between -c and +c")
    elif any(values.get(key) is not None for key in velocity_keys):
        raise ValueError("observation line sampling requires a zeeman section")
    return ObservationConfig(view, dust_frequencies, lower, upper, channels)


def config_from_mapping(mapping, *, base_dir=None) -> ForwardConfig:
    """Validate a configuration mapping and resolve its file paths."""
    mapping = _table(mapping, "configuration")
    unknown = set(mapping) - ForwardConfig.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown configuration key {min(unknown)}")
    version = _integer(mapping.get("schema_version", _SCHEMA_VERSION), "schema_version")
    if version != _SCHEMA_VERSION:
        raise ValueError(f"unsupported configuration schema_version {version}")
    base = Path.cwd() if base_dir is None else Path(base_dir).expanduser().resolve()
    dust_setting, line_setting = mapping.get("dust"), mapping.get("zeeman")
    has_dust = dust_setting is not None and dust_setting is not False
    has_zeeman = line_setting is not None and line_setting is not False
    if not (has_dust or has_zeeman):
        raise ValueError("a dust or zeeman section is required")
    observation_values = _section(mapping, "observation", ObservationConfig, extra_keys=("los_axis",))
    if dust_setting is False:
        observation_values.pop("dust_frequencies_hz", None)
    if line_setting is False:
        for key in ("line_velocity_min_m_s", "line_velocity_max_m_s", "line_channels"):
            observation_values.pop(key, None)
    observation = _observation_config(observation_values, has_dust, has_zeeman)
    run = _section(mapping, "run", RunConfig)
    return ForwardConfig(
        input=_input_config(_section(mapping, "input", InputConfig), base),
        dust=_dust_config(_section(mapping, "dust", DustConfig), observation.dust_frequencies_hz) if has_dust else None,
        zeeman=_zeeman_config(_section(mapping, "zeeman", ZeemanConfig)) if has_zeeman else None,
        observation=observation,
        run=RunConfig(
            precision=_choice(run.get("precision", "float64"), "run.precision", ("float32", "float64")),
            channel_batch_size=_integer(run.get("channel_batch_size", 8), "run.channel_batch_size", minimum=1),
            output=_path(run.get("output"), "run.output", base),
            overwrite=_boolean(run.get("overwrite", False), "run.overwrite"),
        ),
        schema_version=version,
    )


def load_config(path=None, overrides=()) -> ForwardConfig:
    """Load TOML and apply ordered section.key=TOML_LITERAL overrides.

    The configuration directory is the base for all relative paths. For
    command-line-only configurations, the base is the working directory.
    """
    if path is None:
        values, base = {}, Path.cwd()
    else:
        config_path = Path(path).expanduser().resolve()
        with config_path.open("rb") as stream:
            values = tomllib.load(stream)
        base = config_path.parent
    for override in overrides:
        key, separator, literal = override.partition("=")
        key = key.strip()
        if not separator or not _OVERRIDE_KEY.fullmatch(key):
            raise ValueError(f"invalid override {override!r}. Expected section.key=TOML_LITERAL")
        try:
            parsed = tomllib.loads(f"value={literal}")
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"override {key} must be a TOML literal") from error
        if list(parsed) != ["value"]:
            raise ValueError(f"override {key} must contain one TOML literal")
        parent, dot, field = key.partition(".")
        if dot:
            if not isinstance(values.setdefault(parent, {}), dict):
                raise ValueError(f"cannot override {key} because {parent} is not a table")
            values[parent][field] = parsed["value"]
        else:
            values[parent] = parsed["value"]
    return config_from_mapping(values, base_dir=base)


def config_to_mapping(config: ForwardConfig) -> dict:
    """Return the resolved configuration as a JSON-compatible mapping."""
    def json_value(value):
        if isinstance(value, dict):
            return {key: json_value(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [json_value(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    result = json_value(asdict(config))
    result["observation"].pop("view")
    result["observation"]["los_axis"] = config.observation.los_axis
    return result
