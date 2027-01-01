"""Configuration for the array-first molecular-cloud forward workflow."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import hypot, isclose, isfinite, pi
from numbers import Integral, Real
from pathlib import Path
import re
import tomllib

import numpy as np

from ._constants import _LIGHT_SPEED
from ._krylov import CARTESIAN_SOLVERS
from .oblique import _sky_basis, _unit_vector


_SCHEMA_VERSION = 1
_OVERRIDE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")
_LINE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_OBSERVER_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")
_ANOMALOUS_LINE_MODES = ("zeeman", "zeeman_populations", "zeeman_escape_probability", "zeeman_nonlocal")
_POLARIZED_LINE_MODES = ("triplet", *_ANOMALOUS_LINE_MODES)
_LOCAL_LINE_MODES = ("escape_probability", "zeeman_escape_probability")
_NONLOCAL_LINE_MODES = ("nonlocal", "zeeman_nonlocal")
_EXCITATION_LINE_MODES = (*_LOCAL_LINE_MODES, *_NONLOCAL_LINE_MODES)
_PRESCRIBED_POPULATION_MODES = ("populations", "zeeman_populations")
_LINE_MODES = ("lte", "populations", "escape_probability", "nonlocal", *_POLARIZED_LINE_MODES)
_SAMPLING_KEYS = ("line_velocity_min_m_s", "line_velocity_max_m_s", "line_channels")
_NONLOCAL_SAMPLING_KEYS = ("velocity_min_m_s", "velocity_max_m_s", "channels")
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
class PointSourceConfig:
    """A resolved unpolarized stellar source at fixed world coordinates."""

    name: str
    position_m: tuple[float, float, float]
    temperature_k: float | None = None
    radius_m: float | None = None
    spectrum: Path | None = None
    spectral_luminosity_w_hz: tuple[float, ...] | None = None


@dataclass(frozen=True)
class IlluminationConfig:
    """Bands, prescribed dust optics and sources for polarized scattering."""

    frequencies_hz: tuple[float, ...]
    kappa_abs_m2_kg: ScalarOrVector | None = None
    kappa_sca_m2_kg: ScalarOrVector | None = None
    temperature_k: float = 0.0
    optical_model: Path | None = None
    boundary: Path | None = None
    boundary_direction: tuple[float, float, float] | None = None
    boundary_half_angle_deg: float | None = None
    source_model: Path | None = None
    sources: tuple[PointSourceConfig, ...] = ()
    grid_origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    directions: tuple[tuple[float, float, float], ...] | None = None
    weights_sr: tuple[float, ...] | None = None
    phase_function: str = "rayleigh"
    ray_batch_size: int = 64
    volume_geometry: str = "auto"
    krylov_restart: int = 24
    linear_solver: str = "gmres"
    mueller_preconditioner: str = "diagonal"
    mueller_active_cells: int | None = None
    mueller_angular_rank: int | None = None
    mueller_camera_only: bool = False

    def _validate_camera_only(self, view_count, include_mean_intensity):
        """Check the compact solve against the requested illumination products."""
        if not self.mueller_camera_only:
            return
        key = "illumination.mueller_camera_only"
        if self.phase_function != "mueller" or self.linear_solver != "gmres":
            raise ValueError(f"{key} requires phase_function=mueller and linear_solver=gmres")
        if self.mueller_active_cells is None:
            raise ValueError(f"{key} requires an explicit mueller_active_cells bound")
        if self.mueller_angular_rank is not None:
            raise ValueError(f"{key} is incompatible with mueller_angular_rank")
        if self.mueller_preconditioner not in ("diagonal", "isotropic"):
            raise ValueError(f"{key} requires mueller_preconditioner=diagonal or isotropic")
        if view_count != 1:
            raise ValueError(f"{key} requires exactly one camera view")
        if include_mean_intensity:
            raise ValueError(f"{key} cannot supply the mean intensity required by excitation_radiation=illumination")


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
    dust_kappa_i_m2_kg: float | None = None
    dust_kappa_p_m2_kg: float = 0.0


@dataclass(frozen=True)
class NonlocalExcitationConfig:
    """Static transport ordinates and convergence controls for a 3D line solve."""

    velocity_min_m_s: float
    velocity_max_m_s: float
    channels: int
    polar_order: int = 4
    azimuth_count: int = 8
    directions: tuple[tuple[float, float, float], ...] | None = None
    weights_sr: tuple[float, ...] | None = None
    ray_batch_size: int = 64
    minimum_profile_coverage: float = 0.995
    max_iterations: int = 500
    tolerance: float | None = None
    linear_max_iterations: int = 16
    linear_tolerance: float | None = None
    spectral_batch_size: int = 64
    krylov_restart: int | None = None
    chord_order: int = 1
    chord_layout: str = "compact"


@dataclass(frozen=True)
class LineConfig:
    """Resolved model and channel grid for catalog-selected transitions."""

    name: str
    mode: str
    catalog: Path
    transitions: tuple[int, ...]
    line_velocity_min_m_s: float
    line_velocity_max_m_s: float
    line_channels: int
    zeeman_catalog: Path | None = None
    levels: int | None = None
    temperature_k: float | None = None
    abundance_per_h2: float | None = None
    micro_sigma_m_s: float = 0.0
    escape_length_m: float | None = None
    collider_fractions: tuple[tuple[int, float], ...] = ()
    background_temperature_k: float = 2.725
    dispersion: bool | None = None
    damping: str | None = None
    dust_kappa_i_m2_kg: float | None = None
    dust_kappa_p_m2_kg: float = 0.0
    excitation_radiation: str = "blackbody"
    nonlocal_excitation: NonlocalExcitationConfig | None = None
    axial_depth_block: int | None = None


@dataclass(frozen=True)
class ObliqueConfig:
    """Static parallel-ray camera with the line of sight positive away."""

    los_direction: tuple[float, float, float]
    sky_up: tuple[float, float, float] | None = None
    pixel_size_m: tuple[float, float] | None = None
    image_shape: tuple[int, int] | None = None
    subpixels: int = 2
    ray_batch_size: int = 64
    column_density: bool = False
    group_by_depth: bool = False


@dataclass(frozen=True)
class ObservationConfig:
    """Resolved observer side and positive-receding spectral sampling."""

    view: str | None = "+z"
    dust_frequencies_hz: tuple[float, ...] | None = None
    line_velocity_min_m_s: float | None = None
    line_velocity_max_m_s: float | None = None
    line_channels: int | None = None
    los_axes: tuple[str, ...] | None = None
    beam_fwhm_arcsec: tuple[float, float] | None = None
    beam_position_angle_deg: float = 0.0
    distance_m: float | None = None
    receiver_velocity_edges_m_s: tuple[float, ...] | None = None
    beam_half_width: int = 8
    oblique: ObliqueConfig | None = None
    output_contrast: bool = False
    receiver_gauss_order: int | None = None

    @property
    def los_axis(self) -> str | None:
        """Signed world axis of increasing depth for an axis-aligned view."""
        if self.oblique is not None:
            return None
        return self.los_axes[0] if self.los_axes else _opposite_axis(self.view)


@dataclass(frozen=True)
class RunConfig:
    """Floating-point precision, spectral batching and optional array output."""

    precision: str = "float64"
    channel_batch_size: int = 8
    output: Path | None = None
    overwrite: bool = False
    axial_tile_rows: int | None = None


@dataclass(frozen=True)
class ForwardConfig:
    """Resolved forward model, observation, and runtime options."""

    input: InputConfig
    dust: DustConfig | None
    zeeman: ZeemanConfig | None
    observation: ObservationConfig
    run: RunConfig
    schema_version: int = _SCHEMA_VERSION
    lines: tuple[LineConfig, ...] = ()
    illumination: IlluminationConfig | None = None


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
    intensity_value = (
        values.get("kappa_i_m2_kg", 0) if frequencies is None else _required(values, "dust", "kappa_i_m2_kg")
    )
    intensity = _scalar_or_vector(intensity_value, "dust.kappa_i_m2_kg", minimum=0)
    polarized = _scalar_or_vector(values.get("kappa_p_m2_kg", 0), "dust.kappa_p_m2_kg")
    alignment = _number(values.get("alignment", 1), "dust.alignment", minimum=0)
    if alignment > 1:
        raise ValueError("dust.alignment must be at most 1")
    if frequencies is not None:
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


def _xyz(value, name):
    vector = _vector(value, name)
    if len(vector) != 3:
        raise ValueError(f"{name} must be an XYZ triplet")
    return vector


def _unit_xyz(value, name):
    vector = _xyz(value, name)
    if not isclose(hypot(*vector), 1.0, rel_tol=1e-10):
        raise ValueError(f"{name} must contain unit XYZ vectors")
    return vector


def _point_source_tables(values, base):
    tables = {}
    for name, raw in _table(values, "illumination.sources").items():
        if not _LINE_NAME.fullmatch(name):
            raise ValueError(f"invalid illumination source name {name!r}. Use letters, digits and underscores")
        section = f"illumination.sources.{name}"
        source = _table(raw, section)
        unknown = set(source) - (PointSourceConfig.__dataclass_fields__.keys() - {"name"})
        if unknown:
            raise ValueError(f"unknown configuration key {section}.{min(unknown)}")
        if "spectrum" in source:
            source["spectrum"] = _path(source["spectrum"], f"{section}.spectrum", base)
        tables[name] = source
    return tables


def _point_source_config(name, source, bands):
    section = f"illumination.sources.{name}"
    position = _xyz(_required(source, section, "position_m"), f"{section}.position_m")
    spectrum = source.get("spectrum")
    luminosity = source.get("spectral_luminosity_w_hz")
    temperature = _optional_number(source, section, "temperature_k", positive=True)
    radius = _optional_number(source, section, "radius_m", positive=True)
    if luminosity is not None:
        luminosity = _vector(luminosity, f"{section}.spectral_luminosity_w_hz", minimum=0)
        if len(luminosity) != bands:
            raise ValueError(f"{section}.spectral_luminosity_w_hz must have one value per illumination frequency")
    blackbody = temperature is not None or radius is not None
    if sum((spectrum is not None, luminosity is not None, blackbody)) != 1 or (
        blackbody and (temperature is None or radius is None)
    ):
        raise ValueError(f"{section} requires temperature_k and radius_m, a spectrum path, or a luminosity vector")
    return PointSourceConfig(name, position, temperature, radius, spectrum, luminosity)


def _angular_quadrature(values, section):
    directions, weights = (values.get(key) for key in ("directions", "weights_sr"))
    if (directions is None) != (weights is None):
        raise ValueError(f"{section}.directions and {section}.weights_sr must be supplied together")
    if directions is None:
        return None, None
    if isinstance(directions, (str, bytes, Mapping)) or not isinstance(directions, Iterable):
        raise ValueError(f"{section}.directions must be a sequence of unit XYZ vectors")
    directions = tuple(_unit_xyz(direction, f"{section}.directions") for direction in directions)
    weights = _vector(weights, f"{section}.weights_sr", positive=True)
    if len(directions) != len(weights):
        raise ValueError(f"{section}.directions requires one unit XYZ vector per solid-angle weight")
    if not isclose(sum(weights), 4 * pi, rel_tol=1e-10):
        raise ValueError(f"{section}.weights_sr must sum to 4*pi steradians")
    return directions, weights


def _illumination_config(values, base):
    def option(key):
        return values.get(key, getattr(IlluminationConfig, key))

    section = "illumination"
    frequency = _vector(_required(values, section, "frequencies_hz"), f"{section}.frequencies_hz", positive=True)
    if len(frequency) != len(set(frequency)):
        raise ValueError("illumination.frequencies_hz must contain distinct frequencies")
    phase = _choice(
        option("phase_function"), f"{section}.phase_function", ("rayleigh", "mueller", "aligned_dipole"),
    )
    volume_geometry = _choice(
        option("volume_geometry"), f"{section}.volume_geometry", ("auto", "explicit", "streamed", "sweep"),
    )
    if phase == "aligned_dipole" and volume_geometry != "auto":
        raise ValueError("illumination.volume_geometry is only configurable for rayleigh and mueller")
    solver = _choice(option("linear_solver"), f"{section}.linear_solver", CARTESIAN_SOLVERS)
    preconditioner = _choice(
        option("mueller_preconditioner"), f"{section}.mueller_preconditioner",
        ("diagonal", "isotropic", "diffusion"),
    )
    if phase != "mueller" and any(key.startswith("mueller_") for key in values):
        raise ValueError("illumination.mueller_* controls require phase_function=mueller")
    if preconditioner == "diffusion" and solver == "source_iteration":
        raise ValueError("illumination.mueller_preconditioner=diffusion requires gmres or bicgstab")
    restrictions = {}
    for key in ("mueller_active_cells", "mueller_angular_rank"):
        if values.get(key) is not None:
            if solver != "gmres":
                raise ValueError(f"illumination.{key} requires linear_solver=gmres")
            restrictions[key] = _integer(values[key], f"{section}.{key}", minimum=1)
    optical_model = _path(values.get("optical_model"), f"{section}.optical_model", base)
    opacities = {}
    for key in ("kappa_abs_m2_kg", "kappa_sca_m2_kg"):
        value = values.get(key)
        if phase == "aligned_dipole":
            if value is not None:
                raise ValueError(f"illumination.{key} is incompatible with aligned_dipole. Supply optical tensors.")
        elif optical_model is not None and value is not None:
            raise ValueError(f"illumination.{key} cannot be combined with illumination.optical_model")
        elif optical_model is None:
            value = _scalar_or_vector(0 if value is None else value, f"{section}.{key}", minimum=0)
            if isinstance(value, tuple) and len(value) != len(frequency):
                raise ValueError(f"illumination.{key} must be scalar or have one value per illumination frequency")
        opacities[key] = value

    directions, weights = _angular_quadrature(values, section)
    if restrictions.get("mueller_angular_rank", 0) > 4 * (6 if directions is None else len(directions)):
        raise ValueError("illumination.mueller_angular_rank cannot exceed four times the number of directions")

    boundary_direction = values.get("boundary_direction")
    boundary_angle = _optional_number(values, section, "boundary_half_angle_deg", positive=True)
    if (boundary_direction is None) != (boundary_angle is None):
        raise ValueError("illumination.boundary_direction and illumination.boundary_half_angle_deg must be supplied together")
    if boundary_direction is not None:
        boundary_direction = _unit_xyz(boundary_direction, "illumination.boundary_direction")
        if boundary_angle > 180:
            raise ValueError("illumination.boundary_half_angle_deg must be at most 180")

    source_model = _path(values.get("source_model"), f"{section}.source_model", base)
    tables = {}
    if source_model is not None:
        with source_model.open("rb") as stream:
            model = tomllib.load(stream)
        if set(model) != {"sources"}:
            raise ValueError(f"illumination.source_model {source_model} must contain a single top-level sources table")
        tables = _point_source_tables(model["sources"], source_model.parent)
    for name, overrides in _point_source_tables(values.get("sources", {}), base).items():
        tables.setdefault(name, {}).update(overrides)
    return IlluminationConfig(
        frequencies_hz=frequency,
        temperature_k=_number(option("temperature_k"), f"{section}.temperature_k", minimum=0),
        optical_model=optical_model,
        phase_function=phase,
        ray_batch_size=_integer(option("ray_batch_size"), f"{section}.ray_batch_size", minimum=1),
        volume_geometry=volume_geometry,
        krylov_restart=_integer(option("krylov_restart"), f"{section}.krylov_restart", minimum=1),
        linear_solver=solver,
        mueller_preconditioner=preconditioner,
        mueller_camera_only=_boolean(option("mueller_camera_only"), f"{section}.mueller_camera_only"),
        **restrictions,
        boundary=_path(values.get("boundary"), f"{section}.boundary", base),
        boundary_direction=boundary_direction,
        boundary_half_angle_deg=boundary_angle,
        source_model=source_model,
        sources=tuple(_point_source_config(name, source, len(frequency)) for name, source in tables.items()),
        grid_origin_m=_xyz(option("grid_origin_m"), f"{section}.grid_origin_m"),
        directions=directions,
        weights_sr=weights,
        **opacities,
    )


def _line_radiation(values, section, dust):
    """Shared gas temperature, incident bath and optional continuum in a line window."""
    intensity = _optional_number(values, section, "dust_kappa_i_m2_kg", minimum=0)
    polarized = _number(values.get("dust_kappa_p_m2_kg", 0), f"{section}.dust_kappa_p_m2_kg")
    if intensity is None:
        if polarized != 0:
            raise ValueError(f"{section}.dust_kappa_p_m2_kg requires dust_kappa_i_m2_kg")
    elif dust is None:
        raise ValueError(f"{section}.dust_kappa_i_m2_kg requires a dust section")
    elif intensity < abs(polarized) * dust.alignment:
        raise ValueError(f"{section}.dust_kappa_i_m2_kg must cover the aligned polarized opacity")
    return {
        "temperature_k": _optional_number(values, section, "temperature_k", positive=True),
        "background_temperature_k": _number(
            values.get("background_temperature_k", 2.725), f"{section}.background_temperature_k", minimum=0,
        ),
        "dust_kappa_i_m2_kg": intensity,
        "dust_kappa_p_m2_kg": polarized,
    }


def _zeeman_config(values, dust):
    rest = _number(_required(values, "zeeman", "rest_frequency_hz"), "zeeman.rest_frequency_hz", positive=True)
    coefficient = _number(_required(values, "zeeman", "coefficient_hz_per_t"), "zeeman.coefficient_hz_per_t")
    sigma = _optional_number(values, "zeeman", "sigma_velocity_m_s", positive=True)
    micro = _optional_number(values, "zeeman", "micro_sigma_m_s", minimum=0)
    mass = _optional_number(values, "zeeman", "molecular_mass_kg", positive=True)
    if sigma is None and (micro is None or mass is None):
        raise ValueError("zeeman requires sigma_velocity_m_s or both micro_sigma_m_s and molecular_mass_kg")
    if sigma is not None and micro is not None:
        raise ValueError("choose one Zeeman width: sigma_velocity_m_s or thermal plus micro_sigma_m_s")

    extinction = _optional_number(values, "zeeman", "integrated_extinction_hz_m2_kg", minimum=0)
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
        sigma_velocity_m_s=sigma,
        micro_sigma_m_s=micro,
        molecular_mass_kg=mass,
        integrated_extinction_hz_m2_kg=extinction,
        **_line_radiation(values, "zeeman", dust),
        **lte,
    )


@lru_cache(maxsize=16)
def _receiver_rule(edges, order, precision):
    """Host-only nodes in receding m/s and normalized weights shared by all bins."""
    x, w = np.polynomial.legendre.leggauss(order)
    e = np.asarray(edges)
    nodes = (e[:-1, None] + np.diff(e)[:, None] * ((1 + x) / 2)).astype(precision)
    bounds = e.astype(precision)
    if not (np.all(nodes[:, 0] > bounds[:-1]) and np.all(nodes[:, -1] < bounds[1:])
            and np.all(np.diff(nodes.ravel()) > 0) and np.all(np.diff(bounds) > 0)):
        raise ValueError("receiver Gauss nodes or edges unresolved at run.precision")
    weights = (w / 2).astype(precision)
    if not (np.all(weights > 0) and np.isclose(weights.sum(), 1, rtol=4 * np.finfo(precision).eps)):
        raise ValueError("invalid receiver Gauss weights")
    return tuple(nodes.ravel()), tuple(weights)


def _velocity_sampling(values, section, *, defaults=(None, None, None), required=False, keys=_SAMPLING_KEYS):
    sampling = {
        key: default if values.get(key) is None else values[key]
        for key, default in zip(keys, defaults, strict=True)
    }
    if required:
        for key in keys:
            _required(sampling, section, key)
    lower = _optional_number(sampling, section, keys[0])
    upper = _optional_number(sampling, section, keys[1])
    count = sampling[keys[2]]
    if count is not None:
        count = _integer(count, f"{section}.{keys[2]}", minimum=2)
    if (any(value is not None and abs(value) >= _LIGHT_SPEED for value in (lower, upper))
            or (lower is not None and upper is not None and lower >= upper)):
        raise ValueError(f"{section} line limits must be increasing and between -c and +c")
    return lower, upper, count


def _nonlocal_excitation_config(settings, section):
    values = _section({section: settings}, section, NonlocalExcitationConfig)
    lower, upper, channels = _velocity_sampling(values, section, required=True, keys=_NONLOCAL_SAMPLING_KEYS)
    directions, weights = _angular_quadrature(values, section)
    coverage = _number(values.get("minimum_profile_coverage", 0.995), f"{section}.minimum_profile_coverage", minimum=0)
    if coverage > 1:
        raise ValueError(f"{section}.minimum_profile_coverage must be at most 1")
    order = _integer(values.get("chord_order", 1), f"{section}.chord_order", minimum=1)
    layout = _choice(values.get("chord_layout", "compact"), f"{section}.chord_layout", ("compact", "grouped"))
    if order > 6:
        raise ValueError(f"{section}.chord_order must be at most 6")
    if layout == "grouped" and order == 1:
        raise ValueError(f"{section}.chord_layout=grouped requires chord_order >= 2")
    return NonlocalExcitationConfig(
        chord_order=order, chord_layout=layout,
        velocity_min_m_s=lower, velocity_max_m_s=upper, channels=channels,
        polar_order=_integer(values.get("polar_order", 4), f"{section}.polar_order", minimum=1),
        azimuth_count=_integer(values.get("azimuth_count", 8), f"{section}.azimuth_count", minimum=1),
        directions=directions, weights_sr=weights,
        ray_batch_size=_integer(values.get("ray_batch_size", 64), f"{section}.ray_batch_size", minimum=1),
        minimum_profile_coverage=coverage,
        max_iterations=_integer(values.get("max_iterations", 500), f"{section}.max_iterations", minimum=1),
        tolerance=_optional_number(values, section, "tolerance", positive=True),
        linear_max_iterations=_integer(values.get("linear_max_iterations", 16), f"{section}.linear_max_iterations", minimum=1),
        linear_tolerance=_optional_number(values, section, "linear_tolerance", positive=True),
        spectral_batch_size=_integer(values.get("spectral_batch_size", 64), f"{section}.spectral_batch_size", minimum=1),
        krylov_restart=(None if values.get("krylov_restart") is None else
                        _integer(values["krylov_restart"], f"{section}.krylov_restart", minimum=1)),
    )


def _oblique_config(settings):
    section = "observation.oblique"
    values = _section({section: settings}, section, ObliqueConfig)
    los = _vector(_required(values, section, "los_direction"), f"{section}.los_direction")
    if len(los) != 3 or not any(los):
        raise ValueError(f"{section}.los_direction must be a nonzero XYZ vector")
    up = values.get("sky_up")
    if up is not None:
        up = _vector(up, f"{section}.sky_up")
        if len(up) != 3 or not any(up):
            raise ValueError(f"{section}.sky_up must be a nonzero XYZ vector")
        try:
            _sky_basis(_unit_vector(los, "los_direction"), up)
        except ValueError as error:
            raise ValueError(f"{section}.{error}") from error
    pixels = values.get("pixel_size_m")
    if pixels is not None:
        pixels = _scalar_or_vector(pixels, f"{section}.pixel_size_m", positive=True)
        if not isinstance(pixels, tuple):
            pixels = (pixels, pixels)
        if len(pixels) != 2:
            raise ValueError(f"{section}.pixel_size_m must be a scalar or an (x, y) pair")
    image = values.get("image_shape")
    if image is not None:
        if isinstance(image, (str, bytes, Mapping)) or not isinstance(image, Iterable):
            raise ValueError(f"{section}.image_shape must be an (nx, ny) pair of integers")
        image = tuple(_integer(item, f"{section}.image_shape", minimum=1) for item in image)
        if len(image) != 2:
            raise ValueError(f"{section}.image_shape must be an (nx, ny) pair of integers")
    return ObliqueConfig(
        los_direction=los, sky_up=up, pixel_size_m=pixels, image_shape=image,
        subpixels=_integer(values.get("subpixels", 2), f"{section}.subpixels", minimum=1),
        ray_batch_size=_integer(values.get("ray_batch_size", 64), f"{section}.ray_batch_size", minimum=1),
        column_density=_boolean(values.get("column_density", False), f"{section}.column_density"),
        group_by_depth=_boolean(values.get("group_by_depth", False), f"{section}.group_by_depth"),
    )


def _observation_config(values, dust, zeeman, named_lines):
    los_axis, los_axes, legacy_view = (values.get(key) for key in ("los_axis", "los_axes", "view"))
    oblique = values.get("oblique")
    oblique = None if oblique is None or oblique is False else _oblique_config(oblique)
    if oblique is not None or any(value is not None and value is not False for value in (los_axis, los_axes, legacy_view)):
        los_axis, los_axes, legacy_view = (
            None if value is False else value for value in (los_axis, los_axes, legacy_view)
        )
    if sum(value is not None for value in (los_axis, los_axes, legacy_view, oblique)) > 1:
        raise ValueError(
            "choose observation.los_axis, observation.los_axes, observation.oblique or legacy observation.view",
        )
    if oblique is not None:
        view = None
    elif los_axes is not None:
        if isinstance(los_axes, (str, bytes, Mapping)) or not isinstance(los_axes, Iterable):
            raise ValueError("observation.los_axes must be a sequence of signed axes")
        los_axes = tuple(_choice(axis, "observation.los_axes", _OBSERVER_AXES) for axis in los_axes)
        if not los_axes or len(los_axes) != len(set(los_axes)):
            raise ValueError("observation.los_axes must contain distinct signed axes")
        view = _opposite_axis(los_axes[0])
    elif los_axis is None:
        # Existing configs expressed the side on which the observer sits.
        view = _choice("+z" if legacy_view is None else legacy_view, "observation.view", _OBSERVER_AXES)
    else:
        view = _opposite_axis(_choice(los_axis, "observation.los_axis", _OBSERVER_AXES))
    dust_frequencies = values.get("dust_frequencies_hz")
    if dust_frequencies is not None:
        if not dust:
            raise ValueError("observation.dust_frequencies_hz requires a dust section")
        dust_frequencies = _vector(dust_frequencies, "observation.dust_frequencies_hz", positive=True)
    if not (zeeman or named_lines) and any(values.get(key) is not None for key in _SAMPLING_KEYS):
        raise ValueError("observation line sampling requires a zeeman or lines section")
    lower, upper, channels = _velocity_sampling(values, "observation", required=zeeman)
    beam = values.get("beam_fwhm_arcsec")
    distance = _optional_number(values, "observation", "distance_m", positive=True)
    if beam is not None:
        beam = _scalar_or_vector(beam, "observation.beam_fwhm_arcsec", positive=True)
        beam = beam if isinstance(beam, tuple) else (beam, beam)
        if len(beam) != 2 or beam[0] < beam[1]:
            raise ValueError("observation.beam_fwhm_arcsec must be a scalar or ordered (major, minor) pair")
        if distance is None:
            raise ValueError("observation.distance_m is required for a beam")
    receiver = values.get("receiver_velocity_edges_m_s")
    if receiver is not None:
        if not (zeeman or named_lines):
            raise ValueError("observation.receiver_velocity_edges_m_s requires a line model")
        receiver = _vector(receiver, "observation.receiver_velocity_edges_m_s")
        if len(receiver) < 2 or not all(a < b for a, b in zip(receiver, receiver[1:])):
            raise ValueError("observation.receiver_velocity_edges_m_s must contain at least two increasing edges")
        if max(abs(receiver[0]), abs(receiver[-1])) >= _LIGHT_SPEED:
            raise ValueError("observation.receiver_velocity_edges_m_s must be between -c and +c")
    order = values.get("receiver_gauss_order")
    if order is not None:
        order = _integer(order, "observation.receiver_gauss_order", minimum=2)
        if order > 128 or receiver is None or zeeman or not named_lines:
            raise ValueError("receiver_gauss_order requires named lines, receiver edges and order 2..128")
        if any(value is not None for value in (lower, upper, channels)):
            raise ValueError("receiver_gauss_order replaces uniform line sampling")
        lower, upper, channels = receiver[0], receiver[-1], order * (len(receiver) - 1)
    return ObservationConfig(
        view, dust_frequencies, lower, upper, channels, los_axes, beam,
        _number(values.get("beam_position_angle_deg", 0), "observation.beam_position_angle_deg"),
        distance, receiver, _integer(values.get("beam_half_width", 8), "observation.beam_half_width"), oblique,
        receiver_gauss_order=order,
        output_contrast=_boolean(values.get("output_contrast", False), "observation.output_contrast"),
    )


def _validate_line_name(name):
    if not _LINE_NAME.fullmatch(name):
        raise ValueError(f"invalid line name {name!r}. Use an ASCII letter followed by letters, digits or underscores")
    if name in ("dust", "gas", "zeeman", "illumination"):
        raise ValueError(f"line name {name!r} is reserved")


def _has_excitation_transition_axis(line):
    return line.mode in _EXCITATION_LINE_MODES and (
        line.mode in (*_NONLOCAL_LINE_MODES, *_ANOMALOUS_LINE_MODES) or line.excitation_radiation != "blackbody"
    )


def _line_config(name, settings, observation, base, dust):
    section = f"lines.{name}"
    values = _section({section: settings}, section, LineConfig)
    if "name" in values:
        raise ValueError(f"{section}.name is assigned by the table key")
    mode = _choice(_required(values, section, "mode"), f"{section}.mode", _LINE_MODES)
    catalog = _path(_required(values, section, "catalog"), f"{section}.catalog", base)
    transition_source = _required(values, section, "transitions")
    if isinstance(transition_source, (str, bytes, Mapping)) or not isinstance(transition_source, Iterable):
        raise ValueError(f"{section}.transitions must be a sequence of one-based catalog IDs")
    transitions = tuple(_integer(item, f"{section}.transitions", minimum=1) for item in transition_source)
    if not transitions or len(set(transitions)) != len(transitions):
        raise ValueError(f"{section}.transitions must contain distinct catalog IDs")
    zeeman_catalog = _path(values.get("zeeman_catalog"), f"{section}.zeeman_catalog", base)
    levels = values.get("levels")
    dispersion = values.get("dispersion")
    damping = values.get("damping")
    if mode in _POLARIZED_LINE_MODES:
        _required(values, section, "zeeman_catalog")
    elif zeeman_catalog is not None:
        raise ValueError(f"{section}.zeeman_catalog requires a polarized line mode")
    if levels is not None:
        if mode in _POLARIZED_LINE_MODES and mode not in _EXCITATION_LINE_MODES:
            raise ValueError(f"{section}.levels applies to scalar LAMDA lines and polarized excitation modes")
        levels = _integer(levels, f"{section}.levels", minimum=2)
    if mode in _ANOMALOUS_LINE_MODES:
        dispersion = _boolean(True if dispersion is None else dispersion, f"{section}.dispersion")
        damping = _choice("natural" if damping is None else damping, f"{section}.damping", ("natural", "none"))
    elif dispersion is not None or damping is not None:
        raise ValueError(f"{section}.dispersion and damping apply to anomalous Zeeman modes")

    abundance = _optional_number(values, section, "abundance_per_h2", minimum=0)
    if mode in _PRESCRIBED_POPULATION_MODES and abundance is not None:
        raise ValueError(f"{section}.abundance_per_h2 is supplied by the external level populations")
    length = _optional_number(values, section, "escape_length_m", positive=True)
    colliders = ()
    radiation = values.get("excitation_radiation")
    if mode in _EXCITATION_LINE_MODES:
        fractions = _table(_required(values, section, "collider_fractions"), f"{section}.collider_fractions")
        if any(not re.fullmatch(r"[1-9][0-9]*", key) for key in fractions):
            raise ValueError(f"{section}.collider_fractions keys must be positive integer LAMDA partner IDs")
        colliders = tuple(
            (int(key), _number(value, f"{section}.collider_fractions.{key}", minimum=0))
            for key, value in fractions.items()
        )
    elif length is not None or values.get("collider_fractions") is not None or radiation is not None:
        raise ValueError(f"{section}.escape_length_m, collider_fractions and excitation_radiation apply to local excitation modes")
    radiation = _choice(
        "blackbody" if radiation is None else radiation, f"{section}.excitation_radiation",
        ("blackbody", "prescribed", "illumination"),
    )
    nonlocal_settings = values.get("nonlocal_excitation")
    if nonlocal_settings is False:
        nonlocal_settings = None
    nonlocal_excitation = None
    if mode in _LOCAL_LINE_MODES:
        _required(values, section, "escape_length_m")
    if mode in _NONLOCAL_LINE_MODES:
        if length is not None:
            raise ValueError(f"{section}.escape_length_m applies to local excitation modes")
        if radiation != "blackbody":
            raise ValueError(f"{section}.excitation_radiation must be blackbody for non-local excitation")
        if nonlocal_settings is None:
            raise ValueError(f"{section}.nonlocal_excitation is required for {mode} mode")
        nonlocal_excitation = _nonlocal_excitation_config(nonlocal_settings, f"{section}.nonlocal_excitation")
    elif nonlocal_settings is not None:
        raise ValueError(f"{section}.nonlocal_excitation applies to nonlocal and zeeman_nonlocal modes")

    if observation.receiver_gauss_order is not None:
        if mode not in _ANOMALOUS_LINE_MODES:
            raise ValueError(f"receiver_gauss_order supports only {_ANOMALOUS_LINE_MODES}")
        if any(values.get(key) is not None for key in _SAMPLING_KEYS):
            raise ValueError("receiver_gauss_order excludes line sampling overrides")
    lower, upper, channels = _velocity_sampling(
        values, section, defaults=(observation.line_velocity_min_m_s, observation.line_velocity_max_m_s,
                                   observation.line_channels), required=True,
    )
    block = values.get("axial_depth_block")
    if block is not None:
        block = _integer(block, f"{section}.axial_depth_block", minimum=1)
        if (mode != "zeeman" or not dispersion or observation.oblique is not None
                or values.get("dust_kappa_i_m2_kg") is not None
                or not (observation.output_contrast or observation.receiver_gauss_order is not None)):
            raise ValueError(f"{section}.axial_depth_block requires axial dispersive LTE zeeman "
                             "without mixed continuum and with output_contrast or Gauss sampling")
    return LineConfig(
        name=name, mode=mode, catalog=catalog, transitions=transitions,
        line_velocity_min_m_s=lower, line_velocity_max_m_s=upper, line_channels=channels,
        zeeman_catalog=zeeman_catalog, levels=levels,
        abundance_per_h2=abundance,
        **_line_radiation(values, section, dust),
        micro_sigma_m_s=_number(values.get("micro_sigma_m_s", 0), f"{section}.micro_sigma_m_s", minimum=0),
        escape_length_m=length, collider_fractions=colliders, dispersion=dispersion, damping=damping,
        excitation_radiation=radiation, nonlocal_excitation=nonlocal_excitation, axial_depth_block=block,
    )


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
    dust_setting, zeeman_setting, line_setting = (mapping.get(key) for key in ("dust", "zeeman", "lines"))
    has_dust = dust_setting is not None and dust_setting is not False
    has_zeeman = zeeman_setting is not None and zeeman_setting is not False
    illumination_setting = mapping.get("illumination")
    has_illumination = illumination_setting is not None and illumination_setting is not False
    named_settings = {} if line_setting is None or line_setting is False else _table(line_setting, "lines")
    for name in named_settings:
        _validate_line_name(name)
    line_tables = {name: settings for name, settings in named_settings.items() if settings is not False}
    if not (has_dust or has_zeeman or line_tables or has_illumination):
        raise ValueError("a dust, zeeman, lines or illumination section is required")

    def check_names(name, suffixes):
        for suffix in suffixes:
            conflict = f"{name}_{suffix}"
            if conflict in line_tables:
                raise ValueError(f"line names {name!r} and {conflict!r} produce the same output key")

    for name in line_tables:
        check_names(name, ("beam", "boundary", "contrast", "receiver", "rest"))
    observation_values = _section(mapping, "observation", ObservationConfig, extra_keys=("los_axis",))
    if dust_setting is False:
        observation_values.pop("dust_frequencies_hz", None)
    all_named_disabled = line_setting is False or (bool(named_settings) and not line_tables)
    if not has_zeeman and not line_tables and (zeeman_setting is False or all_named_disabled):
        for key in (*_SAMPLING_KEYS, "receiver_velocity_edges_m_s", "receiver_gauss_order"):
            observation_values.pop(key, None)
    observation = _observation_config(observation_values, has_dust, has_zeeman, bool(line_tables))
    dust = _dust_config(_section(mapping, "dust", DustConfig), observation.dust_frequencies_hz) if has_dust else None
    lines = tuple(_line_config(name, settings, observation, base, dust) for name, settings in line_tables.items())
    for line in lines:
        # Only a single view shares its output namespace with the volume diagnostics.
        if len(observation.los_axes or ()) <= 1 and _has_excitation_transition_axis(line):
            check_names(line.name, ("excitation", "excitation_rest"))
        if line.excitation_radiation == "illumination" and not has_illumination:
            raise ValueError(f"lines.{line.name}.excitation_radiation requires an illumination section")
    zeeman = _zeeman_config(_section(mapping, "zeeman", ZeemanConfig), dust) if has_zeeman else None
    if has_dust and observation.dust_frequencies_hz is None and not any(
        line is not None and line.dust_kappa_i_m2_kg is not None for line in (zeeman, *lines)
    ):
        raise ValueError("observation.dust_frequencies_hz is required for standalone dust")
    illumination = None
    if has_illumination:
        illumination = _illumination_config(_section(mapping, "illumination", IlluminationConfig), base)
        illumination._validate_camera_only(
            len(observation.los_axes) if observation.los_axes else 1,
            any(line.excitation_radiation == "illumination" for line in lines),
        )
    run = _section(mapping, "run", RunConfig)
    if run.get("axial_tile_rows") is not None and (
        observation.oblique is not None or not (has_dust or has_zeeman or line_tables)
    ):
        raise ValueError("run.axial_tile_rows requires an axial dust or line camera")
    precision = _choice(run.get("precision", "float64"), "run.precision", ("float32", "float64"))
    if observation.receiver_gauss_order is not None:
        _receiver_rule(observation.receiver_velocity_edges_m_s, observation.receiver_gauss_order, precision)
    return ForwardConfig(
        input=_input_config(_section(mapping, "input", InputConfig), base),
        dust=dust,
        zeeman=zeeman,
        observation=observation,
        run=RunConfig(
            precision=precision,
            channel_batch_size=_integer(run.get("channel_batch_size", 8), "run.channel_batch_size", minimum=1),
            output=_path(run.get("output"), "run.output", base),
            axial_tile_rows=None if run.get("axial_tile_rows") is None else _integer(
                run["axial_tile_rows"], "run.axial_tile_rows", minimum=1,
            ),
            overwrite=_boolean(run.get("overwrite", False), "run.overwrite"),
        ),
        schema_version=version,
        lines=lines,
        illumination=illumination,
    )


def load_config(path=None, overrides=()) -> ForwardConfig:
    """Load TOML and apply ordered dotted-key TOML literal overrides.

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
        *parents, field = key.split(".")
        table = values
        for parent in parents:
            table = table.setdefault(parent, {})
            if not isinstance(table, dict):
                raise ValueError(f"cannot override {key} because {parent} is not a table")
        table[field] = parsed["value"]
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
    if config.run.axial_tile_rows is None:
        result["run"].pop("axial_tile_rows")
    observation = result["observation"]
    if observation.get("receiver_gauss_order") is None:
        observation.pop("receiver_gauss_order", None)
    else:
        for table in (observation, *result["lines"]):
            for key in _SAMPLING_KEYS:
                table.pop(key, None)
    observation.pop("view")
    if observation["oblique"] is None:
        observation.pop("oblique")
    elif not observation["oblique"]["group_by_depth"]:
        observation["oblique"].pop("group_by_depth")
    if observation["los_axes"] is None:
        observation.pop("los_axes")
        if config.observation.oblique is None:
            observation["los_axis"] = config.observation.los_axis
    models = {}
    for line in result.pop("lines"):
        name = line.pop("name")
        if line["axial_depth_block"] is None:
            line.pop("axial_depth_block")
        fractions = line.pop("collider_fractions")
        if line["mode"] in _EXCITATION_LINE_MODES:
            line["collider_fractions"] = {str(partner): fraction for partner, fraction in fractions}
        if line["excitation_radiation"] == "blackbody":
            line.pop("excitation_radiation")
        if line["nonlocal_excitation"] is None:
            line.pop("nonlocal_excitation")
        elif line["nonlocal_excitation"]["krylov_restart"] is None:
            line["nonlocal_excitation"].pop("krylov_restart")
        models[name] = line
    if models:
        result["lines"] = models
    if result["illumination"] is None:
        result.pop("illumination")
    else:
        illumination = result["illumination"]
        # Solver options are optional in resolved mappings. In particular,
        # other phase functions reject even default-valued mueller_* options.
        for key in (
            "phase_function", "ray_batch_size", "volume_geometry", "krylov_restart", "linear_solver",
            "mueller_preconditioner", "mueller_camera_only", "mueller_active_cells", "mueller_angular_rank",
        ):
            if key == "ray_batch_size" and config.illumination.phase_function == "aligned_dipole":
                continue  # Preserve the explicit batch size in aligned-grain metadata.
            if illumination[key] == getattr(IlluminationConfig, key):
                illumination.pop(key)
        illumination["sources"] = {source.pop("name"): source for source in illumination["sources"]}
    return result
