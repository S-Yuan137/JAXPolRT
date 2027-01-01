"""Continuous forward parameters in a JAX-compatible mapping."""

from collections.abc import Mapping
from dataclasses import replace

from .config import ForwardConfig


_DUST = (
    "kappa_i_m2_kg", "kappa_p_m2_kg", "temperature_k", "alignment", "background_temperature_k",
)
_LINE = (
    "temperature_k", "abundance_per_h2", "micro_sigma_m_s", "background_temperature_k",
    "dust_kappa_i_m2_kg", "dust_kappa_p_m2_kg",
)
_ZEEMAN = (*_LINE, "rest_frequency_hz", "coefficient_hz_per_t", "sigma_velocity_m_s",
           "integrated_extinction_hz_m2_kg")
_NAMED_LINE = (*_LINE, "escape_length_m", "line_velocity_min_m_s", "line_velocity_max_m_s")
_OBSERVATION = (
    "dust_frequencies_hz", "line_velocity_min_m_s", "line_velocity_max_m_s",
    "beam_fwhm_arcsec", "beam_position_angle_deg", "distance_m", "receiver_velocity_edges_m_s",
)
_ILLUMINATION = ("kappa_abs_m2_kg", "kappa_sca_m2_kg", "temperature_k")


def _continuous(section, names):
    if section is None:
        return {}
    return {name: getattr(section, name) for name in names if getattr(section, name) is not None}


def _line_parameters(line):
    values = _continuous(line, _NAMED_LINE)
    if line.dust_kappa_i_m2_kg is None:
        values.pop("dust_kappa_p_m2_kg", None)
    if line.collider_fractions:
        values["collider_fractions"] = {str(partner): value for partner, value in line.collider_fractions}
    return values


def forward_parameters(config: ForwardConfig) -> dict:
    """Return the continuous defaults as a PyTree of mappings and real leaves.

    Pass this PyTree, or a subset of its keys, as parameters= to the forward
    API. Models, catalog selection, camera geometry, spectral counts,
    non-local radiation grids and kernel support remain static. Optional
    values set by scene fields can be varied through fields instead. Keep
    the values in the physical domain and hold their shapes and PyTree
    structure fixed under JIT.
    """
    dust = _continuous(config.dust, _DUST)
    zeeman = _continuous(config.zeeman, _ZEEMAN)
    observation = _continuous(config.observation, _OBSERVATION)
    if config.observation.dust_frequencies_hz is None:
        for name in ("kappa_i_m2_kg", "kappa_p_m2_kg", "background_temperature_k"):
            dust.pop(name, None)
    if config.zeeman is None:
        for name in ("line_velocity_min_m_s", "line_velocity_max_m_s"):
            observation.pop(name, None)
    elif config.zeeman.dust_kappa_i_m2_kg is None:
        zeeman.pop("dust_kappa_p_m2_kg", None)
    if config.observation.beam_fwhm_arcsec is None:
        for name in ("beam_position_angle_deg", "distance_m"):
            observation.pop(name, None)
    result = {
        "dust": dust,
        "zeeman": zeeman,
        "lines": {line.name: _line_parameters(line) for line in config.lines},
        "observation": observation,
    }
    if config.observation.receiver_gauss_order is not None:
        observation.pop("receiver_velocity_edges_m_s")
        for line in result["lines"].values():
            line.pop("line_velocity_min_m_s")
            line.pop("line_velocity_max_m_s")
    if config.illumination is not None:
        result["illumination"] = _continuous(config.illumination, _ILLUMINATION)
    return result


def _updates(values, allowed, label):
    if not isinstance(values, Mapping):
        raise ValueError(f"{label} must be a mapping of continuous parameters")
    unknown = set(values) - allowed.keys()
    if unknown:
        raise ValueError(f"unsupported continuous parameter {label}.{min(unknown)}")
    if any(value is None for value in values.values()):
        raise ValueError(f"{label} cannot change which parameters are active")
    return dict(values)


def _bind_parameters(config, values):
    if values is None:
        return config
    defaults = forward_parameters(config)
    updates = _updates(values, defaults, "parameters")
    dust = _updates(updates.get("dust", {}), defaults["dust"], "parameters.dust")
    zeeman = _updates(updates.get("zeeman", {}), defaults["zeeman"], "parameters.zeeman")
    observation = _updates(updates.get("observation", {}), defaults["observation"], "parameters.observation")
    illumination = _updates(updates.get("illumination", {}), defaults.get("illumination", {}), "parameters.illumination")
    models = _updates(updates.get("lines", {}), defaults["lines"], "parameters.lines")
    lines = []
    for line in config.lines:
        label = f"parameters.lines.{line.name}"
        overrides = _updates(models.get(line.name, {}), defaults["lines"][line.name], label)
        fractions = overrides.pop("collider_fractions", None)
        if fractions is not None:
            allowed = defaults["lines"][line.name]["collider_fractions"]
            fractions = _updates(fractions, allowed, label + ".collider_fractions")
            overrides["collider_fractions"] = tuple(
                (partner, fractions.get(str(partner), value)) for partner, value in line.collider_fractions
            )
        lines.append(replace(line, **overrides) if overrides else line)
    return replace(
        config,
        dust=replace(config.dust, **dust) if dust else config.dust,
        zeeman=replace(config.zeeman, **zeeman) if zeeman else config.zeeman,
        lines=tuple(lines),
        observation=replace(config.observation, **observation),
        illumination=replace(config.illumination, **illumination) if illumination else config.illumination,
    )
