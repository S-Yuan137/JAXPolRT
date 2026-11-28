"""File-backed inputs for the configured Rayleigh illumination workflow."""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from .config import IlluminationConfig


class IlluminationInputs(NamedTuple):
    """Prescribed inputs sampled at the configured frequencies in SI units."""

    kappa_abs_m2_kg: np.ndarray
    kappa_sca_m2_kg: np.ndarray
    source_positions_m: np.ndarray
    source_temperatures_k: np.ndarray
    source_radii_m: np.ndarray
    source_spectral_luminosity_w_hz: np.ndarray
    boundary_intensity: np.ndarray | None


def illumination_file_paths(config: IlluminationConfig | None) -> tuple[Path, ...]:
    """Return unique paths declared by the optical, boundary and stellar models."""
    if config is None:
        return ()
    entries = (config.optical_model, config.boundary, config.source_model, *(s.spectrum for s in config.sources))
    return tuple(dict.fromkeys(path for path in entries if path is not None))


def _spectral_arrays(path, dimensions, sampled_frequency):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"illumination spectral model {path} must be a NumPy .npz archive")
    with archive:
        arrays = {}
        for key in ("frequency_hz", *dimensions):
            if key not in archive:
                raise ValueError(f"illumination spectral model {path} is missing {key!r}")
            raw = archive[key]
            if raw.dtype.kind not in "fiu" or not np.all(np.isfinite(raw) & (raw >= 0)):
                raise ValueError(f"{path}: {key} must contain nonnegative finite real values")
            with np.errstate(over="ignore"):
                arrays[key] = raw.astype(np.float64, copy=False)
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"{path}: {key} must be representable in FP64")
    frequency = arrays.pop("frequency_hz")
    if (frequency.ndim != 1 or frequency.size == 0 or np.any(frequency <= 0)
            or np.any(frequency[1:] <= frequency[:-1])):
        raise ValueError(f"{path}: frequency_hz must be a nonempty, positive, strictly increasing vector")
    if np.any((sampled_frequency < frequency[0]) | (sampled_frequency > frequency[-1])):
        raise ValueError(f"{path}: frequency_hz must cover all illumination frequencies")
    result = {}
    for key, expected_ndim in dimensions.items():
        values = arrays[key]
        if values.ndim != expected_ndim or values.shape[0] != frequency.size or not values.size:
            raise ValueError(f"{path}: {key} must have {expected_ndim} axes and lead with frequency_hz")
        result[key] = _interpolate_frequency(frequency, values, sampled_frequency)
    return result


def _interpolate_frequency(frequency, values, requested):
    if frequency.size == 1:
        return np.broadcast_to(values, (requested.size, *values.shape[1:]))
    upper = np.clip(np.searchsorted(frequency, requested), 1, frequency.size - 1)
    lower = upper - 1
    frac = (requested - frequency[lower]) / (frequency[upper] - frequency[lower])
    frac = frac.reshape((-1,) + (1,) * (values.ndim - 1))
    return (1 - frac) * values[lower] + frac * values[upper]


def load_illumination_inputs(config: IlluminationConfig) -> IlluminationInputs:
    """Load NPZ inputs outside JIT, with linear interpolation within their bands.

    Optical tables contain one-dimensional frequency_hz, kappa_abs_m2_kg
    and kappa_sca_m2_kg. Stellar tables contain one-dimensional frequency_hz
    and spectral_luminosity_w_hz. Spatial boundary tables contain vector
    frequency_hz and specific_intensity with axes (frequency, face, u, v).
    All tables cover the required bands without extrapolation. Blackbody
    sources are returned as temperatures and radii for evaluation in JAX.
    For a tabulated source the temperature and radius are zero. For a
    blackbody source the tabulated luminosity column is zero.
    """
    frequency = np.asarray(config.frequencies_hz, dtype=np.float64)
    opacity_fields = {"kappa_abs_m2_kg": 1, "kappa_sca_m2_kg": 1}
    if config.optical_model is None:
        opacities = {
            key: np.broadcast_to(np.asarray(getattr(config, key), dtype=np.float64), frequency.shape)
            for key in opacity_fields
        }
    else:
        opacities = _spectral_arrays(config.optical_model, opacity_fields, frequency)
    luminosity = np.zeros((frequency.size, len(config.sources)))
    temperatures = np.zeros(len(config.sources))
    radii = np.zeros(len(config.sources))
    for column, source in enumerate(config.sources):
        if source.spectrum is not None:
            key = "spectral_luminosity_w_hz"
            luminosity[:, column] = _spectral_arrays(source.spectrum, {key: 1}, frequency)[key]
        elif source.spectral_luminosity_w_hz is not None:
            luminosity[:, column] = source.spectral_luminosity_w_hz
        else:
            temperatures[column] = source.temperature_k
            radii[column] = source.radius_m
    boundary = None
    if config.boundary is not None:
        boundary = _spectral_arrays(config.boundary, {"specific_intensity": 4}, frequency)["specific_intensity"]
        if boundary.shape[1] != 6:
            raise ValueError(f"{config.boundary}: specific_intensity requires six faces in -x,+x,-y,+y,-z,+z order")
    positions = np.asarray([source.position_m for source in config.sources], dtype=np.float64).reshape(-1, 3)
    return IlluminationInputs(
        opacities["kappa_abs_m2_kg"], opacities["kappa_sca_m2_kg"],
        positions, temperatures, radii, luminosity, boundary,
    )
