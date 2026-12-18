"""Read CoreFinder CoreCube snapshots into SI NumPy arrays."""

import pickle
from pathlib import Path

import numpy as np
from numpy._core import multiarray, numeric


_PARSEC_M = 3.085677581491367e16
_MEGAYEAR_S = 31_557_600e6
_SOLAR_MASS_KG = 1.988409870698051e30
_LENGTH_UNITS = {"m": 1.0, "cm": 1e-2, "pc": _PARSEC_M}
_DENSITY_UNITS = {"kg/m^3": 1.0, "g/cm^3": 1e3, "Msun/pc^3": _SOLAR_MASS_KG / _PARSEC_M**3}
_VELOCITY_UNITS = {"m/s": 1.0, "km/s": 1e3, "pc/Myr": _PARSEC_M / _MEGAYEAR_S}
_MAGNETIC_UNITS = {"T": 1.0, "G": 1e-4, "uG": 1e-10}


class _CoreCubeState:
    """Inert target for state written by CoreFinder's CoreCube."""


class _CoreCubeReader(pickle.Unpickler):
    _globals = {
        ("corefinder.core_finder", "CoreCube"): _CoreCubeState,
        ("numpy", "dtype"): np.dtype,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct,
        ("numpy.core.multiarray", "scalar"): multiarray.scalar,
        ("numpy._core.multiarray", "_reconstruct"): multiarray._reconstruct,
        ("numpy._core.multiarray", "scalar"): multiarray.scalar,
        ("numpy.core.numeric", "_frombuffer"): numeric._frombuffer,
        ("numpy._core.numeric", "_frombuffer"): numeric._frombuffer,
    }

    def find_class(self, module, name):
        try:
            return self._globals[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unsupported CoreCube pickle global {module}.{name}") from None

    def persistent_load(self, identifier):
        raise pickle.UnpicklingError("CoreCube pickles must store their arrays inline")


def _positive_number(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _unit(override, label, options, keyword):
    if override is not None:
        return _positive_number(override, keyword)
    if isinstance(label, str) and label in options:
        return options[label]
    raise ValueError(f"CoreCube unit {label!r} is unavailable or unsupported. Specify {keyword}.")


def _field(data, name, shape=None):
    if (
        type(data) is not np.ndarray
        or data.dtype.kind not in "fiu"
        or data.ndim != 3
        or not all(data.shape)
        or (shape is not None and data.shape != shape)
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"CoreCube {name} must be a finite real 3D array matching the grid")
    return data


def _vector(extra, names, shape, scale, region):
    present = tuple(name in extra for name in names)
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f"CoreCube must provide all components {', '.join(names)}")
    data = [_field(extra[name], name, shape)[region] for name in names]
    return np.multiply(np.stack(data, axis=-1), scale, dtype=np.float64)


def _mask_region(state, threshold, shape):
    masks = getattr(state, "masks", None)
    refpoints = getattr(state, "refpoints", None)
    if not isinstance(masks, dict) or not masks:
        raise ValueError("CoreCube has no threshold masks")
    if threshold is None:
        if len(masks) != 1:
            raise ValueError("CoreCube has several masks. Specify core_mask_threshold.")
        threshold = next(iter(masks))
    if threshold not in masks:
        raise ValueError(f"CoreCube has no mask for threshold {threshold!r}")
    if not isinstance(refpoints, dict) or masks.keys() != refpoints.keys():
        raise ValueError("CoreCube mask thresholds and reference points disagree")
    if any(
        type(mask) is not np.ndarray or mask.ndim != 3 or mask.dtype != np.bool_
        for mask in masks.values()
    ):
        raise ValueError("CoreCube threshold masks must be boolean 3D arrays")
    largest = max(masks, key=lambda key: masks[key].shape)
    if masks[largest].shape != shape:
        raise ValueError("The largest CoreCube mask must match the stored grid")
    origin, corner, whole = map(
        np.asarray, (refpoints[largest], refpoints[threshold], getattr(state, "original_shape", None)),
    )
    if (
        any(array.shape != (3,) or array.dtype.kind not in "iu" for array in (origin, corner, whole))
        or np.any(whole <= 0)
        or np.any((origin < 0) | (origin >= whole))
        or np.any((corner < 0) | (corner >= whole))
    ):
        raise ValueError("CoreCube mask reference points must be grid indices in the original cube")
    offset = (corner.astype(np.int64) - origin.astype(np.int64)) % whole.astype(np.int64)
    end = offset + masks[threshold].shape
    if np.any(end > shape):
        raise ValueError("The selected CoreCube mask extends outside the stored grid")
    region = tuple(slice(int(start), int(stop)) for start, stop in zip(offset, end))
    roi = getattr(state, "_mask", None)
    if roi is None:
        return region, masks[threshold]
    if type(roi) is not np.ndarray or roi.shape != shape or roi.dtype != np.bool_:
        raise ValueError("CoreCube's ROI must be a boolean array matching the stored grid")
    return region, roi[region] & masks[threshold]


def load_corefinder(
    path,
    *,
    density_unit_kg_m3=None,
    velocity_unit_m_s=None,
    magnetic_field_unit_t=None,
    length_unit_m=None,
    core_mask_only=False,
    core_mask_threshold=None,
    include_magnetic_field=True,
):
    """Read a CoreFinder CoreCube pickle without importing the CoreFinder package.

    Return density [kg/m^3] and cell_size_m, plus velocity [m/s], magnetic_field
    [T], or temperature_k [K] when those data are available. Physical scalar
    arrays have axes (x, y, z); velocity and field vectors end in an XYZ
    component axis. The values retain their Cartesian signs.

    Density and length default to the units recorded in the file. The
    standard CoreFinder snapshot's pc and Myr metadata also imply its
    documented velocity unit pc/Myr. Supply conversion factors for alternate
    units. A stored magnetic field needs a unit in the metadata or an explicit
    magnetic_field_unit_t. Set include_magnetic_field=False for gas-only runs.
    A temperature array is recognized by its explicit temperature_k key.

    The default uses the whole stored cuboid. Set core_mask_only=True to
    select the sole mask, or use core_mask_threshold to choose a mask.
    Masked loads use CoreFinder's subcube and return the selected mask,
    zeroing density outside its intersection with the ROI. Other fields
    retain their values.
    """
    with Path(path).open("rb") as stream:
        state = _CoreCubeReader(stream).load()
        if stream.read(1):
            raise pickle.UnpicklingError("Expected a single CoreCube object")
    if type(state) is not _CoreCubeState:
        raise ValueError("Expected a CoreFinder CoreCube pickle")

    metadata = getattr(state, "phyinfo", None)
    extra = getattr(state, "_extra_data", None)
    if not isinstance(metadata, dict) or not isinstance(extra, dict):
        raise ValueError("CoreCube must include phyinfo and _extra_data dictionaries")
    density = _field(getattr(state, "_data", None), "density")
    if np.any(density < 0):
        raise ValueError("CoreCube density cannot be negative")
    density_scale = _unit(density_unit_kg_m3, metadata.get("value_unit"), _DENSITY_UNITS, "density_unit_kg_m3")
    length_scale = _unit(length_unit_m, metadata.get("length_unit"), _LENGTH_UNITS, "length_unit_m")
    pixel_size = _positive_number(metadata.get("pixel_size"), "CoreCube pixel_size")
    shape = density.shape
    if core_mask_only or core_mask_threshold is not None:
        region, mask = _mask_region(state, core_mask_threshold, shape)
    else:
        region, mask = (slice(None),) * 3, None
    result = {
        "density": np.multiply(density[region], density_scale, dtype=np.float64),
        "cell_size_m": pixel_size * length_scale,
    }
    if mask is not None:
        result["density"] *= mask
        result["mask"] = mask

    velocity_keys = ("Vx", "Vy", "Vz")
    if any(key in extra for key in velocity_keys):
        velocity_label = metadata.get("velocity_unit")
        if velocity_label is None and (metadata.get("length_unit"), metadata.get("time_unit")) == ("pc", "Myr"):
            velocity_label = "pc/Myr"
        scale = _unit(velocity_unit_m_s, velocity_label, _VELOCITY_UNITS, "velocity_unit_m_s")
        result["velocity"] = _vector(extra, velocity_keys, shape, scale, region)
    magnetic_keys = ("Bx", "By", "Bz")
    if include_magnetic_field and any(key in extra for key in magnetic_keys):
        scale = _unit(
            magnetic_field_unit_t, metadata.get("magnetic_field_unit"), _MAGNETIC_UNITS, "magnetic_field_unit_t",
        )
        result["magnetic_field"] = _vector(extra, magnetic_keys, shape, scale, region)
    if "temperature_k" in extra:
        temperature = _field(extra["temperature_k"], "temperature_k", shape)[region]
        if np.any(temperature <= 0):
            raise ValueError("CoreCube temperature_k must be positive")
        result["temperature_k"] = temperature.astype(np.float64, copy=False)
    return result
