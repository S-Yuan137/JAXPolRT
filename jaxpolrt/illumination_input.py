"""File-backed inputs for the configured polarized scattering workflow."""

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
    scattering_cosine: np.ndarray | None = None
    mueller_matrix: np.ndarray | None = None


def illumination_file_paths(config: IlluminationConfig | None) -> tuple[Path, ...]:
    """Return unique paths declared by the optical, boundary and stellar models."""
    if config is None:
        return ()
    entries = (config.optical_model, config.boundary, config.source_model, *(s.spectrum for s in config.sources))
    return tuple(dict.fromkeys(path for path in entries if path is not None))


def _real_array(raw, name, *, nonnegative=False):
    raw = np.asarray(raw)
    if (
        raw.dtype.kind not in "fiu" or not np.all(np.isfinite(raw))
        or (nonnegative and np.any(raw < 0))
    ):
        expectation = "nonnegative finite real" if nonnegative else "finite real"
        raise ValueError(f"{name} must contain {expectation} values")
    with np.errstate(over="ignore"):
        values = raw.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be representable in FP64")
    return values


def validate_mueller_table(scattering_cosine, mueller_matrix, *, label="Mueller phase table"):
    """Validate an angle-only phase table for randomly oriented particles.

    Stokes order is IQUV, with positive Q perpendicular to the scattering
    plane in both ray bases. Accept a single band or a leading frequency
    axis. Test normalization for the piecewise-linear interpolant in the
    scattering cosine. The returned FP64 arrays retain the supplied values.
    """
    cosine = _real_array(scattering_cosine, f"{label}: scattering_cosine")
    matrix = _real_array(mueller_matrix, f"{label}: mueller_matrix")
    if (cosine.ndim != 1 or cosine.size < 2 or cosine[0] != -1 or cosine[-1] != 1
            or np.any(cosine[1:] <= cosine[:-1])):
        raise ValueError(f"{label}: scattering_cosine must increase strictly from -1 to 1 inclusive")
    if matrix.ndim not in (3, 4) or matrix.shape[-3:] != (cosine.size, 4, 4) or not matrix.size:
        raise ValueError(f"{label}: mueller_matrix must have shape (n_mu, 4, 4) or (frequency, n_mu, 4, 4)")
    if np.any(matrix[..., 0, 0] < 0):
        raise ValueError(f"{label}: Mueller M11 must be nonnegative")

    # Scale each angular matrix for the physical tests. The tolerance covers
    # a few FP32 storage ulps even for phase functions with large dynamic range.
    tolerance = 5e-7
    scale = np.max(np.abs(matrix), axis=(-2, -1), keepdims=True)
    scaled = matrix / np.where(scale > 0, scale, 1)
    if (
        np.any(np.abs(scaled[..., :2, 2:]) > tolerance)
        or np.any(np.abs(scaled[..., 2:, :2]) > tolerance)
        or np.any(np.abs(scaled[..., 0, 1] - scaled[..., 1, 0]) > tolerance)
        or np.any(np.abs(scaled[..., 2, 3] + scaled[..., 3, 2]) > tolerance)
    ):
        raise ValueError(
            f"{label}: expected the mirror-symmetric Mueller block form with M12=M21 and M34=-M43"
        )

    ends = scaled[..., [0, -1], :, :]
    if (
        np.any(np.abs(ends[..., 0, 1]) > tolerance)
        or np.any(np.abs(ends[..., 2, 3]) > tolerance)
        or np.any(np.abs(ends[..., 1, 1] - np.array([-1, 1]) * ends[..., 2, 2]) > tolerance)
    ):
        raise ValueError(
            f"{label}: at scattering_cosine=-1 and +1 use M12=M34=0 and M22=-M33 at -1, M22=M33 at +1"
        )

    # A mixture of scattering Jones matrices has positive semidefinite
    # coherency. The mirror-symmetric form splits its coherency matrix into
    # two 2x2 blocks, whose smaller eigenvalues can be checked without an
    # eigensolve. Average antisymmetric/symmetric pairs within tolerance.
    a, c, d, f = np.moveaxis(np.diagonal(scaled, axis1=-2, axis2=-1), -1, 0)
    b = 0.5 * (scaled[..., 0, 1] + scaled[..., 1, 0])
    e = 0.5 * (scaled[..., 2, 3] - scaled[..., 3, 2])
    first = 0.5 * (a + c) - np.hypot(b, np.hypot(0.5 * (d + f), e))
    second = 0.5 * (a - c - np.abs(d - f))
    if np.any(np.minimum(first, second) < -tolerance):
        raise ValueError(f"{label}: Mueller coherency must be positive semidefinite at every sampled angle")

    integral = np.trapezoid(0.5 * matrix[..., 0, 0], x=cosine, axis=-1)
    error = np.max(np.abs(integral - 1))
    if not error <= 1e-6:
        raise ValueError(
            f"{label}: 0.5 * integral(M11 dμ) must equal 1 within 1e-6 for each band. "
            f"Maximum error was {error:.6g}. Normalize the sampled phase table before loading it."
        )
    return cosine, matrix


def _spectral_arrays(path, dimensions, sampled_frequency, *, mueller=False):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"illumination spectral model {path} must be a NumPy .npz archive")
    with archive:
        arrays = {}
        phase_keys = ("scattering_cosine", "mueller_matrix") if mueller else ()
        for key in ("frequency_hz", *dimensions, *phase_keys):
            if key not in archive:
                raise ValueError(f"illumination spectral model {path} is missing {key!r}")
            arrays[key] = _real_array(archive[key], f"{path}: {key}", nonnegative=key not in phase_keys)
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
    if mueller:
        if arrays["mueller_matrix"].ndim != 4 or arrays["mueller_matrix"].shape[0] != frequency.size:
            raise ValueError(f"{path}: mueller_matrix must have axes (frequency, n_mu, 4, 4) matching frequency_hz")
        cosine, matrix = validate_mueller_table(arrays["scattering_cosine"], arrays["mueller_matrix"], label=str(path))
        result["scattering_cosine"] = cosine
        # Linear interpolation preserves coherency positivity, symmetry, and
        # normalization because both neighboring input bands are validated.
        result["mueller_matrix"] = _interpolate_frequency(frequency, matrix, sampled_frequency)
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
    and kappa_sca_m2_kg. Mueller phases optionally add scattering_cosine
    and mueller_matrix with shape (frequency, n_mu, 4, 4), in the
    scattering-plane frame. Stellar tables contain one-dimensional frequency_hz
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
        opacities = _spectral_arrays(
            config.optical_model, opacity_fields, frequency, mueller=config.phase_function == "mueller",
        )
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
        positions, temperatures, radii, luminosity, boundary, opacities.get("scattering_cosine"),
        opacities.get("mueller_matrix"),
    )
