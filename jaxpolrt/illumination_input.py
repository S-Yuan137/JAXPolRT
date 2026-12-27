"""File-backed inputs for the configured polarized scattering workflow."""

from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .aligned_optics import _relative_phase
from .config import IlluminationConfig


class AlignedOpticalInputs(NamedTuple):
    """Absorption, phase delay and reciprocal dipole channels in the grain frame."""

    absorption_tensor_m2_kg: np.ndarray
    retardance_tensor_rad_m2_kg: np.ndarray
    scattering_jones_real_sqrt_m2_kg: np.ndarray
    scattering_jones_imag_sqrt_m2_kg: np.ndarray


ALIGNED_OPTICAL_FIELDS = (
    *(f"illumination_{name}" for name in AlignedOpticalInputs._fields),
    "illumination_grain_frame",
)
_ALIGNED_TAIL_RANK = (2, 2, 3, 3)
_ALIGNED_REQUIRED = ("absorption_tensor_m2_kg", "scattering_jones_real_sqrt_m2_kg")
_OPTICAL_TOLERANCE = 5e-7
_PSD_ROUNDOFF = 64 * np.finfo(np.float64).eps


class IlluminationInputs(NamedTuple):
    """Prescribed inputs sampled at the configured frequencies in SI units."""

    kappa_abs_m2_kg: np.ndarray | None
    kappa_sca_m2_kg: np.ndarray | None
    source_positions_m: np.ndarray
    source_temperatures_k: np.ndarray
    source_radii_m: np.ndarray
    source_spectral_luminosity_w_hz: np.ndarray
    boundary_intensity: np.ndarray | None
    scattering_cosine: np.ndarray | None = None
    mueller_matrix: np.ndarray | None = None
    aligned_optics: AlignedOpticalInputs | None = None


def illumination_file_paths(config: IlluminationConfig | None) -> tuple[Path, ...]:
    """Return unique paths declared by the optical, boundary and stellar models."""
    if config is None:
        return ()
    entries = (config.optical_model, config.boundary, config.source_model, *(s.spectrum for s in config.sources))
    return tuple(dict.fromkeys(path for path in entries if path is not None))


def _is_real_dtype(dtype):
    return jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.integer)


def _real_array(raw, name, *, nonnegative=False):
    raw = np.asarray(raw)
    if (
        not _is_real_dtype(raw.dtype) or not np.all(np.isfinite(raw))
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


def _spectral_archive(path):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"illumination spectral model {path} must be a NumPy .npz archive")
    return archive


def _archive_array(archive, path, key, *, nonnegative=False):
    if key not in archive:
        raise ValueError(f"illumination spectral model {path} is missing {key!r}")
    return _real_array(archive[key], f"{path}: {key}", nonnegative=nonnegative)


def _spectral_frequency(archive, path, sampled_frequency):
    frequency = _archive_array(archive, path, "frequency_hz", nonnegative=True)
    if (frequency.ndim != 1 or frequency.size == 0 or np.any(frequency <= 0)
            or np.any(frequency[1:] <= frequency[:-1])):
        raise ValueError(f"{path}: frequency_hz must be a nonempty, positive, strictly increasing vector")
    if np.any((sampled_frequency < frequency[0]) | (sampled_frequency > frequency[-1])):
        raise ValueError(f"{path}: frequency_hz must cover all illumination frequencies")
    return frequency


def _spectral_arrays(path, dimensions, sampled_frequency, *, mueller=False):
    archive = _spectral_archive(path)
    with archive:
        frequency = _spectral_frequency(archive, path, sampled_frequency)
        phase_keys = ("scattering_cosine", "mueller_matrix") if mueller else ()
        arrays = {
            key: _archive_array(archive, path, key, nonnegative=key not in phase_keys)
            for key in (*dimensions, *phase_keys)
        }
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


def _require_tensor_tail(value, rank, key):
    if value.ndim < rank or value.shape[-2:] != (3, 3) or not value.size:
        tail = "(channel, 3, 3) with at least one channel" if rank == 3 else "(3, 3)"
        raise ValueError(f"{key} must end in {tail}")


def broadcast_aligned_optics(optics, bands, grid_shape, *, xp=np):
    """Give every coefficient a band axis, keeping uniform fields compact.

    This only checks array shapes and works with NumPy and traced JAX arrays.
    Trailing axes are (3, 3) for tensors, and (channel, 3, 3) for Jones data.
    """
    normalized = []
    for value, rank, key in zip(optics, _ALIGNED_TAIL_RANK, AlignedOpticalInputs._fields, strict=True):
        value = xp.asarray(value)
        _require_tensor_tail(value, rank, f"illumination_{key}")
        lead = value.shape[:-rank]
        if len(lead) in (0, 3):
            value = value[None, ...]
        band, *space = value.shape[:-rank]
        spatial = not space or (
            len(space) == 3 and all(size in (1, expected) for size, expected in zip(space, grid_shape, strict=True))
        )
        if band not in (1, bands) or not spatial:
            raise ValueError(f"illumination_{key} expects optional frequency and XYZ axes before its tensor axes")
        if not _is_real_dtype(value.dtype):
            raise ValueError(f"illumination_{key} must be real-valued")
        normalized.append(xp.broadcast_to(value, (bands, *value.shape[1:])))
    if normalized[2].shape[-3] != normalized[3].shape[-3]:
        raise ValueError("real and imaginary scattering Jones tensors must have the same channel count")
    return AlignedOpticalInputs(*normalized)


def aligned_grain_frame(frame, grid_shape, *, xp=np):
    """Check the static frame layout, preserving the compact shared form."""
    value = xp.asarray(frame)
    key = "illumination_grain_frame"
    _require_tensor_tail(value, 2, key)
    spatial = value.shape[:-2]
    if spatial and (len(spatial) != 3 or any(size not in (1, expected) for size, expected in zip(
        spatial, grid_shape, strict=True,
    ))):
        raise ValueError(f"{key} must have shape (3, 3) or shape (nx, ny, nz, 3, 3)")
    if not _is_real_dtype(value.dtype):
        raise ValueError(f"{key} must be real-valued")
    return value


def _valid_grain_frame(frame, *, xp):
    # Reject grossly invalid host inputs before forming products that
    # could overflow. Traced values use the same bound below.
    bounded = xp.all(xp.abs(frame) <= 1 + _OPTICAL_TOLERANCE)
    if xp is np and not bounded:
        return False
    gram = frame.swapaxes(-1, -2) @ frame
    return (
        bounded
        & xp.all(xp.abs(gram - xp.eye(3, dtype=frame.dtype)) <= _OPTICAL_TOLERANCE)
        & xp.all(xp.linalg.det(frame) > 0)
    )


def _symmetric_tensor(array, label):
    scale = np.max(np.abs(array), axis=(-2, -1), keepdims=True)
    scaled = array / np.where(scale > 0, scale, 1)
    transpose = scaled.swapaxes(-1, -2)
    if np.any(np.abs(scaled - transpose) > _OPTICAL_TOLERANCE):
        raise ValueError(f"{label} must be symmetric across its last two axes")
    return 0.5 * (scaled + transpose)


def _check_aligned_physics(optics, label, *, interpolated=False):
    absorption, retardance, real, imag = optics
    symmetric = _symmetric_tensor(absorption, f"{label}: absorption_tensor_m2_kg")
    # Negative absorption can amplify radiation over thick cells. Allow
    # only eigensolver roundoff, even for arrays originally stored in FP32.
    if np.any(np.linalg.eigvalsh(symmetric) < -_PSD_ROUNDOFF):
        raise ValueError(f"{label}: absorption_tensor_m2_kg must be positive semidefinite. Use FP64 near a zero mode.")
    _symmetric_tensor(retardance, f"{label}: retardance_tensor_rad_m2_kg")
    _symmetric_tensor(real, f"{label}: scattering_jones_real_sqrt_m2_kg (reciprocity)")
    _symmetric_tensor(imag, f"{label}: scattering_jones_imag_sqrt_m2_kg (reciprocity)")

    # Include singleton spatial axes only when needed to align the band and
    # channel axes of homogeneous and spatially varying coefficients.
    if real.ndim < imag.ndim:
        real = real.reshape(real.shape[0], 1, 1, 1, *real.shape[-3:])
    elif imag.ndim < real.ndim:
        imag = imag.reshape(imag.shape[0], 1, 1, 1, *imag.shape[-3:])
    axes = (-3, -2, -1)
    scale = np.maximum(np.max(np.abs(real), axis=axes, keepdims=True), np.max(np.abs(imag), axis=axes, keepdims=True))
    scale = np.where(scale > 0, scale, 1)
    jones = real / scale + 1j * (imag / scale)
    adjoint = jones.swapaxes(-1, -2).conj()
    inward = np.sum(adjoint @ jones, axis=-3)
    outward = np.sum(jones @ adjoint, axis=-3)
    magnitude = np.max(np.maximum(np.abs(inward), np.abs(outward)), axis=(-2, -1), keepdims=True)
    if np.any(np.abs(inward - outward) > _OPTICAL_TOLERANCE * magnitude):
        guidance = " Tabulate the requested frequencies explicitly." if interpolated else ""
        raise ValueError(f"{label}: the sum of T†T must equal the sum of TT† over Jones channels.{guidance}")


def _aligned_optics_arrays(arrays):
    # The second and fourth inputs are optional, with physically inert defaults.
    absorption = arrays["absorption_tensor_m2_kg"]
    real = arrays["scattering_jones_real_sqrt_m2_kg"]
    retardance = arrays.get("retardance_tensor_rad_m2_kg")
    imag = arrays.get("scattering_jones_imag_sqrt_m2_kg")
    if retardance is None:
        retardance = np.zeros((3, 3), dtype=np.float64)
    else:
        _require_tensor_tail(retardance, 2, "retardance_tensor_rad_m2_kg")
        # Remove the unobservable phase before interpolation or a working-precision cast.
        with np.errstate(over="ignore"):
            retardance = _relative_phase(retardance, xp=np)
        if not np.isfinite(retardance).all():
            raise ValueError("relative retardance must be representable in FP64")
    if imag is None:
        imag = np.zeros(real.shape[-3:], dtype=np.float64)
    return AlignedOpticalInputs(absorption, retardance, real, imag)


def _aligned_optical_model(path, sampled_frequency):
    with _spectral_archive(path) as archive:
        frequency = _spectral_frequency(archive, path, sampled_frequency)
        arrays = {}
        for rank, key in zip(_ALIGNED_TAIL_RANK, AlignedOpticalInputs._fields, strict=True):
            if key not in archive and key not in _ALIGNED_REQUIRED:
                continue
            value = _archive_array(archive, path, key)
            _require_tensor_tail(value, rank, f"{path}: {key}")
            if value.ndim != rank + 1 or value.shape[0] != frequency.size:
                raise ValueError(f"{path}: {key} must lead with frequency_hz and have no spatial axes")
            arrays[key] = value
    optics = broadcast_aligned_optics(_aligned_optics_arrays(arrays), frequency.size, ())
    _check_aligned_physics(optics, str(path))
    sampled = AlignedOpticalInputs(*(_interpolate_frequency(frequency, value, sampled_frequency) for value in optics))
    _check_aligned_physics(sampled, f"{path} at the requested frequencies", interpolated=True)
    return sampled


def prepare_aligned_optical_inputs(config, fields, grid_shape, *, optical_inputs=None):
    """Resolve and validate grain-frame optical coefficients outside JAX tracing."""
    if optical_inputs is None and config.optical_model is not None:
        optical_inputs = _aligned_optical_model(config.optical_model, np.asarray(config.frequencies_hz))
    for name in ("kappa_abs_m2_kg", "kappa_sca_m2_kg", "scattering_cosine", "mueller_matrix"):
        if f"illumination_{name}" in fields:
            raise ValueError(f"illumination_{name} is incompatible with aligned_dipole optical tensors")
    arrays = {} if optical_inputs is None else optical_inputs._asdict()
    for key in AlignedOpticalInputs._fields:
        native = f"illumination_{key}"
        if native in fields:
            arrays[key] = _real_array(fields[native], native)
    for key in _ALIGNED_REQUIRED:
        if key not in arrays:
            raise ValueError(f"aligned_dipole requires {key} in the optical model or illumination_{key} in scene arrays")
    optics = broadcast_aligned_optics(_aligned_optics_arrays(arrays), len(config.frequencies_hz), grid_shape)
    _check_aligned_physics(optics, "aligned_dipole")
    frame = aligned_grain_frame(_real_array(
        fields.get("illumination_grain_frame", np.eye(3)), "illumination_grain_frame",
    ), grid_shape)
    if not _valid_grain_frame(frame, xp=np):
        raise ValueError("illumination_grain_frame must have orthonormal columns and positive determinant")
    return optics, frame.copy()


def load_illumination_inputs(config: IlluminationConfig) -> IlluminationInputs:
    """Load NPZ inputs outside JIT, with linear interpolation within their bands.

    Optical tables contain one-dimensional frequency_hz, kappa_abs_m2_kg
    and kappa_sca_m2_kg. Mueller phases optionally add scattering_cosine
    and mueller_matrix with shape (frequency, n_mu, 4, 4), in the
    scattering-plane frame. Aligned dipole tables supply grain-frame absorption
    and Jones tensors in place of scalar opacities. Stellar tables contain one-dimensional frequency_hz
    and spectral_luminosity_w_hz. Spatial boundary tables contain vector
    frequency_hz and specific_intensity with axes (frequency, face, u, v).
    All tables cover the required bands without extrapolation. Blackbody
    sources are returned as temperatures and radii for evaluation in JAX.
    For a tabulated source the temperature and radius are zero. For a
    blackbody source the tabulated luminosity column is zero.
    """
    frequency = np.asarray(config.frequencies_hz, dtype=np.float64)
    opacity_fields = {"kappa_abs_m2_kg": 1, "kappa_sca_m2_kg": 1}
    aligned_optics = None
    if config.phase_function == "aligned_dipole":
        opacities = {}
        if config.optical_model is not None:
            aligned_optics = _aligned_optical_model(config.optical_model, frequency)
    elif config.optical_model is None:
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
        opacities.get("kappa_abs_m2_kg"), opacities.get("kappa_sca_m2_kg"),
        positions, temperatures, radii, luminosity, boundary, opacities.get("scattering_cosine"),
        opacities.get("mueller_matrix"), aligned_optics,
    )
