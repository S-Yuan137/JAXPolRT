"""Independent SciPy reference for blended molecular Zeeman spectra."""

import numpy as np
from scipy.constants import c, h, k
from scipy.integrate import solve_ivp
from scipy.special import wofz


def _sky_dipole_stokes(field):
    """Project the three spherical dipoles onto the sky coherency basis."""
    bx, by, bz = np.moveaxis(field, -1, 0)
    inclination = np.arctan2(np.hypot(bx, by), bz)
    azimuth = np.arctan2(by, bx)
    cos_phi, sin_phi = np.cos(azimuth), np.sin(azimuth)
    radial = np.stack((cos_phi, sin_phi), axis=-1)
    azimuthal = np.stack((-sin_phi, cos_phi), axis=-1)
    pi = np.sin(inclination)[..., None] * radial
    sigma = (np.cos(inclination)[..., None] * radial + 1j * azimuthal) / np.sqrt(2)
    vectors = np.stack((pi, sigma, sigma.conj()), axis=-2)
    ex, ey = np.moveaxis(vectors, -1, 0)
    xx, yy = np.abs(ex)**2, np.abs(ey)**2
    xy = ex * ey.conj()
    return np.stack((xx + yy, xx - yy, 2 * xy.real, -2 * xy.imag), axis=-1) / 2


def _planck(frequency, temperature):
    return 2 * h * frequency**3 / c**2 / np.expm1(h * frequency / (k * temperature))


def reference_anomalous_spectrum(
    frequency_hz,
    center_hz,
    sigma_hz,
    damping_hz,
    integrated_extinction,
    field_t,
    component_shift_hz_t,
    component_strength,
    temperature_k,
    ds_m,
    *,
    stokes_in=None,
    dispersion=True,
):
    """Return emergent IQUV and scalar optical depth from independent transport.

    Frequencies form a vector. Line-dependent arrays broadcast to
    (..., nlayer, nline); field vectors end in (nlayer, 3). Temperatures
    and path lengths broadcast over the sample axes without the line
    dimension. Layers are ordered from the incident face toward +z.
    Damping is the Lorentz half width at half maximum in Hz, and sigma
    is the Gaussian standard deviation. Extinction is integrated over
    frequency in Hz/m at zero field.

    Each component table has axes (line, group, component), in group order
    pi, delta-m = +1, delta-m = -1, with delta-m = m_upper - m_lower.
    A component's signed frequency shift is its table value times |B| in
    tesla. Each group's component strengths sum to one. Stokes V is
    positive for the +1 dipole projected along a +z field. Dispersion
    uses the imaginary part of the complex Voigt profile; positive rho_V
    rotates Q toward U. The incident Stokes vector is optionally spectral.
    Output axes are (frequency, ..., IQUV), with intensity in SI.
    """
    frequency = np.asarray(frequency_hz, dtype=float)
    field = np.asarray(field_t, dtype=float)
    temperature = np.asarray(temperature_k, dtype=float)
    lengths = np.asarray(ds_m, dtype=float)
    shifts = np.asarray(component_shift_hz_t, dtype=float)
    weights = np.asarray(component_strength, dtype=float)
    line_arrays = tuple(np.asarray(value, dtype=float) for value in (
        center_hz, sigma_hz, damping_hz, integrated_extinction,
    ))
    if frequency.ndim != 1 or not frequency.size:
        raise ValueError("frequency_hz must be a nonempty vector")
    if field.ndim < 2 or field.shape[-1] != 3:
        raise ValueError("field_t must end in (nlayer, 3)")
    if shifts.ndim != 3 or shifts.shape[1] != 3 or weights.shape != shifts.shape:
        raise ValueError("component tables must have matching (nline, 3, ncomponent) shapes")
    if not np.allclose(weights.sum(axis=-1), 1, atol=1e-12, rtol=0) or np.any(weights < 0):
        raise ValueError("component strengths must be nonnegative and sum to one per group")

    n_lines = shifts.shape[0]
    sample_shape = np.broadcast_shapes(
        field.shape[:-1], temperature.shape, lengths.shape,
        *(value.shape[:-1] for value in line_arrays),
    )
    field = np.broadcast_to(field, (*sample_shape, 3))
    temperature = np.broadcast_to(temperature, sample_shape)
    lengths = np.broadcast_to(lengths, sample_shape)
    centers, sigmas, damping, strength = (
        np.broadcast_to(value, (*sample_shape, n_lines)) for value in line_arrays
    )
    if np.any(sigmas <= 0) or np.any(temperature <= 0) or np.any(damping < 0):
        raise ValueError("positive sigma and temperature and nonnegative damping are required")
    ray_shape, n_layers = sample_shape[:-1], sample_shape[-1]
    spectrum_shape = (frequency.size, *ray_shape, 4)
    incident = np.zeros(4) if stokes_in is None else np.asarray(stokes_in, dtype=float)
    if incident.shape == (frequency.size, 4):
        incident = incident.reshape(frequency.size, *(1,) * len(ray_shape), 4)
    state = np.broadcast_to(incident, spectrum_shape).copy()
    optical_depth = np.zeros(spectrum_shape[:-1])
    if n_layers == 0:
        return state, optical_depth

    nu = frequency.reshape(frequency.size, *(1,) * len(ray_shape))
    source_scale = np.max(_planck(frequency, temperature.max()))
    scale = max(source_scale, np.max(np.abs(state)), np.finfo(float).tiny)
    state /= scale
    for layer in range(n_layers):
        cell_field = field[..., layer, :]
        cell_width = sigmas[..., layer, :, None, None]
        cell_damping = damping[..., layer, :, None, None]
        field_norm = np.linalg.norm(cell_field, axis=-1)
        frequency_shift = field_norm[..., None, None, None] * shifts
        detuning = nu[..., None] - centers[..., layer, :]
        argument = (detuning[..., None, None] - frequency_shift + 1j * cell_damping)
        profile = wofz(argument / (np.sqrt(2) * cell_width))
        group_profiles = np.sum(profile * weights, axis=-1)
        opacity_scale = (
            strength[..., layer, :] * lengths[..., layer, None]
            / (np.sqrt(2 * np.pi) * sigmas[..., layer, :])
        )
        group_depth = np.sum(group_profiles * opacity_scale[..., None], axis=-2)
        projected = np.einsum("...g,...gs->...s", group_depth, _sky_dipole_stokes(cell_field))
        tau_i, tau_p = projected.real[..., 0], projected.real[..., 1:]
        rho = projected.imag[..., 1:] if dispersion else np.zeros_like(tau_p)
        source = _planck(nu, temperature[..., layer]) / scale
        optical_depth += tau_i

        def derivative(_, flat):
            stokes = flat.reshape(spectrum_shape)
            difference = source - stokes[..., 0]
            polarization = stokes[..., 1:]
            d_intensity = tau_i * difference - np.sum(tau_p * polarization, axis=-1)
            d_polarization = (
                tau_p * difference[..., None] - tau_i[..., None] * polarization
                + np.cross(rho, polarization)
            )
            return np.concatenate((d_intensity[..., None], d_polarization), axis=-1).ravel()

        step = solve_ivp(
            derivative, (0.0, 1.0), state.ravel(), method="DOP853", rtol=3e-13, atol=3e-16,
        )
        if not step.success:
            raise RuntimeError(step.message)
        state = step.y[:, -1].reshape(spectrum_shape)
    return state * scale, optical_depth
