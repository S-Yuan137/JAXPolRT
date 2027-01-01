"""Observer-frame spectra from converged shared-frequency populations."""

import jax
import jax.numpy as jnp

from ._constants import _LIGHT_SPEED
from .anomalous import zeeman_population_pattern_coefficients
from .dipole import rotor_line_coefficients
from .dust import planck_nu
from .excitation import _convergence_multiplier, _level_indices
from .molecular import _map_channels, population_line_coefficients
from .stokes import _formal_solve_rays


def render_population_spectrum(
    solution, paths, observer_basis, frequencies_hz, molecule_density_m3, sigma_velocity_m_s,
    rest_frequency_hz, einstein_a_s, *, levels=None, dipole_axis=None, zeeman=None,
    velocity_m_s=0., background_temperature_k=2.73, external_intensity=0.,
    dust_absorption_m_inv=0., dust_temperature_k=0.,
):
    """Absolute and continuum-subtracted Stokes spectra for one RayPaths chord.

    Supply solve_nonlocal_cartesian's shared result, a near-first ray and
    right-handed basis rows (sky x, sky y, photon direction) in world XYZ.
    Both results are (frequency, 4) in W m^-2 Hz^-1 sr^-1. Use vmap for pixels.
    For scalar excitation pass levels=(weights, upper, lower) with zero-based
    line endpoints and optionally zeeman=(field_T, shifts_Hz_T, weights)
    using the anomalous pattern convention. For a rotor pass the original
    rotational frequencies, A's and dipole_axis. All fields are in world
    coordinates. The supplied width must include the LOS dispersion.
    External intensity adds to the bath at each camera node. Dust absorption
    broadcasts to XYZ plus node. Temperature broadcasts to XYZ.
    """
    if (levels is None) == (dipole_axis is None) or (zeeman is not None and levels is None):
        raise ValueError("choose scalar levels with optional Zeeman patterns or a rotor dipole_axis")
    if not jax.config.x64_enabled:
        raise ValueError("shared population spectra require JAX x64")
    x = solution.fractions
    shape = x.shape[:-1]
    size = x.size // x.shape[-1]

    def real(value):
        if jnp.iscomplexobj(value):
            raise ValueError("camera inputs must be real")
        return jnp.asarray(value, dtype=jnp.float64)

    basis, nodes, rest, a = map(real, (observer_basis, frequencies_hz, rest_frequency_hz, einstein_a_s))
    idx, ds = jnp.asarray(paths.cell_index), real(paths.length)
    if basis.shape != (3, 3) or idx.ndim != 1 or not idx.size or ds.shape != idx.shape:
        raise ValueError("expected a 3x3 basis and one near-first ray")
    if not jnp.issubdtype(idx.dtype, jnp.integer):
        raise ValueError("cell indices must be integers")
    if nodes.ndim != 1 or not nodes.size or rest.ndim != 1 or not rest.size or a.shape != rest.shape:
        raise ValueError("expected a frequency vector and matching rest frequency and A vectors")
    valid = solution.converged & ~jnp.any(solution.inverted)
    valid &= jnp.all(jnp.abs(basis@basis.T-jnp.eye(3)) < 1e-10) & (jnp.linalg.det(basis) > 0)
    valid &= jnp.all((ds >= 0) & jnp.isfinite(ds) & ((ds == 0) | ((idx >= 0) & (idx < size))))
    idx, ds = jnp.where(ds > 0, idx, 0)[::-1], ds[::-1]

    def sample(value, tail=()):
        return jnp.broadcast_to(real(value), (*shape, *tail)).reshape(size, *tail)[idx]

    def project(value):
        return sample(value, (3,))@basis.T

    density = sample(molecule_density_m3)
    number = x.reshape(size, -1)[idx]*density[:, None]
    width = sample(sigma_velocity_m_s)
    velocity = real(velocity_m_s)
    if velocity.ndim == 0:
        velocity = velocity*jnp.array([0., 0., 1.])
    los = project(velocity)[:, 2]
    shift = rest*(los[:, None]/_LIGHT_SPEED)
    sigma = rest*(width[:, None]/_LIGHT_SPEED)
    dust = sample(dust_absorption_m_inv, (nodes.size,)).T
    temperature = sample(dust_temperature_k)
    bath = real(background_temperature_k)
    if bath.ndim:
        raise ValueError("background_temperature_k must be scalar")
    extra = jnp.broadcast_to(real(external_intensity), nodes.shape)
    incident = planck_nu(nodes, bath)+extra
    for value in (nodes, rest, a, width):
        valid &= jnp.all(jnp.isfinite(value) & (value > 0))
    for value in (density, dust, temperature, bath, extra):
        valid &= jnp.all(jnp.isfinite(value) & (value >= 0))
    valid &= jnp.all(jnp.isfinite(los) & (jnp.abs(los) < _LIGHT_SPEED))

    if levels is None:
        axis = project(dipole_axis)
        matrix, source = jax.vmap(rotor_line_coefficients, in_axes=(0, None, None, 0))(number, rest, a, axis)
    else:
        weights, upper, lower = levels
        weights, upper, lower = real(weights), jnp.asarray(upper), jnp.asarray(lower)
        if weights.shape != (x.shape[-1],) or upper.shape != rest.shape or lower.shape != rest.shape:
            raise ValueError("level weights and transition endpoints must match populations and lines")
        valid &= jnp.all((weights > 0) & jnp.isfinite(weights))
        upper, lower, in_range = _level_indices(upper, lower, weights.size)
        valid &= in_range & jnp.all(upper != lower)
        alpha, emission = population_line_coefficients(
            number[:, lower], number[:, upper], weights[upper]/weights[lower], rest, a)
        if zeeman is not None:
            field, offsets, strengths = zeeman
            offsets, strengths = real(offsets), real(strengths)
            if offsets.shape[:2] != (rest.size, 3) or strengths.shape != offsets.shape:
                raise ValueError("supply one Zeeman pattern for each camera transition")
            field = project(field)

    def channel(inputs):
        nu, opacity, sky = inputs
        offset = (nu-rest)-shift
        if zeeman is not None:
            k, j = zeeman_population_pattern_coefficients(
                nu, None, sigma, alpha, emission, field, offsets, strengths, detuning_hz=offset)
        else:
            profile = jnp.exp(-.5*(offset/sigma)**2)/(jnp.sqrt(2*jnp.pi)*sigma)
            if levels is None:
                k = jnp.einsum('dl,dlij->dij', profile, matrix)
                j = jnp.einsum('dl,dli->di', profile, source)
            else:
                k = (profile*alpha).sum(-1)[:, None, None]*jnp.eye(4)
                j = (profile*emission).sum(-1)[:, None]*jnp.eye(4)[0]
        # Shift both equations by the incident field before subtraction.
        thermal = planck_nu(nu, temperature)
        k = k + opacity[:, None, None]*jnp.eye(4)
        j = j.at[:, 0].add(opacity*thermal)
        boundary = sky*jnp.eye(4)[0]
        absolute, shifted = _formal_solve_rays(k, j, ds, boundary, contrast_source=j-k[..., 0]*sky)
        tau = opacity*ds
        foreground = jnp.pad(jnp.cumsum(tau[:0:-1])[::-1], (0, 1))
        continuum = jnp.sum(-jnp.expm1(-tau)*(thermal-sky)*jnp.exp(-foreground))
        return absolute, shifted.at[0].add(-continuum)

    pair = _map_channels(channel, (nodes, dust, incident), 16)
    return tuple(value * _convergence_multiplier(valid, value.dtype) for value in pair)
