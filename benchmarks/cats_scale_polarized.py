"""Continuum and molecular Zeeman cameras for the CATS scale benchmark."""

from jax import checkpoint, lax
import jax.numpy as jnp
import numpy as np

from cats import BOLTZMANN_CONSTANT, HYDROGEN_MASS, LIGHT_SPEED, PLANCK_CONSTANT
from jaxpolrt import (
    gaussian_doppler_offsets,
    lte_line_integrated_extinction,
    planck_nu,
    render_thermal_dust,
    render_zeeman_triplet,
)
from oh_reference import reference_oh_cube
from oh_zeeman import BOHR_MAGNETON, MICRO_SIGMA_M_S, OH_ABUNDANCE
from prototype import DICHROISM, FREQUENCY, OPACITY


OH_BACKGROUND_K = 2.725
OH_CHANNEL_BATCH_SIZE = 8


def _dust_alignment(contrast):
    return 0.78 - 0.30 * contrast / (1.0 + contrast)


def _dust_temperature(gas_temperature_k):
    return 8.0 + 0.85 * gas_temperature_k


def render_polarized_view(
    density_kg_m3,
    temperature_k,
    velocity_xyz,
    field_xyz,
    cell_length_m,
    oh_line,
    oh_energies_k,
    oh_weights,
    oh_mass_kg,
    oh_frequencies_hz,
    parameters,
    *,
    oh_frequency_offsets_hz=None,
    micro_sigma_m_s=MICRO_SIGMA_M_S,
    oh_channel_batch_size=OH_CHANNEL_BATCH_SIZE,
):
    """Return dust IQUV in both bands and continuum-subtracted OH IQUV.

    Inputs have right-handed camera axes, with the last spatial axis
    traversed from the incident boundary to the observer. Velocity and
    magnetic field components are expressed in that same basis.
    Build OH channel offsets directly from the velocity grid when
    possible. The absolute channel frequencies are used for Planck
    radiance.
    Keep the OH frequency block size static when tracing.
    """
    density = density_kg_m3 * jnp.exp(parameters[0])
    temperature_factor = jnp.exp(parameters[2])
    gas_temperature = temperature_k * temperature_factor
    dust_temperature = _dust_temperature(temperature_k) * temperature_factor
    field = field_xyz * jnp.exp(parameters[6])
    dust_scale = jnp.exp(parameters[8])
    dust = render_thermal_dust(
        FREQUENCY, dust_temperature, density, (OPACITY * dust_scale)[:, None, None, None],
        (DICHROISM * dust_scale)[:, None, None, None], field, cell_length_m,
        _dust_alignment(density / jnp.mean(density)),
    )

    n_oh = OH_ABUNDANCE * jnp.exp(parameters[7]) * density / (2.8 * HYDROGEN_MASS)
    strength = lte_line_integrated_extinction(
        n_oh, gas_temperature, oh_energies_k, oh_weights, oh_line.upper, oh_line.lower,
        oh_line.frequency_hz, oh_line.einstein_a_s,
    )
    center_offset, sigma = gaussian_doppler_offsets(
        oh_line.frequency_hz, velocity_xyz[..., 2] + 100.0 * parameters[5],
        gas_temperature, oh_mass_kg, micro_sigma_m_s * jnp.exp(parameters[4]),
    )
    coefficient = -(BOHR_MAGNETON / PLANCK_CONSTANT) * oh_line.lande
    if oh_frequency_offsets_hz is None:
        if isinstance(oh_frequencies_hz, np.ndarray):
            oh_frequency_offsets_hz = np.asarray(oh_frequencies_hz, dtype=np.float64) - oh_line.frequency_hz
        else:
            oh_frequency_offsets_hz = jnp.asarray(oh_frequencies_hz) - oh_line.frequency_hz
    oh_frequencies_hz = jnp.asarray(oh_frequencies_hz)
    oh_frequency_offsets_hz = jnp.asarray(oh_frequency_offsets_hz)
    background_i = planck_nu(oh_frequencies_hz, OH_BACKGROUND_K)
    zeros = jnp.zeros_like(background_i)
    boundary = jnp.stack((background_i, zeros, zeros, zeros), axis=-1)

    def render_channel(inputs):
        frequency, channel_offset, incident = inputs
        return render_zeeman_triplet(
            frequency, None, sigma, strength, field, coefficient,
            gas_temperature, cell_length_m, stokes_in=incident,
            detuning_hz=channel_offset - center_offset,
        ) - incident

    oh = lax.map(
        checkpoint(render_channel),
        (oh_frequencies_hz, oh_frequency_offsets_hz, boundary),
        batch_size=oh_channel_batch_size,
    )
    return dust, oh


def _reference_dust(density, temperature_k, field, cell_length_m):
    """Use a dense symmetric eigenbasis for each physical continuum cell."""
    temperature = _dust_temperature(temperature_k)
    alignment = _dust_alignment(density / np.mean(density))
    bx, by, bz = np.moveaxis(field, -1, 0)
    field_norm_squared = bx**2 + by**2 + bz**2
    mass_column = density * cell_length_m
    polarized_column = mass_column * (DICHROISM[0] / OPACITY[0]) * alignment
    q = np.divide(
        -polarized_column * (bx**2 - by**2), field_norm_squared,
        out=np.zeros_like(density), where=field_norm_squared != 0,
    )
    u = np.divide(
        -2.0 * polarized_column * bx * by, field_norm_squared,
        out=np.zeros_like(density), where=field_norm_squared != 0,
    )
    output = np.zeros((OPACITY.size, *density.shape[:-1], 4))
    frequency = FREQUENCY.reshape(-1, 1, 1)
    for z in range(density.shape[-1]):
        cell = mass_column[..., z, None, None] * np.eye(4)
        cell[..., 0, 1] = cell[..., 1, 0] = q[..., z]
        cell[..., 0, 2] = cell[..., 2, 0] = u[..., z]
        eigenvalues, axes = np.linalg.eigh(cell)
        damping = np.expm1(-OPACITY[:, None, None, None] * eigenvalues)
        exponent = (PLANCK_CONSTANT / BOLTZMANN_CONSTANT) * frequency / temperature[..., z]
        planck = (2 * PLANCK_CONSTANT * frequency**3 / LIGHT_SPEED**2) / np.expm1(exponent)
        contrast = output.copy()
        contrast[..., 0] -= planck
        modes = np.einsum("...ji,b...j->b...i", axes, contrast)
        output += np.einsum("...ij,b...j->b...i", axes, damping * modes)
    return output


def reference_polarized_view(
    density_kg_m3,
    temperature_k,
    velocity_xyz,
    field_xyz,
    cell_length_m,
    oh_line,
    oh_energies_k,
    oh_weights,
    oh_mass_kg,
    oh_frequencies_hz,
    *,
    sample_step=8,
    micro_sigma_m_s=MICRO_SIGMA_M_S,
):
    """Return the independent full dust maps and sampled OH spectra and τ."""
    density, temperature = map(np.asarray, (density_kg_m3, temperature_k))
    field = np.asarray(field_xyz)
    sample = (slice(None, None, sample_step),) * 2
    micro = np.broadcast_to(micro_sigma_m_s, density.shape)[sample]
    dust = _reference_dust(density, temperature, field, cell_length_m)
    oh, tau, _ = reference_oh_cube(
        oh_frequencies_hz, oh_line.frequency_hz, oh_line.einstein_a_s, oh_line.lower, oh_line.upper,
        oh_energies_k, oh_weights, oh_mass_kg, oh_line.lande,
        (OH_ABUNDANCE * density / (2.8 * HYDROGEN_MASS))[sample], temperature[sample],
        np.asarray(velocity_xyz)[..., 2][sample], field[sample], micro, cell_length_m, OH_BACKGROUND_K,
    )
    return dust, oh, tau
