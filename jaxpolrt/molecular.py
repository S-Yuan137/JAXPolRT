"""LTE line strengths, prescribed populations and Gaussian line transfer.

Line coefficients and widths follow van der Tak et al. (2007), Eqs. 7–11,
doi:10.1051/0004-6361:20066820. See docs/references/excitation.md for
the conversion to frequency-integrated coefficients and one-sigma widths.
"""

from operator import index

from jax import Array, checkpoint, lax, tree, vmap
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._constants import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT
from .stokes import _mean_transmission


def lte_line_integrated_extinction(
    number_density_m3: ArrayLike,
    temperature_k: ArrayLike,
    level_energies_k: ArrayLike,
    level_weights: ArrayLike,
    upper_level: int,
    lower_level: int,
    rest_frequency_hz: ArrayLike,
    einstein_a_s: ArrayLike,
) -> Array:
    """Return the integrated unsplit LTE extinction in Hz/m.

    The molecule number density is per cubic metre. Energies divided by
    Boltzmann's constant and statistical weights are one-dimensional
    tables in the same order, with zero-based transition indices. Keep
    these indices static under JIT. The partition sum includes all
    supplied levels. Use the spectroscopic
    transition frequency for stimulated emission, which also avoids
    loss of precision from rounded level energies for radio lines.
    """
    density, temperature, energies, weights, frequency, einstein_a = (
        jnp.asarray(value)
        for value in (
            number_density_m3, temperature_k, level_energies_k, level_weights,
            rest_frequency_hz, einstein_a_s,
        )
    )
    if energies.ndim != 1 or weights.shape != energies.shape or energies.size == 0:
        raise ValueError("level energies and statistical weights must be matching nonempty vectors")
    if not 0 <= upper_level < energies.size or not 0 <= lower_level < energies.size:
        raise ValueError("transition indices must refer to supplied levels")
    energies = energies - jnp.min(energies)
    partition = jnp.sum(weights * jnp.exp(-energies / temperature[..., None]), axis=-1)
    lower_population_times_weight_ratio = (
        density * weights[upper_level] * jnp.exp(-energies[lower_level] / temperature) / partition
    )
    stimulated = -jnp.expm1(-(_PLANCK_CONSTANT / _BOLTZMANN_CONSTANT) * frequency / temperature)
    wavelength = _LIGHT_SPEED / frequency
    return (
        einstein_a * wavelength**2 / (8 * jnp.pi)
        * lower_population_times_weight_ratio * stimulated
    )


def radio_frequency_offset(
    rest_frequency_hz: ArrayLike,
    velocity_toward_observer_m_s: ArrayLike,
) -> Array:
    """Return the nonrelativistic radio Doppler shift from rest in Hz.

    Positive velocity points toward the observer and gives a positive
    frequency offset. A receding-positive LOS velocity enters with a minus
    sign.
    """
    frequency = jnp.asarray(rest_frequency_hz)
    velocity = jnp.asarray(velocity_toward_observer_m_s)
    return frequency * (velocity / _LIGHT_SPEED)


def gaussian_doppler_offsets(
    rest_frequency_hz: ArrayLike,
    velocity_toward_observer_m_s: ArrayLike,
    temperature_k: ArrayLike,
    molecular_mass_kg: ArrayLike,
    microturbulent_sigma_m_s: ArrayLike = 0.0,
) -> tuple[Array, Array]:
    """Return the Gaussian center offset from rest and standard deviation in Hz.

    Positive velocity toward the observer gives a blueshift. The
    one-dimensional thermal and microturbulent velocity variances add, with
    the latter supplied as a standard deviation. Evaluate profiles using
    channel offsets relative to the same rest frequency.
    """
    frequency, temperature, mass, micro_sigma = (
        jnp.asarray(value)
        for value in (
            rest_frequency_hz, temperature_k, molecular_mass_kg, microturbulent_sigma_m_s,
        )
    )
    offset = radio_frequency_offset(frequency, velocity_toward_observer_m_s)
    sigma = (frequency / _LIGHT_SPEED) * jnp.sqrt(
        _BOLTZMANN_CONSTANT * temperature / mass + micro_sigma**2
    )
    return offset, sigma


def gaussian_doppler_parameters(
    rest_frequency_hz: ArrayLike,
    velocity_toward_observer_m_s: ArrayLike,
    temperature_k: ArrayLike,
    molecular_mass_kg: ArrayLike,
    microturbulent_sigma_m_s: ArrayLike = 0.0,
) -> tuple[Array, Array]:
    """Return the absolute Gaussian center and standard deviation in Hz.

    Positive velocity toward the observer gives a blueshift. Use
    :func:`gaussian_doppler_offsets` to retain small shifts during profile
    calculations.
    """
    offset, sigma = gaussian_doppler_offsets(
        rest_frequency_hz, velocity_toward_observer_m_s, temperature_k,
        molecular_mass_kg, microturbulent_sigma_m_s,
    )
    return jnp.asarray(rest_frequency_hz) + offset, sigma


def population_line_coefficients(
    lower_density_m3: ArrayLike,
    upper_density_m3: ArrayLike,
    weight_ratio: ArrayLike,
    rest_frequency_hz: ArrayLike,
    einstein_a_s: ArrayLike,
) -> tuple[Array, Array]:
    """Return integrated line extinction and emissivity from prescribed populations.

    Per-level number densities are in m^-3 and weight_ratio is g_upper/g_lower.
    The results are in Hz/m and W m^-3 sr^-1. Extinction includes stimulated
    emission. It may be negative for externally specified inverted populations.
    """
    lower, upper, ratio, frequency, einstein_a = (
        jnp.asarray(value)
        for value in (
            lower_density_m3, upper_density_m3, weight_ratio, rest_frequency_hz, einstein_a_s,
        )
    )
    wavelength = _LIGHT_SPEED / frequency
    extinction = einstein_a * wavelength**2 / (8 * jnp.pi) * (ratio * lower - upper)
    emission = (_PLANCK_CONSTANT / (4 * jnp.pi)) * frequency * einstein_a * upper
    return extinction, emission


def render_gaussian_line(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    integrated_emissivity: ArrayLike,
    ds: ArrayLike,
    *,
    intensity_in: ArrayLike = 0.0,
) -> Array:
    """Propagate scalar specific intensity through a finite-depth Gaussian line.

    The last sample axis runs from the incident boundary to the observer.
    Leading axes batch rays and frequencies. Gaussian profiles integrate to
    one over frequency; ds is in metres and output is in W m^-2 Hz^-1 sr^-1.
    The incident intensity broadcasts over the leading axes. Scalar samples
    describe one cell. The coefficients may come from LTE or independently
    supplied level populations. This formal solution has no maser saturation.
    Channel and center coordinates can both be offsets in Hz from the same
    reference frequency, which preserves small frequency differences.
    """
    frequency, center, sigma, opacity, emission, lengths, boundary = (
        jnp.asarray(value)
        for value in (
            frequency_hz, center_hz, sigma_hz, integrated_extinction,
            integrated_emissivity, ds, intensity_in,
        )
    )
    dtype = jnp.promote_types(
        jnp.result_type(frequency, center, sigma, opacity, emission, lengths, boundary, 0.0),
        jnp.float32,
    )
    frequency, center, sigma, opacity, emission, lengths, boundary = (
        value.astype(dtype) for value in (frequency, center, sigma, opacity, emission, lengths, boundary)
    )
    profile_ds = jnp.exp(-0.5 * ((frequency - center) / sigma)**2) * (
        lengths / (jnp.sqrt(2 * jnp.pi) * sigma)
    )
    tau, emitted = jnp.broadcast_arrays(opacity * profile_ds, emission * profile_ds)
    depth = tau.shape[-1] if tau.ndim else 1
    ray_shape = jnp.broadcast_shapes(tau.shape[:-1], boundary.shape)
    sample_shape = (*ray_shape, depth)
    tau, emitted = (jnp.moveaxis(jnp.broadcast_to(value, sample_shape), -1, 0) for value in (tau, emitted))
    boundary = jnp.broadcast_to(boundary, ray_shape)

    def step(incoming, cell):
        optical_depth, source = cell
        return incoming * jnp.exp(-optical_depth) + source * _mean_transmission(optical_depth), None

    outgoing, _ = lax.scan(step, boundary, (tau, emitted))
    return outgoing


def _map_channels(function, inputs, batch_size, *, batched=False):
    """Trace one block shape, including when the last block is incomplete.

    JAX lax.map with batch_size traces a separate vmap for a short tail.
    Balance the block widths under the same cap and repeat the final valid
    sample for padding. Trim before any reduction or observation operator
    so padded channels carry neither physical signal nor cotangent.
    """
    count = inputs[0].shape[0]
    blocks = (count + batch_size - 1) // batch_size
    width = (count + blocks - 1) // blocks
    padding = blocks * width - count

    def tile(value):
        if padding:
            value = jnp.pad(value, ((0, padding),) + ((0, 0),) * (value.ndim - 1), mode="edge")
        return value.reshape(blocks, width, *value.shape[1:])

    block = function if batched else vmap(function)
    output = lax.map(checkpoint(block), tuple(map(tile, inputs)))
    return tree.map(lambda value: value.reshape(-1, *value.shape[2:])[:count], output)


def render_gaussian_spectrum(
    frequencies_hz: ArrayLike,
    center_hz: ArrayLike,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    integrated_emissivity: ArrayLike,
    ds: ArrayLike,
    *,
    intensity_in: ArrayLike = 0.0,
    channel_batch_size: int = 16,
) -> Array:
    """Render a frequency vector in blocks with checkpointed line propagation.

    Per-cell inputs broadcast over ray and depth axes and are shared across
    all frequencies. Incident intensity is scalar or has a leading channel
    axis followed by broadcastable ray axes. The result starts with channel.
    Keep the positive channel_batch_size static under JIT. Backpropagation
    recomputes one block of profile and transport coefficients at a time.
    Channel and center coordinates can both be offsets in Hz from the same
    reference frequency.
    """
    frequency, incident = jnp.asarray(frequencies_hz), jnp.asarray(intensity_in)
    if frequency.ndim != 1 or frequency.size == 0:
        raise ValueError("frequencies_hz must be a nonempty vector")
    if incident.ndim == 0:
        incident = jnp.broadcast_to(incident, frequency.shape)
    elif incident.shape[0] != frequency.size:
        raise ValueError("intensity_in must be scalar or have a leading frequency axis")
    batch_size = index(channel_batch_size)
    if batch_size < 1:
        raise ValueError("channel_batch_size must be positive")

    def render_channel(inputs):
        nu, boundary = inputs
        return render_gaussian_line(
            nu, center_hz, sigma_hz, integrated_extinction, integrated_emissivity,
            ds, intensity_in=boundary,
        )

    return _map_channels(render_channel, (frequency, incident), batch_size)
