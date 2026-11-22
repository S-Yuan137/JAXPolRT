"""LTE line strengths and Doppler profiles from molecular spectroscopy."""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike

from .dust import _BOLTZMANN_CONSTANT, _LIGHT_SPEED, _PLANCK_CONSTANT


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


def gaussian_doppler_parameters(
    rest_frequency_hz: ArrayLike,
    velocity_toward_observer_m_s: ArrayLike,
    temperature_k: ArrayLike,
    molecular_mass_kg: ArrayLike,
    microturbulent_sigma_m_s: ArrayLike = 0.0,
) -> tuple[Array, Array]:
    """Return the center and Gaussian standard deviation in Hz.

    Positive velocity gives a blueshift using the nonrelativistic radio
    convention. The one-dimensional thermal and microturbulent velocity
    variances add, with the latter supplied as a standard deviation.
    """
    frequency, velocity, temperature, mass, micro_sigma = (
        jnp.asarray(value)
        for value in (
            rest_frequency_hz, velocity_toward_observer_m_s, temperature_k,
            molecular_mass_kg, microturbulent_sigma_m_s,
        )
    )
    center = frequency * (1 + velocity / _LIGHT_SPEED)
    sigma = (frequency / _LIGHT_SPEED) * jnp.sqrt(
        _BOLTZMANN_CONSTANT * temperature / mass + micro_sigma**2
    )
    return center, sigma
