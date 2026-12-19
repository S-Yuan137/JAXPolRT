"""Rayleigh scattering from prescribed unpolarized illumination."""

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike


def rayleigh_scattering_emissivity(
    incident_direction: ArrayLike,
    incident_intensity: ArrayLike,
    solid_angle_weights: ArrayLike,
    scattering_coefficient: ArrayLike,
) -> Array:
    """Return local (I, Q, U, V) emissivity into +z for spherical Rayleigh scatterers.

    The last axes of incident_direction are (n_directions, 3) and contain
    unit photon propagation vectors in the observer's Cartesian frame.
    incident_intensity and solid_angle_weights broadcast over the leading
    sample axes and n_directions. The scattered emissivity sums over
    n_directions. scattering_coefficient is the total scattering coefficient
    per metre and broadcasts over the remaining sample axes.

    Positive Q is linear polarization along +x and positive U is linear
    polarization halfway from +x to +y. The Rayleigh phase function
    integrates to one over outgoing solid angle. Weights are incident
    solid-angle quadrature weights in sr, so SI specific intensity gives
    emissivity in W m^-3 Hz^-1 sr^-1. The incident field is prescribed and
    unpolarized. Use the result as an additive source in the transfer equation.

    For the dipole projection see Bohren & Huffman, ch. 5 (DOI
    10.1002/9783527618156.ch5). The inclined-ring check uses Yang & Wang
    (2026), Eq. (13), with the sign of Q set by the sky basis above.
    """
    direction, intensity, weights, coefficient = (
        jnp.asarray(value)
        for value in (
            incident_direction, incident_intensity, solid_angle_weights, scattering_coefficient
        )
    )
    if direction.ndim < 2 or direction.shape[-1] != 3:
        raise ValueError("incident_direction must end in (n_directions, 3)")

    dtype = jnp.promote_types(
        jnp.result_type(direction, intensity, weights, coefficient, 0.0), jnp.float32
    )
    nx, ny, nz = jnp.moveaxis(direction.astype(dtype), -1, 0)
    phase = jnp.stack(
        (1 + nz**2, ny**2 - nx**2, -2 * nx * ny, jnp.zeros_like(nz)), axis=-1
    )
    weighted_intensity = intensity.astype(dtype) * weights.astype(dtype)
    angular_sum = jnp.sum(weighted_intensity[..., None] * phase, axis=-2)
    return (3.0 / (16.0 * jnp.pi)) * coefficient.astype(dtype)[..., None] * angular_sum
