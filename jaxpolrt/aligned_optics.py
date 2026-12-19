"""Direction-dependent aligned electric-dipole dust coefficients."""

from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .mueller_phase import mueller_sky_x
from .stokes import propagation_matrix


class AlignedMaterial(NamedTuple):
    """World-frame continuum coefficients for each cell.

    Absorption, scattering loss and retardance are inverse lengths.
    ``jones`` holds mass scattering amplitudes, and ``density`` in kg/m³
    is applied linearly when computing the scattered emissivity.
    """

    absorption: Array
    scattering_loss: Array
    retardance: Array
    jones: Array
    density: Array


def _rotate_tensor(tensor, frame):
    return jnp.einsum("...ia,...ab,...jb->...ij", frame, tensor, frame, precision=lax.Precision.HIGHEST)


def _relative_phase(tensor, *, xp=jnp):
    return tensor - tensor[..., 0, 0, None, None] * xp.eye(3, dtype=tensor.dtype)


def prepare_aligned_material(
    density: ArrayLike,
    absorption: ArrayLike,
    retardance: ArrayLike,
    jones: ArrayLike,
    grain_frame: ArrayLike | None = None,
) -> AlignedMaterial:
    """Rotate prescribed mass tensors into world coordinates and apply density.

    The absorption tensor is real, symmetric and positive semidefinite in
    m²/kg. The retardance tensor is real and symmetric in rad m²/kg. The
    complex electric dipole Jones tensors have final axes (channel, 3, 3),
    units of sqrt(m²/kg), and reciprocal transpose symmetry. Distinct
    channels scatter incoherently and must obey sum(T Tᴴ) = sum(Tᴴ T) for
    isotropic thermal equilibrium. The optional proper grain frame holds
    the three local axes in its columns. Arrays broadcast over all leading
    spatial axes. Supply validated inputs with nonnegative density in kg/m³.

    The continuum loss tensor is the sum of TᴴT over Jones channels. It
    follows from the angular integral of the outgoing transverse projector
    and uses the same normalization as :func:`scattering_coherency`.
    """
    density, absorption, retardance, jones = map(jnp.asarray, (density, absorption, retardance, jones))
    frame = None if grain_frame is None else jnp.asarray(grain_frame)
    real_arrays = (density, absorption, retardance) if frame is None else (density, absorption, retardance, frame)
    if any(jnp.issubdtype(value.dtype, jnp.complexfloating) for value in real_arrays):
        raise ValueError("density, mass tensors and grain_frame must be real")
    if absorption.shape[-2:] != (3, 3) or retardance.shape[-2:] != (3, 3):
        raise ValueError("absorption and retardance must end in (3, 3)")
    if jones.ndim < 3 or jones.shape[-2:] != (3, 3):
        raise ValueError("jones must end in (channel, 3, 3)")
    dtype = jnp.promote_types(jnp.result_type(*real_arrays, jones.real, 0.0), jnp.float32)
    density, absorption, retardance = (value.astype(dtype) for value in (density, absorption, retardance))
    jones = jones.astype(jnp.promote_types(dtype, jnp.complex64))
    # Average the paired entries within the host input symmetry tolerance.
    absorption, retardance, jones = (
        0.5 * value + 0.5 * value.swapaxes(-1, -2) for value in (absorption, retardance, jones)
    )
    # Drop the unobservable common Jones phase before rotating the tensor
    # so a large isotropic phase cannot contaminate its small differences.
    retardance = _relative_phase(retardance)
    if frame is not None:
        if frame.shape[-2:] != (3, 3):
            raise ValueError("grain_frame must end in (3, 3)")
        frame = frame.astype(dtype)
        absorption = _rotate_tensor(absorption, frame)
        retardance = _rotate_tensor(retardance, frame)
        jones = _rotate_tensor(jones, frame[..., None, :, :])
    shape = jnp.broadcast_shapes(density.shape, absorption.shape[:-2], retardance.shape[:-2], jones.shape[:-3])
    density = jnp.broadcast_to(density, shape)
    jones = jnp.broadcast_to(jones, (*shape, *jones.shape[-3:]))
    scattering_loss = jnp.einsum("...cai,...caj->...ij", jones.conj(), jones, precision=lax.Precision.HIGHEST)
    mass = density[..., None, None]
    return AlignedMaterial(mass * absorption, mass * scattering_loss, mass * retardance, jones, density)


def aligned_sky_basis(direction: ArrayLike, sky_x: ArrayLike | None = None) -> Array:
    """Return transverse real basis columns (..., XYZ, xy) for each photon ray.

    Directions must be unit vectors. The positive-Q reference is projected
    world +x by default, with +y at parallel directions. A prescribed
    ``sky_x`` must have a nonzero projection transverse to the ray.
    """
    direction = jnp.asarray(direction)
    x = mueller_sky_x(direction, sky_x)
    return jnp.stack((x, jnp.cross(direction, x)), axis=-1)


def _project(tensor, basis):
    return jnp.einsum("...ai,...ab,...bj->...ij", basis, tensor, basis, precision=lax.Precision.HIGHEST)


def _pauli_components(tensor):
    xx, yy, xy = tensor[..., 0, 0].real, tensor[..., 1, 1].real, tensor[..., 0, 1]
    return jnp.stack((0.5 * xx + 0.5 * yy, 0.5 * xx - 0.5 * yy, xy.real, -xy.imag), axis=-1)


def propagation_coefficients(material: AlignedMaterial, basis: ArrayLike) -> tuple[Array, Array, Array]:
    """Return eta, rho and the absorptive eta in a supplied sky basis.

    Positive retardance causes Jones phase exp(+i R ds), where R is the
    transverse projection. The Stokes generator convention is dS/ds=-K S.
    """
    basis = jnp.asarray(basis)
    absorptive_eta = _pauli_components(_project(material.absorption, basis))
    scattering_eta = _pauli_components(_project(material.scattering_loss, basis))
    # A common phase cancels in the Jones coherency product. Remove it
    # before projection so a large isotropic retardance does not leak into
    # the tiny polarized terms through a roundoff error in the sky basis.
    rho = -2 * _pauli_components(_project(_relative_phase(material.retardance), basis))[..., 1:]
    return absorptive_eta + scattering_eta, rho, absorptive_eta


def directional_coefficients(
    material: AlignedMaterial, direction: ArrayLike, sky_x: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Return the extinction matrix and the thermal source per unit Planck intensity.

    The thermal emissivity follows Kirchhoff's law for the absorptive
    part of extinction. Scattering and retardance do not generate heat.
    """
    eta, rho, absorptive_eta = propagation_coefficients(material, aligned_sky_basis(direction, sky_x))
    return propagation_matrix(eta, rho), absorptive_eta


def stokes_to_world(stokes: ArrayLike, basis: ArrayLike) -> Array:
    """Embed an IQUV vector in a 3D coherency tensor in the supplied sky basis."""
    i, q, u, v = jnp.moveaxis(jnp.asarray(stokes), -1, 0)
    xy = 0.5 * u - 0.5j * v
    xx, yy = 0.5 * i + 0.5 * q, 0.5 * i - 0.5 * q
    transverse = jnp.stack((jnp.stack((xx, xy), -1), jnp.stack((xy.conj(), yy), -1)), -2)
    return _rotate_tensor(transverse, jnp.asarray(basis))


def world_to_stokes(coherency: ArrayLike, basis: ArrayLike) -> Array:
    """Project world coherency into IQUV with 2 C_xy = U - i V."""
    transverse = _project(jnp.asarray(coherency), jnp.asarray(basis))
    return 2 * _pauli_components(transverse)


def stokes_to_coherency(stokes: ArrayLike, direction: ArrayLike, sky_x: ArrayLike | None = None) -> Array:
    """Embed a directional Stokes intensity or flux in world coherency."""
    return stokes_to_world(stokes, aligned_sky_basis(direction, sky_x))


def coherency_to_stokes(coherency: ArrayLike, direction: ArrayLike, sky_x: ArrayLike | None = None) -> Array:
    """Project world coherency into the Stokes sky basis for a photon ray."""
    return world_to_stokes(coherency, aligned_sky_basis(direction, sky_x))


def scattering_coherency(material: AlignedMaterial, mean_coherency: ArrayLike) -> Array:
    """Scatter mean world coherency into an emissivity tensor per metre.

    The angular mean uses weights w/(4π), with unresolved beam coherency
    from its flux divided by 4π. Project the returned world tensor into
    any outgoing sky basis to obtain a per-steradian Stokes emissivity.
    The 3/2 factor makes the continuum integral of this source equal the
    angular integral of the scattering part of extinction.

    For incoherent Jones mixtures see Kim, Mandel & Wolf (1987), DOI
    10.1364/JOSAA.4.000433. The mass and angular normalization used here
    is derived in docs/references/scattering.md.
    """
    mean = jnp.asarray(mean_coherency)
    jones = material.jones
    internal = jnp.matmul(jones, mean[..., None, :, :], precision=lax.Precision.HIGHEST)
    outgoing = jnp.einsum("...cia,...cja->...ij", internal, jones.conj(), precision=lax.Precision.HIGHEST)
    return (1.5 * material.density)[..., None, None] * outgoing


def pack_coherency(coherency: ArrayLike) -> Array:
    """Pack a Hermitian 3×3 coherency into nine real coefficients."""
    matrix = jnp.asarray(coherency)
    diagonal = jnp.diagonal(matrix, axis1=-2, axis2=-1).real
    upper = matrix[..., (0, 0, 1), (1, 2, 2)]
    return jnp.concatenate((diagonal, upper.real, upper.imag), axis=-1)


def unpack_coherency(packed: ArrayLike) -> Array:
    """Recover a Hermitian coherency from its nine real coefficients."""
    xx, yy, zz, xy, xz, yz, ixy, ixz, iyz = jnp.moveaxis(jnp.asarray(packed), -1, 0)
    xy, xz, yz = xy + 1j * ixy, xz + 1j * ixz, yz + 1j * iyz
    rows = ((xx, xy, xz), (xy.conj(), yy, yz), (xz.conj(), yz.conj(), zz))
    return jnp.stack(tuple(jnp.stack(row, axis=-1) for row in rows), axis=-2)
