"""M22 independent SciPy reference for a two-level OH-like cloud.

The 1667 MHz spectroscopy is entry 3 of the POLARIS OH main-line catalog
(revision 03280f5a555952bd5c6c3dcd7c881454ed637c24). The collision rate,
abundance and two-level truncation are synthetic. See polaris_normalization.md
and Lankhaar & Teague (2023), Appendix A, doi:10.1051/0004-6361/202345840
for the dipole normalization. No JAX populations, paths or camera coefficients
enter this calculation.
"""

from types import SimpleNamespace

import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import expm
from scipy.special import wofz

from .anomalous_reference import _planck, _sky_dipole_stokes
from .nonlocal_cartesian import BACKGROUND_K, Cloud, intersect_voxels, reference


_NU = 1.667359e9
_A = 7.663e-11
_MASS = 17 * 1.66053906892e-27
_SIZE = 2e14
_MICRO = 42.
# Equal Landé factors make every m pair in one branch coincide in
# frequency. Each branch has unit area before the dipole projection.
# Sign order is pi, delta-m = +1, delta-m = -1 in the photon frame.
_SHIFTS = np.array([0., 1., -1.]) * (0.700973560462 * 9.2740100657e-24 / h)


def _populations(scene):
    catalog = SimpleNamespace(
        frequency_hz=np.array([_NU]), einstein_a_s=np.array([_A]), mass_kg=_MASS,
        upper=np.array([1]), lower=np.array([0]), energies_k=np.array([0., h * _NU / k]),
        weights=np.array([5., 5.]),
    )
    # Equal statistical weights. Detailed balance determines the upward rate.
    collisions = np.zeros((scene.hydrogen_m3.size, 2, 2))
    collisions[:, 1, 0] = 3e-18 * scene.hydrogen_m3.ravel()
    collisions[:, 0, 1] = collisions[:, 1, 0] * np.exp(-h * _NU / (k * scene.kinetic_k.ravel()))

    # Two Gauss-Legendre polar nodes and six equally spaced azimuths.
    az = np.arange(6) * np.pi / 3
    ring = np.sqrt(2 / 3) * np.column_stack((np.cos(az), np.sin(az)))
    directions = np.column_stack((np.tile(ring, (2, 1)), np.repeat([-1., 1.], 6) / np.sqrt(3)))
    paths = intersect_voxels(scene.hydrogen_m3.shape, scene.spacing_m, directions)
    fractions, photons, residual = reference(
        catalog, scene, directions, np.ones(12), paths,
        channels=np.linspace(-850., 850., 81), collisions=collisions, root_tolerance=1e-13,
    )
    if (not np.all(np.isfinite(photons) & (photons >= 0))
            or not np.all(np.isfinite(fractions) & (fractions >= 0))
            or np.any(fractions[..., 1] > fractions[..., 0])
            or np.max(np.abs(fractions.sum(axis=-1) - 1)) > 2e-10):
        raise RuntimeError("nonphysical two-level population or mean radiation")
    return fractions, photons, residual


def _camera(scene, field, fractions):
    # +z sightline: sky axes (-x,+y), photon propagation along -z.
    # Solve the absolute spectrum in units of each channel's incident
    # blackbody, then subtract the boundary at the very end.
    channels = np.linspace(-500., 500., 51)[:, None, None]
    bath = _planck(_NU * (1 - channels / c), BACKGROUND_K)
    shape = (channels.size, *scene.hydrogen_m3.shape[:2])
    state = np.zeros((*shape, 5))
    state[..., 0] = state[..., 4] = 1.
    depth = np.zeros(shape)
    molecule = scene.hydrogen_m3 * scene.abundance
    for z in reversed(range(scene.hydrogen_m3.shape[2])):
        b = field[:, :, z] * [-1, 1, -1]
        detuning = (_NU / c) * (scene.velocity_m_s[:, :, z, 2] - channels)
        sigma = (_NU / c) * np.sqrt(k * scene.kinetic_k[:, :, z] / _MASS + _MICRO**2)
        shifted = detuning[..., None] - np.linalg.norm(b, axis=-1)[..., None] * _SHIFTS
        argument = (shifted + 1j * _A / (4 * np.pi)) / (np.sqrt(2) * sigma[..., None])
        profiles = wofz(argument) / (np.sqrt(2 * np.pi) * sigma[..., None])
        projected = np.einsum("cxyg,xygs->cxys", profiles, _sky_dipole_stokes(b))
        lower, upper = np.moveaxis(fractions[:, :, z], -1, 0) * molecule[:, :, z]
        opacity = _A * (c / _NU)**2 / (8 * np.pi) * (lower - upper)
        emission = (h * _NU * _A / (4 * np.pi)) * upper
        tau = _SIZE * opacity[..., None] * projected
        depth += tau[..., 0].real

        # Augment the propagation matrix with a constant spontaneous source.
        # The imaginary profile generates the cross product rho x (Q,U,V).
        generator = np.zeros((*shape, 5, 5))
        generator[..., :4, :4] = -tau[..., 0, None, None].real * np.eye(4)
        generator[..., 0, 1:4] = generator[..., 1:4, 0] = -tau[..., 1:].real
        generator[..., 1:4, 1:4] += np.cross(np.eye(3), tau[..., None, 1:].imag)
        generator[..., :4, 4] = (_SIZE * emission / bath)[..., None] * projected.real
        state = np.einsum("...ij,...j->...i", expm(generator), state)

    if (not np.all(np.isfinite(state)) or not np.all(np.isfinite(depth) & (depth >= 0))
            or np.any(np.linalg.norm(state[..., 1:4], axis=-1) > state[..., 0])):
        raise RuntimeError("invalid absolute Stokes vector or optical depth")
    state[..., 0] -= 1
    return (state[..., :4] * bath[..., None])[:, ::-1], float(depth.max())


def solve(fields):
    """Return world fractions and occupations, sky contrast IQUV, peak tau and rate residual."""
    hydrogen = np.asarray(fields["density"], dtype=float) / (2.8 * 1.6735575e-27)
    shape = hydrogen.shape
    scene = Cloud(
        np.full(3, _SIZE), hydrogen, np.full(shape, 1e-5),
        np.broadcast_to(fields["gas_temperature_k"], shape),
        np.broadcast_to(fields["velocity"], (*shape, 3)),
        np.full(shape, _MICRO), np.zeros((*shape, 3)),
    )
    field = np.broadcast_to(fields["magnetic_field"], (*shape, 3))
    fractions, photons, residual = _populations(scene)
    contrast, peak_tau = _camera(scene, field, fractions)
    return fractions, photons, contrast, peak_tau, residual
