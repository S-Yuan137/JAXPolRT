"""Fixed-geometry direct absorption from one isotropic star."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .cartesian_rays import _grid, trace_cartesian_rays
from .nonlocal_transport import _attenuation


class StellarDeposition(NamedTuple):
    """Cell average of 4πJν (frequency last) and whole-grid spectral powers."""

    flux_w_m2_hz: jnp.ndarray
    absorbed_w_hz: jnp.ndarray
    escaped_w_hz: jnp.ndarray


def prepare_stellar_deposition(shape, cell_size_m, position_m, *, rays):
    """Prepare an absorption-only evaluator for cubic cells and one fixed star.

    Coordinates start at the lower box corner. Increase the even launch count
    until every cell has positive path length, then check angular convergence.
    The returned function accepts density (kg/m³, grid shape), absorption
    opacity (m²/kg) and luminosity (W/Hz), both vectors in the same band
    order. Negative or nonfinite material or power gives NaNs under JIT too.
    """
    shape, spacing = _grid(shape, cell_size_m)
    if np.ndim(cell_size_m) != 0:
        raise ValueError("cell_size_m must be scalar")
    if not isinstance(rays, (int, np.integer)) or rays <= 0 or rays % 2:
        raise ValueError("rays must be a positive even integer")
    dx = float(spacing[0])
    star = np.asarray(position_m, dtype=float) / dx
    if star.shape != (3,) or not np.all(np.isfinite(star)):
        raise ValueError("expected one finite xyz position")

    # Equal-power golden-angle spiral. Intersect forward half-rays in cell units.
    i = np.arange(rays)
    z = 1 - 2 * (i + 0.5) / rays
    phi = np.pi * (3 - np.sqrt(5)) * i
    r = np.sqrt(1 - z * z)
    direction = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)
    parallel = direction == 0
    safe = np.where(parallel, 1, direction)
    a, b = -star / safe, (shape - star) / safe
    near = np.maximum(0, np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
    far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
    # Exclude tangencies along the outer faces.
    hit = (far > near) & ~np.any(parallel & ((star <= 0) | (star >= shape)), axis=1)
    if not hit.any():
        raise ValueError("no stellar coverage, increase rays")
    start = np.clip(star + near[hit, None] * direction[hit], 0, shape)
    ids, lengths = trace_cartesian_rays(shape, 1., start, -direction[hit])
    if not np.allclose(lengths.sum(axis=1), (far - near)[hit], rtol=1e-10, atol=1e-10):
        raise ValueError("unresolved stellar intersections")
    if np.unique(ids[lengths > 0]).size != np.prod(shape):
        raise ValueError("incomplete stellar coverage, increase rays")
    misses = int(rays - hit.sum())

    def deposit(density, kappa_m2_kg, luminosity_w_hz):
        inputs = tuple(map(jnp.asarray, (density, kappa_m2_kg, luminosity_w_hz)))
        if any(x.dtype.kind not in "iuf" for x in inputs):
            raise TypeError("expected real density, opacity and luminosity")
        dtype = jnp.result_type(*inputs, jnp.float32)
        rho, kappa, power = (x.astype(dtype) for x in inputs)
        if rho.shape != shape or kappa.ndim != 1 or not kappa.size or power.shape != kappa.shape:
            raise ValueError("expected grid density and matching nonempty band vectors")
        ds = jnp.asarray(lengths, dtype)
        tau = ((rho.ravel()[ids] * dx) * ds)[..., None] * kappa
        upstream = jnp.pad(jnp.cumsum(tau[:, :-1], axis=1), ((0, 0), (1, 0), (0, 0)))
        path = jnp.exp(-upstream) * _attenuation(tau)[1] * ds[..., None]
        moment = jnp.zeros((rho.size, power.size), dtype).at[ids].add(path) / rays
        # Scale in cell units to avoid forming dx**3 in single precision.
        flux = moment.reshape(shape + power.shape) * ((power / dx) / dx)
        absorbed = ((rho.ravel() * dx) @ moment) * kappa * power
        escaped = power * ((misses + jnp.exp(-tau.sum(axis=1)).sum(axis=0)) / rays)
        valid = jnp.all(jnp.isfinite(tau))
        for x in (rho, kappa, power, flux, absorbed, escaped):
            valid &= jnp.all(jnp.isfinite(x) & (x >= 0))
        return StellarDeposition(*(jnp.where(valid, x, jnp.nan) for x in (flux, absorbed, escaped)))

    return deposit
