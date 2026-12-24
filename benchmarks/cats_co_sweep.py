"""Time one M23 radiation update with a known 10 K source at fixed populations."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k
from scipy.special import exprel

from examples.cats_data import HYDROGEN_MASS
from jaxpolrt.nonlocal_transport import cartesian_excitation_transport
from .cats_co_memory import measure
from .cats_co_p0 import _memory


def boltzmann(catalog):
    energy_k = np.r_[0., np.cumsum(h * catalog.frequency_hz / k)]
    levels = catalog.weights * np.exp(-energy_k / 10.)
    return levels / levels.sum()


def reference(n, geometry, channels, velocity, variance, width, alpha, bath, source):
    """Exact chord means at corners, faces and interior sites on the same ray set."""
    directions, weights, paths = geometry
    coordinates = np.indices((3, 3, 3)).reshape(3, -1)
    sites = np.array([0, n // 2, n - 1])[coordinates]
    targets = np.ravel_multi_index(sites, (n,) * 3)
    result = np.zeros((2, targets.size, len(bath)))
    for i, (direction, weight) in enumerate(zip(directions, weights, strict=True)):
        # Translate only the selected rays from the compact reference plane.
        axis, = np.flatnonzero(direction == 0)
        shift = sites[axis] * paths.stride[i]
        base = paths.cell_index[i, :, 0]
        order = np.argsort(base)
        row = order[np.searchsorted(base[order], targets - shift)]
        cells = paths.cell_index[i, row] + shift[:, None]
        np.testing.assert_array_equal(cells[:, 0], targets)
        lengths = paths.length[i, row]
        sigma = np.sqrt(width**2 + variance[cells] @ direction**2)
        x = (channels - (velocity[cells] @ direction)[..., None]) / sigma[..., None]
        profile = np.exp(-.5 * x**2) / (sigma[..., None] * np.sqrt(2 * np.pi))
        w = profile[:, 0].copy()
        w[:, [0, -1]] *= .5
        w /= w.sum(axis=1, keepdims=True)
        columns = lengths[..., None] * profile
        upstream = np.einsum("prv,prl->plv", columns[:, 1:], alpha[cells[:, 1:]])
        local = 2 * columns[:, :1] * alpha[targets, :, None]
        # At s=1, d exprel(-s*t)/ds = exp(-t) - exprel(-t).
        attenuated = (bath - source)[None, :, None] * np.exp(-upstream)
        mean = exprel(-local)
        values = np.stack([source[None, :, None] + attenuated * mean,
                           attenuated * (np.exp(-local) - (1 + upstream) * mean)])
        result += weight * np.einsum("bplv,pv->bpl", values, w)
    return targets, result / weights.sum()


def one_sweep(catalog, fields, geometry):
    n = fields["density"].shape[0]
    levels = boltzmann(catalog)
    nu = catalog.frequency_hz
    bath, source = (1 / np.expm1(h * nu / (k * t)) for t in (2.725, 10.))
    density = fields["density"].ravel() * (1.e-4 / (2.8 * HYDROGEN_MASS))
    coefficient = density[:, None] * (catalog.einstein_a_s * (c / nu)**3 / (8 * np.pi))
    velocity, variance = (fields[name].reshape(-1, 3) for name in ("velocity", "velocity_variance_m2_s2"))
    width = np.sqrt(k * 10. / catalog.mass_kg + 85.**2)
    channels = np.linspace(-2100., 2100., 65)
    upper = levels[catalog.upper]
    delta = catalog.weights[catalog.upper] / catalog.weights[catalog.lower] * levels[catalog.lower] - upper

    def response(rays, speeds, variances, rates):
        def predict(scale):
            exchange, lo, hi, _ = cartesian_excitation_transport(
                jnp.asarray(channels), *rays, jnp.full((rates.shape[0],), width), speeds, variances,
                rates * scale, jnp.asarray(bath), active_profiles=rates[:, 0] > 0,
                ray_batch_size=64, spectral_batch_size=128,
            )
            return exchange(jnp.asarray(upper), jnp.asarray(delta), total_occupation=True), (lo, hi)
        return jax.jvp(predict, (1.,), (1.,), has_aux=True)

    args = jax.block_until_ready(jax.device_put((geometry, velocity, variance, coefficient)))
    (occupation, tangent, coverage), record = measure(response, args, 0)
    record["measurement_rss_bytes"] = _memory()
    if not .995 <= coverage[0] <= coverage[1] <= 1.005:
        raise ValueError(f"Invalid profile coverage {coverage}")
    values = np.stack([occupation, tangent])
    if (not np.isfinite(values).all() or np.any(occupation < bath - 1e-12)
            or np.any(occupation > source + 1e-12) or np.any(tangent < -1e-12)):
        raise ValueError("Failed isothermal radiation bounds or monotonicity")
    ids, exact = reference(n, geometry, channels, velocity, variance, width, coefficient * delta, bath, source)
    error = abs(values[:, ids] - exact).max(axis=1) / abs(exact).max(axis=1)
    np.testing.assert_array_less(error, 1e-10)
    record.update(coverage=list(map(float, coverage)), checked_cells=len(ids),
                  peak_errors_occupation_jvp=error.max(axis=1).tolist())
    return record
