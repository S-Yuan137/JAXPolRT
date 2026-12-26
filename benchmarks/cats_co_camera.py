"""Independent M23 camera replays and a constant-source control in SI.

The complex step differentiates only the ordered camera. Population tangents
enter as data from the JAX excitation solve. The LTE control bypasses that solve.
"""

import numpy as np
from scipy.constants import c, h, k

from examples.cats_data import CELL_LENGTH, DENSITY_UNIT, HYDROGEN_MASS

VELOCITY = np.linspace(-2000., 2000., 129)
STEP = 1e-20
_T = 10.
_MICRO = 85.


def _planck(nu, temperature):
    return (2 * h / c**2) * nu**3 / np.expm1(h * nu / (k * temperature))


def _boundary(rest, velocity=VELOCITY):
    return _planck(rest[:, None] * (1 - velocity / c), 2.725)


def _prefactor(catalog):
    return 1e-4 * catalog.einstein_a_s[:2] * (c / catalog.frequency_hz[:2])**3 / (8 * np.pi)


def _ray_columns(catalog, fields, axis, velocity=VELOCITY):
    """Molecular velocity profile times H2 column, ordered far to near."""
    order = (axis, (axis + 1) % 3, (axis + 2) % 3)
    column = fields["density"] * fields["cell_size_m"] / (2.8 * HYDROGEN_MASS)
    width = np.sqrt(k * fields["gas_temperature_k"] / catalog.mass_kg
                    + _MICRO**2 + fields["velocity_variance_m2_s2"][..., axis])
    x = (velocity + fields["velocity"][..., axis, None]) / width[..., None]
    return ((column / width)[..., None] * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)).transpose(*order, 3)


def replay(catalog, fields, fractions, df, axes=(0, 1, 2), *, profile_at_axis=None, integrate=True,
           velocity=VELOCITY):
    """Return W + i*STEP*dW/ds for each view and line, given f and df/ds at s=1.

    An optional profile callback supplies per-cell column profiles in camera
    order for frozen-population diagnostics. With integrate=False, keep the
    channel axis last and return complex spectral contrast.
    """
    rest = catalog.frequency_hz[:2]
    bath = _boundary(rest, velocity)
    f = fractions[..., :3] + 1j * STEP * df[..., :3]
    ratio = catalog.weights[1:3] / catalog.weights[:2]
    delta = ratio * f[..., :2] - f[..., 1:]
    if not np.all(delta.real > 0):
        raise ValueError("M23 replay requires positive net absorption")
    source = (2 * h / c**2) * rest**3 * f[..., 1:] / delta
    alpha = (1 + 1j * STEP) * _prefactor(catalog) * delta
    maps = []
    for axis in axes:
        order = (axis, 3, (axis + 1) % 3, (axis + 2) % 3)
        intensity = bath[:, None, None, :]
        columns = (_ray_columns(catalog, fields, axis, velocity) if profile_at_axis is None
                   else profile_at_axis(axis))
        for profile, opacity, src in zip(columns, alpha.transpose(order), source.transpose(order), strict=True):
            tau = opacity[..., None] * profile
            intensity = intensity + (src[..., None] - intensity) * (-np.expm1(-tau))
        contrast = intensity - bath[:, None, None, :]
        maps.append(np.trapezoid(contrast, velocity, axis=-1) if integrate else contrast)
    return np.stack(maps)


def _lte_opacity(catalog):
    # Fixed 10 K Boltzmann ladder using transition frequencies for exact
    # Kirchhoff balance. Keep all six levels in the partition sum.
    energy = np.r_[0., np.cumsum(h * catalog.frequency_hz / k)]
    f = catalog.weights * np.exp(-energy / _T)
    f /= f.sum()
    return _prefactor(catalog) * (catalog.weights[1:3] / catalog.weights[:2] * f[:2] - f[1:3])


def lte_depth(catalog, fields):
    """Shape (view, line, sky x, sky y, velocity)."""
    profiles = np.stack([_ray_columns(catalog, fields, axis).sum(axis=0) for axis in range(3)])
    return _lte_opacity(catalog)[None, :, None, None, None] * profiles[:, None]


def lte_maps(catalog, depth):
    """The source is constant. The abundance derivative of 1−exp(−sτ) is τ exp(−τ)."""
    rest = catalog.frequency_hz[:2]
    contrast = _planck(rest, _T)[:, None] - _boundary(rest)
    weight = -np.expm1(-depth) + 1j * STEP * depth * np.exp(-depth)
    return np.trapezoid(contrast[None, :, None, None, :] * weight, VELOCITY, axis=-1)


def smooth_limit(catalog, order=32):
    """Continuous 10 K LTE cloud with the same 129 camera samples and 4×4 aperture.

    Use Gauss-Legendre quadrature over the entire depth and independently over
    each transverse pixel. Integrate intensity, never a pixel-averaged depth.
    """
    r, weights = np.polynomial.legendre.leggauss(order)
    weights = weights / 2
    transverse = (np.arange(4)[:, None] - 1.5) / 2 + r / 4
    n, w = transverse.size, weights
    a = (0.35, -0.25, 0.20)
    g = (160., -100., 200.)
    sigma = np.sqrt(k * _T / catalog.mass_kg + _MICRO**2)
    column = DENSITY_UNIT * (16 * CELL_LENGTH) / (2.8 * HYDROGEN_MASS)
    opacity = column * _lte_opacity(catalog)
    result = []
    for axis in range(3):
        x = (VELOCITY + g[axis] * r[:, None]) / sigma
        profile = (w * (1 + a[axis] * r)) @ np.exp(-0.5 * x**2) / (sigma * np.sqrt(2 * np.pi))
        area = np.outer(1 + a[(axis + 1) % 3] * transverse, 1 + a[(axis + 2) % 3] * transverse)
        # Work a single row of four pixels at a time.
        rows = []
        for strip in area.reshape(4, order, n):
            depth = opacity[:, None, None, None] * strip[..., None] * profile
            values = lte_maps(catalog, depth[None])[0].reshape(2, order, 4, order)
            rows.append(np.einsum("lixj,i,j->lx", values, w, w))
        result.append(np.stack(rows, axis=1))
    return np.stack(result)


def cube_transmission(n, direction, tau):
    """Monochromatic volume mean and central-chord mean in a uniform unit cube.

    For uniform points the survival function of the upstream distance is
    P(D>t) = product_i(1−|d_i|t) until t=1/max|d_i|. Integrate its negative
    derivative against transmission. This avoids subtraction at high opacity.
    """
    from scipy.integrate import quad
    from scipy.special import exprel

    d = np.abs(np.asarray(direction, dtype=float))
    d /= np.linalg.norm(d)
    cutoff = 1 / d.max()

    def density(t):
        x, y, z = 1 - t * d
        return d[0] * y * z + d[1] * z * x + d[2] * x * y

    volume = quad(lambda t: np.exp(-tau * t) * density(t), 0., cutoff, epsabs=1e-13, epsrel=1e-13)[0]
    half = cutoff / (2 * n)
    centers = (np.arange(n) + 0.5) / n
    distance = np.full((n, n, n), np.inf)
    for component, coord in zip(d, np.ix_(centers, centers, centers), strict=True):
        if component:
            distance = np.minimum(distance, coord / component)
    chord = np.exp(-tau * (distance - half)).mean() * exprel(-tau * 2 * half)
    return float(volume), float(chord)
