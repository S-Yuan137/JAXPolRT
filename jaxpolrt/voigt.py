"""Differentiable absorption and dispersion profiles for spectral lines."""

from math import pi, prod, sqrt

from jax import Array, custom_jvp, lax
import jax.numpy as jnp
from jax.typing import ArrayLike


_SQRT_PI = sqrt(pi)
_WING_RADIUS = 6.5
_NEAR_REAL_AXIS = 1e-6

# Weideman (1994), SIAM J. Numer. Anal. 31, 1497–1518,
# doi:10.1137/0731077. The order is 40, L = sqrt(40 / sqrt(2)).
# In descending powers, these are the reversed Fourier coefficients
# 1 through 40 of [0, exp(-t**2) * (L**2 + t**2)], with
# t = L * tan(k*pi/160), k = -79,...,79, after an FFT shift and division by 160.
_WEIDEMAN_LENGTH = 5.3182958969449885
_WEIDEMAN_COEFFICIENTS = (
    -1.7356980998791865e-15,
    1.201674910759281e-15,
    1.1519170220749485e-14,
    -5.231716366324404e-15,
    -7.0710880221594084e-14,
    1.3778224047664046e-14,
    4.5341448909434655e-13,
    1.203330952919568e-13,
    -2.9077185104142701e-12,
    -2.7277735625830245e-12,
    1.7714185673867179e-11,
    3.4727420938907015e-11,
    -9.055138860958323e-11,
    -3.5632350403602684e-10,
    2.1085990731251058e-10,
    3.0177804255515641e-09,
    3.2497465829450789e-09,
    -1.8315616834296834e-08,
    -6.351773483015411e-08,
    1.4198642372953429e-08,
    5.9121369530290573e-07,
    1.4835661133172014e-06,
    -1.0660138984162729e-06,
    -1.8007447144723407e-05,
    -5.5913092642348794e-05,
    -3.9393631454838051e-05,
    0.00043980701598696703,
    0.002705405633073729,
    0.010048186242783535,
    0.029202916471241881,
    0.071823617790743283,
    0.15504263802479504,
    0.29989437996150059,
    0.5266528988277086,
    0.8472174576593815,
    1.2563815675765133,
    1.7253830848179779,
    2.2015137948783119,
    2.6160541527618597,
    2.8996245093897048,
)

# The wing expansion coefficients are (1/2)_n. Differentiating k times
# multiplies each by (2n+1)_k and shifts the power of 1/z by k.
_WING_TERMS = 24
_WING_ORDERS = (0, 1, 2, 3, 4, 5)
_WING_COEFFICIENTS = tuple(
    tuple(
        prod(k + 0.5 for k in range(n)) * prod(2 * n + 1 + k for k in range(order))
        for n in reversed(range(_WING_TERMS))
    )
    for order in _WING_ORDERS
)


def _complex_argument(value):
    value = jnp.asarray(value)
    return value.astype(jnp.promote_types(value.dtype, jnp.complex64))


def _wing_argument(z):
    """Classify by squared radius and return 1/z on the wings, 1 elsewhere."""
    # Saturating either component at R leaves |z| >= R unchanged and
    # keeps the squared comparison finite even at very large detuning.
    x = jnp.minimum(jnp.abs(z.real), _WING_RADIUS)
    y = jnp.minimum(jnp.abs(z.imag), _WING_RADIUS)
    wings = x**2 + y**2 >= _WING_RADIUS**2
    safe = jnp.where(wings, z, 1)
    # Normalizing by the larger component puts the squared norm in [1, 2].
    scale = jnp.maximum(jnp.abs(safe.real), jnp.abs(safe.imag))
    u, v = safe.real / scale, safe.imag / scale
    factor = (1 / scale) / (u**2 + v**2)
    return wings, lax.complex(u * factor, -v * factor)


def _profile_polynomial(coefficients, z):
    """Evaluate a real-coefficient polynomial in four short Goertzel chains.

    See Higham (2002), doi:10.1137/1.9780898718027.ch5. Each chain uses
    v² = 2 Re(v) v - |v|² to keep its partial polynomial in the form
    a v + b with real a and b. The last three steps combine the residues.
    """
    v = z**4
    r, s = 2 * v.real, -(v.real**2 + v.imag**2)
    groups = []
    for i in range(4):
        a, b, *rest = coefficients[i::4]
        for coefficient in rest:
            a, b = r * a + b, s * a + coefficient
        groups.append(v * a + b)
    return ((groups[0] * z + groups[1]) * z + groups[2]) * z + groups[3]


def _wing_series(inverse, derivative_order):
    polynomial = _profile_polynomial(_WING_COEFFICIENTS[derivative_order], inverse**2)
    return (1j / _SQRT_PI) * (-1)**derivative_order * inverse**(derivative_order + 1) * polynomial


@custom_jvp
def complex_voigt(z: ArrayLike) -> Array:
    """Evaluate the complex Faddeeva function in the closed upper half-plane.

    The convention is w(z) = exp(-z**2) * erfc(-i*z). For radio line profiles
    Re(w) gives absorption, and Im(w) gives dispersion that is positive
    at positive real detuning. Both real and complex arguments are accepted.
    Use FP64 for weak damping or small Zeeman differences.
    """
    z = _complex_argument(z)
    wings, inverse = _wing_argument(z)
    center = jnp.where(wings, 0, z)

    # Reuse the reciprocal of L - i z. In the core, |z| < 6.5 and
    # Im(z) >= 0 bound its squared modulus between L² and (L + 6.5)².
    length = _WEIDEMAN_LENGTH
    x, y = center.real, center.imag
    real = length + y
    inv_sq = 1 / (real**2 + x**2)
    reciprocal = lax.complex(real * inv_sq, x * inv_sq)
    # (L + i z) / (L - i z), expanded with the same squared modulus.
    argument = lax.complex(((length - y) * real - x**2) * inv_sq, (2 * length) * x * inv_sq)
    numerator = _profile_polynomial(_WEIDEMAN_COEFFICIENTS, argument)
    core = (1 / _SQRT_PI + 2 * numerator * reciprocal) * reciprocal
    tail = _wing_series(inverse, 0)

    # Recover absorption from the exact real-axis Gaussian and a second
    # order Taylor step about z. This avoids a roundoff absorption floor
    # from cancellation of the rational approximation terms at weak damping.
    y = z.imag
    near_axis = y <= _NEAR_REAL_AXIS
    step = jnp.where(near_axis, y, 0)
    first = (2j / _SQRT_PI) - 2 * center * core
    second = -2 * (core + center * first)
    gaussian = jnp.exp(-(z.real**2))
    absorption = gaussian - step * first.imag + 0.5 * step**2 * second.real
    core = lax.complex(jnp.where(near_axis, absorption, core.real), core.imag)
    tail += jnp.where(near_axis, gaussian, 0)
    return jnp.where(wings, tail, core)


@complex_voigt.defjvp
def _complex_voigt_jvp(primals, tangents):
    (z,), (dz,) = primals, tangents
    value = complex_voigt(z)
    z = _complex_argument(z)
    wings, inverse = _wing_argument(z)
    # The differential equation is stable in the core. In the far wings
    # its terms nearly cancel, so differentiate the inverse-power series.
    core_derivative = (2j / _SQRT_PI) - 2 * jnp.where(wings, 0, z) * value
    wing_derivative = _wing_series(inverse, 1)
    gaussian_derivative = -2 * (z.real * jnp.exp(-(z.real**2)))
    wing_derivative += jnp.where(z.imag <= _NEAR_REAL_AXIS, gaussian_derivative, 0)
    derivative = jnp.where(wings, wing_derivative, core_derivative)
    return value, derivative * dz


def _voigt_moments(z, highest):
    z = _complex_argument(z)
    value = complex_voigt(z)
    wings, inverse = _wing_argument(z)
    center = jnp.where(wings, 0, z)
    near_axis = z.imag <= _NEAR_REAL_AXIS
    x = jnp.where(near_axis, z.real, 0)
    gaussian = jnp.exp(-(x**2))
    gaussian_derivative = -2 * (x * gaussian)
    first = jnp.where(
        wings,
        _wing_series(inverse, 1) + jnp.where(near_axis, gaussian_derivative, 0),
        (2j / _SQRT_PI) - 2 * center * value,
    )

    derivatives = [value, first]
    for order in range(2, highest + 1):
        gaussian, gaussian_derivative = gaussian_derivative, -2 * (x * gaussian_derivative + (order - 1) * gaussian)
        wing = _wing_series(inverse, order) + jnp.where(near_axis, gaussian_derivative, 0)
        core = -2 * (center * derivatives[-1] + (order - 1) * derivatives[-2])
        derivatives.append(jnp.where(wings, wing, core))
    return tuple(derivatives)


@custom_jvp
def complex_voigt_derivatives(z: ArrayLike) -> tuple[Array, Array, Array, Array, Array]:
    """Return w(z) and its first four complex derivatives.

    The core uses the Faddeeva differential recurrence. The far wings
    directly differentiate the inverse-power series to avoid subtracting
    nearly equal terms at large detuning.
    """
    return _voigt_moments(z, 4)


@complex_voigt_derivatives.defjvp
def _voigt_moments_jvp(primals, tangents):
    # w is entire, so D w^(k)[dz] = w^(k+1) dz. The fifth derivative
    # uses the same cancellation-safe wing expansion as orders 0 through 4.
    # No differentiation through the numerical core/wing switch is needed.
    (z,), (dz,) = primals, tangents
    derivatives = _voigt_moments(z, 5)
    return derivatives[:-1], tuple(value * dz for value in derivatives[1:])


def voigt_line_profile(
    offset_hz: ArrayLike, sigma_hz: ArrayLike, damping_hz: ArrayLike = 0.0,
) -> Array:
    """Return the absorption plus imaginary dispersion profile in Hz⁻¹.

    The line offset is frequency minus the displaced center. sigma_hz is
    the positive Gaussian standard deviation, and damping_hz is the
    nonnegative Lorentzian half width at half maximum. Inputs broadcast.
    The real part integrates to one over all frequencies.
    """
    offset, sigma, damping = (jnp.asarray(value) for value in (offset_hz, sigma_hz, damping_hz))
    scale = sqrt(2) * sigma
    return complex_voigt((offset + 1j * damping) / scale) / (sqrt(2 * pi) * sigma)
