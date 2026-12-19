"""Stokes coefficients and finite-depth transfer for anomalous Zeeman lines."""

from jax import Array, checkpoint, lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .dispersive import _formal_solve_lte_dispersive
from .dust import planck_nu
from .stokes import _formal_solve_lte_dichroic, propagation_matrix
from .voigt import complex_voigt, complex_voigt_derivatives
from .zeeman import _line_frequency_input


def _profile_blocks(evaluate, z, split_sq, weak):
    """Group cell/line pairs by the existing weak-field test, retaining channel order."""
    # Small inputs and general broadcasting need no permutation. For spectral
    # cubes the same field mask applies across the leading frequency axes.
    if weak.size < 64 or z.shape[-weak.ndim:] != weak.shape:
        return evaluate(z, split_sq, weak, slice(None))

    # Exclusive positions from each end form a bijection, even if one
    # class is empty. Only integer addresses depend on the discrete mask.
    # All physical inputs, including the component tables, stay in the AD path.
    index = jnp.arange(weak.size)
    resolved = jnp.cumsum(~weak.ravel(), dtype=index.dtype)
    position = jnp.where(weak.ravel(), weak.size - 1 - index + resolved, resolved - 1)
    order = jnp.zeros_like(index).at[position].set(index, unique_indices=True)

    # At most one block straddles the switch. Replay a block on the reverse
    # pass instead of keeping the component profiles for every channel.
    flat = z.reshape((*z.shape[:-weak.ndim], weak.size))
    blocks = 8
    indices = jnp.pad(order, (0, -order.size % blocks), mode="edge").reshape(blocks, -1)

    def piece(ids):
        return evaluate(flat[..., ids], split_sq.ravel()[ids], weak.ravel()[ids], ids % weak.shape[-1])

    def restore(values):
        packed = jnp.moveaxis(values, 0, -2).reshape((*flat.shape[:-1], -1))
        return packed[..., position].reshape(z.shape)

    return tuple(map(restore, lax.map(checkpoint(piece), indices)))


def _project_profile(z, field, shifts, weights, width):
    """Project complex branch profiles onto the camera Stokes basis.

    See Lankhaar & Teague (2023), Appendix A, doi:10.1051/0004-6361/202345840.
    Our q = m_upper - m_lower, higher moments and numerical switch are
    specified in docs/references/zeeman.md.
    """
    # Scale the magnetic vector so its norm bounds all dimensionless shifts.
    scale = jnp.max(jnp.abs(shifts), axis=(-2, -1))
    relative_shift = shifts / jnp.where(scale > 0, scale, 1)[:, None, None]
    b = field[..., None, :] * (scale / width)[..., None]
    bx, by, bz = jnp.moveaxis(b, -1, 0)
    transverse_sq = bx**2 + by**2
    split_sq = transverse_sq + bz**2
    small = split_sq < 1e-5

    # For mirrored transitions the π−σ difference is even in the field
    # amplitude and σ+−σ− is odd. Factoring these powers preserves both
    # weak polarization and its Cartesian derivatives as B approaches zero.
    squared_shift = relative_shift**2
    second = jnp.sum(weights * squared_shift, axis=-1)
    fourth = jnp.sum(weights * squared_shift**2, axis=-1)
    first_plus = jnp.sum(weights[:, 1] * relative_shift[:, 1], axis=-1)
    third_plus = jnp.sum(weights[:, 1] * relative_shift[:, 1]**3, axis=-1)
    delta_second = second[:, 0] - second[:, 1]
    delta_fourth = fourth[:, 0] - fourth[:, 1]

    def evaluate(argument, squared, weak, line):
        def series():
            u = jnp.where(weak, squared, 0)
            profile, d1, d2, d3, d4 = complex_voigt_derivatives(argument)
            average = profile + u * (second[line, 1] * d2 / 2 + u * fourth[line, 1] * d4 / 24)
            transverse = delta_second[line] * d2 / 4 + u * delta_fourth[line] * d4 / 48
            circular = -(first_plus[line] * d1 + u * third_plus[line] * d3 / 6)
            return average, transverse, circular

        def resolved():
            regular = jnp.where(weak, 1, squared)
            magnitude = jnp.sqrt(regular)
            shift = jnp.where(weak, 0, magnitude)[..., None, None] * relative_shift[line]
            offsets = argument[..., None, None] - shift
            profiles = jnp.sum(weights[line] * complex_voigt(offsets), axis=-1)
            pi, plus, minus = jnp.moveaxis(profiles, -1, 0)
            average = (plus + minus) / 2
            return average, (pi - average) / (2 * regular), (plus - minus) / (2 * magnitude)

        def empty():
            return (jnp.zeros(jnp.broadcast_shapes(argument.shape, weak.shape), dtype=z.dtype),) * 3

        moments = lax.cond(jnp.any(weak), series, empty)
        components = lax.cond(jnp.all(weak), empty, resolved)
        return tuple(jnp.where(weak, a, b) for a, b in zip(moments, components, strict=True))

    average, transverse, circular = _profile_blocks(evaluate, z, split_sq, small)
    return jnp.stack((
        average + transverse * transverse_sq,
        transverse * (bx**2 - by**2),
        transverse * (2 * bx * by),
        circular * bz,
    ), axis=-1)


def _valid_pattern(shifts, weights):
    """Check the symmetry assumed by the series without assuming a component order."""
    eps = jnp.finfo(weights.dtype).eps
    tolerance = max(2e-10, 8 * eps)  # Catalog rounding, or working-precision roundoff.
    valid = jnp.all(jnp.isfinite(shifts) & jnp.isfinite(weights) & (weights >= 0))
    valid &= jnp.all(jnp.abs(weights.sum(axis=-1) - 1) <= tolerance)

    # Compare the total strength at each displacement with its reflection.
    # Degenerate components may be split differently or padded with zeros.
    def mass(displacement, strength):
        same = jnp.isclose(shifts[..., None], displacement[..., None, :], atol=0, rtol=8 * eps)
        return jnp.sum(jnp.where(same, strength[..., None, :], 0), axis=-1)

    reflected = mass(-shifts[:, (0, 2, 1)], weights[:, (0, 2, 1)])
    return valid & jnp.all(jnp.abs(mass(shifts, weights) - reflected) <= tolerance)


def _pattern_profiles(frequency, line_frequency, sigma, field, shifts, weights, damping, relative, *amplitudes):
    if field.shape[-1:] != (3,):
        raise ValueError("magnetic_field must end in (Bx, By, Bz)")
    if shifts.ndim != 3 or shifts.shape[1] != 3 or min(shifts.shape) == 0 or shifts.shape != weights.shape:
        raise ValueError("component shifts and weights must have shape (n_lines, 3, n_components)")
    n_lines = shifts.shape[0]
    if any(value.ndim and value.shape[-1] not in (1, n_lines)
           for value in (line_frequency, sigma, damping, *amplitudes)):
        raise ValueError("line-dependent inputs must be scalar or end in the line axis")

    dtype = sigma.dtype
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("Zeeman pattern inputs must be real-valued")
    # Validate the shared line data before dividing or selecting either
    # field regime. Keep the table check independent of the channel grid.
    valid = _valid_pattern(shifts, weights) & jnp.isfinite(sigma) & (sigma > 0)
    sigma = jnp.where(valid, sigma, jnp.nan)
    damping = jnp.where(jnp.isfinite(damping) & (damping >= 0), damping, jnp.nan)
    width = jnp.sqrt(jnp.asarray(2, dtype=dtype)) * sigma
    detuning = line_frequency if relative else frequency[..., None] - line_frequency
    z = (detuning + 1j * damping) / width
    frequency_profile = _project_profile(z, field, shifts, weights, width)
    return frequency_profile, jnp.sqrt(jnp.asarray(2 * jnp.pi, dtype=dtype)) * sigma


def _lte_pattern_terms(
    frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field,
    component_shifts_hz_t, component_weights, temperature_k, damping_hz, detuning_hz,
):
    line_frequency = _line_frequency_input(center_hz, detuning_hz)
    values = tuple(jnp.asarray(value) for value in (
        frequency_hz, line_frequency, sigma_hz, integrated_extinction, magnetic_field,
        component_shifts_hz_t, component_weights, temperature_k, damping_hz,
    ))
    dtype = jnp.promote_types(jnp.result_type(*values, 0.0), jnp.float32)
    frequency, line_frequency, sigma, extinction, field, shifts, weights, temperature, damping = (
        value.astype(dtype) for value in values
    )
    frequency_profile, normalization = _pattern_profiles(
        frequency, line_frequency, sigma, field, shifts, weights, damping, detuning_hz is not None, extinction,
    )
    gain = extinction / normalization
    coefficients = jnp.sum(frequency_profile * gain[..., None], axis=-2)
    eta = coefficients.real
    rho = coefficients[..., 1:].imag
    return eta, rho, planck_nu(frequency, temperature)


def zeeman_pattern_coefficients(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    component_shifts_hz_t: ArrayLike,
    component_weights: ArrayLike,
    temperature_k: ArrayLike,
    *,
    damping_hz: ArrayLike = 0.0,
    dispersion: bool = True,
    detuning_hz: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Return propagation matrices and LTE emissivities for overlapping lines.

    Centers include the Doppler shift. Centers, Gaussian standard deviations,
    integrated zero-field extinction in Hz/m, and Lorentz HWHM in Hz have
    a final line axis or are scalar. Other properties broadcast over sample
    axes. Light travels along +z, B is in tesla, and +Q is along +x.

    Component arrays are (n_lines, 3, n_components) in π, σ+, σ− order for
    q = m_upper - m_lower of 0, +1, -1. Shifts give signed displacement
    from the line center per tesla of field magnitude. Weights sum to one
    per group, allow zero padding, and the patterns must have an even π
    group and mirrored σ groups, as for isotropic sublevel populations.
    Gaussian widths must be positive and damping nonnegative. Invalid
    patterns or widths return NaN coefficients, including under JIT.
    For equal positive Landé factors a +z field gives positive V in the blue
    σ group. The complex Voigt profile contributes absorption through its
    real part and magneto-optical dispersion through its imaginary part.

    Line coefficients are added at each frequency before transfer. The LTE
    source is Planck intensity in the same cell. Keep dispersion static
    under JIT. To retain small offsets at a radio carrier, pass detuning_hz
    (channel minus Doppler-shifted center) directly with center_hz=None.
    Detuning is scalar or has a final line axis, and the absolute channel
    frequency still determines the Planck source.
    """
    eta, rho, source = _lte_pattern_terms(
        frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field,
        component_shifts_hz_t, component_weights, temperature_k, damping_hz, detuning_hz,
    )
    if not dispersion:
        rho = jnp.zeros_like(rho)
    emissivity = source[..., None] * eta
    matrix = propagation_matrix(eta, rho)
    return jnp.broadcast_to(matrix, (*emissivity.shape[:-1], 4, 4)), emissivity


def zeeman_population_pattern_coefficients(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    integrated_emissivity: ArrayLike,
    magnetic_field: ArrayLike,
    component_shifts_hz_t: ArrayLike,
    component_weights: ArrayLike,
    *,
    damping_hz: ArrayLike = 0.0,
    dispersion: bool = True,
    detuning_hz: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Return Stokes propagation matrix and spontaneous emissivity from populations.

    Each transition supplies the integrated extinction in Hz m^-1 (including
    stimulated emission) and integrated spontaneous emissivity in W m^-3 sr^-1,
    for example from ``population_line_coefficients``. These arrays are scalar
    or end in the line axis. The component patterns, sample axes, relative
    detuning and Stokes conventions match ``zeeman_pattern_coefficients``.

    Magnetic sublevels within each parent level have statistical populations
    and no coherences. Both emission and extinction therefore share the real
    projected dipole profile. Only the extinction amplitude weights the
    imaginary dispersive profile. The coefficients of overlapping transitions
    are summed in each cell. The output emissivity per Hz is well defined even
    when the stimulated emission cancels absorption exactly. Signed extinction
    gives coefficients for linear transfer with prescribed populations.
    """
    line_frequency = _line_frequency_input(center_hz, detuning_hz)
    values = tuple(jnp.asarray(value) for value in (
        frequency_hz, line_frequency, sigma_hz, integrated_extinction, integrated_emissivity,
        magnetic_field, component_shifts_hz_t, component_weights, damping_hz,
    ))
    dtype = jnp.promote_types(jnp.result_type(*values, 0.0), jnp.float32)
    frequency, line_frequency, sigma, extinction, emission, field, shifts, weights, damping = (
        value.astype(dtype) for value in values
    )
    profile, normalization = _pattern_profiles(
        frequency, line_frequency, sigma, field, shifts, weights, damping, detuning_hz is not None,
        extinction, emission,
    )
    coefficients = jnp.sum(profile * (extinction / normalization)[..., None], axis=-2)
    eta = coefficients.real
    rho = coefficients[..., 1:].imag if dispersion else jnp.zeros_like(eta[..., 1:])
    emissivity = jnp.sum(profile.real * (emission / normalization)[..., None], axis=-2)
    matrix = propagation_matrix(eta, rho)
    shape = jnp.broadcast_shapes(frequency.shape, matrix.shape[:-2], emissivity.shape[:-1])
    return jnp.broadcast_to(matrix, (*shape, 4, 4)), jnp.broadcast_to(emissivity, (*shape, 4))


def render_zeeman_pattern(
    frequency_hz: ArrayLike,
    center_hz: ArrayLike | None,
    sigma_hz: ArrayLike,
    integrated_extinction: ArrayLike,
    magnetic_field: ArrayLike,
    component_shifts_hz_t: ArrayLike,
    component_weights: ArrayLike,
    temperature_k: ArrayLike,
    ds: ArrayLike,
    *,
    damping_hz: ArrayLike = 0.0,
    stokes_in: ArrayLike | None = None,
    dispersion: bool = True,
    detuning_hz: ArrayLike | None = None,
) -> Array:
    """Propagate overlapping LTE Zeeman lines using the component pattern.

    Inputs and conventions match zeeman_pattern_coefficients. The last
    broadcast sample axis is depth, after removing the line axis. Its cells
    run from the incident boundary toward the observer. Lengths are in
    metres, and incident IQUV defaults to zero.
    """
    eta, rho, source = _lte_pattern_terms(
        frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field,
        component_shifts_hz_t, component_weights, temperature_k, damping_hz, detuning_hz,
    )
    if dispersion:
        return _formal_solve_lte_dispersive(eta, rho, source, ds, stokes_in)
    return _formal_solve_lte_dichroic(eta, source, ds, stokes_in)
