"""Reproduce analytical transfer checks from the Kratos-polrad paper.

Yang & Wang, MNRAS 553, stag2002 (2026), https://doi.org/10.1093/mnras/stag2002.
Section and equation numbers follow https://arxiv.org/abs/2512.01283v2.
Upstream project: https://github.com/wll745881210/kratos_polrad.
This benchmark uses the published equations and JAXPolRT's solver.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import formal_solve, propagate_cell, propagation_matrix


def _uniform_depths(eta, rho, emissivity, depths, incident):
    matrix = propagation_matrix(eta, rho)
    solve = jax.jit(jax.vmap(propagate_cell, in_axes=(None, None, 0, None)))
    return np.asarray(solve(matrix, emissivity, depths, incident))


def _appendix_a():
    """Evaluate the exact affine solution using scalar and complex modes."""
    alpha_i, alpha_q, alpha_uv = 0.9, 0.23, -0.37
    incident = np.array([1.0, 0.1, 0.5, 0.2])
    source = np.array([1.3, 0.15, -0.23, 0.11])
    depths = np.concatenate(([0.0], np.geomspace(1e-4, 30.0, 63)))
    actual = _uniform_depths(
        [alpha_i, alpha_q, 0.0, 0.0], [alpha_uv, 0.0, 0.0], source, depths, incident
    )

    def forced_mode(rate, initial, forcing):
        return np.exp(rate * depths) * initial + np.expm1(rate * depths) * forcing / rate

    plus = forced_mode(-(alpha_i + alpha_q), incident[0] + incident[1], source[0] + source[1])
    minus = forced_mode(-(alpha_i - alpha_q), incident[0] - incident[1], source[0] - source[1])
    uv = forced_mode(
        -alpha_i + 1j * alpha_uv, incident[2] + 1j * incident[3], source[2] + 1j * source[3]
    )
    expected = np.column_stack(((plus + minus) / 2, (plus - minus) / 2, uv.real, uv.imag))
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
    return float(np.max(np.abs(actual - expected)))


def _isothermal_slab():
    """Check the isothermal dichroic slab polarization from Eq. (16)."""
    p0 = 0.1
    depths = np.geomspace(1e-4, 30.0, 64)
    eta = np.array([1.0, p0, 0.0, 0.0])
    # In blackbody intensity units the thermal emission is K @ (1, 0, 0, 0).
    actual = _uniform_depths(eta, np.zeros(3), eta, depths, np.zeros(4))
    transmitted_difference = np.exp(-depths) * np.sinh(p0 * depths)
    emitted_mean = -0.5 * (np.expm1(-(1.0 - p0) * depths) + np.expm1(-(1.0 + p0) * depths))
    expected = transmitted_difference / emitted_mean
    polarization = actual[:, 1] / actual[:, 0]
    np.testing.assert_allclose(polarization, expected, rtol=2e-12, atol=1e-12)
    return float(np.max(np.abs(polarization - expected)))


def _twisted_slab():
    """Check the weak-coupling approximation in Eqs. (14) and (15)."""
    p0 = 0.03
    cells = 512
    depths = np.linspace(1 / 32, 1.0, 32)

    def ray(depth):
        # Optical depth is measured from the exit face of the slab.
        tau = depth * (1.0 - (jnp.arange(cells) + 0.5) / cells)
        angle = -4.0 * jnp.pi * tau
        cosine, sine, zeros = jnp.cos(angle), jnp.sin(angle), jnp.zeros_like(tau)
        # Eq. (15) uses the opposite U sign from a sky basis in which
        # positive B_y produces positive U. This reflection also changes
        # the sign of the axial rotation from the artificial U/V coupling.
        eta = jnp.stack((jnp.ones_like(tau), -p0 * cosine, -p0 * sine, zeros), axis=-1)
        rho = jnp.stack((p0 * cosine, p0 * sine, zeros), axis=-1)
        stokes = formal_solve(
            propagation_matrix(eta, rho), jnp.zeros((cells, 4)),
            jnp.full(cells, depth / cells), jnp.array([1.0, 0.0, 0.0, 0.0]),
        )
        return stokes[1:] / stokes[0]

    actual = np.asarray(jax.jit(jax.vmap(ray))(depths))
    angle = 4.0 * np.pi * depths
    amplitude = p0 / (4.0 * np.pi)
    expected = np.column_stack((
        amplitude * np.sin(angle),
        -amplitude * (1.0 - np.cos(angle)),
        amplitude**2 * (np.sin(angle) - angle),
    ))
    errors = np.max(np.abs(actual - expected), axis=0) / np.max(np.abs(expected), axis=0)
    np.testing.assert_array_less(errors, 1e-4)
    return dict(zip(("Q", "U", "V"), errors.tolist()))


def main():
    jax.config.update("jax_enable_x64", True)
    print(json.dumps({
        "appendix_a_max_abs_iquv_error": _appendix_a(),
        "isothermal_slab_max_abs_polarization_error": _isothermal_slab(),
        "twisted_slab_peak_normalized_error": _twisted_slab(),
    }, indent=2))


if __name__ == "__main__":
    main()
