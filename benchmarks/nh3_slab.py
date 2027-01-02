"""Stock pythonradex 3.0.3 slab comparison and separate angular sensitivity test."""

from importlib.metadata import version
from pathlib import Path
import sys

import jax
import numpy as np
from pythonradex.helpers import generate_CMB_background
from pythonradex.radiative_transfer import Source
from scipy.constants import c, k
from scipy.special import expn

from benchmarks.nh3 import CENTRES, catalog, receiver, slab
from benchmarks.nh3_reference import spectra


def check_inputs(gas, molecule):
    (partner,) = gas.partners
    collider = "para-H2"
    assert set(molecule.coll_transitions) == {collider}
    for actual, expected in [
        ([level.g for level in molecule.levels], gas.weights),
        (molecule.iup_rad_transitions, gas.upper),
        (molecule.ilow_rad_transitions, gas.lower),
        (molecule.coll_iup[collider], partner.upper),
        (molecule.coll_ilow[collider], partner.lower),
        (molecule.Tkin_data[collider], partner.temperature_k),
    ]:
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in [
        ([level.E / k for level in molecule.levels], gas.energies_k),
        (molecule.nu0, gas.frequency_hz),
        (molecule.A21, gas.einstein_a_s),
        (molecule.K21_matrix[collider], partner.downward_m3_s),
    ]:
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)
    # pythonradex pairs profiles if their +/-1.57 FWHM intervals intersect.
    f = gas.frequency_hz
    pairs = abs(f[:, None] - f) <= 1570 * (f[:, None] + f) / c
    np.fill_diagonal(pairs, False)
    assert pairs.sum() == 2 * 192
    for mask, indices in zip(pairs, molecule.overlapping_lines, strict=True):
        np.testing.assert_array_equal(np.flatnonzero(mask), indices)


def channels(source, gas, background):
    # pythonradex emits S*(1-exp(-tau)) along the normal. Add transmitted
    # background and subtract the unobscured CMB at each physical frequency.
    velocity = np.arange(-2080.0, 2100.0, 40.0)
    nu = (gas.frequency_hz[CENTRES, None] * (1 + velocity / c)).ravel()
    emitted = source.spectrum(nu=nu, output_type="specific intensity")
    tau = source.tau(nu=nu)
    rj = (emitted + background(nu) * np.expm1(-tau)) * c**2 / (2 * k * nu**2)
    return rj.reshape(2, 5, 21, 5).mean(-1)


def analytic_beta(tau):
    """Diagnostic only. Integral of mu*(1-exp(-tau/mu))/tau from 0 to 1."""
    # Stable recurrence for (1/2-E3(tau))/tau. Preserve the package's
    # transparent fallback for nonpositive intermediate optical depths.
    t = np.where(tau > 0, tau, 1.0)
    return np.where(tau > 0, 0.5 * (-np.expm1(-t) / t + expn(2, t)), 1.0)


def compare(path):
    assert version("pythonradex") == "3.0.3"
    gas = catalog(path)

    def make_source():
        model = Source(str(path), "static slab", "Gaussian", 1000.0, treat_line_overlap=True)
        model.relative_convergence = 1e-10
        model.min_tau_considered_for_convergence = 0.0
        return model

    source = make_source()
    check_inputs(gas, source.emitting_molecule)
    background = generate_CMB_background()
    solve, observe = slab(gas, order=192, step=100.0), receiver(gas)
    for n, column in [(1e4, 1e12), (1e4, 1e14), (1e3, 1e14)]:
        params = dict(
            N=column * 1e4,
            Tkin=10.0,
            collider_densities={"para-H2": n * 1e6},
            ext_background=background,
            T_dust=0.0,
            tau_dust=0.0,
        )
        source.update_parameters(**params)
        source.solve_radiative_transfer()
        result = solve(n, column)
        x = source.level_pop
        tau = source.tau_nu0_individual_transitions
        assert np.all(np.isfinite(tau)) and np.all(x > 0)
        np.testing.assert_allclose(x.sum(), 1.0, atol=1e-12, rtol=0.0)
        invalid = gas.transition_ids[tau < 0]
        print(n, column, "iterations", source.n_iter_convergence, "inverted", invalid)
        np.testing.assert_array_equal(gas.transition_ids[result.inverted.ravel()], invalid)
        if n == 1e3:
            np.testing.assert_array_equal(invalid, [22, 23, 24, 26, 27, 31, 32])
            assert not result.converged
            continue
        assert result.converged and not len(invalid)
        observed = np.asarray(observe(result, column))
        external = channels(source, gas, background)
        common = spectra(gas, x, column)
        pop = np.asarray(result.fractions).ravel()
        print("max relative population", np.max(abs(pop / x - 1)), "max absolute", np.max(abs(pop - x)))
        print(
            "max channel K", np.max(abs(observed - external)), "camera only", np.max(abs(common - external))
        )
        area, expected = 0.2 * observed.sum(-1), 0.2 * external.sum(-1)
        print("JAX K km/s", area, "pythonradex K km/s", expected, "relative", area / expected - 1)
        assert np.isfinite(common).all() and np.isfinite(external).all()
        print("common relative", area / (0.2 * common.sum(-1)) - 1)
        worst = np.argmax(abs(pop / x - 1))
        print("largest relative error at level", worst + 1, "population", x[worst])
        np.testing.assert_allclose(pop, x, rtol=2e-3, atol=0.0)
        np.testing.assert_allclose(observed, external, rtol=0.0, atol=1.2e-5)
        np.testing.assert_allclose(area, expected, rtol=7e-4, atol=0.0)
        # Separate sensitivity experiment. Keep the stock comparison above
        # independent and never substitute this run for an acceptance check.
        custom = make_source()
        custom.geometry.beta = analytic_beta
        custom.update_parameters(**params)
        custom.solve_radiative_transfer()
        assert np.all(custom.tau_nu0_individual_transitions >= 0)
        diagnostic = 0.2 * channels(custom, gas, background).sum(-1)
        assert np.isfinite(diagnostic).all() and np.all(custom.level_pop > 0)
        print(
            "modified beta only: max relative population and area differences",
            np.max(abs(pop / custom.level_pop - 1)),
            np.max(abs(area / diagnostic - 1)),
        )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    compare(Path(sys.argv[1]))
