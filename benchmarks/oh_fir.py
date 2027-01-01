"""OH pumping in a finite plane-parallel cloud with normal incidence spectra."""

import argparse
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k

from jaxpolrt import (SharedSpectrum, apply_spectral_channels, cell_center_ray_paths,
                      downward_collision_rates, formal_solve, load_lamda_catalog,
                      population_line_coefficients, shared_frequency_grid,
                      solve_nonlocal_cartesian, spectral_channel_weights,
                      zeeman_population_pattern_coefficients)
from jaxpolrt.catalogs import load_anomalous_catalog


def blackbody(f, t):
    return 2*h*f**3/c**2/jnp.expm1(h*f/(k*t))


def model(path, levels=24, cells=2, order=3, spacing=300., sigma=1000.):
    """Host geometry and LAMDA data, then a traceable solve in SI units."""
    if sha256(path.read_bytes()).hexdigest() != "39791e80be6c061cf888c9920710193cfa582519f3df77657f4218f7a5346b23":
        raise ValueError("unexpected OH catalog")
    gas = load_lamda_catalog(path, levels=levels)
    p = gas.partners[0]
    assert p.lamda_id == 2 and p.temperature_k[0] <= 20 <= p.temperature_k[-1]
    down = downward_collision_rates(20., 1e9, p.temperature_k, p.upper, p.lower,
                                    p.downward_m3_s, n_levels=levels)
    mu, w = np.polynomial.legendre.leggauss(order)
    mu = (mu+1)/2
    directions = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    directions = np.concatenate([directions, -directions])
    shape = (1, 1, cells)
    length = 1e15
    paths = cell_center_ray_paths(shape, [4*length/mu.min()]*2+[length/cells], directions)
    nodes, weights = shared_frequency_grid(gas.frequency_hz, 8*sigma+2500., spacing)
    opacity = (nodes/(c/160e-6))**2
    illumination = opacity*blackbody(nodes, 15.)

    def solve(column, external, mixed, shear, cutoff_um=0.):
        velocity = jnp.zeros((*shape, 3)).at[..., 2].set(shear*((np.arange(cells)+0.5)/cells-0.5))
        spectrum = SharedSpectrum(nodes, weights, mixed*opacity/length, 15.)
        return solve_nonlocal_cartesian(
            gas.energies_k, gas.weights, gas.upper, gas.lower, gas.frequency_hz, gas.einstein_a_s,
            down, jnp.full(shape, column/length), sigma, 20., velocity_m_s=velocity,
            shared_spectrum=spectrum, lines_per_node=6, external_intensity=external*illumination*(c/nodes >= cutoff_um*1e-6),
            paths=paths, directions=directions, angle_weights=np.tile(w, 2),
            background_temperature_k=2.73, tolerance=1e-10, max_iterations=1000)

    return gas, jax.jit(solve)


def observe(gas, lines, x, column, external, mixed, shear=0., field=(1., 2., 4.), sigma=1000.):
    """Binned line contrast above the dust continuum along +z in RJ kelvin.

    Pass None for lines to compute scalar quartet spectra. Otherwise supply
    the two POLARIS main-line patterns. The magnetic field is in nT.
    """
    cells = x.shape[2]
    select = slice(4) if lines is None else slice(1, 3)
    nu = gas.frequency_hz[select]
    u, l = gas.upper[select], gas.lower[select]
    # Work per segment, in column units. Each segment has unit path length.
    populations = x[0, 0]*column/cells
    alpha, emit = population_line_coefficients(
        populations[:, l], populations[:, u], gas.weights[u]/gas.weights[l],
        nu, gas.einstein_a_s[select])
    velocity = shear*((jnp.arange(cells)+0.5)/cells-0.5)
    center = nu*(1+velocity[:, None]/c)
    sigma = nu*sigma/c
    edges = np.linspace(-4250., 4250., 86)
    f = (nu[:, None]*(1+(edges[:-1]+50.)/c)).ravel()
    if lines is None:
        phi = jnp.exp(-0.5*((f[:, None, None]-center)/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
        matrix = (phi*alpha).sum(-1)[..., None, None]
        source = (phi*emit).sum(-1)[..., None]
    else:
        matrix, source = zeeman_population_pattern_coefficients(
            f[:, None], center, sigma, alpha, emit, np.asarray(field)*1e-9,
            np.stack([line.component_shifts_hz_t for line in lines]),
            np.stack([line.component_weights for line in lines]))
    scale = (f/(c/160e-6))**2
    tau = mixed*scale/cells
    b = blackbody(f, 15.)
    ambient = blackbody(f, 2.73) + external*scale*b
    # Subtract the incident field before transfer to preserve weak signals.
    source -= matrix[..., 0]*ambient[:, None, None]
    source = source.at[..., 0].add((tau*(b-ambient))[:, None])
    matrix += tau[:, None, None, None]*jnp.eye(source.shape[-1])
    if lines is None:
        from jaxpolrt.stokes import _mean_transmission

        def step(incoming, layer):
            depth, emission = layer
            return incoming*jnp.exp(-depth)+emission*_mean_transmission(depth), None

        contrast, _ = jax.lax.scan(step, jnp.zeros_like(source[:, 0]),
                                   (matrix[..., 0].swapaxes(0, 1), source.swapaxes(0, 1)))
    else:
        contrast = jax.vmap(formal_solve, in_axes=(0, 0, None, None))(
            matrix, source, jnp.ones(cells), jnp.zeros(4))
    contrast = contrast.at[:, 0].add(jnp.expm1(-tau*cells)*(b-ambient))
    spectra = (contrast*(c**2/(2*k*f**2))[:, None]).reshape(len(nu), 85, -1)
    response = spectral_channel_weights(edges, edges[::5])
    return jax.vmap(apply_spectral_channels, in_axes=(0, None))(spectra, response)


def homogeneous_reference(gas, column, external, mixed, order=6, cutoff_um=0.):
    """Independent single-zone intensity average and nonlinear rate solve.

    With identical illumination on both faces, two identical slab halves
    have the same angle-averaged intensity as the entire homogeneous chord.
    """
    from scipy.optimize import least_squares
    from scipy.special import exprel

    nu, a, u, l = gas.frequency_hz, gas.einstein_a_s, gas.upper, gas.lower
    g = gas.weights
    ratio = g[u]/g[l]
    nodes, df = shared_frequency_grid(nu, 10500., 300.)
    profile = np.exp(-0.5*((nodes-nu[:, None])*c/(nu[:, None]*1000.))**2)
    profile /= (profile@df)[:, None]
    mu, w = np.polynomial.legendre.leggauss(order)
    mu, w = (mu+1)/2, w/2
    emission = column*a*h*nu/(4*np.pi)
    scale = (nodes/(c/160e-6))**2
    dust = mixed*scale
    planck = 2*h*nodes**3/c**2
    b = planck/np.expm1(h*nodes/(k*15.))
    incident = planck/np.expm1(h*nodes/(k*2.73))+external*scale*b*(c/nodes >= cutoff_um*1e-6)
    unit = 2*h*nu**3/c**2
    p = gas.partners[0]
    down = np.zeros((len(g), len(g)))
    down[p.upper, p.lower] = np.array([np.interp(20., p.temperature_k, row) for row in p.downward_m3_s])*1e9
    lte = g*np.exp(-gas.energies_k/20)
    collision = down + down.T*lte[None, :]/lte[:, None]

    def equations(log_x):
        x = np.exp(log_x)
        alpha = dust+(emission*(x[l]*ratio-x[u])/unit)@profile
        source = dust*b+(emission*x[u])@profile
        tau = alpha/mu[:, None]
        if np.min(tau) < -600:
            # Backtrack unrepresentable trial amplification in the trust region.
            return np.full_like(log_x, np.inf)
        escape = exprel(-tau)
        # Explicit removable singularity, including effectively empty gaps.
        small = abs(tau) < 1e-5
        response = np.where(small, 0.5-tau/6+tau**2/24, (1-escape)/np.where(small, 1, tau))
        mean = w@(incident*escape+source*response/mu[:, None])
        occupation = (profile@(df*mean))/unit
        rates = collision.copy()
        np.add.at(rates, (u, l), a*(1+occupation))
        np.add.at(rates, (l, u), a*ratio*occupation)
        residual = np.log(x@rates)-np.log(x*rates.sum(axis=1))
        residual[0] = x.sum()-1
        return residual

    start = lte/lte.sum()
    if column > 1e18:
        start = homogeneous_reference(gas, 1e18, external, mixed, order, cutoff_um)
    solution = least_squares(equations, np.log(start), xtol=1e-13, ftol=1e-13,
                             gtol=1e-14, bounds=(-100., 0.))
    assert solution.success and np.max(abs(solution.fun)) < 1e-9, solution.message
    return np.exp(solution.x)


def check_pumping(gas, solve):
    """Compare symmetric two-cell solutions to the dense independent root."""
    from scipy.special import exprel

    previous = None
    for column, ext, mix, cutoff in [(1e16, 0., .06, 0.), (1e17, 0., .06, 0.)] + [
            (col, .06, 0., cut) for col in [1e16, 3e19] for cut in [60., 50., 30.]]:
        r = solve(column, ext, mix, 0., cutoff)
        x = homogeneous_reference(gas, column, ext, mix, cutoff_um=cutoff)
        ratios = x/gas.weights
        inverted = ratios[gas.upper] > ratios[gas.lower]
        np.testing.assert_array_equal(r.inverted, np.broadcast_to(inverted, r.inverted.shape))
        print("column, external, mixed, cutoff", column, ext, mix, cutoff,
              "iterations", int(r.iterations), "balance", float(np.max(r.relative_balance_error)),
              "inverted IDs", gas.transition_ids[inverted])
        assert r.iterations < 1000 and np.max(r.relative_balance_error) < 5e-10
        if inverted.any():
            assert not r.converged and np.isnan(r.fractions).all()
            previous = None
            continue
        assert r.converged
        error = np.max(abs(r.fractions/x-1))
        assert error < 1e-8
        actual = observe(gas, None, r.fractions, column, ext, mix)[..., 0]
        # Independent normal emergent intensity, subtracting the dust-only
        # solution after transfer and averaging five subbins per channel.
        nu = gas.frequency_hz[:4]
        f = nu[:, None]*(1+np.arange(-4200, 4201, 100)/c)
        b = 2*h*f**3/c**2
        scale = (f/(c/160e-6))**2
        dust = mix*scale
        thermal = b/np.expm1(h*f/(k*15.))
        incoming = b/np.expm1(h*f/(k*2.73))+ext*scale*thermal
        continuum = incoming*np.exp(-dust)+thermal*(-np.expm1(-dust))
        u, l = gas.upper[:4], gas.lower[:4]
        width = nu[:, None]*1000/c
        phi = np.exp(-0.5*((f-nu[:, None])/width)**2)/(width*np.sqrt(2*np.pi))
        emission = column*gas.einstein_a_s[:4]*h*nu/(4*np.pi)
        diff = gas.weights[u]*(ratios[l]-ratios[u])
        tau = dust+phi*(emission*diff*c**2/(2*h*nu**3))[:, None]
        source = thermal*dust+phi*(emission*x[u])[:, None]
        intensity = incoming*np.exp(-tau)+source*exprel(-tau)
        expected = ((intensity-continuum)*c**2/(2*k*f**2)).reshape(4, 17, 5).mean(axis=-1)
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-8)
        print("max population relative error", float(error), "centre K", actual[:, 8])
        if previous is not None:
            print("change from previous valid cutoff K", actual[:, 8]-previous)
        previous = actual[:, 8]


def benchmark(path, splitting):
    if sha256(splitting.read_bytes()).hexdigest() != "1be5c2c84feee9ee539d24a685561434c386832aa2735597df1453dcdf1d8d8e":
        raise ValueError("unexpected OH splitting table")
    lines = load_anomalous_catalog(path, splitting, (2, 3)).transitions
    results = {}
    for levels, n, m, spacing in ([(i, 4, 6, 300.) for i in [8, 12, 16, 20, 24]] +
                                  [(24, i, 6, 300.) for i in [2, 8]] +
                                  [(24, 4, i, 300.) for i in [3, 12, 24, 48]] +
                                  [(24, 4, 6, i) for i in [600., 150.]]):
        gas, solve = model(path, levels, n, m, spacing)
        for mode, ext, mix in [('external', .06, 0.), ('mixed', 0., .06)]:
            r = solve(1e16, ext, mix, 0.)
            key = (levels, n, m, spacing, mode)
            assert r.converged, (key, r.iterations, r.inverted)
            quartet = observe(gas, None, r.fractions, 1e16, ext, mix)
            results[key] = np.asarray(quartet[..., 0])
            print(*key, "line centre [mK]", results[key][:, 8]*1e3)
            if (levels, n, m, spacing) == (24, 4, 6, 300.):
                scalar = observe(gas, lines, r.fractions, 1e16, ext, mix, field=(0., 0., 0.))
                np.testing.assert_allclose(scalar[..., 0], quartet[1:3, :, 0], rtol=1e-9, atol=1e-14)
                polarized = observe(gas, lines, r.fractions, 1e16, ext, mix)
                print("peak |IQUV| K", np.max(abs(polarized), axis=1))
                assert np.all(np.max(abs(polarized), axis=1) > 0)
        if (levels, n, m, spacing) == (24, 2, 6, 300.):
            check_pumping(gas, solve)
        jax.clear_caches()
    for mode in ["external", "mixed"]:
        base = results[24, 4, 6, 300., mode]
        for first, second, limit in [
            (results[24, 4, 24, 300., mode], results[24, 4, 48, 300., mode], 5e-8),
            (base, results[24, 8, 6, 300., mode], 2e-7),
            (base, results[24, 4, 6, 150., mode], 1e-10),
            (base, results[20, 4, 6, 300., mode], 1e-8),
        ]:
            assert np.max(abs(first-second)) < limit
    for key, spectrum in results.items():
        print(*key, "max change K", np.max(abs(spectrum-results[24, 4, 6, 300., key[-1]])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("splitting", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    benchmark(args.catalog, args.splitting)
