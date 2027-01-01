"""Independent axis-ray intensity transfer and nonlinear rate solve (small grids)."""

import argparse
from hashlib import sha256
from pathlib import Path

import jax
import numpy as np
import scipy
from scipy.constants import c, h, k
from scipy.optimize import root
from scipy.special import exprel, hyp1f1

from jaxpolrt import SharedSpectrum, cell_center_ray_paths, load_lamda_catalog, solve_nonlocal_cartesian


def reference(model, *, independent=False, frozen=None):
    """Solve all level balances simultaneously. Use physical I_nu in SI."""
    energies, g, u, l, nu, A, down, density, sigma, temp = model["args"]
    grid = density.shape
    n = density.size
    f, df, dust, td = model["shared_spectrum"]
    velocity = np.broadcast_to(model["velocity_m_s"], (*grid, 3)).reshape(n, 3)
    size = model["size"]
    b = 2*h*nu**3/c**2
    ratio = g[u]/g[l]
    spontaneous = h*nu*A/(4*np.pi)
    thermal = g*np.exp(-energies/temp)
    collision = down + down.T * thermal[None, :]/thermal[:, None]

    def planck(t):
        if t == 0:
            return np.zeros_like(f)
        return 2*h*f**3/c**2/np.expm1(h*f/(k*t))

    boundary = planck(model["background_temperature_k"]) + model.get("external_intensity", 0.)
    continuum = dust*planck(td)
    rays = []
    for direction in model["directions"]:
        # Generate columns directly, independent of the JAX path table.
        axis = np.argmax(abs(direction))
        columns = np.moveaxis(np.arange(n).reshape(grid), axis, 0).reshape(grid[axis], -1)
        if direction[axis] < 0:
            columns = columns[::-1]
        center = nu*(1+(velocity@direction)[:, None]/c)
        profile = np.exp(-0.5*((f-center[..., None])/(nu[:, None]*sigma/c))**2)
        profile /= (profile@df)[..., None]
        rays.append((columns, profile))

    def radiation(x):
        result = np.zeros((n, len(u)))
        power = density.reshape(n, 1)*spontaneous
        for columns, profile in rays:
            j = (power*x[:, u])[..., None]*profile
            alpha = (power*(ratio*x[:, l]-x[:, u])/b)[..., None]*profile
            if not independent:
                j = j.sum(axis=1, keepdims=True)
                alpha = alpha.sum(axis=1, keepdims=True)
            emitted = (j+continuum)*size
            incoming = boundary
            for cells in columns:
                tau = (alpha[cells]+dust)*size
                # Integral over fractional depth of exp(-tau*t) and
                # (1-exp(-tau*t))/tau, including exactly transparent bins.
                mean = incoming*exprel(-tau)+0.5*emitted[cells]*hyp1f1(1, 3, -tau)
                result[cells] += ((mean*profile[cells])@df)/b
                incoming = incoming*np.exp(-tau)+emitted[cells]*exprel(-tau)
        return result/len(rays)

    if frozen is not None:
        return radiation(frozen.reshape(n, -1)).reshape(*grid, -1)

    def residual(flat):
        x = flat.reshape(n, -1)
        photons = radiation(x)
        flow = x@collision-x*collision.sum(axis=1)
        net = A*(x[:, u]*(1+photons)-ratio*x[:, l]*photons)
        for i, (upper, lower) in enumerate(zip(u, l)):
            flow[:, upper] -= net[:, i]
            flow[:, lower] += net[:, i]
        flow[:, 0] = x.sum(axis=1)-1
        return flow.ravel()

    initial = np.tile(thermal/thermal.sum(), n)
    solution = root(residual, initial, tol=1e-11)
    assert solution.success and abs(solution.fun).max() < 1e-12, solution.message
    x = solution.x.reshape(n, -1)
    return x.reshape(*grid, -1), radiation(x).reshape(*grid, -1)


def solve(model):
    args = model.copy()
    size = args.pop("size")
    material = args.pop("args")
    paths = cell_center_ray_paths(material[7].shape, size, args["directions"])
    return solve_nonlocal_cartesian(*material, paths=paths, tolerance=1e-11, **args)


def oh(path, spacing=150., dust_depth=0.01, *, full_column=None):
    expected = "39791e80be6c061cf888c9920710193cfa582519f3df77657f4218f7a5346b23"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("unexpected LAMDA oh@hfs.dat")
    levels = 8 if full_column is None else 24
    gas = load_lamda_catalog(path, levels=levels)
    np.testing.assert_array_equal(gas.transition_ids, np.arange(1, 15 if levels == 8 else 96))
    p = gas.partners[0]
    assert p.lamda_id == 2 and p.temperature_k[0] == 15
    down = np.zeros((levels, levels))
    down[p.upper, p.lower] = p.downward_m3_s[:, 0]*(1e11 if levels == 8 else 1e9)
    intervals = []
    for nu in sorted(gas.frequency_hz):
        width = nu*8000/c
        if intervals and intervals[-1][1] >= nu-width:
            intervals[-1][1] = nu+width
        else:
            intervals.append([nu-width, nu+width])
    edges = [np.linspace(a, b, int((b-a)*c/(a*spacing))+2) for a, b in intervals]
    nodes = np.concatenate([(e[1:]+e[:-1])/2 for e in edges])
    weights = np.concatenate([np.diff(e) for e in edges])
    density = np.arange(8.).reshape(2, 2, 2)+7
    size = 1e13
    velocity = (density[..., None]-10)*np.array([100., -50., 30.])
    directions = np.r_[np.eye(3), -np.eye(3)]
    if full_column is not None:
        size = 1e15
        density = np.full((1, 1, 1), full_column/size)
        velocity = np.zeros(3)
        directions = directions[[2, 5]]
    return dict(args=(gas.energies_k, gas.weights, gas.upper, gas.lower, gas.frequency_hz,
                      gas.einstein_a_s, down, density, 1000., 15.),
                directions=directions, angle_weights=np.ones(len(directions)),
                size=size, velocity_m_s=velocity,
                background_temperature_k=2.725,
                shared_spectrum=SharedSpectrum(nodes, weights, dust_depth/size*(nodes/2.5e12)**2, 22.))


def camera(path, splitting, model, fractions):
    """Observe the (0,0) column along +z. Hold the camera dust fixed."""
    from jaxpolrt import formal_solve, population_line_coefficients, zeeman_population_pattern_coefficients
    from jaxpolrt.catalogs import load_anomalous_catalog

    expected = "1be5c2c84feee9ee539d24a685561434c386832aa2735597df1453dcdf1d8d8e"
    if sha256(splitting.read_bytes()).hexdigest() != expected:
        raise ValueError("unexpected POLARIS OH splitting table")
    lines = load_anomalous_catalog(path, splitting, (2, 3)).transitions
    _, g, u, l, nu, a, _, density, width, _ = model["args"]
    u, l, nu, a = (x[1:3] for x in (u, l, nu, a))
    populations = fractions[0, 0]*density[0, 0, :, None]
    extinction, emission = population_line_coefficients(
        populations[:, l], populations[:, u], g[u]/g[l], nu, a)
    f = (nu[:, None]*(1+np.linspace(-4000, 4000, 81)/c)).ravel()
    center = nu*(1+model["velocity_m_s"][0, 0, :, 2:3]/c)
    matrix, source = zeeman_population_pattern_coefficients(
        f[:, None], center, nu*width/c, extinction, emission, np.array([1., 2., 4.])*1e-9,
        np.stack([t.component_shifts_hz_t for t in lines]), np.stack([t.component_weights for t in lines]))
    unit = np.array([1., 0., 0., 0.])
    dust = 0.01/model["size"]*(f/2.5e12)**2
    matrix += dust[:, None, None, None]*np.eye(4)
    planck_scale = 2*h*f**3/c**2
    source += (dust*planck_scale/np.expm1(h*f/(k*22.)))[:, None, None]*unit
    incident = (planck_scale/np.expm1(h*f/(k*2.725)))[:, None]*unit
    outgoing = jax.vmap(formal_solve, in_axes=(0, 0, None, 0))(
        matrix, source, np.full(2, model["size"]), incident)
    return ((outgoing-incident)*(c**2/(2*k*f**2))[:, None]).reshape(2, 81, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("splitting", type=Path)
    args = parser.parse_args()
    path = args.catalog
    jax.config.update("jax_enable_x64", True)
    print("JAX", jax.__version__, "SciPy", scipy.__version__, "NumPy", np.__version__)
    model = oh(path)
    answer = solve(model)
    assert answer.converged
    x, photons = reference(model)
    for name, actual, expected in [("fractions", answer.fractions, x),
                                   ("occupation", answer.mean_photon_occupation, photons)]:
        print(name, "max relative error", np.max(abs(actual/expected-1)))
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=0)
    unpumped = solve(oh(path, dust_depth=0.)).fractions
    for name, other in [("isolated", reference(model, independent=True)[0]),
                        ("no dust", unpumped),
                        ("half spacing", solve(oh(path, spacing=75.)).fractions)]:
        print(name, "max absolute ground-state change", np.max(abs(other[..., :4]-x[..., :4])))
        assert np.all(np.isfinite(other))

    spectra = camera(path, args.splitting, model, answer.fractions)
    difference = spectra-camera(path, args.splitting, model, unpumped)
    print("main-line peak |IQUV| (K)", abs(spectra).max(axis=1))
    print("peak pumping change (K)", abs(difference).max(axis=1))
    assert np.all(abs(difference).max(axis=1) > 0)

    # Two-stream diagnostic with the complete catalog, including an
    # out-of-domain case. Never feed inverted populations to the camera.
    for column in (1e17, 1e18):
        full = oh(path, spacing=300., full_column=column)
        answer = solve(full)
        x, photons = reference(full)
        _, g, u, l = full["args"][:4]
        inverted = x[..., u] > x[..., l]*(g[u]/g[l])
        np.testing.assert_array_equal(answer.inverted, inverted)
        print(column, "inverted IDs", np.flatnonzero(inverted)+1)
        if column == 1e17:
            assert answer.converged
            print("full catalog max relative error", np.max(abs(answer.fractions/x-1)))
            np.testing.assert_allclose(answer.fractions, x, rtol=2e-8, atol=0)
        else:
            assert not answer.converged and np.isnan(answer.fractions).all()
            np.testing.assert_array_equal(np.flatnonzero(inverted)+1, [4, 13, 55])
