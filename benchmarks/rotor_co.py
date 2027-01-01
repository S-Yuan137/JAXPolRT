"""Four rotational levels of CO in the uniform-field rapid-precession limit."""

from hashlib import sha256
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k

from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, load_lamda_catalog,
                      rotor_line_coefficients, rotor_rate_table, shared_frequency_grid,
                      solve_nonlocal_cartesian)

TEMP = 30.
WIDTH = 200.


def catalog(path):
    if sha256(path.read_bytes()).hexdigest() != "dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9":
        raise ValueError("expected the PyRaTE CO table")
    gas = load_lamda_catalog(path, levels=4)
    np.testing.assert_array_equal(gas.transition_ids, [1, 2, 3])
    rates = np.zeros((4, 4))
    for partner, fraction in zip(gas.partners, (.7, .3), strict=True):
        assert partner.temperature_k[3] == TEMP
        rates[partner.upper, partner.lower] += fraction*partner.downward_m3_s[:, 3]
    return gas.frequency_hz, gas.einstein_a_s, rates


def mixing(down, factor):
    return factor*jnp.diagonal(down, offset=-1, axis1=-2, axis2=-1)/jnp.array([1., 3., 5.])


def slab(data, order=12):
    f, a, rates = data
    mu, w = np.polynomial.legendre.leggauss(order)
    mu = (mu+1)/2
    rays = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    paths = cell_center_ray_paths((1, 1, 1), [1e14*4/min(mu)]*2+[1e14], rays)
    spectrum = SharedSpectrum(*shared_frequency_grid(f, 8*WIDTH, WIDTH/4))

    @jax.jit
    def solve(n, column, factor):
        down = rates*n
        return solve_nonlocal_cartesian(
            *rotor_rate_table(f, a, down, mixing(down, factor)),
            jnp.full((1, 1, 1), column/1e14), WIDTH, TEMP, directions=rays, angle_weights=w,
            paths=paths, dipole_axis=jnp.array([0., 0., 1.]), shared_spectrum=spectrum, lines_per_node=8,
            background_temperature_k=0., tolerance=1e-11)
    return solve


def signed_states(data, density, factor):
    """Explicit Wigner strengths and collision matrix for the CO references."""
    from sympy.physics.wigner import wigner_3j

    f, a, rates = data
    states = [(j, m) for j in range(4) for m in range(-j, j+1)]
    j = np.array([level for level, m in states])
    groups = np.array([level*(level+1)//2+abs(m) for level, m in states])
    energies = np.r_[0., np.cumsum(f)*h/k]
    lte = np.exp(-energies[j]/TEMP)
    collision = np.zeros((16, 16))
    branches = []
    for u, (ju, m) in enumerate(states):
        for l, (jl, r) in enumerate(states):
            if jl == ju and u != l:
                collision[u, l] = factor*rates[ju, ju-1]*density/(2*ju-1)
            if ju <= jl:
                continue
            collision[u, l] = density*rates[ju, jl]/(2*jl+1)
            collision[l, u] = collision[u, l]*lte[u]/lte[l]
            q = m-r
            if ju-jl == 1 and abs(q) <= 1:
                strength = (2*ju+1)*float(wigner_3j(ju, 1, jl, -m, q, r))**2
                branches.append((u, l, jl, q, strength*a[jl]))
    u, l, line, q, spontaneous = map(np.array, zip(*branches))
    dipoles = np.array([[1, 1j*s, 0] if s else [0, 0, 1] for s in q])
    dipoles /= np.linalg.norm(dipoles, axis=1)[:, None]
    return lte, groups, collision, u, l, line, spontaneous, dipoles


def signed_reference(data, density, column, factor, sobolev=False, order=12):
    """Resolve all 16 signed states. Column is per m/s in the Sobolev limit."""
    from scipy.optimize import root
    from scipy.special import exprel

    f, a, _ = data
    lte, groups, collision, u, l, line, spontaneous, dipoles = signed_states(data, density, factor)
    # Cartesian dipoles in the field frame. The second axis is orthogonal
    # to both the ray and the projected field.
    mu, w = np.polynomial.legendre.leggauss(order)
    mu = (mu+1)/2
    parallel = np.stack([mu, np.zeros_like(mu), -np.sqrt(1-mu**2)], axis=1)
    e = np.stack([parallel, np.broadcast_to([0., 1., 0.], parallel.shape)], axis=1)
    angular = 1.5*abs(e@dipoles.T)**2
    # Integrate separately over separated bands (over 10^5 Doppler widths apart).
    indices = [np.where(line == i)[0] for i in range(3)]
    nu = f[line]
    norm = column*spontaneous*(c/nu)**3/(4*np.pi)
    if not sobolev:
        nodes, df = shared_frequency_grid(f, 8*WIDTH, WIDTH/4)
        velocity = (nodes-f[:, None])*c/f[:, None]
        profile = np.exp(-.5*(velocity/WIDTH)**2)/(np.sqrt(2*np.pi)*WIDTH)
        measures = profile*df*c/f[:, None]
        profile /= measures.sum(axis=1, keepdims=True)
        measures /= measures.sum(axis=1, keepdims=True)

    def equations(x):
        occ = np.zeros_like(nu)
        for i, ids in enumerate(indices):
            weights = angular[..., ids]
            depth = weights@(norm[ids]*(x[l[ids]]-x[u[ids]]))
            emission = weights@(norm[ids]*x[u[ids]])
            if sobolev:
                loss = 1-exprel(-depth/mu[:, None]**2)
            else:
                loss = (1-exprel(-depth[..., None]*profile[i]/mu[:, None, None]))@measures[i]
            mean = emission/depth*loss
            occ[ids] = np.einsum('a,ap,apb->b', w/2, mean, weights)
        matrix = collision.copy()
        np.add.at(matrix, (u, l), spontaneous*(1+occ))
        np.add.at(matrix, (l, u), spontaneous*occ)
        residual = (x@matrix-x*matrix.sum(1))/a[0]
        residual[0] = x.sum()-1
        return residual

    solution = root(equations, lte/lte.sum(), tol=1e-11)
    assert solution.success and max(abs(solution.fun)) < 1e-10, solution.message
    x = solution.x
    assert np.all(x > 0) and np.all(x[l] > x[u])
    # Transverse view with electric field parallel to B defining positive Q.
    proj = 1.5*abs(np.array([[0., 0., 1.], [0., 1., 0.]])@dipoles.T)**2
    tau = np.stack([proj[:, i]@(norm[i]*(x[l[i]]-x[u[i]])) for i in indices])
    emissivity = np.stack([proj[:, i]@(norm[i]*x[u[i]]) for i in indices])
    return np.bincount(groups, weights=x), tau, emissivity


def benchmark(data):
    f, a, rates = data
    solve = slab(data)
    for density in [2.1e8, 2.1e9, 2.1e10]:
        for column in [1e18, 1e19, 1e20]:
            for factor in ([.1, 1., 10.] if column == 1e19 else [1.]):
                solution = solve(density, column, factor)
                assert solution.converged
                x = solution.fractions.ravel()
                expected, tau, emission = signed_reference(data, density, column, factor)
                np.testing.assert_allclose(x, expected, rtol=2e-9)
                matrix, source = rotor_line_coefficients(x*column, f, a, [1., 0., 0.])
                modes = np.array([[1., 1., 0., 0.], [1., -1., 0., 0.]])
                np.testing.assert_allclose(matrix[:, 0]@modes.T, tau*f[:, None]/c, rtol=1e-8)
                scale = 2*h*f**4/c**3
                np.testing.assert_allclose(source@modes.T, emission*scale[:, None], rtol=1e-8)
                print(density, column, factor, "max relative x error", float(np.max(abs(x/expected-1))),
                      "transverse thin probe jQ/jI", np.asarray(source[:, 1]/source[:, 0]))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    benchmark(catalog(Path(sys.argv[1])))
