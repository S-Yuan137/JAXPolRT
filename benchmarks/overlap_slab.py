"""One homogeneous slab with blending and mixed dust vs pythonradex 3.0.3."""

from pathlib import Path

import jax
import numpy as np
from scipy.constants import c, h, k

from .shared_spectrum import SharedSpectrum, load_lamda_catalog

TABLE = Path(__file__).with_name("overlap.dat")


def slab(column=1e16, depth=0.1):
    gas = load_lamda_catalog(TABLE)
    down = np.zeros((3, 3))
    p = gas.partners[0]
    down[p.upper, p.lower] = p.downward_m3_s[:, 0]*1e11
    nodes = np.linspace(1e11-1.5e6, 1e11+1.7e6, 161)
    return dict(args=(gas.energies_k, gas.weights, gas.upper, gas.lower, gas.frequency_hz,
                      gas.einstein_a_s, down, np.full((1, 1, 1), column/1e13), 400., 20.),
                size=1e13, directions=np.array([[0., 0., 1.], [0., 0., -1.]]),
                angle_weights=np.ones(2), velocity_m_s=np.zeros(3), background_temperature_k=2.725,
                shared_spectrum=SharedSpectrum(nodes, np.full_like(nodes, 2e4), depth/1e13, 15.))


def compare(column, depth):
    from pythonradex.radiative_transfer import Source
    from jaxpolrt import cell_center_ray_paths, solve_nonlocal_cartesian

    source = Source(str(TABLE), "static slab", "Gaussian", 400*np.sqrt(8*np.log(2)),
                    treat_line_overlap=True)
    source.relative_convergence = 1e-10
    source.min_tau_considered_for_convergence = 0.
    source.update_parameters(N=column, Tkin=20., collider_densities={"H2": 1e11},
                             ext_background=lambda f: 2*h*f**3/c**2/np.expm1(h*f/(k*2.725)),
                             T_dust=15., tau_dust=depth)
    source.solve_radiative_transfer()
    model = slab(column, depth)
    mu, w = np.polynomial.legendre.leggauss(64)
    mu = (mu+1)/2
    directions = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    paths = cell_center_ray_paths((1, 1, 1), [1e18, 1e18, model.pop("size")], directions)
    model.update(directions=directions, angle_weights=w, paths=paths)
    result = solve_nonlocal_cartesian(*model.pop("args"), **model, tolerance=1e-11)
    assert result.converged
    x = np.array(result.fractions).ravel()
    print(column, depth, x, source.level_pop, max(abs(x/source.level_pop-1)))
    np.testing.assert_allclose(x, source.level_pop, rtol=5e-5, atol=0)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    for column in [1e15, 1e16, 1e17]:
        compare(column, 0.1)
