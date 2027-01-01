"""Compare the LAMDA HCN hyperfine slab against pythonradex 3.0.3."""

from hashlib import sha256
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.constants import h, k
from pythonradex.radiative_transfer import Source

from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, load_lamda_catalog,
                      shared_frequency_grid, solve_nonlocal_cartesian)


def compare(path):
    if sha256(path.read_bytes()).hexdigest() != "b301fb897a022d68cb73916bfdcfd0af5fa84acd30cd4d1c23773868ccd20841":
        raise ValueError("unexpected hcn@hfs.dat")
    gas = load_lamda_catalog(path)
    p = gas.partners[0]
    assert p.temperature_k[4] == 25 and p.lamda_id == 1
    down = np.zeros((25, 25))
    down[p.upper, p.lower] = p.downward_m3_s[:, 4]*1e11
    mu, w = np.polynomial.legendre.leggauss(48)
    mu = (mu+1)/2
    directions = np.stack([np.sqrt(1-mu**2), np.zeros_like(mu), mu], axis=1)
    paths = cell_center_ray_paths((1, 1, 1), [1e18, 1e18, 1e13], directions)
    f = gas.frequency_hz
    grid = shared_frequency_grid(f, 9000., 300.)
    for overlap in (False, True):
        source = Source(str(path), "static slab", "Gaussian", 2500., treat_line_overlap=overlap)
        source.relative_convergence = 1e-9
        source.update_parameters(N=5e18, Tkin=25., collider_densities={"H2": 1e11},
                                 ext_background=0., T_dust=0., tau_dust=0.)
        source.solve_radiative_transfer()
        spectrum = (dict(shared_spectrum=SharedSpectrum(*grid), lines_per_node=6) if overlap else
                    dict(channel_velocity_m_s=np.linspace(-9000., 9000., 61)))
        result = solve_nonlocal_cartesian(
            gas.energies_k, gas.weights, gas.upper, gas.lower, f, gas.einstein_a_s, down,
            np.full((1, 1, 1), 5e5), 2500/np.sqrt(8*np.log(2)), 25.,
            directions=directions, angle_weights=w, paths=paths, background_temperature_k=0.,
            tolerance=1e-10, max_iterations=800, relaxation=1. if overlap else 0.5, **spectrum)
        print("overlap", overlap, result.iterations, result.converged, np.flatnonzero(result.inverted) if overlap else "")
        assert result.converged

        def tex(x):
            u, l = gas.upper, gas.lower
            return h*f/k/np.log((x[l]*gas.weights[u])/(x[u]*gas.weights[l]))

        ids = np.array([4, 6])
        actual, expected = tex(np.array(result.fractions).ravel()), tex(source.level_pop)
        print(gas.transition_ids[ids], actual[ids], expected[ids], max(abs(actual/expected-1)))
        if overlap:
            np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=0.)
            np.testing.assert_allclose(actual[ids], expected[ids], rtol=2e-5, atol=0.)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    compare(Path(sys.argv[1]))
