"""Execute the pinned PyRaTE population and directional opacity kernels."""

from hashlib import sha256
from pathlib import Path
import importlib.util
import sys

import jax
import numpy as np
from scipy.constants import h
from sympy.physics.wigner import wigner_3j

from benchmarks.rotor_co import TEMP, catalog, slab
from jaxpolrt import rotor_line_coefficients


def run(folder):
    path = folder / "populations.py"
    if sha256(path.read_bytes()).hexdigest() != "0ae423b4a2ce0d6fb96545e370d7d4291f6aecc4f3f7f441b1513b211df4ce8e":
        raise ValueError("unexpected PyRaTE revision")
    spec = importlib.util.spec_from_file_location("pyrate_populations", path)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    f, a, rates = data = catalog(folder / "lambda/co.dat")
    # PyRaTE orders radiative links by lower m first, collisions by upper m.
    links, strength, collisions = [], [], []
    for j in range(1, 4):
        for l in range(j):
            for m in range(j+1):
                for r in range(l+1):
                    collisions.append([len(collisions)+1, j+1, l+1, rates[j, l]*1e6/(2*l+1)])
        for r in range(j):
            for m in range(j+1):
                if abs(m-r) <= 1:
                    links.append([j, m, j-1, r])
                    strength.append((2*j+1)*float(wigner_3j(j, 1, j-1, -m, m-r, r))**2)
    links, collisions = np.array(links), np.array(collisions)
    freq = f[links[:, 2]]
    ein_a = a[links[:, 2]]*strength
    ein_b = ein_a*code.c**2/(2*code.h*freq**3)
    energy = np.r_[0., np.cumsum(f)*h*1e7]
    weight = np.array([1, 1, 2, 1, 2, 2, 1, 2, 2, 2])
    ones = np.ones((1, 1, 1))
    zero = np.zeros_like(ones)
    # One cell, optically thin, cgs length and densities. No CMB.
    solve = slab(data)
    for density in [210., 2100., 21000.]:
        pd, tau = code.populations(
            True, False, 3, ones*density, ones, ones*TEMP, zero, 1e5, zero, 1e5, zero, 1e5,
            np.array([0.]), np.array([0.]), collisions, collisions, ein_a, ein_b, ein_b, energy,
            freq, np.ones(4), np.array([TEMP]), True, zero, zero, ones, 4, collisions, collisions, links)
        actual = solve(density*1e6, 1e9, 1.)
        expected = pd.ravel()*weight
        print(density, "max PyRaTE optical depth", tau.max(),
              "max relative difference", np.max(abs(actual.fractions.ravel()/expected-1)))
        assert actual.converged
        np.testing.assert_allclose(actual.fractions.ravel(), expected, rtol=1e-6, atol=0.)

    # Compare *polarized* opacities for a frozen, non-statistical population.
    solution = solve(2.1e9, 1e19, 1.)
    assert solution.converged
    grouped = np.array(solution.fractions.ravel())
    _, opacity, _ = code.auxiliaryAr(freq, ein_a, len(freq)+1, False)
    for mu in [0., .5, 1.]:
        axis = np.array([np.sqrt(1-mu**2), 0., mu])
        perp, parallel = code.GKOd(grouped/weight, 3*opacity, code.GKangles(axis), links, np.arange(4))
        matrix, _ = rotor_line_coefficients(grouped, f, a, axis)
        # Convert from Hz cm^2 per molecule to Hz m^2.
        modes = np.array([parallel[:, 4], perp])*1e-4
        result = np.array([matrix[:, 0, 0]+matrix[:, 0, 1], matrix[:, 0, 0]-matrix[:, 0, 1]])
        print("mu", mu, "opacity relative error", np.max(abs(result/modes-1)))
        np.testing.assert_allclose(result, modes, rtol=1e-12, atol=0.)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    run(Path(sys.argv[1]))
