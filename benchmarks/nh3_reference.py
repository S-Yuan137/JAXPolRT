"""Independent homogeneous full-chord equations for the para-NH3 benchmark."""

from pathlib import Path
import sys

import jax
import numpy as np
from scipy.constants import c, h, k
from scipy.optimize import root
from scipy.sparse import csr_matrix, vstack
from scipy.special import exprel

from benchmarks.nh3 import CENTRES, SIGMA, catalog, geometry, receiver, slab


def moving_mean(f, nodes, df, mu, w, jump):
    """Mirror symmetry maps the negative hemisphere to exchanged halves."""
    sky = 2 * h * nodes**3 / c**2 / np.expm1(h * nodes / (k * 2.73))
    kernels = []
    for cosine in mu:
        for speed in (-jump / 2, jump / 2):
            phi = np.exp(-0.5 * (((nodes[:, None] - f) * c / f - cosine * speed) / SIGMA) ** 2)
            kernels.append(csr_matrix(phi / (df @ phi)))
    matrix = vstack(kernels, format="csr")
    scale = 0.5 / mu[:, None, None]

    def mean(opacity, emissivity):
        depth = (matrix @ opacity).reshape(len(mu), 2, -1) * scale
        emit = (matrix @ emissivity).reshape(depth.shape) * scale
        beta = exprel(-depth)
        # Integrate intensity along each half-chord including the far half
        # as the incident field of the near half.
        small = abs(depth) < 1e-6
        response = (1 - beta) / np.where(small, 1.0, depth)
        response[small] = 0.5 - depth[small] / 6
        intensity = sky * beta + emit * response
        intensity[:, 1] += beta[:, 1] * (emit[:, 0] - sky * depth[:, 0]) * beta[:, 0]
        return matrix.T @ (intensity * df * w[:, None, None] / 2).ravel()

    return mean


def static_mean(f, nodes, df, mu, w, overlap):
    phi = np.exp(-0.5 * ((nodes[:, None] - f) * c / (SIGMA * f)) ** 2)
    phi /= df @ phi
    # Sparse summation over actual nonzero profile samples. Isolating
    # transitions changes only their mutual illumination and trapping.
    node, line = np.nonzero(phi)
    # Split selected transitions onto private copies of exactly the same
    # physical nodes. The inversion/FIR bands are disjoint in this file.
    fir = f[line] > 1e11
    isolate = {"all": np.zeros_like(fir), "none": np.ones_like(fir), "FIR": ~fir, "inversion": fir}[overlap]
    index = node.copy()
    index[isolate] = len(nodes) + np.arange(isolate.sum())
    profile = phi[node, line]
    measure = profile * df[node]
    nu = np.r_[nodes, nodes[node[isolate]]]
    sky = 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * 2.73))

    def mean_intensity(opacity, emissivity):
        depth = np.bincount(index, profile * opacity[line])
        emit = np.bincount(index, profile * emissivity[line])
        escape = w @ exprel(-depth[None, :] / mu[:, None])
        small = abs(depth) < 1e-9
        response = (1 - escape) / np.where(small, 1.0, depth)
        response[small] = w @ (1 / (2 * mu)) - depth[small] * (w @ (1 / (6 * mu**2)))
        mean = sky * escape + emit * response
        return np.bincount(line, measure * mean[index])

    return mean_intensity


def reference(
    gas, density, column, temperature, *, order=12, step=200.0, control=False, overlap="all", jump=None
):
    """Log-population solve with analytic depth averages in physical intensity."""
    f, u, l, a, g = gas.frequency_hz, gas.upper, gas.lower, gas.einstein_a_s, gas.weights
    rate = h * f * a * column * 1e4 / (4 * np.pi)
    ratio = g[u] / g[l]
    unit = 2 * h * f**3 / c**2
    (p,) = gas.partners
    down = np.zeros((48, 48))
    down[p.upper, p.lower] = (
        density * 1e6 * np.array([np.interp(temperature, p.temperature_k, row) for row in p.downward_m3_s])
    )
    if control:
        for i in range(0, 48, 3):
            down[i : i + 3, i : i + 3] = 0
            for j in range(0, i, 3):
                block = down[i : i + 3, j : j + 3]
                total = np.average(block.sum(1), weights=g[i : i + 3])
                block[:] = total * g[j : j + 3] / g[j : j + 3].sum()
    thermal = g * np.exp(-gas.energies_k / temperature)
    collision = down + down.T * thermal[None, :] / thermal[:, None]
    _, w, _, spectrum = geometry(gas, order, step)
    mu = (np.polynomial.legendre.leggauss(order)[0] + 1) / 2
    nodes, df = spectrum.nodes_hz, spectrum.weights_hz
    if jump is not None and overlap != "all":
        raise ValueError("moving reference requires full overlap")
    pump = (
        static_mean(f, nodes, df, mu, w, overlap)
        if jump is None
        else moving_mean(f, nodes, df, mu, w, jump)
    )

    def equations(z):
        x = np.exp(z)
        occupation = pump(rate * (ratio * x[l] - x[u]) / unit, rate * x[u]) / unit
        rates = collision.copy()
        rates[u, l] += a * (1 + occupation)
        rates[l, u] += a * ratio * occupation
        residual = np.log(x @ rates) - np.log(x * rates.sum(1))
        residual[0] = x.sum() - 1
        return residual

    # Start from statistical equilibrium under the CMB alone plus collisions.
    thin = collision.copy()
    bg = 1 / np.expm1(h * f / (k * 2.73))
    thin[u, l] += a * (1 + bg)
    thin[l, u] += a * ratio * bg
    generator = thin.T - np.diag(thin.sum(1))
    generator[0] = 1.0
    start = np.linalg.solve(generator, np.eye(48)[0])
    assert np.all(start > 0)
    result = root(equations, np.log(start), tol=1e-11)
    assert result.success and max(abs(result.fun)) < 1e-9, max(abs(result.fun))
    x = np.exp(result.x)
    return x, gas.transition_ids[x[u] > ratio * x[l]]


def spectra(gas, x, column, samples=5, jump=None, report_depth=False):
    """Direct Gaussian slab solution, including all transitions in the camera."""
    f, u, l, a, g = gas.frequency_hz, gas.upper, gas.lower, gas.einstein_a_s, gas.weights
    centre = gas.frequency_hz[CENTRES]
    v = np.linspace(-2100.0, 2100.0, samples * 21, endpoint=False) + 100.0 / samples
    nodes = (centre[..., None] * (1 + v / c)).ravel()
    width = f * SIGMA / c
    sky = 2 * h * nodes**3 / c**2 / np.expm1(h * nodes / (k * 2.73))
    speeds = [0.0] if jump is None else [-jump / 2, jump / 2]
    delta = np.zeros_like(sky)
    total_depth = np.zeros_like(sky)
    for speed in speeds:
        phi = np.exp(-0.5 * ((nodes[:, None] - f - speed * f / c) / width) ** 2) / (
            np.sqrt(2 * np.pi) * width
        )
        tau = phi @ (
            column * 1e4 * a * (c / f) ** 2 * (g[u] / g[l] * x[l] - x[u]) / (8 * np.pi * len(speeds))
        )
        emit = phi @ (column * 1e4 * a * x[u] * h * f / (4 * np.pi * len(speeds)))
        total_depth += tau
        delta = delta * np.exp(-tau) + (emit - tau * sky) * exprel(-tau)
    if report_depth:
        print("peak sampled optical depth", total_depth.reshape(2, -1).max(axis=1))
    rj = delta * c**2 / (2 * k * nodes**2)
    return rj.reshape(2, 5, 21, samples).mean(-1)


def compare(path):
    gas = catalog(path)
    solve, observe = slab(gas), receiver(gas)
    for n, column in [(1e4, 1e12), (1e4, 1e13), (1e4, 1e14), (1e4, 1e15), (1e3, 1e14)]:
        for control in (False, True):
            result = solve(n, column, 10.0, control)
            x, inverted = reference(gas, n, column, 10.0, control=control)
            print(n, column, "statistical", control, "inverted", inverted)
            np.testing.assert_array_equal(gas.transition_ids[result.inverted.ravel()], inverted)
            if len(inverted):
                assert not result.converged and np.isnan(result.fractions).all()
                continue
            assert result.converged
            s = observe(result, column)
            truth = spectra(gas, x, column, report_depth=True)
            print(
                "max relative x",
                np.max(abs(result.fractions.ravel() / x - 1)),
                "max K",
                np.max(abs(s - truth)),
                "K km/s",
                0.2 * truth.sum(-1),
            )
            np.testing.assert_allclose(result.fractions.ravel(), x, rtol=1e-8, atol=0.0)
            np.testing.assert_allclose(s, truth, rtol=1e-8, atol=1e-10)
            if not control:
                for overlap in ("FIR", "inversion", "none"):
                    frozen, invalid = reference(gas, n, column, 10.0, overlap=overlap)
                    expected = [24, 26] if column >= 1e14 and overlap != "FIR" else []
                    np.testing.assert_array_equal(invalid, expected)
                    if len(invalid):
                        print(overlap, "inverted", invalid)
                    else:
                        print(overlap, "same blended camera", 0.2 * spectra(gas, frozen, column).sum(-1))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    compare(Path(sys.argv[1]))
