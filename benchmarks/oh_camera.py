"""OH 119 micron blend and 18 cm receiver spectra from one population cube."""

from hashlib import sha256
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h, k
from scipy.special import exprel

from benchmarks.oh_fir import blackbody, homogeneous_reference, model, observe
from jaxpolrt import (apply_spectral_channels, render_population_spectrum,
                      spectral_channel_weights, trace_cartesian_rays)
from jaxpolrt.catalogs import load_anomalous_catalog


def camera(gas, solution, column, external, mixed, nodes, *, lines=None, shear=0., sigma=1000.):
    length = 1e15
    cells = solution.fractions.shape[2]
    chord = trace_cartesian_rays((1, 1, cells), [length, length, length/cells],
                                [.5*length, .5*length, length], [0., 0., 1.])
    z = (np.arange(cells)+.5)/cells-.5
    velocity = jnp.zeros((cells, 3)).at[:, 2].set(shear*z)
    scale = (nodes/(c/160e-6))**2
    select = slice(None)
    zeeman = None
    if lines is not None:
        select = slice(1, 3)
        zeeman = (np.array([1., 2., 4.])*1e-9,
                  np.stack([line.component_shifts_hz_t for line in lines]),
                  np.stack([line.component_weights for line in lines]))
    return render_population_spectrum(
        solution, chord, np.eye(3), nodes, column/length, sigma,
        gas.frequency_hz[select], gas.einstein_a_s[select],
        levels=(gas.weights, gas.upper[select], gas.lower[select]), zeeman=zeeman,
        velocity_m_s=velocity, external_intensity=external*scale*blackbody(nodes, 15.),
        dust_absorption_m_inv=mixed*scale/length, dust_temperature_k=15.)


def reference(gas, x, column, external, mixed, nodes):
    """Homogeneous normal chord, analytic transfer using all 95 transitions."""
    nu, u, l = gas.frequency_hz, gas.upper, gas.lower
    photons = 2*h*nodes**3/c**2
    dust = (nodes/(c/160e-6))**2
    thermal = photons/np.expm1(h*nodes/(k*15.))
    sky = photons/np.expm1(h*nodes/(k*2.73))+external*dust*thermal
    depth = mixed*dust
    continuum = sky*np.exp(-depth)+thermal*(-np.expm1(-depth))
    width = nu*1000./c
    phi = np.exp(-.5*((nodes[:, None]-nu)/width)**2)/(width*np.sqrt(2*np.pi))
    rate = column*gas.einstein_a_s*h*nu/(4*np.pi)
    delta = gas.weights[u]/gas.weights[l]*x[l]-x[u]
    opacity = phi*(rate*delta*c**2/(2*h*nu**3))
    emission = phi*(rate*x[u])

    tau = depth+opacity.sum(-1)
    total = sky*np.exp(-tau)+(depth*thermal+emission.sum(-1))*exprel(-tau)
    # Control with the same populations but each transition propagated alone.
    tau_one = depth[:, None]+opacity
    alone = sky[:, None]*np.exp(-tau_one)+((depth*thermal)[:, None]+emission)*exprel(-tau_one)
    return (total, total-continuum), (alone-continuum[:, None]).sum(axis=1)


def main_line_reference(gas, x, column, external, mixed, nodes):
    """Independent analytic dipoles and affine exponential for the OH main lines."""
    from scipy.constants import physical_constants
    from scipy.linalg import expm
    from scipy.special import wofz

    # Equal upper and lower Lande factors within each pinned multiplet
    # collapse all components with the same delta m onto one frequency.
    field = np.array([1., 2., 4.])*1e-9
    norm = np.linalg.norm(field)
    radial = field[:2]/np.linalg.norm(field[:2])
    tangent = np.array([-radial[1], radial[0]])
    pi = radial*np.linalg.norm(field[:2])/norm
    sigma = (radial*field[2]/norm+1j*tangent)/np.sqrt(2)
    ex, ey = np.stack([pi, sigma, sigma.conj()]).T
    cross = ex*ey.conj()
    angular = np.stack([abs(ex)**2+abs(ey)**2, abs(ex)**2-abs(ey)**2,
                        2*cross.real, -2*cross.imag], axis=1)/2
    scale = (nodes/(c/160e-6))**2
    unit = 2*h*nodes**3/c**2
    b = unit/np.expm1(h*nodes/(k*15.))
    sky = unit/np.expm1(h*nodes/(k*2.73))+external*scale*b
    depth = mixed*scale
    eta = np.zeros((len(nodes), 4), complex)
    eta[:, 0] = depth
    j = np.zeros_like(eta.real)
    j[:, 0] = depth*b
    for i, lande in enumerate([1.16828926744, .700973560462], start=1):
        nu, a, u, l = (v[i] for v in (gas.frequency_hz, gas.einstein_a_s, gas.upper, gas.lower))
        shifts = physical_constants["Bohr magneton"][0]/h*lande*norm*np.array([0., 1., -1.])
        width = 1000.*nu/c
        profile = wofz(((nodes-nu)[:, None]-shifts)/(np.sqrt(2)*width))@angular/(np.sqrt(2*np.pi)*width)
        eta += column*a*(c/nu)**2/(8*np.pi)*(x[l]-x[u])*profile
        j += column*a*h*nu/(4*np.pi)*x[u]*profile.real
    op = np.zeros((len(nodes), 5, 5))
    op[:, :4, :4] = -eta[:, :1, None].real*np.eye(4)
    op[:, 0, :4] = op[:, :4, 0] = -eta.real
    for i, m, r in [(1, 2, 3), (2, 3, 1), (3, 1, 2)]:
        op[:, i, m] = -eta[:, r].imag
        op[:, m, i] = eta[:, r].imag
    op[:, :4, 4] = j/unit[:, None]
    step = expm(op)
    out = step[:, :4, 0]*sky[:, None]+step[:, :4, 4]*unit[:, None]
    out[:, 0] -= sky*np.exp(-depth)+b*(-np.expm1(-depth))
    return (out*(c**2/(2*k*nodes**2))[:, None]).reshape(2, 17, 5, 4).mean(axis=2)


def run(path, splitting):
    gas, solve = model(path, order=6)
    column, ext, mix = 1e16, .02, .06
    rejected = solve(10*column, ext, mix, 0.)
    inverted = gas.transition_ids[rejected.inverted[0, 0, 0]]
    print("rejected column", 10*column, "inverted IDs", inverted)
    assert not rejected.converged
    np.testing.assert_array_equal(inverted, [1, 8])
    solution = solve(column, ext, mix, 0.)
    assert solution.converged
    x = homogeneous_reference(gas, column, ext, mix)
    np.testing.assert_allclose(solution.fractions.reshape(2, -1), np.tile(x, (2, 1)), rtol=1e-8)
    # Include both IDs 5 and 7 in every channel, including both wings.
    center = gas.frequency_hz[4]
    previous = None
    for count in (5, 10, 20):
        edges = np.linspace(-4000., 6000., 20*count+1)*center/c
        nodes = center+(edges[:-1]+edges[1:])/2
        response = spectral_channel_weights(edges, edges[::count])
        pair = camera(gas, solution, column, ext, mix, nodes)
        expected_pair, separate = reference(gas, x, column, ext, mix, nodes)
        for actual, expected in zip(pair, expected_pair, strict=True):
            binned = apply_spectral_channels(actual, response)
            truth = expected.reshape(20, count).mean(axis=1)
            discrepancy = np.max(abs(binned[:, 0]-truth))/np.max(abs(truth))
            print(count, "maximum error / peak", float(discrepancy))
            assert discrepancy < 2e-8 and np.all(binned[:, 1:] == 0)
        if previous is not None:
            print("contrast refinement / peak", float(np.max(abs(binned-previous))/np.max(abs(binned))))
        previous = binned
    print("separate-line bias / peak", np.max(abs(separate.reshape(20, count).mean(1)-truth))/np.max(abs(truth)))

    assert sha256(splitting.read_bytes()).hexdigest() == "1be5c2c84feee9ee539d24a685561434c386832aa2735597df1453dcdf1d8d8e"
    lines = load_anomalous_catalog(path, splitting, (2, 3)).transitions
    for patterns, select in [(None, slice(4)), (lines, slice(1, 3))]:
        f = gas.frequency_hz[select]
        nodes = (f[:, None]*(1+np.arange(-4200., 4201., 100.)/c)).ravel()
        _, contrast = camera(gas, solution, column, ext, mix, nodes, lines=patterns)
        rj = contrast*(c**2/(2*k*nodes**2))[:, None]
        binned = np.asarray(rj).reshape(len(f), 17, 5, 4).mean(axis=2)
        if patterns is not None:
            independent = main_line_reference(gas, x, column, ext, mix, nodes)
            print("independent max |IQUV| differences K", np.max(abs(binned-independent), axis=(0, 1)))
            np.testing.assert_allclose(binned, independent, atol=2e-12, rtol=1e-8)
        expected = observe(gas, patterns, solution.fractions, column, ext, mix)
        print("integrated I [K km/s]", .5*binned[..., 0].sum(axis=1))
        print("receiver peak |IQUV| K", np.max(abs(binned), axis=1))
        np.testing.assert_allclose(binned[..., :expected.shape[-1]], expected, atol=2e-12, rtol=1e-8)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    run(Path(sys.argv[1]), Path(sys.argv[2]))
