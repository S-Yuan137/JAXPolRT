"""Varying local quantization axes, with an independent signed-state solution."""

from itertools import product
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, h
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from benchmarks.rotor_co import TEMP, WIDTH, catalog, mixing, signed_states
from jaxpolrt import (SharedSpectrum, cell_center_ray_paths, rotor_line_coefficients, rotor_rate_table,
                      shared_frequency_grid, solve_nonlocal_cartesian)


def scene(shape):
    x, y, z = np.indices(shape)
    field = np.stack([1.-.8*z, .3+z-y, x-.4], -1)
    field /= np.linalg.norm(field, axis=-1, keepdims=True)
    density = 2.1e9*(1.+x+.3*y-.4*z)
    rays = np.vstack([np.eye(3), -np.eye(3), np.array(list(product([-1., 1.], repeat=3)))/np.sqrt(3)])
    weights = np.repeat([1/15, 3/40], [6, 8])
    paths = cell_center_ray_paths(shape, [2e13, 4e13, 3e13], rays)
    return density, field, rays, weights, paths


def solver(data, density, weights, paths, spacing=.6):
    f, a, rates = data
    down = density[..., None, None]*rates
    grid = SharedSpectrum(*shared_frequency_grid(f, 8*WIDTH, spacing*WIDTH))

    @jax.jit
    def solve(field, rays):
        return solve_nonlocal_cartesian(
            *rotor_rate_table(f, a, down, mixing(down, .1)), 1e-4*density, WIDTH, TEMP,
            directions=rays, angle_weights=weights, paths=paths, dipole_axis=field,
            shared_spectrum=grid, lines_per_node=8, background_temperature_k=0., tolerance=1e-11)
    return solve


def transverse_frames(z):
    x = np.cross(z, np.eye(3)[np.argmin(abs(z), axis=1)])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], axis=1)


def reference(data, density, field, rays, weights, paths):
    """Independent operator, sharing only the geometry and frequency quadrature."""
    f, _, _ = data
    lte, groups, collision, u, l, line, a, dipoles = signed_states(data, 1., .1)
    gas = density.ravel()
    # Rotate spherical dipoles into the lab, project onto fixed sky axes.
    lab = dipoles @ transverse_frames(field.reshape(-1, 3))
    p, q = np.einsum('ani,cbi->nacb', transverse_frames(rays)[:, :2], lab)
    angular = 1.5*np.stack([abs(p)**2+abs(q)**2, abs(p)**2-abs(q)**2,
                            2*(p*q.conj()).real], -1)
    nodes, df = shared_frequency_grid(f, 8*WIDTH, .6*WIDTH)
    velocity = (nodes.reshape(3, -1)-f[:, None])*c/f[:, None]
    phi = np.exp(-.5*(velocity/WIDTH)**2)/(WIDTH*np.sqrt(2*np.pi))
    measure = phi*df.reshape(3, -1)*c/f[:, None]
    phi /= measure.sum(axis=1, keepdims=True)
    measure /= measure.sum(axis=1, keepdims=True)
    # Separated lines, carry Stokes in units of each line's 2 h nu0^3 / c^2.
    scale = (1e-4*gas[:, None])*a*(c/f[line])**3/(8*np.pi)
    basis = angular*scale[None, :, :, None]
    idx, ds = paths
    directions = np.arange(len(rays))[:, None]
    x = np.tile(lte/lte.sum(), (gas.size, 1))
    for _ in range(200):
        pump = np.zeros_like(scale)
        coefficients = []
        for band in range(3):
            ids = np.flatnonzero(line == band)
            alpha = np.einsum('acbi,cb->aci', basis[:, :, ids], x[:, l[ids]]-x[:, u[ids]])
            source = np.einsum('acbi,cb->aci', basis[:, :, ids], x[:, u[ids]])
            coefficients.append(np.stack([alpha, source]))
            op = np.zeros((*alpha.shape[:2], 4, 4))
            op[..., :3, :3] = -alpha[..., :1, None]*np.eye(3)
            op[..., 0, :3] = -alpha
            op[..., :3, 0] = -alpha
            op[..., :3, 3] = source
            op = op[:, :, None]*phi[band, :, None, None]
            state = np.zeros(op.shape[:-1])
            state[..., 3] = 1
            for step in range(ds.shape[-1]-1, 0, -1):
                distance = ds[..., step]
                use = distance > 0
                generator = op[directions, idx[..., step]][use]*distance[use, None, None, None]
                state[use] = (expm(generator)@state[use, ..., None])[..., 0]
            # Integrate the whole target chord with three accumulator rows.
            aug = np.zeros((*op.shape[:-2], 7, 7))
            aug[..., :4, :4] = op*(2*ds[..., 0, None, None, None])
            aug[..., 4:, :3] = np.eye(3)
            mean = (expm(aug)[..., 4:, :4]@state[..., None])[..., 0]
            pump[:, ids] = np.einsum('acvi,acbi,v,a->cb', mean, angular[:, :, ids], measure[band], weights)
        rates = gas[:, None, None]*collision
        rates[:, u, l] += a*(1+pump)
        rates[:, l, u] += a*pump
        generator = rates.swapaxes(1, 2).copy()
        generator[:, np.arange(16), np.arange(16)] = -rates.sum(-1)
        generator[:, 0] = 1.
        updated = np.linalg.solve(generator, np.broadcast_to(np.eye(16)[:, :1], (*gas.shape, 16, 1)))[..., 0]
        assert np.all(updated > 0) and np.all(updated[:, l] > updated[:, u])
        error = np.max(abs(updated/x-1))
        x = updated
        if error < 1e-12:
            return x @ np.eye(10)[groups], np.stack(coefficients, axis=-2)
    raise RuntimeError("signed-state solve failed to converge")


def compare(data, shape):
    density, field, rays, weights, paths = scene(shape)
    solve = solver(data, density, weights, paths)
    result = solve(field, rays)
    assert result.converged
    x = np.asarray(result.fractions).reshape(-1, 10)
    refined = solver(data, density, weights, paths, spacing=.3)(field, rays)
    assert refined.converged
    print(shape, "frequency refinement", np.max(abs(refined.fractions/result.fractions-1)))
    np.testing.assert_allclose(refined.fractions, result.fractions, rtol=1e-6)
    rotation = Rotation.from_rotvec([.22, -.38, .81]).as_matrix()
    rotated = solve(field@rotation, rays@rotation)
    assert rotated.converged
    print(shape, "rotation error", np.max(abs(rotated.fractions/result.fractions-1)))
    np.testing.assert_allclose(rotated.fractions, result.fractions, rtol=1e-11)
    expected, coefficients = reference(data, density, field, rays, weights, paths)
    print(shape, "relative error", np.max(abs(x/expected-1)))
    np.testing.assert_allclose(x, expected, rtol=2e-9)
    # Check all camera components in the same observer frames as the reference.
    f, a, _ = data
    axes = np.einsum('aij,cj->aci', transverse_frames(rays), field.reshape(-1, 3))
    camera = jax.vmap(jax.vmap(rotor_line_coefficients, in_axes=(0, None, None, 0)),
                      in_axes=(None, None, None, 0))
    matrix, emission = camera(x*density.ravel()[:, None]*1e-4, f, a, axes)
    actual = np.stack([matrix[..., 0, :3]*c/f[:, None], emission[..., :3]*c**3/(2*h*f[:, None]**4)])
    error = np.max(abs(actual-coefficients)/coefficients[..., :1])
    print(shape, "K and j errors relative to I", error)
    assert error < 1e-9

    if shape == (1, 1, 2):
        def signal(t):
            b = jnp.array([jnp.cos(t), jnp.sin(t), 0.])
            axes = jnp.array(field).at[0, 0, 0].set(b)
            y = solve(axes, rays).fractions[0, 0, 1]
            return y[1]-.5*y[2]

        def independent(t):
            axes = field.copy()
            axes[0, 0, 0] = [np.cos(t), np.sin(t), 0.]
            y, _ = reference(data, density, axes, rays, weights, paths)
            return y[1, 1]-.5*y[1, 2]

        t, step = .41, 1e-4
        difference = (independent(t+step)-independent(t-step))/(2*step)
        tangent = jax.jvp(signal, (t,), (1.,))[1]
        reverse = jax.grad(signal)(t)
        print("alignment derivative per radian", difference, float(tangent), float(reverse))
        np.testing.assert_allclose([tangent, reverse], difference, rtol=2e-5)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    data = catalog(Path(sys.argv[1]))
    for shape in [(1, 1, 2), (2, 2, 2)]:
        compare(data, shape)
