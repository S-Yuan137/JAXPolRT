"""Para-ammonia inversion groups in a plane-parallel para-H2 core."""

from hashlib import sha256
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c, k

from jaxpolrt import (
    SharedSpectrum,
    cell_center_ray_paths,
    downward_collision_rates,
    load_lamda_catalog,
    render_population_spectrum,
    shared_frequency_grid,
    solve_nonlocal_cartesian,
    trace_cartesian_rays,
)

SIGMA = 1000 / np.sqrt(8 * np.log(2))
LENGTH = 1e15
# In increasing frequency: red outer, red inner, main, blue inner, blue outer.
CENTRES = np.array([[1, 3, 2, 5, 4], [8, 10, 9, 12, 11]]) - 1


def catalog(path):
    if (
        sha256(path.read_bytes()).hexdigest()
        != "57482f483959fef4f11d556141a82a446f344879393309cbb4282c40d2315aa3"
    ):
        raise ValueError("expected the pinned LAMDA p-nh3@loreau.dat")
    gas = load_lamda_catalog(path)
    (partner,) = gas.partners
    assert partner.lamda_id == 2 and gas.weights.size == 48
    np.testing.assert_array_equal(gas.transition_ids, np.arange(1, 116))
    assert partner.downward_m3_s.shape == (1127, 11)
    assert set(zip(*np.tril_indices(48, -1))) - set(zip(partner.upper, partner.lower)) == {(3, 0)}
    return gas


def statistical(down, weights):
    """Eq. 4 control only. Reconstruct spin-free rates from the rounded table."""
    # Each consecutive triplet is a single J,K,inversion state.
    g = jnp.asarray(weights).reshape(16, 3)
    p = g / g.sum(axis=1, keepdims=True)
    totals = jnp.einsum("im,imjn->ij", p, down.reshape(16, 3, 16, 3))
    distributed = jnp.tril(totals, -1)[:, None, :, None] * p[None, None, :, :]
    return jnp.broadcast_to(distributed, (16, 3, 16, 3)).reshape(48, 48)


def collision(gas, density, temperature):
    (p,) = gas.partners
    return downward_collision_rates(
        temperature, density * 1e6, p.temperature_k, p.upper, p.lower, p.downward_m3_s, n_levels=48
    )


def geometry(gas, order, step):
    mu, w = np.polynomial.legendre.leggauss(order)
    mu = (mu + 1) / 2
    rays = np.stack([np.sqrt(1 - mu**2), np.zeros_like(mu), mu], axis=1)
    paths = cell_center_ray_paths((1, 1, 1), [4 * LENGTH / mu.min()] * 2 + [LENGTH], rays)
    grid = SharedSpectrum(*shared_frequency_grid(gas.frequency_hz, 8 * SIGMA, step))
    return rays, w / 2, paths, grid


def velocity(jump):
    if jump is None:
        return 0.0
    return jump * jnp.array([[[[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]]]])


def slab(gas, order=12, step=200.0):
    """Return a solver taking para-H2 cm^-3, para-NH3 cm^-2 and T in K.

    A jump (near minus far velocity, m/s) selects two equal half slabs.
    Use the same jump and column when calling the receiver.
    """
    rays, w, paths, grid = geometry(gas, order, step)

    both = np.vstack([rays, -rays])
    halves = cell_center_ray_paths((1, 1, 2), [4 * LENGTH / rays[0, 2]] * 2 + [LENGTH / 2], both)

    @jax.jit
    def solve(density, column, temperature=10.0, control=False, jump=None):
        moving = jump is not None
        down = collision(gas, density, temperature)
        down = jnp.where(control, statistical(down, gas.weights), down)
        domain = (temperature >= 5.0) & (temperature <= 100.0)
        if moving:
            domain &= jnp.abs(jump) <= 800.0
        return solve_nonlocal_cartesian(
            gas.energies_k,
            gas.weights,
            gas.upper,
            gas.lower,
            gas.frequency_hz,
            gas.einstein_a_s,
            jnp.where(domain, down, jnp.nan),
            jnp.full((1, 1, 2 if moving else 1), column * 1e4 / LENGTH),
            SIGMA,
            temperature,
            shared_spectrum=grid,
            lines_per_node=7,
            velocity_m_s=velocity(jump),
            directions=both if moving else rays,
            angle_weights=np.tile(w, 2) / 2 if moving else w,
            paths=halves if moving else paths,
            background_temperature_k=2.73,
            tolerance=1e-10,
            max_iterations=4000,
        )

    return solve


def receiver(gas, samples=5):
    """Return a JIT renderer of (doublet, group, channel) excess RJ temperatures."""
    chords = [
        trace_cartesian_rays(
            (1, 1, n), [LENGTH, LENGTH, LENGTH / n], [LENGTH / 2, LENGTH / 2, LENGTH], [0.0, 0.0, 1.0]
        )
        for n in (1, 2)
    ]
    # 21 contiguous 200 m/s channels around each reference transition.
    offsets = ((np.arange(21 * samples) + 0.5) / samples - 10.5) * 200.0
    nodes = (gas.frequency_hz[CENTRES, None] * (1 + offsets / c)).ravel()

    @jax.jit
    def observe(result, column, jump=None):
        # All other bands are separated by more than 10,000 sigma.
        _, contrast = render_population_spectrum(
            result,
            chords[jump is not None],
            np.eye(3),
            nodes,
            column * 1e4 / LENGTH,
            SIGMA,
            gas.frequency_hz[:13],
            gas.einstein_a_s[:13],
            velocity_m_s=velocity(jump),
            levels=(gas.weights, gas.upper[:13], gas.lower[:13]),
            background_temperature_k=2.73,
        )
        rj = contrast[:, 0] * c**2 / (2 * k * nodes**2)
        return rj.reshape(2, 5, 21, samples).mean(-1)

    return observe


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    gas = catalog(Path(sys.argv[1]))
    solve, observe = slab(gas), receiver(gas)
    for column in np.logspace(12, 15, 4):
        for density in np.logspace(2, 9, 8):
            result = solve(density, column)
            assert bool(result.converged) == (column < 1e14 or density >= 1e4)
            if result.converged:
                area = np.asarray(0.2 * observe(result, column).sum(-1))
                assert np.isfinite(area).all()
                print(density, column, "K km/s", area)
            else:
                assert result.inverted.any() and result.relative_balance_error.max() < 1e-10
                print(
                    density,
                    column,
                    "rejected",
                    result.iterations,
                    result.relative_balance_error.max(),
                    "inverted IDs",
                    gas.transition_ids[result.inverted.ravel()],
                )
