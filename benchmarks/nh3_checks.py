"""Angular, frequency and velocity checks on the pinned para-ammonia model."""

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.nh3 import catalog, receiver, slab
from benchmarks.nh3_reference import reference, spectra


def motion(gas):
    solve, observe = slab(gas), receiver(gas)
    refined = slab(gas, order=24, step=100.0)
    n, column, t = 1e4, 1e14, 13.0
    for jump in (0.0, 300.0, -800.0, 800.0):
        result = solve(n, column, t, jump=jump)
        x, invalid = reference(gas, n, column, t, jump=jump)
        print("jump m/s", jump, "inverted", invalid)
        for mask in result.inverted.reshape(2, -1):
            np.testing.assert_array_equal(gas.transition_ids[mask], invalid)
        np.testing.assert_array_equal(invalid, [24] if jump == 800.0 else [])
        fine = refined(n, column, t, jump=jump)
        np.testing.assert_array_equal(fine.inverted, result.inverted)
        assert bool(fine.converged) == bool(result.converged)
        if len(invalid):
            assert jump == 800.0 and not result.converged
            continue
        assert result.converged
        s = observe(result, column, jump)
        change = np.max(abs(0.2 * (observe(fine, column, jump) - s).sum(-1)))
        print("refined area change K km/s", change)
        assert change < 1e-3
        truth = spectra(gas, x, column, jump=jump)
        print(
            "max relative x",
            np.max(abs(result.fractions / x - 1)),
            "max K",
            np.max(abs(s - truth)),
            "K km/s",
            0.2 * truth.sum(-1),
        )
        np.testing.assert_allclose(result.fractions / x, 1.0, rtol=1e-8)
        np.testing.assert_allclose(s, truth, rtol=1e-8, atol=1e-10)
        if jump == 0.0:
            single = solve(n, column, t)
            np.testing.assert_allclose(s, observe(single, column), rtol=1e-8, atol=1e-10)

    base = np.array([n, column, t, 300.0])

    def ratio(offset):
        n, col, temp, jump = base * jnp.exp(offset)
        state = solve(n, col, temp, jump=jump)
        main = observe(state, col, jump)[:, 2].sum(-1)
        return jnp.log(main[1] / main[0])

    def independent(offset):
        n, col, temp, jump = base * np.exp(offset)
        x, invalid = reference(gas, n, col, temp, jump=jump)
        assert not len(invalid)
        main = spectra(gas, x, col, jump=jump)[:, 2].sum(-1)
        return np.log(main[1] / main[0])

    point = jnp.zeros(4)
    forward = jax.jit(jax.jacfwd(ratio))(point)
    reverse = jax.jit(jax.grad(ratio))(point)
    fd = [(independent(d) - independent(-d)) / 2e-4 for d in np.eye(4) * 1e-4]
    print("JVP", forward, "VJP", reverse, "SciPy FD", fd)
    np.testing.assert_allclose(forward, reverse, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(forward, fd, rtol=1e-5, atol=1e-7)


def convergence(gas):
    camera, fine = receiver(gas), receiver(gas, 10)
    areas = {}
    for order, step in [(6, 200.0), (12, 200.0), (24, 200.0), (48, 200.0), (24, 100.0)]:
        solve = slab(gas, order, step)
        values = []
        for col in [1e13, 1e14, 1e15]:
            state = solve(1e4, col)
            assert state.converged
            s = camera(state, col)
            diff = np.max(abs(fine(state, col) - s))
            print(order, step, col, "channel refinement K", diff)
            assert diff < 1e-3
            values.append(0.2 * s.sum(-1))
        areas[order, step] = np.asarray(values)
    for coarse, fine in [
        ((6, 200), (12, 200)),
        ((12, 200), (24, 200)),
        ((24, 200), (48, 200)),
        ((24, 200), (24, 100)),
    ]:
        delta = np.max(abs(areas[coarse] - areas[fine]))
        print(coarse, fine, "max area change K km/s", delta)
        if coarse[0] == 24:
            assert delta < 1e-5


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    gas = catalog(Path(sys.argv[1]))
    motion(gas)
    convergence(gas)
