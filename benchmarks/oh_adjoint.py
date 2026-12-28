"""Audit local OH rate derivatives and the safety of combining cotangents."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.oh_pair import check_tables, ref, scene, setup
from jaxpolrt.catalogs import load_lamda_catalog
from jaxpolrt.excitation import _scaled_population_solve, _solve_implicit_linear, solve_escape_probability
from jaxpolrt.line_model import _cloud_collision_rates, _independent_pullbacks


def weak_link():
    # Symmetric rates in two doublets linked by a slow exchange.
    def pull(e, g, h):
        q = jnp.array([[0., 1, 0, 0], [1, 0, e, 0], [0, e, 0, 1], [0, 0, 1, 0]])
        matrix = (q - jnp.diag(q.sum(1))).at[0].set(1)

        def solve(b):
            def op(x):
                return matrix @ x

            if b.dtype == jnp.float32:
                return _scaled_population_solve(op, b, 50 * jnp.finfo(b.dtype).eps)

            def direct(linear, v):
                return jnp.linalg.solve(jax.vmap(linear)(jnp.eye(4)).T, v)

            return _solve_implicit_linear(op, b, direct, 2e-11)

        _, one = jax.vjp(solve, jnp.zeros(4))
        _, pair = jax.vjp(_independent_pullbacks(solve, 2), jnp.zeros(4))
        return jnp.stack([one(g)[0], one(h)[0], one(g + h)[0], pair((g, h))[0]])

    a = jnp.array([1., 1, 0, 0]) * 2**-12
    evaluate = jax.jit(pull)
    for link in (.01, .001, 1e-6):
        for other in (1 - a, -a, a):
            values = np.asarray(evaluate(link, a, other))
            print("link", link, "accepted a, b, merged, separate", np.isfinite(values).all(1))
            np.testing.assert_allclose(values[3], values[0] + values[1], equal_nan=True, atol=1e-6)


def audit(directory):
    gas = directory / "oh@hfs.dat"
    check_tables(gas, directory / "oh@hfs_zeeman.dat")
    # Equal 5% ortho fractions, but only the second window varies.
    with TemporaryDirectory() as tmp:
        forward = setup(scene(Path(tmp), gas, directory / "oh@hfs_zeeman.dat"))

    def independent(o):
        return forward(jnp.zeros(5), {"2": 1 - o, "3": o})[0]

    _, response = jax.jvp(independent, (jnp.float32(.05),), (jnp.float32(1.),))
    np.testing.assert_array_equal(response[0], 0)
    assert np.isfinite(response[1]).all() and np.max(abs(response[1])) > 0

    cat = load_lamda_catalog(gas, levels=8)
    nu = cat.frequency_hz
    bath = 2 * ref.H * nu**3 / ref.C**2 / np.expm1(ref.H * nu / (ref.K * ref.CAMERA_TEMPERATURE))
    zero = jnp.float32(0.)
    weight = jnp.linspace(-1., 1., 8)

    @jax.jit
    def observe(n, t, ortho):
        def populations(p):
            kinetic = t + 3 * p
            o = ortho + .01 * p
            down, _ = _cloud_collision_rates(cat, {2: 1 - o, 3: o}, n, kinetic, jnp.float32)
            width = jnp.sqrt(ref.K * kinetic / cat.mass_kg + ref.MICRO_WIDTH**2)
            return solve_escape_probability(
                cat.energies_k, cat.weights, cat.upper, cat.lower, nu, cat.einstein_a_s, down,
                n * 3e-7 * jnp.exp(.2 * p), ref.ESCAPE_LENGTH, width, kinetic, ref.CAMERA_TEMPERATURE,
            ).fractions

        f, dp = jax.jvp(populations, (zero,), (jnp.float32(1.),))
        return f, dp, jax.vjp(populations, zero)[1](weight)[0]

    for n, t, ortho in ((2e9, 17., .02), (8e9, 24., .05), (2e10, 36., .08),
                        (6e10, 48., .01), (2e10, 36., .1)):
        f, dp, grad = map(np.asarray, observe(n, t, ortho))

        def reference(p):
            o = ortho + .01 * p
            flows = []

            def sample(layer, flow):
                # All eight physical rate equations, including the omitted one.
                flows.extend([flow(f.astype(float)), flow(f.astype(float) + p * dp.astype(float))])

            values, depths, _ = ref.reference_populations(
                cat, bath[:, None], np.zeros_like(bath[:, None]), temperatures=[t + 3 * p],
                abundance=3e-7 * np.exp(.2 * p), colliders={"2": 1 - o, "3": o}, bands=nu,
                hydrogen=[n], audit=sample,
            )
            return values[0], depths.min(), np.asarray(flows)

        exact, depth, _ = reference(0.)
        if depth < 0:
            assert np.isnan(f).all() and np.isnan(dp).all() and np.isnan(grad)
            print("rejected", n, t, ortho, depth)
            continue
        h = 2e-4
        plus, minus = reference(h), reference(-h)
        slope = (plus[0] - minus[0]) / (2 * h)
        forcing, residual = plus[2] - minus[2]
        relative = np.linalg.norm(residual) / np.linalg.norm(forcing)
        error = np.linalg.norm(dp - slope) / np.linalg.norm(slope)
        print(n, t, ortho, "min depth, flow residual, slope error, conservation", depth, relative, error, dp.sum())
        np.testing.assert_allclose(f, exact, atol=2e-6, rtol=0)
        np.testing.assert_allclose(grad, np.asarray(weight) @ slope, atol=2e-7, rtol=1e-4)
        assert abs(dp.sum()) < 2e-8 and relative < 1e-4 and error < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    weak_link()
    if not jax.config.x64_enabled:
        audit(args.directory)
