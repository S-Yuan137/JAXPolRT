"""Time the full paired OH escape solve and native cameras in one trace."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.cats_camera_cost import measure
from benchmarks.oh_pair import LINES, check_tables, material, ref, scene
from jaxpolrt import load_config, prepare_forward_camera, prepare_line_catalogs, render_forward
from jaxpolrt.catalogs import load_lamda_catalog


def check_volume(gas, grid, values, dp, direction):
    """Fresh SciPy solves for every distinct density and layer in the volume."""
    catalog = load_lamda_catalog(gas, levels=8)
    nu = catalog.frequency_hz
    bath = 2 * ref.H * nu**3 / ref.C**2 / np.expm1(ref.H * nu / (ref.K * ref.CAMERA_TEMPERATURE))
    radiation = np.repeat(bath[:, None], 2, axis=1)
    x, y, z = np.indices((grid,) * 3)
    worst = np.zeros(3)
    for offset in range(1 - grid, grid):
        index = (0, max(offset, 0), max(-offset, 0), slice(2))
        f, tangent = np.asarray(values[index], float), np.asarray(dp[index], float)

        def solve(step):
            t, a, mix, _, _ = material(step * np.asarray(direction, float), np)
            flows = []

            def audit(layer, flow):
                p = f[layer]
                flows.append([flow(p), flow(p + step * tangent[layer])])

            fractions, depths, _ = ref.reference_populations(
                catalog, radiation, np.zeros_like(radiation), temperatures=t, abundance=a,
                colliders=mix, bands=nu, hydrogen=ref.HYDROGEN * (1 + .003 * offset), audit=audit,
            )
            assert depths.min() > 0
            return fractions, np.asarray(flows), depths

        exact, _, depths = solve(0.)
        h = 2e-4
        plus, minus = solve(h), solve(-h)
        slope = (plus[0] - minus[0]) / (2 * h)
        forcing, residual = (plus[1] - minus[1]).transpose(1, 0, 2)
        relative = np.linalg.norm(residual, axis=1) / np.linalg.norm(forcing, axis=1)
        mask = x - y == offset
        parity = z[mask] % 2
        errors = [np.max(abs(values[:, mask] - exact[parity])),
                  np.max(abs(dp[:, mask] - slope[parity])), relative.max()]
        worst = np.maximum(worst, errors)
        if offset == -4:
            print("previously rejected layer: min depth, flow residual", depths[0].min(), relative[0])
    print("max fraction, tangent and relative flow errors", worst)
    limits = [2e-6, 1e-7, 1e-4] if values.dtype == np.float32 else [1e-11, 1e-9, 1e-6]
    np.testing.assert_array_less(worst, limits)


def run(directory, root, save, grid=8, populations_only=False):
    gas = directory / "oh@hfs.dat"
    split = directory / "oh@hfs_zeeman.dat"
    check_tables(gas, split)
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    cfg = load_config(scene(root, gas, split), (
        'observation.oblique.image_shape=[3,3]', 'observation.output_contrast=true',
        f'run.precision="{dtype.__name__}"',
    ))
    x, y, z = np.indices((grid,) * 3)
    z = z % 2
    density = (ref.DENSITY[z] * (1 + .003 * (x - y))).astype(dtype)
    camera = prepare_forward_camera(cfg, {"density": density})
    catalogs = prepare_line_catalogs(cfg)

    def forward(p):
        t, a, mix, v, b = material(p, jnp)
        fields = dict(density=density, gas_temperature_k=t[z], velocity=v[z], magnetic_field=b)
        params = {name: {"abundance_per_h2": a, "collider_fractions": mix} for name in LINES}
        out = render_forward(cfg, fields, camera=camera, line_catalogs=catalogs, parameters={"lines": params})

        def pair(key):
            return jnp.stack([out[f"line_{name}_{key}"] for name in LINES])

        return (jnp.stack([pair("iquv"), pair("contrast_iquv")]), pair("population_fraction"),
                pair("excitation_converged"), pair("excitation_iterations"), pair("excitation_relative_balance_error"))

    def spectra(p):
        return forward(p)[0]

    p = jnp.zeros(5, dtype)
    d = jnp.array([.7, -.2, .3, .5, -.6], dtype)
    if populations_only:
        # Let XLA discard the cameras. Both windows still return all cells.
        def populations(a):
            return forward(a)[1]

        _, values = measure("populations", populations, (p,), 7)
        push, (_, dp) = measure("jvp", lambda a, t: jax.jvp(populations, (a,), (t,)), (p, d), 7)
        probe = jnp.asarray(np.random.default_rng(4).normal(size=values.shape), dtype)
        _, grad = measure("vjp", lambda a, w: jax.vjp(populations, a)[1](w)[0], (p, probe), 7)
        assert jnp.isfinite(values).all() and jnp.isfinite(dp).all() and jnp.isfinite(grad).all()
        np.testing.assert_allclose(dp.sum(-1), 0, atol=2e-8 if dtype == np.float32 else 1e-14)
        np.testing.assert_allclose(np.sum(np.asarray(dp, float) * np.asarray(probe)),
                                   np.dot(np.asarray(d, float), np.asarray(grad)), rtol=1e-3 if dtype == np.float32 else 1e-8)
        check_volume(gas, grid, np.asarray(values), np.asarray(dp), d)
        for i, direction in enumerate(jnp.eye(5, dtype=dtype)):
            derivative = np.asarray(push(p, direction)[1], float)
            assert np.isfinite(derivative).all()
            np.testing.assert_allclose(derivative.sum(-1), 0, atol=2e-8 if dtype == np.float32 else 1e-14)
            if i >= 3:  # Velocity and B only enter the cameras here.
                np.testing.assert_array_equal(derivative, 0)
            else:
                check_volume(gas, grid, np.asarray(values), derivative, direction)
            np.testing.assert_allclose(np.sum(derivative * np.asarray(probe)), grad[i],
                                       atol=2e-6 if dtype == np.float32 else 1e-12, rtol=0)
        return

    f, (s, fractions, flags, steps, balance) = measure("forward", forward, (p,), 7)
    assert flags.all() and jnp.isfinite(s).all()
    for array in (fractions, flags, steps, balance):
        np.testing.assert_array_equal(array[0], array[1])
    jvp, (_, tangent) = measure("jvp", lambda a, b: jax.jvp(spectra, (a,), (b,)), (p, d), 7)
    peak = np.max(abs(np.asarray(tangent)), axis=(2, 3, 4), keepdims=True)
    weights = np.max(abs(np.asarray(s)), axis=(2, 3, 4), keepdims=True)
    w = jnp.asarray(np.random.default_rng(4).normal(size=s.shape) / weights, dtype)
    _, grad = measure("vjp", lambda a, b: jax.vjp(spectra, a)[1](b)[0], (p, w), 7)
    h = .0002 if dtype == np.float64 else .02
    plus, minus = f(p + h * d), f(p - h * d)
    assert plus[2].all() and minus[2].all()
    fd = (plus[0] - minus[0]) / (2 * h)
    if not (np.isfinite(tangent).all() and np.isfinite(grad).all()):
        raise FloatingPointError(f"Nonfinite AD despite primal convergence. VJP {grad}")
    error = np.max(abs(np.asarray(fd - tangent)) / peak)
    print("FD", error, "adjoint", jnp.vdot(tangent, w), jnp.vdot(d, grad))
    assert error < (2e-6 if dtype == np.float64 else .02)
    np.testing.assert_allclose(jnp.vdot(tangent, w), jnp.vdot(d, grad),
                               rtol=2e-8 if dtype == np.float64 else 2e-4, atol=0)

    # Independent directions catch cancellations in the combined probe.
    # Reuse the compiled executables, including a fresh solve on each side.
    jac = []
    for direction in jnp.eye(p.size, dtype=dtype):
        response = jvp(p, direction)[1]
        plus, minus = f(p + h * direction), f(p - h * direction)
        assert plus[2].all() and minus[2].all()
        fresh = (plus[0] - minus[0]) / (2 * h)
        scale = np.max(abs(np.asarray(response)), axis=(2, 3, 4))
        error = np.max(abs(np.asarray(fresh - response)), axis=(2, 3, 4)) / scale
        print("component FD", len(jac), error.max())
        assert error.max() < (2e-6 if dtype == np.float64 else .02)
        jac.append(np.asarray(response))
    jac = np.stack(jac)
    projected = np.sum(jac.astype(float) * np.asarray(w), axis=tuple(range(1, jac.ndim)))
    print("projected", projected, "VJP", grad)
    np.testing.assert_allclose(projected, grad, rtol=2e-8 if dtype == np.float64 else 5e-4, atol=0)
    if save:
        np.savez(save, native=s, fractions=fractions, flags=flags, steps=steps, balance=balance,
                 tangent=tangent, grad=grad, fd=fd, jac=jac, probe=w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--grid", type=int, choices=(8, 12, 16), default=8)
    parser.add_argument("--populations-only", action="store_true")
    args = parser.parse_args()
    if args.populations_only and args.save:
        parser.error("--save requires the full camera")
    with TemporaryDirectory() as tmp:
        run(args.directory, Path(tmp), args.save, args.grid, args.populations_only)
