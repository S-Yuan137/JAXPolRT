"""Compare centre and volume stellar heating in the same dust equilibrium solve."""

import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import root

from benchmarks.aligned_deposition import directions, intersections
from jaxpolrt import (
    cell_center_ray_paths,
    config_from_mapping,
    point_source_mean_intensity,
    prepare_point_source_paths,
    render_forward,
    solve_dust_equilibrium,
    trace_cartesian_rays,
)
from jaxpolrt.illumination import point_source_rayleigh_blocked
from jaxpolrt.nonlocal_transport import _attenuation

SIDE = 2e14
NU = np.array([0.6, 1.5, 3.0]) * 1e12
WIDTH = np.array([0.5, 1.0, 1.2]) * 1e12
AXES = np.vstack((np.eye(3), -np.eye(3)))
STARS = dict(
    near=[0.385, 0.375, 0.375],
    centre=[0.375] * 3,
    edge=[0.5 + 1e-9, 0.41, 0.61],
    external=[-0.24, 0.88, 0.36],
)


def material(n, p):
    x, y, z = np.indices((n,) * 3) // (n // 2)
    density = (2 + x + 0.5 * y + 0.7 * z) * 1e-16 * (1 + p[0] * ((x == 0) & (y == 0)))
    kappa = np.array([5.0, 15.0, 35.0]) * (1 + p[1] * np.array([0.2, 0.6, 1.0]))
    power = np.array([0.3, 1.0, 0.4]) * 1e14 * (1 + p[2])
    field = np.stack((1 + x - z, 0.3 + y + z, 0.5 + 0.1 * x), axis=-1) * 1e-8
    return density, kappa, power, field


def volume(n, star, rays):
    near, far, hit = intersections(star, rays)
    start = np.clip(star + near[hit, None] * rays[hit], 0, 1)
    ids, ds = trace_cartesian_rays((n,) * 3, 1 / n, start, -rays[hit])
    np.testing.assert_allclose(ds.sum(axis=1), (far - near)[hit], rtol=0, atol=1e-13)
    if np.unique(ids[ds > 0]).size != n**3:
        raise ValueError("incomplete stellar coverage, increase --rays")

    ds = jnp.asarray(ds * SIDE)

    def heat(rho, kappa, power):
        tau = (rho.ravel()[ids] * ds)[..., None] * kappa
        upstream = jnp.pad(jnp.cumsum(tau[:, :-1], axis=1), ((0, 0), (1, 0), (0, 0)))
        path = jnp.exp(-upstream) * _attenuation(tau)[1] * ds[..., None]
        flux = (
            jnp.zeros((n**3, 3)).at[ids].add(path)
            * power
            / (len(rays) * (SIDE / n) ** 3)
        )
        escape = (len(rays) - hit.sum() + jnp.exp(-tau.sum(axis=1)).sum(axis=0)) / len(
            rays
        )
        return flux.reshape((n,) * 3 + (3,)), escape

    return heat


def reference_flux(n, star, rays, rho, kappa, power):
    # Independent sorted plane crossings and differences in transmitted power.
    planes = np.arange(n + 1)[:, None, None] / n - star
    # A parallel ray has no crossing, including when it lies in a plane.
    times = np.divide(
        planes, rays, out=np.full((n + 1, len(rays), 3), np.inf), where=rays != 0
    )
    times[0] = np.where(rays == 0, -np.inf, times[0])
    lo = np.maximum(0, np.minimum(times[0], times[-1]).max(axis=1))
    hi = np.maximum(times[0], times[-1]).min(axis=1)
    hit = hi > lo
    t = times[:, hit].transpose(1, 0, 2).reshape(hit.sum(), -1)
    edges = np.sort(np.clip(t, lo[hit, None], hi[hit, None]), axis=1)
    removed = np.zeros((*rho.shape, 3))
    beam = np.ones((hit.sum(), 3))
    for a, b in zip(edges.T[:-1], edges.T[1:], strict=True):
        live = b > a
        cell = tuple(
            np.floor(n * (star + (0.5 * (a + b))[live, None] * rays[hit][live]))
            .astype(int)
            .T
        )
        tau = (rho[cell] * SIDE * (b - a)[live])[:, None] * kappa
        loss = beam[live] * -np.expm1(-tau)
        np.add.at(removed, cell, loss)
        beam[live] -= loss
    return removed * power / (len(rays) * (SIDE / n) ** 3 * rho[..., None] * kappa)


def workflow(n, source):
    dx = SIDE / n
    paths = cell_center_ray_paths((n,) * 3, dx, AXES)
    config = config_from_mapping(
        {
            "input": {"cell_size_m": dx},
            "dust": {"alignment": 1.0, "kappa_i_m2_kg": 15.0, "kappa_p_m2_kg": 3.0},
            "observation": {"los_axis": "-z", "dust_frequencies_hz": [NU[1]]},
        }
    )

    def run(p):
        rho, kappa, power, field = material(n, p)
        flux, escape = source(rho, kappa, power)
        heat = flux @ (WIDTH * kappa)
        eq = solve_dust_equilibrium(
            NU,
            WIDTH,
            kappa,
            rho,
            np.ones(6),
            paths,
            0.0,
            heating_w_kg=heat,
            tolerance=2e-11,
            linear_tolerance=2e-10,
        )
        image = render_forward(
            config,
            {
                "density": rho,
                "dust_temperature_k": eq.temperature_k,
                "magnetic_field": field,
            },
            parameters={
                "dust": {"kappa_i_m2_kg": kappa[1], "kappa_p_m2_kg": 0.2 * kappa[1]}
            },
        )["dust_iquv"][0]
        absorbed = (rho[..., None] * flux * kappa).sum(axis=(0, 1, 2)) * dx**3 / power
        result = jnp.concatenate(
            (eq.temperature_k.ravel(), image.ravel() * 1e15, absorbed)
        )
        return result, (eq.converged, eq.relative_energy_error, escape)

    return run


def centre_source(n, star):
    paths = prepare_point_source_paths((n,) * 3, SIDE / n, star * SIDE)

    def source(rho, kappa, power):
        mean = point_source_mean_intensity(
            power[:, None], kappa[:, None, None, None] * rho, paths
        )
        return 4 * np.pi * jnp.moveaxis(mean, 0, -1), None

    return source


def report(n, run):
    start = perf_counter()
    f = jax.jit(run)
    values, (ok, error, escape) = jax.block_until_ready(f(jnp.zeros(3)))
    cold = perf_counter() - start
    start = perf_counter()
    jax.block_until_ready(f(jnp.zeros(3)))
    warm = perf_counter() - start
    if not ok or not np.isfinite(values).all():
        raise RuntimeError("failed equilibrium")
    temp = np.asarray(values[: n**3])
    image = np.asarray(values[n**3 : -3]).reshape(n, n, 4)
    if escape is not None:
        np.testing.assert_allclose(values[-3:] + escape, 1, rtol=0, atol=2e-12)
    return dict(
        escape=None if escape is None else escape.tolist(),
        absorption=values[-3:].tolist(),
        peak_K=float(temp.max()),
        mean_K=float(temp.mean()),
        mean_image=image.mean((0, 1)).tolist(),
        residual=float(np.max(error)),
        cold_s=cold,
        warm_s=warm,
    ), np.asarray(values)


def independent(n, star, rays, p):
    rho, kappa, power, field = material(n, p)
    flux = reference_flux(n, star, rays, rho, kappa, power)
    heat = flux @ (WIDTH * kappa)
    tau = rho[..., None] * kappa * (SIDE / n)

    def planck(t):
        return (
            2
            * 6.62607015e-34
            * NU**3
            / 299792458.0**2
            / np.expm1(6.62607015e-34 * NU / (1.380649e-23 * t[..., None]))
        )

    def balance(log_temp, diagnostic=False):
        source = planck(np.exp(log_temp.reshape(rho.shape)))
        mean = np.zeros_like(source)
        outward = np.zeros(3)
        for axis in range(3):
            for step in (1, -1):
                incoming = np.zeros((n, n, 3))
                for i in range(n)[::step]:
                    idx = (slice(None),) * axis + (i,)
                    delta = source[idx] - incoming
                    mean[idx] += (incoming + delta * -np.expm1(-tau[idx] / 2)) / 6
                    incoming += delta * -np.expm1(-tau[idx])
                outward += incoming.sum((0, 1)) / 6
        if diagnostic:
            return (
                4
                * np.pi
                * (SIDE / n) ** 2
                * (outward @ WIDTH)
                / (np.sum(heat * rho) * (SIDE / n) ** 3)
            )
        scale = 4 * np.pi * kappa * WIDTH
        return np.log((source @ scale) / (mean @ scale + heat)).ravel()

    solution = root(
        balance, np.full(n**3, np.log(10.0)), tol=1e-11, options={"factor": 0.05}
    )
    if not solution.success or np.max(abs(solution.fun)) > 1e-9:
        raise RuntimeError("independent equilibrium failed")
    temperature = np.exp(solution.x.reshape(rho.shape))
    blackbody = planck(temperature)[..., 1] * 1e15
    image = np.zeros((n, n, 4))
    for cell in np.ndindex(rho.shape):
        bx, by, _ = field[cell] / np.linalg.norm(field[cell])
        q, u = 0.2 * (by**2 - bx**2), -0.4 * bx * by
        matrix = np.array([[1.0, q, u], [q, 1.0, 0.0], [u, 0.0, 1.0]])
        pixel = image[cell[:2]][:3]
        source = np.array([blackbody[cell], 0.0, 0.0])
        pixel[:] = source + expm(-tau[cell][1] * matrix) @ (pixel - source)
    absorbed = (
        (rho[..., None] * flux * kappa).sum(axis=(0, 1, 2)) * (SIDE / n) ** 3 / power
    )
    return np.r_[temperature.ravel(), image.ravel(), absorbed], balance(
        solution.x, True
    )


def gradients(n, star, rays, run, values):
    zero = jnp.zeros(3)

    def f(p):
        return run(p)[0]

    expected, ratio = independent(n, star, rays, np.zeros(3))
    np.testing.assert_allclose(values, expected, rtol=2e-8, atol=1e-10)
    tangent = jax.jit(lambda d: jax.jvp(f, (zero,), (d,))[1])
    jac = np.stack([tangent(d) for d in np.eye(3)])
    # Separate probes keep temperature from dominating the camera check.
    for subset in (slice(0, n**3), slice(n**3, -3)):
        probe = np.zeros_like(values)
        probe[subset] = np.sin(np.arange(len(values[subset])) + 0.4)
        adj = jax.jit(jax.grad(lambda p: f(p) @ probe))(zero)
        np.testing.assert_allclose(adj, jac @ probe, rtol=1e-7, atol=1e-10)
    errors = []
    for step in (2e-4, 1e-4):
        fd = np.stack(
            [
                (independent(n, star, rays, h)[0] - independent(n, star, rays, -h)[0])
                / (2 * step)
                for h in step * np.eye(3)
            ]
        )
        np.testing.assert_allclose(jac, fd, rtol=5e-6, atol=1e-8)
        diff = abs(jac - fd)
        errors.append([float(diff[:, : n**3].max()), float(diff[:, n**3 : -3].max())])
    return dict(
        thermal_escape_over_heat=ratio,
        fd_max_abs=errors,
        peak_image_slopes=abs(jac[:, n**3 : -3].reshape(3, -1, 4)).max(axis=1).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, choices=[2, 4, 8], default=4)
    parser.add_argument("--star", choices=STARS, default="near")
    parser.add_argument("--rays", type=int, default=4096)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("set JAX_ENABLE_X64=1")
    n = args.grid
    if args.rays < 64 or args.rays % 2:
        parser.error("use an even ray count >=64")
    star = np.array(STARS[args.star])
    rays = directions(args.rays)
    result = dict(config=vars(args))
    if args.star == "centre" and n == 4:
        try:
            centre_source(n, star)
        except ValueError as error:
            if "separations" not in str(error):
                raise
            result["centre"] = "coincident source excluded"
        else:
            raise AssertionError("unexpected finite centre flux")
    else:
        result["centre"], values = report(n, workflow(n, centre_source(n, star)))
        rho, kappa, power, _ = material(n, np.zeros(3))
        _, mean = point_source_rayleigh_blocked(
            power[1:2], rho * kappa[1], star[None] * SIDE, np.full(3, SIDE / n)
        )
        rayleigh = (
            4 * np.pi * np.sum(mean * rho * kappa[1]) * (SIDE / n) ** 3 / power[1]
        )
        np.testing.assert_allclose(rayleigh, values[-2], rtol=1e-10)
        result["rayleigh_direct_removal"] = float(rayleigh)
    run = workflow(n, volume(n, star, rays))
    result["volume"], values = report(n, run)
    if args.check:
        result["checks"] = gradients(n, star, rays, run, values)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
