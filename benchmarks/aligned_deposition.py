"""Finite-volume stellar coherencies in the aligned two-star benchmark."""

import argparse
import json
import resource
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import aligned_shadow as shadow
from benchmarks.aligned_refinement import (
    ABS,
    N,
    PHASE,
    SKY,
    STAR,
    adjoint,
    rule,
    transmit,
)
from jaxpolrt.aligned_cartesian import (
    aligned_cartesian_sources,
    aligned_point_sources,
    render_aligned_rays,
    render_aligned_stellar_camera,
    solve_aligned_cartesian,
)
from jaxpolrt.aligned_optics import (
    AlignedMaterial,
    aligned_sky_basis,
    prepare_aligned_material,
    propagation_coefficients,
    stokes_to_world,
)
from jaxpolrt.cartesian_rays import trace_cartesian_rays
from jaxpolrt.illumination_camera import prepare_stellar_camera
from jaxpolrt.oblique import prepare_oblique_camera
from jaxpolrt.stokes import _segment_response, propagation_matrix


def directions(count, phase=0.0):
    """Equal-area spiral. Rotate in azimuth to probe angular sampling."""
    i = np.arange(count)
    z = 1 - 2 * (i + 0.5) / count
    phi = np.pi * (3 - np.sqrt(5)) * i + phase
    r = np.sqrt(1 - z * z)
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def prepare(n, star, rays):
    """Outward paths in a unit cube, including vacuum misses from outside."""
    with np.errstate(divide="ignore"):
        lo, hi = -star / rays, (1 - star) / rays
    near = np.maximum(0.0, np.minimum(lo, hi).max(axis=1))
    far = np.maximum(lo, hi).min(axis=1)
    hit = far > near
    origins = np.clip(star + near[hit, None] * rays[hit], 0, 1)
    paths = trace_cartesian_rays((n,) * 3, 1 / n, origins, -rays[hit])
    np.testing.assert_allclose(paths.length.sum(axis=1), (far - near)[hit], atol=1e-13)
    basis = aligned_sky_basis(rays[hit])
    ids, lengths = (jnp.asarray(x.T) for x in paths)
    misses = len(rays) - len(origins)

    def deposit(cloud, luminosity):
        flat = AlignedMaterial(*(x.reshape(n**3, *x.shape[3:]) for x in cloud))
        # Launch unit Stokes I per direction. Apply physical weights only
        # after transport, so the budget also works at zero luminosity.
        beam = jnp.zeros((len(origins), 4)).at[:, 0].set(1.0)
        initial = (beam, jnp.zeros((n**3, 3, 3), complex), jnp.array(0.0))

        def advance(state, sample):
            incoming, integral, error = state
            cells, ds = sample
            local = AlignedMaterial(*(x[cells] for x in flat))
            eta, rho, _ = propagation_coefficients(local, basis)
            k = propagation_matrix(eta, rho)
            exp, phi = _segment_response(-ds[:, None, None] * k)
            outgoing = (exp @ incoming[..., None])[..., 0]
            path = ds[:, None] * (phi @ incoming[..., None])[..., 0]
            defect = incoming[:, 0] - outgoing[:, 0] - jnp.sum(eta * path, axis=1)
            integral = integral.at[cells].add(stokes_to_world(path, basis))
            return (outgoing, integral, jnp.maximum(error, jnp.max(abs(defect)))), None

        (out, total, error), _ = jax.lax.scan(
            jax.checkpoint(advance), initial, (ids, lengths)
        )
        power = luminosity / len(rays)
        integrated = total.reshape((n, n, n, 3, 3)) * power

        # Contract absorption and scattering separately. No division by opacity.
        def removed(rate):
            return jnp.einsum("...ij,...ji->...", rate, integrated).real

        absorbed = removed(cloud.absorption)
        scattered = removed(cloud.scattering_loss)
        escape = power * (out[:, 0].sum() + misses)
        moment = integrated * (n**3 / (4 * np.pi))
        return moment, absorbed, scattered, escape, jax.lax.stop_gradient(error)

    return deposit


def cloud_at(point, n):
    density, frame, channel, power = shadow.material(point, jnp)
    parent = shadow.parents(n)
    cloud = prepare_aligned_material(
        density[parent], ABS, PHASE, channel[None], frame[parent]
    )
    return cloud, 4 * np.pi * power


def numpy_deposit(point, n, star, rays, degree=6):
    """Independent world-Jones integral using plane intersections and Gauss panels."""
    g, _, power = shadow.optics(point)
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    # Intersect each launch ray with the three sets of coordinate planes.
    with np.errstate(divide="ignore"):
        times = (np.arange(n + 1)[:, None, None] / n - star) / rays
    near = np.maximum(0.0, np.minimum(times[0], times[-1]).max(axis=1))
    far = np.maximum(times[0], times[-1]).min(axis=1)
    mask = far > near
    times = times[:, mask].transpose(1, 0, 2).reshape(mask.sum(), -1)
    edges = np.sort(np.clip(times, near[mask, None], far[mask, None]), axis=1)
    direction = rays[mask]
    beam = (
        np.eye(3, dtype=complex) - direction[:, :, None] * direction[:, None, :]
    ) / 2
    result = np.zeros((n, n, n, 3, 3), complex)
    for lower, upper in zip(edges.T[:-1], edges.T[1:], strict=True):
        live = upper > lower
        if not live.any():
            continue
        ray = direction[live]
        xyz = star + 0.5 * (lower + upper)[live, None] * ray
        cell = np.floor(n * xyz).astype(int)
        parent = (cell // (n // 2)) @ np.array([4, 2, 1])
        length = (upper - lower)[live]
        a = transmit(g[parent, None], ray[:, None], length[:, None] * (nodes + 1) / 2)
        sample = a @ beam[live, None] @ adjoint(a)
        path = np.einsum("s,rsij->rij", weights, sample) * length[:, None, None] / 2
        np.add.at(result, tuple(cell.T), path)
        end = transmit(g[parent], ray, length)
        beam[live] = end @ beam[live] @ adjoint(end)
    return result * (power[1] * n**3 / len(rays))


def coupled(n, stars, order, deposit):
    """Use the public aligned solver. Replace the secondary source only."""
    spacing = np.full(3, 1 / n)
    camera = prepare_oblique_camera(
        (n,) * 3,
        spacing,
        -N,
        sky_up=[0, 1, 0],
        image_shape=(1, 1),
        pixel_size_m=1.0,
        subpixels=1,
    )
    stellar = prepare_stellar_camera(camera, stars)
    correction = shadow.prepare_delta(camera, stars, 8)
    diffuse, weights = rule(order)

    def observe(point):
        cloud, power = cloud_at(point, n)
        secondary, absorption, scattering, escape, _ = deposit(cloud, power[1])
        primary, _ = aligned_point_sources(
            cloud, power[:1], stars[:1], spacing, ray_batch_size=128
        )
        solution = solve_aligned_cartesian(
            cloud,
            0.0,
            diffuse,
            4 * np.pi * weights,
            spacing,
            direct_moments=primary + secondary,
            ray_batch_size=128,
        )

        def image(moment):
            k, j = aligned_cartesian_sources(cloud, 0.0, moment, N, sky_x=SKY[0])
            return render_aligned_rays(k, j, camera.paths).ravel()

        direct = render_aligned_stellar_camera(
            cloud, power, stellar, N, sky_x=SKY[0]
        ).ravel()
        raw = image(solution.moments)
        # Restore the centre beam before adding shadow.prepare_delta, whose
        # subtraction assumes centre sampling. Do not change later orders.
        centre, _ = aligned_point_sources(
            cloud, power[1:], stars[1:], spacing, ray_batch_size=128
        )
        integrated = raw + image(centre - secondary) + correction(point)
        budget = jnp.array([absorption.sum(), scattering.sum(), escape, power[1]])
        return jnp.stack([raw, integrated, direct, budget]), (
            solution.converged,
            solution.relative_residual,
        )

    return observe


def compare(n, stars, order, rays, deposit, check_reverse):
    observe = coupled(n, stars, order, deposit)
    point = shadow.POINT
    start = perf_counter()
    run = (
        jax.jit(lambda p, d: jax.jvp(observe, (p,), (d,), has_aux=True))
        .lower(point, np.eye(4)[0])
        .compile()
    )
    compile_s = perf_counter() - start
    times, slopes = [], []
    for direction in (np.eye(4)[0], *np.eye(4)):
        start = perf_counter()
        value, slope, (ok, residual) = jax.block_until_ready(run(point, direction))
        times.append(perf_counter() - start)
        if not ok or not np.isfinite([value, slope]).all():
            raise RuntimeError("invalid solve or JVP")
        slopes.append(np.asarray(slope))
    derivatives = np.stack(slopes[1:])
    np.testing.assert_allclose(
        derivatives[:, 3, :3].sum(axis=1), derivatives[:, 3, 3], atol=1e-10
    )
    if check_reverse:
        probe = jnp.array(
            [
                [0.3, 0.2, -0.4, 0.7],
                [-0.4, 0.5, 0.2, -0.6],
                [0.1, -0.2, 0.5, 0.6],
                [0.03, -0.04, 0.01, 0.0],
            ]
        )
        reverse = jax.jit(jax.grad(lambda p: jnp.sum(observe(p)[0] * probe)))(point)
        np.testing.assert_allclose(
            reverse, np.einsum("ijk,jk->i", derivatives, probe), rtol=2e-7, atol=1e-9
        )

    def reference(p):
        mean = numpy_deposit(p, n, stars[1], rays)
        images, _ = shadow.reference(
            p, n, stars, order, degree=8, splits=1, secondary_moment=mean
        )
        g, t, powers = shadow.optics(p)
        ids = shadow.parents(n)
        loss = -2 * np.trace(g[ids] @ mean, axis1=-2, axis2=-1).real.mean()
        sca = np.trace(t[ids] @ mean @ adjoint(t[ids]), axis1=-2, axis2=-1).real.mean()
        budget = 4 * np.pi * np.array([loss - sca, sca, powers[1] - loss, powers[1]])
        return np.stack([images[0], images[3], images[4], budget])

    expected = reference(point)
    np.testing.assert_allclose(value, expected, rtol=1e-7, atol=1e-10)
    errors = []
    for step in (1e-4, 5e-5):
        fd = np.stack(
            [
                (reference(point + h) - reference(point - h)) / (2 * step)
                for h in step * np.eye(4)
            ]
        )
        np.testing.assert_allclose(derivatives, fd, rtol=3e-6, atol=3e-9)
        errors.append(abs(derivatives - fd).max(axis=(0, 2)).tolist())
    return dict(
        value=value.tolist(),
        derivatives=derivatives.tolist(),
        fd_max_abs=errors,
        compile_s=compile_s,
        first_s=times[0],
        warm_s=times[1:],
        residual=float(residual),
    )


def radial_control():
    """Unit extinction per metre, constant 0.4 albedo and unit luminosity."""
    rays = directions(256)
    eye = np.eye(3)
    cloud = prepare_aligned_material(
        np.ones((4,) * 3), 0.6 * eye, 0 * eye, np.sqrt(0.4) * eye[None]
    )
    for star in np.array(
        [[0.375] * 3, [0.5 + 1e-9, 0.41, 0.61], [1 - 1e-9, 0.41, 0.61]]
    ):
        with np.errstate(divide="ignore"):
            distance = np.min(np.where(rays > 0, 1 - star, star) / abs(rays), axis=1)
        transmitted = np.exp(-distance).mean()
        moment, a, s, e, defect = jax.jit(prepare(4, star, rays))(cloud, 1.0)
        np.testing.assert_allclose(
            [
                a.sum(),
                s.sum(),
                e,
                4 * np.pi * np.trace(moment, axis1=-2, axis2=-1).real.mean(),
                defect,
            ],
            [
                0.6 * (1 - transmitted),
                0.4 * (1 - transmitted),
                transmitted,
                1 - transmitted,
                0,
            ],
            atol=2e-13,
            rtol=0,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--rays", type=int, default=1024)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--order", type=int, choices=[5, 7], default=7)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--coupled", action="store_true")
    parser.add_argument(
        "--adjoint", action="store_true", help="also run the coupled check"
    )
    parser.add_argument("--save-loss", help="write removed power per cell as .npy")
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("set JAX_ENABLE_X64=1")
    if args.control:
        radial_control()
    n = args.grid
    if n < 2 or n % 2 or args.rays < 64 or args.rays % 2:
        parser.error("use an even grid >=2 and an even ray count >=64")
    stars = np.array([STAR, shadow.SECOND if args.external else shadow.INSIDE])
    rays = directions(args.rays)
    start = perf_counter()
    deposit = prepare(n, stars[1], rays)
    run = jax.jit(deposit)
    cloud, light = cloud_at(shadow.POINT, n)
    jax.block_until_ready(run(cloud, light[1]))
    cold = perf_counter() - start
    start = perf_counter()
    mean, a, s, e, defect = jax.block_until_ready(run(cloud, light[1]))
    warm = perf_counter() - start
    fractions = np.array([a.sum(), s.sum(), e]) / float(light[1])
    np.testing.assert_allclose(fractions.sum(), 1.0, atol=1e-12, rtol=0)
    if not (
        defect < 1e-12
        and np.linalg.eigvalsh(mean).min() >= -1e-12
        and min(a.min(), s.min(), e) >= 0
    ):
        raise RuntimeError("segment conservation or positivity failed")
    if args.save_loss:
        np.save(args.save_loss, np.asarray(a + s))
    images, residual = shadow.reference(
        shadow.POINT, n, stars, args.order, secondary_moment=np.asarray(mean)
    )
    result = dict(
        config=vars(args),
        fractions=fractions.tolist(),
        max_defect=float(defect),
        empty=int((a + s == 0).sum()),
        deposit_cold_s=cold,
        deposit_warm_s=warm,
        reference=images.tolist(),
        residual=float(residual),
    )
    if args.coupled or args.adjoint:
        result["coupled"] = compare(n, stars, args.order, rays, deposit, args.adjoint)
    result["maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
