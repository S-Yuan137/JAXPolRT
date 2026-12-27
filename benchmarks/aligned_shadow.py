"""Two-star test of camera integration in a piecewise uniform aligned cloud."""

import argparse
import json
import resource
from time import perf_counter

import numpy as np
from scipy.linalg import expm

from benchmarks.aligned_refinement import ABS, CHANNEL, N, PHASE, SKY, STAR, adjoint, rule, samples, stokes, transmit


POINT = np.array([.41, 1., 1., 1.])  # rotation, Jones scale, secondary power, screen density
SECOND = np.array([-.24, .88, .36])
INSIDE = np.array([.39, .63, .43])
CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T
EXIT = .5 + N * (.5 / N[2])


def material(point, xp):
    angle, scale, light, screen = point
    x, y, z = CORNERS.T
    rho = xp.where((x == 0) & (y == 1) & (z == 0), 6. * screen, .55 + .3*x + .4*y + .55*z)
    tilt = .65*y - .4*z + .12
    roll = angle + .5*x - .7*y + .34*z
    zero, one = xp.zeros_like(roll), xp.ones_like(roll)
    c, s = xp.cos(tilt), xp.sin(tilt)
    rx = xp.stack([one, zero, zero, zero, c, -s, zero, s, c], axis=-1).reshape(8, 3, 3)
    c, s = xp.cos(roll), xp.sin(roll)
    rz = xp.stack([c, -s, zero, s, c, zero, zero, zero, one], axis=-1).reshape(8, 3, 3)
    return rho, rz @ rx, scale * CHANNEL, xp.array([1., .45 * light])


def parents(n):
    return np.arange(8).reshape(2, 2, 2)[np.ix_(*([np.arange(n) // (n // 2)] * 3))]


def optics(point):
    rho, frame, body, power = material(point, np)
    channel = frame @ body @ adjoint(frame)
    g = frame @ (-.5 * ABS + 1j * PHASE) @ adjoint(frame) - .5 * adjoint(channel) @ channel
    return rho[:, None, None] * g, np.sqrt(rho[:, None, None]) * channel, power


def propagate(g, start, end):
    """Clip each finite segment against the eight parent boxes, then order by entry."""
    delta = end - start
    distance = np.linalg.norm(delta, axis=-1)
    direction = delta / distance[..., None]
    amplitude = np.eye(3) - direction[..., :, None] * direction[..., None, :]
    # The fixture has no ray lying in a parent face.
    with np.errstate(divide="ignore"):
        lo = (.5 * CORNERS - start[..., None, :]) / delta[..., None, :]
        hi = (.5 * (CORNERS + 1) - start[..., None, :]) / delta[..., None, :]
    entry = np.maximum(0., np.minimum(lo, hi).max(axis=-1))
    leave = np.minimum(1., np.maximum(lo, hi).min(axis=-1))
    lengths = np.maximum(leave - entry, 0.) * distance[..., None]
    ids = np.argsort(np.where(lengths > 0, entry, np.inf), axis=-1)
    for i in range(4):  # at most three interior plane crossings
        cell = ids[..., i]
        ds = np.take_along_axis(lengths, cell[..., None], axis=-1)[..., 0]
        amplitude = transmit(g[cell], direction, ds) @ amplitude
    return amplitude


def incident(g, stars, power, targets):
    mean = 0.
    for star, light in zip(stars, power, strict=True):
        a = propagate(g, star, targets)
        r2 = np.sum((targets - star)**2, axis=-1)
        mean += light * (a @ adjoint(a)) / (8 * np.pi * r2[..., None, None])
    return mean


def embedded_budget(n):
    """Check total removal from the embedded star's direct beam alone.

    Use luminosity 4 pi so the 4 pi converting mean intensity to integrated
    power cancels. The source is internal, so every emitted ray enters gas.
    """
    g, channel, _ = optics(POINT)
    grid = parents(n)
    xyz = (np.moveaxis(np.indices((n,) * 3), 0, -1) + .5) / n
    mean = incident(g, [INSIDE], [1.], xyz)
    loss = -2 * np.trace(g[grid] @ mean, axis1=-2, axis2=-1).real
    jones = channel[grid]
    scattered = np.trace(jones @ mean @ adjoint(jones), axis1=-2, axis2=-1).real
    # Independent check: angularly integrate unscattered power escaping
    # through the cube, with no volume sampling of the inverse-square peak.
    removed = {}
    for order in (41, 83, 131):
        rays, weights = rule(order)
        face = np.where(rays > 0, 1., 0.)
        distances = np.full_like(rays, np.inf)
        np.divide(face - INSIDE, rays, out=distances, where=rays != 0)
        exit_points = INSIDE + rays * distances.min(axis=1, keepdims=True)
        amplitude = propagate(g, INSIDE, exit_points)
        escape = .5 * np.trace(amplitude @ adjoint(amplitude), axis1=-2, axis2=-1).real
        removed[order] = float(weights @ (1 - escape))
    return dict(centre_loss=float(loss.mean()), largest_cell=float(loss.max() / n**3),
                centre_scattering=float(scattered.mean()), removed_by_order=removed)


def lattice(n, rays, weights, g, channel, rhs):
    """Exact half-cell transfers on axial, edge and corner lattice directions."""
    grid = parents(n)
    # For these ordinates a characteristic visits successive cell centres.
    # Build a four-component complex screen propagator and a source block
    # acting on all nine entries of the world coherency in row-major order.
    sweeps = []
    for ray, weight in zip(rays, weights, strict=True):
        shift = np.sign(ray).astype(int)
        if not np.allclose(ray, shift / np.linalg.norm(shift)):
            raise ValueError("reference requires lattice directions")
        axis = np.argmax(abs(shift))
        x = np.cross(ray, np.eye(3)[np.argmin(abs(ray))])
        x /= np.linalg.norm(x)
        sky = np.stack([x, np.cross(ray, x)])
        half = np.linalg.norm(shift) / (2 * n)
        transfer, source = [], []
        for gen, t in zip(g, channel, strict=True):
            projected = sky @ gen @ sky.T
            block = np.zeros((13, 13), complex)
            block[:4, :4] = np.kron(projected, np.eye(2)) + np.kron(np.eye(2), projected.conj())
            block[:4, 4:] = 1.5 * np.kron(sky @ t, sky @ t.conj())
            step = expm(half * block)
            transfer.append(step[:4, :4])
            source.append(step[:4, 4:])
        plane = np.moveaxis(np.arange(n**3).reshape(grid.shape), axis, 0)[::shift[axis]]
        offset = np.delete(shift, axis)
        prev = np.indices((n, n)) - offset[:, None, None]
        valid = ((prev >= 0) & (prev < n)).all(axis=0)
        take = np.ravel_multi_index(prev, (n, n), mode="clip")
        sweeps.append((plane.reshape(n, -1), take.ravel(), valid.reshape(-1, 1), np.array(transfer),
                       np.array(source), weight * np.kron(sky, sky)))

    direct = rhs.reshape(-1, 9)
    mean = direct
    ids = grid.ravel()
    for _ in range(80):
        updated = direct.copy()
        for plane, take, valid, transfer, source, lift in sweeps:
            emission = np.einsum("ijk,ik->ij", source[ids], mean)
            beam = np.zeros((n*n, 4), complex)
            for cells in plane:
                m = transfer[ids[cells]]
                centre = np.einsum("ijk,ik->ij", m, beam[take] * valid) + emission[cells]
                updated[cells] += centre @ lift
                beam = np.einsum("ijk,ik->ij", m, centre) + emission[cells]
        residual = abs(updated - mean).max() / abs(direct).max()
        if residual < 1e-11:
            return updated.reshape(rhs.shape), residual
        mean = updated
    raise RuntimeError("independent source iteration failed")


def reference(point, n, stars, order, degree=12, splits=4, *, secondary_moment=None):
    g, channel, power = optics(point)
    xyz = (np.moveaxis(np.indices((n,)*3), 0, -1) + .5) / n
    if secondary_moment is None:
        rhs = incident(g, stars, power, xyz)
    else:
        rhs = incident(g, stars[:1], power[:1], xyz) + secondary_moment
    mean, residual = lattice(n, *rule(order), g, channel, rhs)
    # Integrate down the entire camera chord with independently refined panels.
    edges = ((EXIT[:, None] - np.arange(1, n) / n) / N[:, None]).ravel()
    edges = np.unique(np.r_[0., edges[(edges > 0) & (edges < 1/N[2])], 1/N[2]])
    cuts = np.linspace(edges[:-1], edges[1:], splits + 1, axis=1)
    dist, ds = samples(np.unique(cuts), degree)
    xyz = EXIT - dist.ravel()[:, None] * N
    cells = tuple(np.floor(xyz * n).astype(int).T)
    a = propagate(g, xyz, EXIT) @ channel[parents(n)[cells]]

    def image(moments):
        return stokes(np.einsum("i,ijk->jk", 1.5 * ds.ravel(), a @ moments @ adjoint(a)))

    centred = image(rhs[cells])
    integrated = image(incident(g, stars, power, xyz))
    diffuse = image(mean[cells])
    direct = np.zeros(4)
    for star, light in zip(stars, power, strict=True):
        if np.all(abs(SKY @ (star - .5)) < .5):
            end = star + N * np.min((1 - star) / N)
            a = propagate(g, star, end)
            direct += light * stokes(a @ adjoint(a)) / 2
    return np.stack([diffuse, centred, integrated, diffuse - centred + integrated, direct]), residual


def prepare_delta(camera, stars, degree):
    """Fixed one-pixel camera, single central chord. No near-source regularization."""
    import jax.numpy as jnp

    from jaxpolrt.aligned_cartesian import _direct_rays, aligned_cartesian_sources, render_aligned_rays
    from jaxpolrt.aligned_optics import (
        AlignedMaterial, aligned_sky_basis, prepare_aligned_material, scattering_coherency,
        stokes_to_world, world_to_stokes,
    )
    from jaxpolrt.cartesian_rays import RayPaths, trace_cartesian_rays

    shape, spacing = camera.grid_shape, camera.cell_size_m
    if camera.paths.length.shape[:-1] != (1, 1, 1):
        raise ValueError("expected one central ray")
    photon = camera.basis[2]
    extent = np.asarray(shape) * spacing
    moving = photon != 0
    origin = extent / 2 + photon * np.min(extent[moving] / (2 * np.abs(photon[moving])))
    length = camera.paths.length.ravel()
    edges = np.r_[0., np.cumsum(length[length > 0])]
    dist, ds = samples(edges, degree)
    points = origin - dist.ravel()[:, None] * photon
    ids = np.repeat(camera.paths.cell_index.ravel()[length > 0], degree)
    centres = (np.array(np.unravel_index(ids, shape)).T + .5) * spacing
    # Trace backwards from both the quadrature nodes and the original centres.
    targets = np.stack([points, centres])
    delta = targets[None] - stars[:, None, None]
    radius = np.linalg.norm(delta, axis=-1)
    closest = np.clip((origin - stars) @ photon, 0., edges[-1])
    if np.any(np.linalg.norm(origin - closest[:, None] * photon - stars, axis=1) < 1e-12) or np.any(radius == 0):
        raise ValueError("singular point source")
    direction = delta / radius[..., None]
    stellar = trace_cartesian_rays(shape, spacing, targets, direction, max_distance=radius)
    # The renderer expects the observer end first.
    forward = trace_cartesian_rays(shape, spacing, points, -photon)
    foreground = RayPaths(*(v[:, ::-1] for v in forward))
    basis = aligned_sky_basis(direction)
    screen = aligned_sky_basis(photon, camera.basis[0])
    parent = parents(shape[0])

    def correction(point):
        rho, frames, t, light = material(point, jnp)
        cloud = prepare_aligned_material(rho[parent], ABS, PHASE, t[None], frames[parent])
        flux = light[:, None, None] / (4 * np.pi * radius**2)
        beam = _direct_rays(cloud, basis, stellar, flux)
        moment = stokes_to_world(beam, basis).sum(axis=0)
        local = AlignedMaterial(*(v.reshape(-1, *v.shape[3:])[ids] for v in cloud))
        delta_j = scattering_coherency(local, moment[0] - moment[1])
        incident_stokes = world_to_stokes(delta_j, screen)
        extinction, zero = aligned_cartesian_sources(cloud, 0., jnp.zeros((3, 3)), photon, sky_x=camera.basis[0])
        observed = render_aligned_rays(extinction, zero, foreground, incident_stokes=incident_stokes)
        return jnp.asarray(ds.ravel()) @ observed

    return correction


def native(n, stars, order, degree, check_reverse):
    import jax
    import jax.numpy as jnp
    from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_forward_illumination, render_forward

    if not jax.config.x64_enabled:
        raise ValueError("set JAX_ENABLE_X64=1")
    rays, weights = rule(order)
    config = config_from_mapping({
        "input": {"cell_size_m": 1. / n},
        "illumination": {"phase_function": "aligned_dipole", "frequencies_hz": [1e12],
                         "temperature_k": 0., "ray_batch_size": 128, "directions": rays.tolist(),
                         "weights_sr": (4 * np.pi * weights).tolist()},
        "observation": {"oblique": {"los_direction": [-2, -1, -3], "sky_up": [0, 1, 0],
                                    "image_shape": [1, 1], "pixel_size_m": 1., "subpixels": 1}},
        "run": {"precision": "float64"},
    })
    parent = parents(n)

    def fields(point):
        rho, frame, t, light = material(point, jnp)
        return dict(density=rho[parent], illumination_absorption_tensor_m2_kg=ABS,
                    illumination_retardance_tensor_rad_m2_kg=PHASE,
                    illumination_scattering_jones_real_sqrt_m2_kg=t.real[None],
                    illumination_scattering_jones_imag_sqrt_m2_kg=t.imag[None],
                    illumination_grain_frame=frame[parent], illumination_source_positions_m=stars,
                    illumination_source_luminosity_w_hz=4 * np.pi * light[None])

    camera = prepare_forward_camera(config, fields(POINT))
    geometry = prepare_forward_illumination(config, fields(POINT), camera=camera)

    def observe(point):
        result = render_forward(config, fields(point), illumination=geometry, camera=camera)
        maps = jnp.stack([result["illumination_" + key + "_iquv"].ravel() for key in ("direct", "diffuse")])
        return maps * jnp.where(result["illumination_converged"][0], 1., jnp.nan)

    def measure(fn):
        t = perf_counter()
        run = jax.jit(lambda p, d: jax.jvp(fn, (p,), (d,))).lower(POINT, np.eye(4)[0]).compile()
        compiled = perf_counter() - t
        slopes, times = [], []
        for d in (np.eye(4)[0], *np.eye(4)):
            t = perf_counter()
            value, slope = jax.block_until_ready(run(POINT, d))
            times.append(perf_counter() - t)
            if not np.isfinite([value, slope]).all():
                raise RuntimeError("invalid image or JVP")
            slopes.append(slope)
        return dict(value=value.tolist(), derivatives=np.asarray(slopes[1:]).tolist(),
                    compile_s=compiled, first_s=times[0], warm_s=times[1:])

    delta = prepare_delta(camera.camera, stars, degree)
    added = measure(delta)
    probe = jnp.array([.7, -.4, .5, .8])
    reverse = jax.jit(jax.grad(lambda p: delta(p) @ probe))(POINT)
    np.testing.assert_allclose(reverse, np.array(added["derivatives"]) @ probe, rtol=1e-7, atol=1e-10)
    base = measure(observe)
    if check_reverse:
        reverse = jax.jit(jax.grad(lambda p: (observe(p)[1] + delta(p)) @ probe))(POINT)
        expected = (np.array(base["derivatives"])[:, 1] + added["derivatives"]) @ probe
        np.testing.assert_allclose(reverse, expected, rtol=1e-7, atol=1e-10)
    return base, added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--order", type=int, choices=(3, 5, 7), default=7)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--adjoint", action="store_true", help="also check the combined camera and volume VJP")
    parser.add_argument("--degree", type=int, help="camera Gauss points per panel (native 8, reference 12)")
    parser.add_argument("--budget", action="store_true", help="only check embedded-star removal")
    parser.add_argument("--step", type=float, default=1e-4)
    args = parser.parse_args()
    n = args.grid
    if args.degree is None:
        args.degree = 8 if args.native else 12
    if n < 2 or n % 2 or not 0 < args.step < 1 or args.degree < 1:
        parser.error("use a positive even grid, positive degree and step in (0,1)")
    if args.budget:
        if args.native or args.adjoint:
            parser.error("--budget is a standalone reference diagnostic")
        print(json.dumps(dict(grid=n, **embedded_budget(n)), allow_nan=False))
        return
    if args.adjoint and not args.native:
        parser.error("--adjoint requires --native")
    stars = np.array([STAR, INSIDE if args.inside else SECOND])
    report = dict(settings=vars(args))
    if args.native:
        base, delta = native(n, stars, args.order, args.degree, args.adjoint)
        report.update(native=base, correction=delta)

    # Compare at identical camera nodes when checking JAX. Reference-only
    # runs independently subdivide the panels to test path integration.
    def solve(point):
        return reference(point, n, stars, args.order, degree=args.degree, splits=1 if args.native else 4)

    start = perf_counter()
    value, residual = solve(POINT)
    slopes = np.stack([(solve(POINT + h)[0] - solve(POINT - h)[0]) / (2 * args.step)
                       for h in args.step * np.eye(4)])
    report.update(reference_s=perf_counter() - start, value=value.tolist(),
                  derivatives=slopes.tolist(), residual=residual)
    if args.native:
        np.testing.assert_allclose(base["value"], value[[4, 0]], rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(base["derivatives"], slopes[:, [4, 0]], rtol=3e-6, atol=2e-9)
        np.testing.assert_allclose(delta["value"], value[2] - value[1], rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(delta["derivatives"], slopes[:, 2] - slopes[:, 1], rtol=3e-6, atol=2e-9)
    report["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
