"""Homogeneous cube control for the oblique aligned-star regression.

The independent solver uses translation invariance inside a convex box.
One convolution includes every scattering path from cell centre to boundary.
It is specific to uniform optical tensors and a cold cloud with no bath.
"""

import argparse
import json
import resource
import time

import numpy as np
from scipy.integrate import lebedev_rule
from scipy.spatial.transform import Rotation


N = np.array([2., 1., 3.]) / np.sqrt(14)
SKY = np.array([[3., 0., -2.], [-2., 13., -3.]]) / np.sqrt([[13], [182]])
STAR = .5 - .95 * N + .13 * SKY[0]
ABS = np.diag([.18, .61, .32])
PHASE = np.diag([.7, -.6, .2])
CHANNEL = np.diag([.86, .31 + .25j, -.23 + .51j])
POINT = np.array([.41, 1., 1.])
EYE = np.eye(3)


def rule(order, rotate=False):
    xyz, weight = lebedev_rule(order)
    if np.min(weight) <= 0:
        raise ValueError("use a positive-weight Lebedev rule")
    rays = xyz.T
    if rotate:
        rays = Rotation.from_euler("xy", [.37, .61]).apply(rays)
    return rays, weight / (4 * np.pi)


def adjoint(a):
    return a.conj().swapaxes(-1, -2)


def transmit(g, ray, length):
    """Transverse Jones exponential from the two-dimensional characteristic polynomial."""
    p = EYE - ray[..., :, None] * ray[..., None, :]
    a = (p @ g @ p) * np.asarray(length)[..., None, None]
    t = np.trace(a, axis1=-2, axis2=-1)[..., None, None] / 2
    b = a - t * p
    z = np.sqrt(np.trace(b @ b, axis1=-2, axis2=-1)[..., None, None] / 2)
    return np.exp(t) * (np.cosh(z) * p + np.sinc(1j * z / np.pi) * b)


def stokes(coherency):
    j = SKY @ coherency @ SKY.T
    return np.array([j.trace().real, (j[0, 0] - j[1, 1]).real, 2 * j[0, 1].real, -2 * j[0, 1].imag])


def segments(n, ray):
    # Distances upstream from a target centre. Integrate to the last
    # possible source cell. Zero padding handles earlier exits.
    c = np.abs(ray[ray != 0])
    faces = ((np.arange(n) + .5) / (n * c[:, None])).ravel()
    return np.unique(np.r_[0., faces[faces <= (n - .5) / (n * max(c))]])


def samples(edges, degree):
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    half = np.diff(edges)[:, None] / 2
    return edges[:-1, None] + half * (1 + nodes), half * weights


def kernel(n, g, channel, rays, weights, degree):
    # C-order vectorization: vec(A J A*) = (A kron conj(A)) vec(J).
    # Complex FFTs preserve all nine world tensor entries independently.
    k = np.zeros((2 * n,) * 3 + (9, 9), complex)
    for ray, weight in zip(rays, weights, strict=True):
        edges = segments(n, ray)
        dist, ds = samples(edges, degree)
        a = transmit(g, ray, dist) @ channel
        block = np.einsum("sqia,sqjb,sq->sijab", a, a.conj(), 1.5 * weight * ds)
        offsets = np.rint(n * ((edges[1:] + edges[:-1]) / 2)[:, None] * ray).astype(int)
        np.add.at(k, tuple(offsets.T), block.reshape(-1, 9, 9))
    return np.fft.fftn(k, axes=(0, 1, 2))


def scatter(direct, operator):
    n = len(direct)
    rhs = direct.reshape(n, n, n, 9)
    current = rhs
    for _ in range(80):
        modes = np.fft.fftn(current, s=(2 * n,) * 3, axes=(0, 1, 2))
        response = np.einsum("...ij,...j->...i", operator, modes)
        updated = rhs + np.fft.ifftn(response, axes=(0, 1, 2))[:n, :n, :n]
        residual = abs(updated - current).max() / abs(rhs).max()
        if residual < 1e-12:
            return updated.reshape(direct.shape), residual
        current = updated
    raise RuntimeError("scattering iteration failed")


def camera_samples(n, degree):
    # Central camera ray traced backwards from the high-z face.
    length = 1 / N[2]
    exit_point = .5 + N * length / 2
    cuts = ((exit_point[:, None] - np.arange(1, n) / n) / N[:, None]).ravel()
    edges = np.unique(np.r_[0., cuts[(cuts > 0) & (cuts < length)], length])
    dist, ds = samples(edges, degree)
    x = exit_point - dist[..., None] * N
    cells = np.floor(n * x).astype(int)
    return dist, ds, x, cells


def first_order_delta(n, degree):
    """JAX camera-only experiment. Replace only starlight scattered once."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import expm

    dist, ds, x, cells = camera_samples(n, degree)
    centres = (cells + .5) / n

    def correction(point):
        angle, scale, light = point
        c, s = jnp.cos(angle), jnp.sin(angle)
        frame = jnp.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        channel = scale * frame @ CHANNEL @ frame.T
        generator = frame @ (-.5 * ABS + 1j * PHASE) @ frame.T - .5 * channel.conj().T @ channel

        def stellar_moment(location):
            offset = location - STAR
            r = jnp.linalg.norm(offset)
            ray = offset / r
            p = EYE - jnp.outer(ray, ray)
            a = expm((location[2] / ray[2]) * p @ generator @ p) @ p
            return light * (a @ a.conj().T) / (8 * jnp.pi * r**2)

        def integrand(distance, sample, centre):
            delta = stellar_moment(sample) - stellar_moment(centre)
            a = expm(distance * SKY @ generator @ SKY.T) @ SKY @ channel
            return 1.5 * a @ delta @ a.conj().T

        values = jax.vmap(integrand)(dist.ravel(), x.reshape(-1, 3), centres.reshape(-1, 3))
        j = jnp.einsum("s,sij->ij", ds.ravel(), values)
        return jnp.array([j.trace().real, (j[0, 0] - j[1, 1]).real, 2 * j[0, 1].real, -2 * j[0, 1].imag])

    return correction


def reference(point, n, rays, weights, degree=8):
    angle, amplitude, light = point
    frame = Rotation.from_rotvec([0., 0., angle]).as_matrix()
    channel = amplitude * frame @ CHANNEL @ frame.T
    g = frame @ (-.5 * ABS + 1j * PHASE) @ frame.T - .5 * adjoint(channel) @ channel

    def star(x):
        # Every point in the cube sees the star through its low-z face.
        offset = x - STAR
        r = np.linalg.norm(offset, axis=-1)
        ray = offset / r[..., None]
        a = transmit(g, ray, x[..., 2] / ray[..., 2])
        return light * (a @ adjoint(a)) / (8 * np.pi * r[..., None, None]**2)

    grid = (np.indices((n,) * 3).transpose(1, 2, 3, 0) + .5) / n
    incident = star(grid)
    mean, residual = scatter(incident, kernel(n, g, channel, rays, weights, degree))
    dist, ds, x, indices = camera_samples(n, degree)
    cells = tuple(indices.transpose(2, 0, 1))
    a = transmit(g, N, dist) @ channel

    def camera(source):
        return stokes(np.einsum("sq,sqij->ij", 1.5 * ds, a @ source @ adjoint(a)))

    direct = transmit(g, N, 1 / N[2])
    # Only the first scattering order uses the known continuous stellar
    # illumination. All later orders retain the original volume solution.
    first = camera(incident[cells])
    multiple = camera((mean - incident)[cells])
    exact_first = camera(star(x))
    return np.stack([stokes(light * direct @ adjoint(direct) / 2), first + multiple,
                     first, exact_first, exact_first + multiple]), residual


def native(n, rays, weights, degree):
    """Run the configured public solver with one synchronized JVP per call."""
    import jax
    import jax.numpy as jnp

    from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_forward_illumination, render_forward

    if not jax.config.x64_enabled:
        raise ValueError("set JAX_ENABLE_X64=1 for the production comparison")
    config = config_from_mapping({
        "input": {"cell_size_m": 1. / n},
        "illumination": {"phase_function": "aligned_dipole", "frequencies_hz": [1e12],
                         "temperature_k": 0., "ray_batch_size": 128, "directions": rays.tolist(),
                         "weights_sr": (4 * np.pi * weights).tolist()},
        "observation": {"oblique": {"los_direction": [-2, -1, -3], "sky_up": [0, 1, 0],
                                    "image_shape": [1, 1], "pixel_size_m": 1., "subpixels": 1}},
        "run": {"precision": "float64"},
    })

    def fields(p):
        angle, scale, light = p
        c, s = jnp.cos(angle), jnp.sin(angle)
        return dict(
            density=jnp.ones((n,) * 3),
            illumination_absorption_tensor_m2_kg=ABS,
            illumination_retardance_tensor_rad_m2_kg=PHASE,
            illumination_scattering_jones_real_sqrt_m2_kg=scale * CHANNEL.real[None],
            illumination_scattering_jones_imag_sqrt_m2_kg=scale * CHANNEL.imag[None],
            illumination_grain_frame=jnp.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]),
            illumination_source_positions_m=STAR[None],
            illumination_source_luminosity_w_hz=jnp.array([[4 * np.pi * light]]),
        )

    camera = prepare_forward_camera(config, fields(POINT))
    geometry = prepare_forward_illumination(config, fields(POINT), camera=camera)

    def observe(p):
        result = render_forward(config, fields(p), illumination=geometry, camera=camera)
        maps = jnp.stack([result["illumination_" + key + "_iquv"].ravel() for key in ("direct", "diffuse")])
        return maps, (result["illumination_converged"], result["illumination_relative_residual"])

    def measure(function):
        start = time.perf_counter()
        fn = jax.jit(lambda p, d: jax.jvp(function, (p,), (d,), has_aux=True)).lower(POINT, EYE[0]).compile()
        compile_s = time.perf_counter() - start
        timings, slopes = [], []
        for direction in (EYE[0], EYE[0], *EYE):
            start = time.perf_counter()
            value, slope, (ok, residual) = jax.block_until_ready(fn(POINT, direction))
            timings.append(time.perf_counter() - start)
            if not ok.all() or not np.isfinite([value, slope]).all():
                raise RuntimeError("invalid production solve or tangent")
            slopes.append(slope)
        return dict(compile_s=compile_s, first_s=timings[0], warm_s=timings[1:]), value, jnp.stack(slopes[-3:]), residual

    timing, images, derivatives, residual = measure(observe)
    delta = first_order_delta(n, degree)
    extra, change, tangent, _ = measure(lambda p: (delta(p), (jnp.array(True), jnp.array(0.))))
    return dict(backend=jax.default_backend(), jax=jax.__version__, timing=timing, delta_timing=extra,
                residual=float(residual[0]), images=images.tolist(), derivatives=derivatives.tolist(),
                corrected=(images[1] + change).tolist(), corrected_derivatives=(derivatives[:, 1] + tangent).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--order", type=int, default=7, help="Lebedev polynomial order")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--degree", type=int, default=8, help="Gauss points per segment")
    parser.add_argument("--step", type=float, default=1e-4)
    parser.add_argument("--native", action="store_true", help="also compare render_forward JVPs")
    args = parser.parse_args()
    if not 1 <= args.grid <= 32 or args.degree < 1 or not 0 < args.step < 1:
        parser.error("use 1..32 cells per axis, positive degree and 0 < step < 1")
    rays, weights = rule(args.order, args.rotate)
    result = dict(settings=vars(args), directions=len(rays), numpy=np.__version__)
    if args.native:
        result["native"] = native(args.grid, rays, weights, args.degree)
    start = time.perf_counter()

    def solve(point):
        return reference(point, args.grid, rays, weights, args.degree)

    image, residual = solve(POINT)
    result.update(reference_s=time.perf_counter() - start, residual=residual, images=image.tolist())
    derivatives = []
    for step in args.step * EYE:
        derivatives.append((solve(POINT + step)[0] - solve(POINT - step)[0]) / (2 * args.step))
    result["derivatives"] = np.asarray(derivatives).tolist()
    if args.native:
        np.testing.assert_allclose(result["native"]["images"], image[:2], rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(result["native"]["derivatives"], np.array(derivatives)[:, :2],
                                   rtol=2e-6, atol=1e-9)
        np.testing.assert_allclose(result["native"]["corrected"], image[4], rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(result["native"]["corrected_derivatives"], np.array(derivatives)[:, 4],
                                   rtol=2e-6, atol=1e-9)
    result["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
