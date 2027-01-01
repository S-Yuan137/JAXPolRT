"""Finite-depth illumination checks with independent geometric and thermal references."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import (
    blackbody_spectral_luminosity,
    cell_center_ray_paths,
    point_source_flux,
    point_source_mean_intensity,
    prepare_point_source_paths,
    solve_dust_equilibrium,
)


_C = 299792458.0
_H = 6.62607015e-34
_K = 1.380649e-23


def _segment_box_lengths(sources, centres, lower_faces, spacing):
    """Clip each finite source-to-target segment to each voxel independently."""
    start = sources[:, None, None, :]
    delta = centres[None, :, None, :] - start
    lower = lower_faces[None, None, :, :]
    upper = lower + spacing
    # A parallel coordinate imposes no constraint on the segment if it
    # lies inside the cell. Otherwise give its interval zero overlap.
    parallel = delta == 0
    inside = (start >= lower) & (start <= upper)
    safe_delta = np.where(parallel, 1, delta)
    a, b = (lower - start) / safe_delta, (upper - start) / safe_delta
    enter = np.where(parallel, np.where(inside, 0, 1), np.minimum(a, b))
    leave = np.where(parallel, np.where(inside, 1, 0), np.maximum(a, b))
    overlap = np.clip(np.minimum(leave.min(axis=-1), 1) - np.maximum(enter.max(axis=-1), 0), 0, 1)
    return overlap * np.linalg.norm(delta[..., 0, :], axis=-1)[..., None]


def test_internal_and_external_stars_in_a_nonuniform_cloud():
    shape = (3, 2, 1)
    spacing = np.array([3e13, 4e13, 5e13])
    origin = np.array([-1e14, 2e13, -4e13])
    lower_faces = origin + np.indices(shape).reshape(3, -1).T * spacing
    centres = lower_faces + spacing / 2
    # A small cluster contains one embedded star and two external stars
    # on opposite sides of the cloud. Two spectra use different opacities.
    sources = origin + np.array([[-1.2, 0.7, 2], [1.3, 0.2, 0.6], [4, 1.7, -0.9]]) * spacing
    paths = prepare_point_source_paths(shape, spacing, sources, grid_origin_m=origin)
    # The first two stars specify temperatures and radii. The third has
    # a tabulated spectrum on the same spectral channels.
    frequency = np.array([[1.7e14], [4.8e14]])
    radius = np.array([5.4e8, 2.1e9])
    temperature = np.array([4600., 5700.])
    tabulated = 1e10 * np.array([[1.6], [0.9]])
    blackbody = (8 * np.pi**2 * _H / _C**2) * frequency**3 * radius**2 / np.expm1(
        _H * frequency / (_K * temperature)
    )
    luminosity = np.concatenate((blackbody, tabulated), axis=1)
    modeled_luminosity = jnp.concatenate((
        blackbody_spectral_luminosity(frequency[:, 0], temperature, radius), tabulated,
    ), axis=1)
    extinction = 1e-14 * np.array([[0.3, 0.8, 2.1, 1.4, 0.1, 0.7], [1.1, 0.7, 3.2, 0.6, 0.2, 1.5]])
    extinction = extinction.reshape((2, *shape))
    direction_to_cell = centres[None] - sources[:, None]
    distance = np.linalg.norm(direction_to_cell, axis=-1)
    geometry = _segment_box_lengths(sources, centres, lower_faces, spacing)
    optical_depth = np.einsum("sij,fj->fsi", geometry, extinction.reshape(2, -1))
    flux = luminosity[..., None] * np.exp(-optical_depth) / (4 * np.pi * distance**2)
    mean = flux.sum(axis=1) / (4 * np.pi)
    assert optical_depth.max() > 1.5
    np.testing.assert_allclose(paths.distance_m.reshape(distance.shape), distance, rtol=2e-15)
    np.testing.assert_allclose(
        paths.directions.reshape(direction_to_cell.shape), direction_to_cell / distance[..., None], atol=2e-15,
    )

    @jax.jit
    def illuminate(source_luminosity, extinction_m_inv):
        return point_source_mean_intensity(source_luminosity, extinction_m_inv, paths)

    actual_flux = point_source_flux(modeled_luminosity, extinction, paths)
    np.testing.assert_allclose(actual_flux.reshape(flux.shape), flux, rtol=8e-14)
    np.testing.assert_allclose(illuminate(luminosity, extinction).reshape(mean.shape), mean, rtol=8e-14)

    d_luminosity = 0.1 * luminosity * np.array([[2.1, -0.5, 0.34], [-1.0, 0.4, 0.3]])
    d_extinction = 0.17 * extinction * np.cos(np.arange(12).reshape(extinction.shape))
    d_tau = np.einsum("sij,fj->fsi", geometry, d_extinction.reshape(2, -1))
    d_flux = flux * (d_luminosity[..., None] / luminosity[..., None] - d_tau)
    expected = d_flux.sum(axis=1) / (4 * np.pi)
    _, tangent = jax.jvp(illuminate, (luminosity, extinction), (d_luminosity, d_extinction))
    np.testing.assert_allclose(tangent.reshape(expected.shape), expected, rtol=2e-12)
    probe = jnp.linspace(-0.7, 1.9, expected.size).reshape((2, *shape))
    _, transpose = jax.vjp(illuminate, luminosity, extinction)
    adjoint_luminosity, adjoint_extinction = transpose(probe)
    response = jnp.vdot(adjoint_luminosity, d_luminosity) + jnp.vdot(adjoint_extinction, d_extinction)
    np.testing.assert_allclose(response, np.vdot(probe, expected.reshape(probe.shape)), rtol=2e-12)


def test_anisotropic_boundary_in_a_finite_depth_rectangular_cell():
    frequency = 1.4e12
    opacity, density = 8., 1.6e-14
    spacing = np.array([1.2e13, 2e13, 0.8e13])
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.array([0.19, 0.16, 0.15, 0.19, 0.16, 0.15])
    paths = cell_center_ray_paths((1, 1, 1), spacing, directions)
    tau = opacity * density * np.tile(spacing / 2, 2)
    escaping_weights = weights * np.exp(-tau)
    escaping_weights /= escaping_weights.sum()
    prefactor = 2 * _H * frequency**3 / _C**2
    photon_temperature = _H * frequency / _K
    scale = prefactor / np.expm1(photon_temperature / 30.)
    incident = scale * np.array([1.73, 0.04, 0., 0.18, 0.21, 0.11])
    direction = scale * np.array([0.17, -0.03, 0.12, 0.12, -0.09, 0.08])
    # The only voxel has a constant LTE source B. Along each quadrature
    # ray J_i = B(1-exp(-tau_i)) + I_i exp(-tau_i). Summing J_i and
    # setting J=B gives a weighted mean of the incident intensities.
    mean = escaping_weights @ incident
    temperature = photon_temperature / np.log1p(prefactor / mean)
    mean_slope = escaping_weights @ direction
    d_planck_d_temperature = photon_temperature / temperature**2 * mean * (1 + mean / prefactor)
    temperature_slope = mean_slope / d_planck_d_temperature

    @jax.jit
    def equilibrium(parameter):
        return solve_dust_equilibrium(
            [frequency], [0.4e12], [opacity], jnp.full((1, 1, 1), density),
            weights, paths, (incident + parameter * direction)[None, :],
            initial_temperature_k=20., tolerance=2e-11,
        )

    solution, tangent = jax.jvp(equilibrium, (0.,), (1.,))
    assert bool(solution.converged)
    np.testing.assert_allclose(solution.temperature_k, temperature, rtol=3e-10)
    np.testing.assert_allclose(solution.mean_intensity, mean, rtol=3e-10)
    np.testing.assert_allclose(tangent.temperature_k, temperature_slope, rtol=3e-9)
    np.testing.assert_allclose(tangent.mean_intensity, mean_slope, rtol=3e-9)
    adjoint = jax.grad(lambda p: equilibrium(p).temperature_k.sum())(0.)
    np.testing.assert_allclose(adjoint, temperature_slope, rtol=3e-9)


def test_direct_heating_to_polarized_dust():
    """Absorption only. Direct starlight deposits heat once, outside the diffuse solve."""
    from scipy.linalg import expm
    from scipy.optimize import root
    from jaxpolrt import config_from_mapping, render_forward

    shape = (2, 2, 2)
    x, y, z = np.indices(shape)
    dx = 1e14
    density = (2 + x + .5 * y + .7 * z) * 1e-16
    field = np.stack((1 + x - z, .3 + y + z, .5 + .1 * x), axis=-1) * 1e-8
    nu = np.array([.6, 1.5, 3.]) * 1e12
    widths = np.array([.5, 1., 1.2]) * 1e12
    opacity = np.array([5., 15., 35.])
    luminosity = np.array([.3, 1., .4]) * 1e16
    star = dx * np.array([[-1., .3, .8]])
    directions = np.vstack((np.eye(3), -np.eye(3))).astype(int)
    weights = np.tile([.2, .17, .13], 2)

    def blackbody(t):
        return (2 * _H / _C**2) * nu**3 / np.expm1((_H / _K) * nu / t)

    incident = blackbody(13.)[:, None] * np.array([1., .4, .7, .2, .3, .6])
    # Clip the star segments independently and integrate each diffuse
    # ordinate from its upstream face to the target half-cell.
    lower = np.indices(shape).reshape(3, -1).T * dx
    centres = lower + dx / 2
    lengths = _segment_box_lengths(star, centres, lower, dx)[0]
    distance = np.linalg.norm(centres - star, axis=1)
    tau = opacity[:, None] * (lengths @ density.ravel())
    flux = luminosity[:, None] * np.exp(-tau) / (4 * np.pi * distance**2)
    heat = ((widths * opacity) @ flux).reshape(shape) + .01
    quadrature = 4 * np.pi * widths * opacity

    def balance(temperature):
        source = blackbody(temperature.reshape(*shape, 1))
        mean = np.zeros_like(source)
        for target in np.ndindex(shape):
            for i, direction in enumerate(directions):
                upstream = np.array(target) - direction
                intensity = incident[:, i]
                if np.all((upstream >= 0) & (upstream < shape)):
                    cell = tuple(upstream)
                    intensity = intensity + (source[cell] - intensity) * -np.expm1(-opacity * density[cell] * dx)
                absorbed = -np.expm1(-opacity * density[target] * dx / 2)
                mean[target] += weights[i] * (intensity + (source[target] - intensity) * absorbed)
        return ((source - mean) @ quadrature - heat).ravel()

    solved = root(balance, np.full(density.size, 20.), tol=1e-11)
    assert solved.success and np.max(abs(solved.fun) / heat.ravel()) < 1e-9
    temperature = solved.x.reshape(shape)
    # Native -z camera, photon +z. Advance I,Q,U in front of a dark sky.
    stokes = np.zeros(3)
    for k in range(shape[2]):
        cell = (1, 0, k)
        bx, by, _ = field[cell] / np.linalg.norm(field[cell])
        q, u = .2 * (by**2 - bx**2), -.4 * bx * by
        matrix = np.array([[1., q, u], [q, 1., 0.], [u, 0., 1.]])
        source = np.array([blackbody(temperature[cell])[1], 0., 0.])
        stokes = source + expm(-dx * density[cell] * opacity[1] * matrix) @ (stokes - source)

    paths = cell_center_ray_paths(shape, dx, directions)
    direct = prepare_point_source_paths(shape, dx, star)
    config = config_from_mapping({
        "input": {"cell_size_m": dx},
        "dust": {"alignment": 1., "kappa_i_m2_kg": 15., "kappa_p_m2_kg": 3.},
        "observation": {"los_axis": "-z", "dust_frequencies_hz": [nu[1]]},
    })

    def observe(p, *, linear_tolerance=2e-12):
        # The perturbed column lies outside the observed camera pixel.
        rho = density * (1 + p[0] * ((x == 0) & (y == 0)))
        kappa = opacity * (1 + p[1] * jnp.array([.2, .6, 1.]))
        direct_mean = point_source_mean_intensity(
            luminosity[:, None] * (1 + p[2]), kappa[:, None, None, None] * rho, direct,
        )
        deposited = 4 * jnp.pi * jnp.einsum("f,fxyz->xyz", widths * kappa, direct_mean) + .01 * (1 + p[3])
        result = solve_dust_equilibrium(
            nu, widths, kappa, rho, weights, paths, incident, heating_w_kg=deposited,
            tolerance=2e-12, linear_tolerance=linear_tolerance, frequency_batch_size=2,
        )
        image = render_forward(config, {
            "density": rho, "dust_temperature_k": result.temperature_k, "magnetic_field": field,
        }, parameters={"dust": {"kappa_i_m2_kg": kappa[1], "kappa_p_m2_kg": .2 * kappa[1]}})
        pixel = image["dust_iquv"][0, 1, 0] / stokes[0]
        return jnp.concatenate((result.temperature_k.ravel(), pixel)), result

    zero = jnp.zeros(4)
    run = jax.jit(observe)
    values, eq = run(zero)
    assert eq.converged and values[-1] == 0
    np.testing.assert_allclose(eq.temperature_k, temperature, rtol=2e-10)
    np.testing.assert_allclose(eq.net_cooling_w_kg, heat, rtol=2e-10)
    np.testing.assert_allclose(values[-4:-1], stokes / stokes[0], rtol=2e-10)

    def physical(p):
        return observe(p)[0][:-1]

    tangent = jax.jit(lambda d: jax.jvp(physical, (zero,), (d,))[1])
    probe = jnp.sin(jnp.arange(density.size + 3) + .5)
    adjoint = jax.jit(jax.grad(lambda p: physical(p) @ probe))(zero)
    for d in np.eye(4):
        response = tangent(d)
        np.testing.assert_allclose(response @ probe, adjoint @ d, rtol=2e-9)
        assert np.min(abs(response[-3:])) > 1e-6
        for h in (.0005, .00025):
            left, a = run(-h * d)
            right, b = run(h * d)
            assert a.converged and b.converged
            estimate = (right[:-1] - left[:-1]) / (2 * h)
            np.testing.assert_allclose(estimate, response, rtol=12 * h**2)

    # The temperature solve still succeeds when the requested implicit
    # residual is below roundoff. Test a camera-only pullback so a bad
    # temperature cotangent cannot hide a detached image.
    def unresolved(p):
        products, state = observe(p, linear_tolerance=1e-24)
        return products[-4:-1], state.converged

    image, slope, ok = jax.jit(lambda p: jax.jvp(unresolved, (p,), (jnp.ones_like(p),), has_aux=True))(zero)
    assert ok and np.isnan(slope).all()
    np.testing.assert_allclose(image, values[-4:-1], rtol=2e-10)
    gradient = jax.jit(jax.grad(lambda p: unresolved(p)[0][0]))(zero)
    assert np.isnan(gradient).all()
