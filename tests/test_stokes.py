import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import formal_solve, propagate_cell, propagation_matrix, rotate_stokes


@pytest.mark.parametrize("opacity", [0.0, 1e-12, 0.7, 100.0])
def test_scalar_absorption_and_emission_slab(opacity):
    ds = 1.4
    stokes_in = jnp.array([1.5, 0.2, -0.1, 0.3])
    emission = jnp.array([0.9, -0.2, 0.05, 0.1])
    optical_depth = opacity * ds
    source_integral = ds if opacity == 0.0 else -np.expm1(-optical_depth) / opacity
    expected = np.exp(-optical_depth) * stokes_in + source_integral * emission

    result = propagate_cell(opacity * jnp.eye(4), emission, ds, stokes_in)

    np.testing.assert_allclose(result, expected, rtol=2e-12, atol=3e-13)


def test_bright_source_in_transparent_cell_and_its_gradients():
    matrix = jnp.zeros((4, 4))
    emission = jnp.array([1.2e10, 2.0e9, -3.0e9, 1.0e9])
    ds = 2.4
    stokes_in = jnp.array([1.5, 0.2, -0.1, 0.3])
    weights = jnp.array([0.7, -0.4, 0.09, 0.1])

    def observable(local_emission, length):
        return weights @ propagate_cell(matrix, local_emission, length, stokes_in)

    result = propagate_cell(matrix, emission, ds, stokes_in)
    grad_emission, grad_length = jax.grad(observable, argnums=(0, 1))(emission, ds)

    np.testing.assert_allclose(result, stokes_in + ds * emission, rtol=2e-12)
    np.testing.assert_allclose(grad_emission, ds * weights, rtol=2e-12)
    np.testing.assert_allclose(grad_length, weights @ emission, rtol=2e-12)


def test_zero_length_and_subdivision_of_a_constant_cell():
    matrix = propagation_matrix(
        jnp.array([0.4, 0.1, -0.05, 0.02]), jnp.array([0.2, 0.3, -0.4])
    )
    emission = jnp.array([0.8, 0.06, -0.12, 0.02])
    stokes_in = jnp.array([1.3, -0.3, 0.1, 0.1])
    ds = jnp.array([0.0, 0.6, 0.8])

    np.testing.assert_array_equal(propagate_cell(matrix, emission, 0.0, stokes_in), stokes_in)
    np.testing.assert_allclose(
        formal_solve(jnp.tile(matrix, (3, 1, 1)), jnp.tile(emission, (3, 1)), ds, stokes_in),
        propagate_cell(matrix, emission, ds.sum(), stokes_in),
        rtol=2e-12,
        atol=3e-13,
    )


def test_dichroic_slab_attenuates_linear_modes_independently():
    eta_i = 0.7
    eta_q = 0.25
    ds = 1.3
    stokes_in = jnp.array([1.4, 0.2, -0.15, 0.25])
    matrix = propagation_matrix(jnp.array([eta_i, eta_q, 0.0, 0.0]), jnp.zeros(3))
    plus_mode = (stokes_in[0] + stokes_in[1]) * np.exp(-(eta_i + eta_q) * ds)
    minus_mode = (stokes_in[0] - stokes_in[1]) * np.exp(-(eta_i - eta_q) * ds)
    expected = np.array(
        [
            (plus_mode + minus_mode) / 2,
            (plus_mode - minus_mode) / 2,
            stokes_in[2] * np.exp(-eta_i * ds),
            stokes_in[3] * np.exp(-eta_i * ds),
        ]
    )

    result = propagate_cell(matrix, jnp.zeros(4), ds, stokes_in)

    np.testing.assert_allclose(result, expected, rtol=2e-12, atol=3e-13)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_dispersion_rotates_polarization_with_right_handed_sign(axis):
    rho = np.pi / 2 * jnp.eye(3)[axis]
    stokes_in = jnp.array([1.0, 0.0, 0.0, 0.0]).at[1 + (axis + 1) % 3].set(0.8)
    expected = jnp.array([1.0, 0.0, 0.0, 0.0]).at[1 + (axis + 2) % 3].set(0.8)

    result = propagate_cell(propagation_matrix(jnp.zeros(4), rho), jnp.zeros(4), 1.0, stokes_in)

    np.testing.assert_allclose(result, expected, rtol=2e-12, atol=3e-13)


@pytest.mark.smoke
def test_noncommuting_segments_follow_input_order():
    matrices = propagation_matrix(
        jnp.zeros(4), (np.pi / 2) * jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    )
    emission = jnp.zeros((2, 4))
    ds = jnp.ones(2)
    stokes_in = jnp.array([1.0, 0.8, 0.0, 0.0])

    np.testing.assert_allclose(
        formal_solve(matrices, emission, ds, stokes_in), [1.0, 0.0, 0.0, 0.8], atol=3e-13
    )
    np.testing.assert_allclose(
        formal_solve(matrices[::-1], emission, ds, stokes_in), [1.0, 0.0, 0.8, 0.0], atol=3e-13
    )


def _example_ray():
    eta = jnp.array([[0.6, 0.12, 0.03, -0.1], [0.9, 0.08, -0.15, 0.2]])
    rho = jnp.array([[0.15, -0.6, 0.3], [0.21, 0.11, -0.2]])
    emission = jnp.array([[0.5, 0.1, -0.02, -0.15], [0.9, -0.2, 0.25, 0.01]])
    ds = jnp.array([0.25, 0.8])
    stokes_in = jnp.array([1.2, -0.5, 0.1, 0.1])
    return propagation_matrix(eta, rho), emission, ds, stokes_in


def test_passive_rotation_covariance_of_the_ray():
    matrices, emission, ds, stokes_in = _example_ray()
    angle = 0.37
    cosine, sine = np.cos(2 * angle), np.sin(2 * angle)
    rotation = jnp.array(
        [[1, 0, 0, 0], [0, cosine, sine, 0], [0, -sine, cosine, 0], [0, 0, 0, 1]]
    )

    np.testing.assert_allclose(
        rotate_stokes(jnp.array([1.0, 1.0, 0.0, 0.0]), np.pi / 4),
        [1.0, 0.0, -1.0, 0.0],
        atol=3e-13,
    )
    rotated_result = formal_solve(
        rotation @ matrices @ rotation.T,
        rotate_stokes(emission, angle),
        ds,
        rotate_stokes(stokes_in, angle),
    )
    expected = rotate_stokes(formal_solve(matrices, emission, ds, stokes_in), angle)

    np.testing.assert_allclose(rotated_result, expected, rtol=2e-12, atol=3e-13)


def test_physical_stokes_cone():
    matrices, emission, ds, _ = _example_ray()
    fully_polarized_input = jnp.array([1.0, 0.6, 0.0, -0.8])
    intensity, *polarization = formal_solve(matrices, emission, ds, fully_polarized_input)

    assert intensity >= np.linalg.norm(polarization)


def test_ray_differential_matches_finite_difference_and_adjoint():
    inputs = _example_ray()
    direction = tuple(
        jnp.cos(jnp.arange(value.size, dtype=value.dtype)).reshape(value.shape)
        for value in inputs
    )
    cotangent = jnp.array([0.7, -0.4, 0.09, 0.1])
    epsilon = 1e-5
    solver = jax.jit(formal_solve)

    _, jvp = jax.jvp(solver, inputs, direction)
    plus = solver(*(value + epsilon * step for value, step in zip(inputs, direction)))
    minus = solver(*(value - epsilon * step for value, step in zip(inputs, direction)))
    _, pullback = jax.vjp(solver, *inputs)
    transpose_product = sum(
        jnp.vdot(gradient, step) for gradient, step in zip(pullback(cotangent), direction)
    )

    np.testing.assert_allclose(jvp, (plus - minus) / (2 * epsilon), rtol=5e-9, atol=2e-10)
    np.testing.assert_allclose(jnp.vdot(jvp, cotangent), transpose_product, atol=2e-12)


def test_masked_cells_do_not_affect_forward_or_reverse_propagation():
    matrices, emission, ds, stokes_in = _example_ray()

    def insert_nan(array):
        padded_shape = (1,) + array.shape[1:]
        return jnp.concatenate((array[:1], jnp.full(padded_shape, jnp.nan), array[1:]))

    padded_inputs = tuple(map(insert_nan, (matrices, emission, ds)))
    valid_mask = jnp.array([True, False, True])
    incident = jnp.stack((stokes_in, 2 * stokes_in))

    def unpadded_objective(matrices, emission, ds):
        return formal_solve(matrices, emission, ds, stokes_in).sum()

    def padded_objective(matrices, emission, ds):
        return formal_solve(matrices, emission, ds, stokes_in, valid_mask=valid_mask).sum()

    np.testing.assert_allclose(
        formal_solve(*padded_inputs, stokes_in, valid_mask=valid_mask),
        formal_solve(matrices, emission, ds, stokes_in),
        rtol=2e-12,
        atol=3e-13,
    )

    def solve_with_mask(matrices, emission, ds, stokes, mask):
        return formal_solve(matrices, emission, ds, stokes, valid_mask=mask)

    permutation = jnp.array([1, 0, 2])
    batched_inputs = tuple(jnp.stack((array, array[permutation])) for array in padded_inputs)
    masks = jnp.stack((valid_mask, valid_mask[permutation]))
    batched_solver = jax.jit(jax.vmap(solve_with_mask))
    expected_batch = jax.vmap(formal_solve, in_axes=(None, None, None, 0))(
        matrices, emission, ds, incident
    )
    np.testing.assert_allclose(
        batched_solver(*batched_inputs, incident, masks), expected_batch, rtol=2e-12, atol=3e-13
    )

    argnums = (0, 1, 2)
    padded_gradients = jax.grad(padded_objective, argnums=argnums)(*padded_inputs)
    unpadded_gradients = jax.grad(unpadded_objective, argnums=argnums)(matrices, emission, ds)

    for padded, unpadded in zip(padded_gradients, unpadded_gradients):
        np.testing.assert_array_equal(padded[1], jnp.zeros_like(padded[1]))
        np.testing.assert_allclose(padded[jnp.array([0, 2])], unpadded, rtol=2e-12, atol=3e-13)


def test_empty_ray_returns_its_incident_stokes_vector():
    stokes_in = jnp.array([1.0, 0.25, 0.3, -0.1])

    result = formal_solve(jnp.empty((0, 4, 4)), jnp.empty((0, 4)), jnp.empty(0), stokes_in)

    np.testing.assert_array_equal(result, stokes_in)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dispersive_series_and_mixed_lanes_match_ordered_exponentials(dtype):
    from scipy.linalg import expm, expm_frechet

    from jaxpolrt.dispersive import _formal_solve_lte_dispersive

    # A vanishing Jones invariant with a nonzero generator, zero splitting,
    # pure rotation and a thin wing. The final ray forces mixed evaluation.
    coefficients = np.array([
        [2., 1.2, 0., 0., 0., 1.2, 0.],
        [0.3, 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 0., .9],
        [1e-8, 2e-9, -3e-9, 0., 0., .3, 0.],
        [40., 0., 39.8, 0., .4, 0., .2],
    ])
    cells = np.stack((coefficients, np.broadcast_to([.7, .1, .2, .1, -.3, .1, .06], coefficients.shape)), 1)
    delta = np.random.default_rng(8).normal(size=cells.shape)*.03
    incident = np.array([1., .15, -.23, .31])
    source = np.array([.8, 2.])

    def matrix(row):
        i, q, u, v, a, b, c = row
        return np.array([[i, q, u, v], [q, i, c, -b], [u, -c, i, a], [v, b, -a, i]])

    expected, slopes = [], []
    for path, perturbation in zip(cells, delta, strict=True):
        state, tangent = incident, np.zeros(4)
        for row, drow, intensity in zip(path, perturbation, source, strict=True):
            eq = np.array([intensity, 0., 0., 0.])
            transfer = expm(-matrix(row))
            derivative = expm_frechet(-matrix(row), -matrix(drow), compute_expm=False)
            tangent = transfer @ tangent + derivative @ (state-eq)
            state = eq + transfer @ (state-eq)
        expected.append(state)
        slopes.append(tangent)

    def solve(x):
        return _formal_solve_lte_dispersive(
            x[..., :4], x[..., 4:], jnp.asarray(source, dtype), 1., jnp.asarray(incident, dtype),
        )

    tol = 5e-6 if dtype == jnp.float32 else 2e-12
    for count in (4, 5):
        x, dx = jnp.asarray(cells[:count], dtype), jnp.asarray(delta[:count], dtype)
        actual, dy = jax.jvp(solve, (x,), (dx,))
        np.testing.assert_allclose(actual, expected[:count], atol=tol, rtol=tol)
        np.testing.assert_allclose(dy, slopes[:count], atol=tol, rtol=tol)
        grad = jax.grad(lambda a: solve(a).sum())(x)
        np.testing.assert_allclose(jnp.sum(grad*dx), np.sum(slopes[:count]), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_affine_pair_ordered_tangent_and_adjoint(dtype):
    from scipy.integrate import solve_ivp

    from jaxpolrt.coupled import render_line_pair

    # Mixed doubling counts in a single block. Include a transparent
    # emitter, a zero path, and dispersion about nonparallel axes.
    lengths = np.array([[0., .1, 1.], [1., 6., .7], [.2, .3, 0.]])
    matrices = np.array([
        [[0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 0.]],
        [[2., .5, .2, 0.], [.5, 2., .7, 0.], [.2, -.7, 2., .1], [0., 0., -.1, 2.]],
        [[.2, 0., .1, 0.], [0., .2, 0., -.4], [.1, 0., .2, 0.], [0., .4, 0., .2]],
    ])
    rng = np.random.default_rng(31)
    sources = rng.normal(size=(3, 4, 2)) * .05
    initial = rng.normal(size=(4, 2))
    initial[:, 1] = 0.
    delta = rng.normal(size=matrices.shape) * .03
    dj = rng.normal(size=sources.shape) * .02
    expected = []
    for ray in lengths:
        state = np.stack([initial, np.zeros_like(initial)]).ravel()
        for i, ds in enumerate(ray):
            if not ds:
                continue

            def rhs(_, state, i=i):
                y, dy = state.reshape(2, 4, 2)
                return np.stack([sources[i] - matrices[i] @ y,
                                 dj[i] - delta[i] @ y - matrices[i] @ dy]).ravel()

            result = solve_ivp(rhs, (0., ds), state, method="DOP853", rtol=1e-13, atol=1e-15)
            assert result.success
            state = result.y[:, -1]
        expected.append(state.reshape(2, 4, 2))

    def render(p):
        k = jnp.asarray(matrices, dtype) + p*jnp.asarray(delta, dtype)
        j = jnp.asarray(sources, dtype) + p*jnp.asarray(dj, dtype)
        # Give the two sources separate homogeneous boundary conditions.
        pair = render_line_pair(k, j[..., 0], j[..., 1], 1., jnp.asarray(lengths, dtype),
                                jnp.asarray(initial[:, 0], dtype))
        return jnp.stack(pair, -1)

    p = jnp.array(0., dtype)
    y, dy = jax.jit(lambda x: jax.jvp(render, (x,), (jnp.ones_like(x),)))(p)
    w = jnp.asarray(rng.normal(size=y.shape), dtype)
    g = jax.jit(jax.grad(lambda x: jnp.sum(w * render(x))))(p)
    exact, tangent = np.swapaxes(expected, 0, 1)
    tol = 5e-6 if dtype == jnp.float32 else 2e-12
    np.testing.assert_allclose(y, exact, rtol=tol, atol=tol)
    np.testing.assert_allclose(dy, tangent, rtol=tol, atol=tol)
    np.testing.assert_allclose(g, np.sum(np.asarray(w)*tangent), rtol=tol, atol=tol)
