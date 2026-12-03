import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, render_forward, render_zeeman_triplet, zeeman_triplet_coefficients
from jaxpolrt.dust import integrate_optically_thin
from jaxpolrt.zeeman import weak_zeeman_emissivity


def test_normalized_gaussian_and_weak_field_spectral_derivative():
    center = 1.665e9
    sigma = 10000.0
    emission = 2.3
    field = 45.0
    coefficient = 3.0
    frequencies = center + sigma * jnp.linspace(-7, 7, 1401)

    result = weak_zeeman_emissivity(frequencies, center, sigma, emission, field, coefficient)
    intensity, q, u, circular = np.asarray(result).T
    offset = (np.asarray(frequencies) - center) / sigma
    expected_intensity = emission * np.exp(-0.5 * offset**2) / (np.sqrt(2 * np.pi) * sigma)
    expected_circular = -coefficient * field * offset * expected_intensity / sigma

    np.testing.assert_allclose(intensity, expected_intensity, rtol=1e-13)
    np.testing.assert_allclose(circular, expected_circular, rtol=1e-13)
    np.testing.assert_array_equal(q, 0.0)
    np.testing.assert_array_equal(u, 0.0)
    np.testing.assert_allclose(
        intensity.sum() * (frequencies[1] - frequencies[0]), emission, rtol=1e-11
    )
    np.testing.assert_allclose(circular, -circular[::-1], rtol=1e-13, atol=1e-20)
    assert np.all(intensity >= np.abs(circular))

    sample = center + sigma * jnp.array([-2.0, -0.25, 0.25, 2.0])
    plus = sample + 2.0
    minus = sample - 2.0

    def intensity_at(frequency):
        return weak_zeeman_emissivity(frequency, center, sigma, emission, 0.0, coefficient)[..., 0]

    derivative = (intensity_at(plus) - intensity_at(minus)) / (plus - minus)
    actual_v = weak_zeeman_emissivity(sample, center, sigma, emission, field, coefficient)[..., 3]
    np.testing.assert_allclose(actual_v, coefficient * field * derivative, rtol=2e-8)


def test_field_reversal_and_derivative_at_zero_field():
    coefficient = 2.8
    center = 1.665e9
    sigma = 12000.0
    frequency = center - sigma
    emission = 3.4

    def stokes(field):
        return weak_zeeman_emissivity(frequency, center, sigma, emission, field, coefficient)

    forward = stokes(30.0)
    backward = stokes(-30.0)
    np.testing.assert_array_equal(forward[:3], backward[:3])
    np.testing.assert_array_equal(forward[3], -backward[3])
    assert forward[3] > 0.0
    assert stokes(0.0)[3] == 0.0

    expected_dv_db = coefficient * np.exp(-0.5) * emission / (sigma**2 * np.sqrt(2 * np.pi))
    gradient = jax.jit(jax.jacrev(stokes))(0.0)
    np.testing.assert_allclose(gradient, [0.0, 0.0, 0.0, expected_dv_db], rtol=1e-13)


def test_velocity_components_mix_with_frequency_dependent_field_weights():
    sigma = 8000.0
    centers = jnp.array([1.665e9, 1.665e9 + 4 * sigma])
    frequencies = centers + sigma * jnp.array([-1.0, 1.0])
    emission = jnp.array([1.6, 2.9])
    lengths = jnp.array([0.8, 0.4])
    fields = jnp.array([20.0, -35.0])
    coefficient = 2.8

    @jax.jit
    def spectrum(b_los):
        local = weak_zeeman_emissivity(
            frequencies[:, None], centers, sigma, emission, b_los, coefficient
        )
        return integrate_optically_thin(local, lengths)

    result = spectrum(fields)
    offset = (np.asarray(frequencies)[:, None] - np.asarray(centers)) / sigma
    profile = np.exp(-0.5 * offset**2) / (np.sqrt(2 * np.pi) * sigma)
    contributions = np.asarray(emission * lengths) * profile
    derivative = -offset * contributions / sigma
    expected_i = contributions.sum(axis=-1)
    expected_v = coefficient * (derivative @ np.asarray(fields))

    np.testing.assert_allclose(result[:, 0], expected_i, rtol=1e-13)
    np.testing.assert_allclose(result[:, 3], expected_v, rtol=1e-13)
    np.testing.assert_allclose(
        jax.jacrev(spectrum)(fields)[:, 3, :], coefficient * derivative, rtol=1e-13
    )
    effective_fields = result[:, 3] / (coefficient * derivative.sum(axis=-1))
    np.testing.assert_allclose(effective_fields, fields, atol=0.01)


def _blackbody(frequency, temperature):
    planck, boltzmann, speed_of_light = 6.62607015e-34, 1.380649e-23, 299792458.0
    exponent = planck * frequency / (boltzmann * temperature)
    return (2 * planck / speed_of_light**2) * frequency**3 / np.expm1(exponent)


def _gaussian(offset, sigma):
    return np.exp(-0.5 * (offset / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


@pytest.mark.parametrize("reference_tau, field_sign", [(1e-4, 1), (1.2, 1), (8.0, -1)])
def test_longitudinal_sigma_modes_transfer(reference_tau, field_sign):
    center, sigma, coefficient, length = 1.665e9, 6000.0, 2300.0, 1.4
    offset = sigma * np.array([-2.0, -0.45, 0.0, 0.7, 2.1])
    frequencies = center + offset
    temperature = 14.0
    blackbody = _blackbody(frequencies, temperature)
    incident = np.array([0.37, -0.06, 0.11, -0.13])
    bz = 1.8 * field_sign
    extinction = reference_tau / (length * _gaussian(0.0, sigma))

    tau_right = extinction * length * _gaussian(offset + coefficient * bz, sigma)
    tau_left = extinction * length * _gaussian(offset - coefficient * bz, sigma)
    right = (incident[0] + incident[3]) * np.exp(-tau_right) - np.expm1(-tau_right)
    left = (incident[0] - incident[3]) * np.exp(-tau_left) - np.expm1(-tau_left)
    attenuation = np.exp(-0.5 * (tau_right + tau_left))
    expected = np.stack((
        0.5 * (right + left), incident[1] * attenuation,
        incident[2] * attenuation, 0.5 * (right - left),
    ), axis=-1)

    actual = render_zeeman_triplet(
        frequencies[:, None], center, sigma, extinction, np.array([0, 0, bz]),
        coefficient, temperature, length, stokes_in=blackbody[:, None] * incident,
    )

    np.testing.assert_allclose(actual / blackbody[:, None], expected, rtol=2e-12, atol=2e-13)


@pytest.mark.parametrize("angle", [0.0, np.pi / 4])
def test_transverse_triplet_selects_pi_polarization_in_the_sky_plane(angle):
    center, sigma, coefficient, length = 1.665e9, 5500.0, 4400.0, 2.0
    field_strength = 1.6
    offset = sigma * np.array([-1.4, 0.0, 1.4])
    frequencies = center + offset
    temperature = 8.0
    blackbody = _blackbody(frequencies, temperature)
    extinction = 2.7 / (length * _gaussian(0.0, sigma))
    field = field_strength * np.array([np.cos(angle), np.sin(angle), 0.0])

    shift = coefficient * field_strength
    tau_pi = extinction * length * _gaussian(offset, sigma)
    tau_sigma = 0.5 * extinction * length * (
        _gaussian(offset + shift, sigma) + _gaussian(offset - shift, sigma)
    )
    parallel, perpendicular = -np.expm1(-tau_pi), -np.expm1(-tau_sigma)
    linear = 0.5 * (parallel - perpendicular)
    expected = np.stack((
        0.5 * (parallel + perpendicular), linear * np.cos(2 * angle),
        linear * np.sin(2 * angle), np.zeros_like(linear),
    ), axis=-1)

    actual = render_zeeman_triplet(
        frequencies[:, None], center, sigma, extinction, field, coefficient, temperature, length,
    )

    np.testing.assert_allclose(actual / blackbody[:, None], expected, rtol=2e-12, atol=2e-13)


def test_oblique_triplet_lte_equilibrium_and_zero_temperature_opacity():
    center, sigma, frequency, coefficient = 1.665e9, 4200.0, 1.665002e9, -5100.0
    extinction, temperature, length = 3e4, 16.0, 1.2
    fields = np.array([[0.5, -0.9, 0.7], [1.1, 0.3, -0.8]])
    magnitude = np.linalg.norm(fields, axis=-1)
    x, y, z = (fields / magnitude[:, None]).T
    shift = coefficient * magnitude
    pi = _gaussian(frequency - center, sigma)
    right = _gaussian(frequency - center + shift, sigma)
    left = _gaussian(frequency - center - shift, sigma)
    sigma_mean = 0.5 * (right + left)
    eta = 0.5 * extinction * np.stack((
        pi * (1 - z**2) + sigma_mean * (1 + z**2),
        (pi - sigma_mean) * (x**2 - y**2),
        (pi - sigma_mean) * 2 * x * y,
        (right - left) * z,
    ), axis=-1)

    matrix, source = zeeman_triplet_coefficients(
        frequency, center, sigma, extinction, fields, coefficient, np.array([temperature, 0.0])
    )

    np.testing.assert_allclose(matrix[:, 0, :], eta, rtol=2e-13)
    np.testing.assert_allclose(matrix[:, :, 0], eta, rtol=2e-13)
    expected_polarized_block = eta[:, :1, None] * np.eye(3)
    np.testing.assert_allclose(matrix[:, 1:, 1:], expected_polarized_block, rtol=2e-13)
    assert np.all(eta[:, 0] >= np.linalg.norm(eta[:, 1:], axis=-1))

    blackbody = _blackbody(frequency, temperature)
    np.testing.assert_allclose(source[0] / blackbody, eta[0], rtol=2e-13)
    np.testing.assert_array_equal(source[1], np.zeros(4))
    equilibrium = np.array([blackbody, 0.0, 0.0, 0.0])
    output = jax.jit(render_zeeman_triplet)(
        frequency, center, sigma, extinction, fields, coefficient, temperature,
        length, stokes_in=equilibrium,
    )
    np.testing.assert_allclose(output / blackbody, equilibrium / blackbody, atol=3e-13)


def test_triplet_zero_field_derivative_matches_weak_field_limit():
    center, sigma, coefficient, length = 1.665e9, 6200.0, 3300.0, 1.4
    frequency, temperature = center - sigma, 15.0
    extinction = 2.4 / (length * _gaussian(0.0, sigma))
    blackbody = _blackbody(frequency, temperature)
    incident = 0.16 * blackbody

    def source(field):
        _, j = zeeman_triplet_coefficients(
            frequency, center, sigma, extinction, field, coefficient, temperature,
        )
        return j / blackbody

    def observation(field):
        return render_zeeman_triplet(
            frequency, center, sigma, extinction, field, coefficient, temperature,
            length, stokes_in=jnp.array([incident, 0.0, 0.0, 0.0]),
        ) / blackbody

    def weak(field):
        return weak_zeeman_emissivity(
            frequency, center, sigma, extinction, field, coefficient,
        )[3]

    zero_field = jnp.zeros(3)
    d_eta_v_d_bz = jax.grad(weak)(0.0)
    source_derivative = np.zeros((4, 3))
    source_derivative[3, 2] = d_eta_v_d_bz
    np.testing.assert_allclose(jax.jit(jax.jacrev(source))(zero_field), source_derivative, atol=2e-13)

    tau = extinction * length * _gaussian(frequency - center, sigma)
    observation_derivative = source_derivative * (1 - incident / blackbody) * length * np.exp(-tau)
    np.testing.assert_allclose(
        jax.jit(jax.jacfwd(observation))(zero_field), observation_derivative, atol=2e-13,
    )

    # For very small splitting, subtracting the nominally equal sigma
    # profiles directly would lose precision before extracting Stokes V.
    tiny_bz = 1e-10 * sigma / coefficient
    positive = source(jnp.array([0.0, 0.0, tiny_bz]))[3]
    negative = source(jnp.array([0.0, 0.0, -tiny_bz]))[3]
    np.testing.assert_allclose(positive / tiny_bz, d_eta_v_d_bz, rtol=2e-10)
    np.testing.assert_allclose(negative, -positive, rtol=2e-13)


def test_thick_cold_foreground_self_absorbs_and_order_matters():
    center, broad_sigma, coefficient = 1.665e9, 6000.0, 1700.0
    frequencies = center + broad_sigma * np.array([-1.5, 0.0, 1.5])
    centers = np.array([center - 500.0, center + 300.0])
    sigmas = broad_sigma * np.array([1.0, 0.45])
    temperature = np.array([35.0, 4.0])
    fields = np.array([[0.0, 0.0, 0.6], [0.0, 0.0, -0.5]])
    lengths = np.array([0.9, 1.3])
    extinction = np.array([4.0, 7.0]) / (lengths * _gaussian(0.0, sigmas))
    offset = frequencies[:, None] - centers
    tau_right = extinction * lengths * _gaussian(offset + coefficient * fields[:, 2], sigmas)
    tau_left = extinction * lengths * _gaussian(offset - coefficient * fields[:, 2], sigmas)
    blackbody = _blackbody(frequencies[:, None], temperature)

    def reference(order):
        right = np.zeros(frequencies.shape)
        left = np.zeros_like(right)
        for index in order:
            right = right * np.exp(-tau_right[:, index]) - blackbody[:, index] * np.expm1(-tau_right[:, index])
            left = left * np.exp(-tau_left[:, index]) - blackbody[:, index] * np.expm1(-tau_left[:, index])
        return np.stack((0.5 * (right + left), np.zeros_like(right),
                         np.zeros_like(right), 0.5 * (right - left)), axis=-1)

    @jax.jit
    def render(scale, order):
        ordered_centers, ordered_sigmas, ordered_extinction = (
            jnp.asarray(value)[order] for value in (centers, sigmas, extinction)
        )
        ordered_fields, ordered_temperature, ordered_lengths = (
            jnp.asarray(value)[order] for value in (fields, temperature, lengths)
        )
        return render_zeeman_triplet(
            frequencies[:, None], ordered_centers, ordered_sigmas, scale * ordered_extinction,
            ordered_fields, coefficient, ordered_temperature, ordered_lengths,
        )

    forward_order, reverse_order = np.array([0, 1]), np.array([1, 0])
    forward = render(1.0, forward_order)
    reverse = render(1.0, reverse_order)
    normalization = blackbody[:, :1]
    np.testing.assert_allclose(forward / normalization, reference(forward_order) / normalization, atol=2e-13)
    np.testing.assert_allclose(reverse / normalization, reference(reverse_order) / normalization, atol=2e-13)
    assert forward[1, 0] < 0.3 * min(forward[0, 0], forward[2, 0])
    assert reverse[1, 0] > 5 * forward[1, 0]

    step = 1e-5
    derivative = jax.jacfwd(render, argnums=0)(1.0, forward_order)
    difference = (render(1.0 + step, forward_order) - render(1.0 - step, forward_order)) / (2 * step)
    np.testing.assert_allclose(derivative / normalization, difference / normalization, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("tau", [1e6, 1e10])
def test_separated_circular_modes_keep_weak_response_at_large_peak_depth(tau):
    rest, sigma, temperature = 1.667359e9, 450.0, 21.0
    coefficient, field_unit = 450.0 / 1e-8, 1e-8
    coordinate = np.linspace(4.502, 4.498, 5)
    width_m_s = sigma * 299792458.0 / rest
    incoming_modes = np.array([0.59, 0.27])
    incident = np.array([incoming_modes.mean(), 0.0, 0.0, (incoming_modes[0] - incoming_modes[1]) / 2])
    config = config_from_mapping({
        "input": {"cell_size_m": 1.0},
        "zeeman": {
            "rest_frequency_hz": rest, "coefficient_hz_per_t": -coefficient,
            "sigma_velocity_m_s": width_m_s,
            "integrated_extinction_hz_m2_kg": tau * np.sqrt(2 * np.pi) * sigma,
            "temperature_k": temperature, "background_temperature_k": 0.0,
        },
        "observation": {
            "los_axis": "-z", "output_contrast": True,
            "line_velocity_min_m_s": float(-coordinate[0] * width_m_s),
            "line_velocity_max_m_s": float(-coordinate[-1] * width_m_s), "line_channels": 5,
        },
    })
    source = _blackbody(rest, temperature)
    channel_source = _blackbody(rest + sigma * coordinate, temperature)

    @jax.jit
    def direct(splitting):
        return render_zeeman_triplet(
            rest, None, sigma, np.array([tau]) * np.sqrt(2 * np.pi) * sigma,
            jnp.stack((0.0, 0.0, splitting * field_unit)), coefficient, temperature, 1.0,
            detuning_hz=coordinate[:, None] * sigma, stokes_in=incident * source,
        ) / source

    @jax.jit
    def contrast(splitting):
        products = render_forward(config, {
            "density": jnp.ones((1, 1, 1)), "velocity": jnp.zeros(3),
            "magnetic_field": jnp.stack((0.0, 0.0, splitting * field_unit)),
        })
        return products["zeeman_contrast_iquv"][:, 0, 0] / channel_source[:, None]

    def stokes(modes):
        return np.column_stack((modes.mean(axis=1), np.zeros((5, 2)), (modes[:, 0] - modes[:, 1]) / 2))

    modal_coordinate = coordinate[:, None] + np.array([1.0, -1.0]) * 4.5
    modal_depth = tau * np.exp(-0.5 * modal_coordinate**2)
    depth_derivative = -modal_depth * modal_coordinate * np.array([1.0, -1.0])
    for model, incoming in ((direct, incoming_modes), (contrast, np.zeros(2))):
        exact = stokes(incoming - (1 - incoming) * np.expm1(-modal_depth))
        response = stokes((1 - incoming) * np.exp(-modal_depth) * depth_derivative)
        actual, tangent = jax.jvp(model, (4.5,), (1.0,))
        cotangent = response / np.linalg.norm(response)
        adjoint = jax.vjp(model, 4.5)[1](cotangent)[0]
        np.testing.assert_allclose(actual, exact, rtol=0, atol=3e-12)
        assert np.linalg.norm(response) > 1e-12
        assert np.linalg.norm(tangent - response) / np.linalg.norm(response) < 3e-8
        np.testing.assert_allclose(adjoint, np.vdot(response, cotangent), rtol=3e-8)
