"""Signed response of ordered OH triplets and a fixed CATS column."""

import jax
import numpy as np

from examples.cats_data import CATS_CROP, CELL_LENGTH, load_crop
from jaxpolrt import config_from_mapping, render_forward, weak_zeeman_fit

C = 299792458.
NU = 1667359000.
SPLIT = 9.81e9
WIDTH = 95.
SIGMA = WIDTH * NU / C
KAPPA = 8e4
CHANNEL = np.linspace(-1200., 1200., 601)
OFFSET = -CHANNEL * NU / C
AREA = SIGMA * np.sqrt(2 * np.pi)


def camera():
    cfg = config_from_mapping({
        "input": {"cell_size_m": CELL_LENGTH},
        "zeeman": {
            "rest_frequency_hz": NU, "coefficient_hz_per_t": SPLIT,
            "sigma_velocity_m_s": WIDTH, "integrated_extinction_hz_m2_kg": KAPPA,
            "background_temperature_k": 2.725,
        },
        "observation": {
            "los_axis": "+z", "line_channels": len(CHANNEL), "output_contrast": True,
            "line_velocity_min_m_s": CHANNEL[0], "line_velocity_max_m_s": CHANNEL[-1],
        },
        "run": {"channel_batch_size": 32},
    })

    @jax.jit
    def render(rho, temperature, velocity, field, scale=1.):
        out = render_forward(cfg, {
            "density": rho[None, None], "gas_temperature_k": temperature[None, None],
            "velocity": velocity[None, None], "magnetic_field": field[None, None],
        }, parameters={"zeeman": {"integrated_extinction_hz_m2_kg": scale * KAPPA}})
        return (out["zeeman_contrast_iquv"][:, 0, 0], out["line_frequency_offset_hz"],
                out["zeeman_iquv"][:, 0, 0])

    return render


def planck(t):
    nu = NU + OFFSET
    h = 6.62607015e-34
    return 2 * h * nu**3 / C**2 / np.expm1(h * nu / (1.380649e-23 * t))


def ordered(tau, temperature, velocity, field_nt):
    """Exact I,V contrast for longitudinal fields, inputs nearest first."""
    modes = []
    for sign in (1, -1):
        intensity = 0.
        for depth, t, v, b in reversed(list(zip(tau, temperature, velocity, field_nt, strict=True))):
            x = ((v - CHANNEL) / WIDTH + sign * SPLIT * 1e-9 * b / SIGMA)
            loss = -np.expm1(-depth * np.exp(-0.5 * x**2))
            intensity = intensity + (planck(t) - planck(2.725) - intensity) * loss
        modes.append(intensity)
    return np.stack(((modes[0] + modes[1]) / 2, (modes[0] - modes[1]) / 2), axis=-1)


def compare(value, reference, tolerance):
    peak = np.max(np.abs(reference), axis=0)
    error = np.max(abs(np.asarray(value) - reference), axis=0) / peak
    assert np.all(error < tolerance), error
    return error


def diagnose(y):
    fit = weak_zeeman_fit(OFFSET, y, SPLIT)
    assert fit.valid
    i, v = np.asarray(y)[:, [0, 3]].T
    design = np.column_stack((np.gradient(i, OFFSET) * SPLIT * 1e-9, i))
    nt, leakage = np.linalg.lstsq(design, v, rcond=None)[0]
    np.testing.assert_allclose([fit.b_los_t * 1e9, fit.leakage], [nt, leakage], atol=1e-11)
    return float(nt), float(fit.residual_rms / np.sqrt(np.mean(v**2)))


def slabs():
    render = camera()
    z = np.array([0., 0., 1.])

    def native(p):
        tau, temp, velocity, field = p
        return render(tau * AREA / (KAPPA * CELL_LENGTH), temp,
                      velocity[:, None] * z, field[:, None] * z * 1e-9)

    p = np.array([[1., 1.], [5., 30.], [0., 0.], [1., .08]])
    moving = p.copy()
    moving[2, 0] = 95.
    cases = {"uniform": p.copy(), "same": p, "reversal": p.copy(),
             "swapped": p[:, ::-1], "moving": moving, "thin": p.copy()}
    cases["uniform"][3] = 1.
    cases["reversal"][3, 0] = -1.
    cases["thin"][0] *= .01
    for name, params in cases.items():
        y, offset, absolute = native(params)
        np.testing.assert_allclose(offset, OFFSET, atol=1e-10)
        ref = ordered(*params)
        err = compare(y[:, (0, 3)], ref, 2e-10)
        ref[:, 0] += planck(2.725)
        compare(absolute[:, (0, 3)], ref, 2e-10)
        field, residual = diagnose(y)
        print(name, "fit nT, relative residual, I/V errors", field, residual, err)
        if name == "uniform":
            assert abs(field - 1) < .005
        elif name == "same":
            assert field < 0 and residual > .1
        else:
            assert field > 0

    # Project the separate first-order circular responses on one common
    # zero-field derivative template, including the leakage column.
    weights = []
    for unit in np.eye(2):
        iv = ordered(*p[:3], 1j * 1e-20 * unit)
        signal = np.zeros((len(CHANNEL), 4))
        signal[:, 0] = iv[:, 0].real
        signal[:, 3] = iv[:, 1].imag / 1e-20
        weights.append(float(diagnose(signal)[0]))
    print("linear weights", weights, "prediction nT", weights @ p[3])
    assert weights[0] < 0 and abs(sum(weights) - 1) < .005
    vacuum = p.copy()
    vacuum[0] = 0
    dark = native(vacuum)[0]
    invalid = weak_zeeman_fit(OFFSET, dark, SPLIT)
    assert not invalid.valid and np.isnan(invalid.b_los_t)

    # The fixed unpolarized incident spectrum has zero parameter derivative.
    def iv_fn(x):
        return native(x)[2][:, (0, 3)]

    direction = np.array([[.2, -.1], [1., -2.], [15., -20.], [.3, -.2]])
    _, tangent = jax.jvp(iv_fn, (moving,), (direction,))
    exact = ordered(*(moving + 1j * 1e-20 * direction)).imag / 1e-20
    print("JVP", compare(tangent, exact, 2e-9))
    for h in (1e-3, 5e-4):
        fd = (ordered(*(moving + h * direction)) - ordered(*(moving - h * direction))) / (2 * h)
        print("FD", h, compare(tangent, fd, 1e-6))
    _, pull = jax.vjp(iv_fn, moving)
    for k in range(2):
        probe = np.zeros_like(exact)
        probe[:, k] = np.sin(CHANNEL / 120 + .5) / abs(exact[:, k]).max()
        grad = pull(probe)[0]
        ref = [np.sum(probe * ordered(*(moving + 1j * 1e-20 * d)).imag) / 1e-20
               for d in np.eye(8).reshape(8, 4, 2)]
        np.testing.assert_allclose(grad.ravel(), ref, rtol=1e-7, atol=1e-10)


def cats():
    density, magnetic, velocity = load_crop(CATS_CROP)
    rho, b, v = (a[7, 7] for a in (density, magnetic, velocity))
    temperature = np.full_like(rho, 10.)
    print("mass-weighted nT", np.average(b[:, 2], weights=rho) * 1e9)
    render = camera()

    def spectrum(scale):
        return render(rho, temperature, v, b, scale)[0][:, (0, 3)]

    for scale in (.1, 1., 10., 100.):
        full, offset, _ = render(rho, temperature, v, b, scale)
        np.testing.assert_allclose(offset, OFFSET, atol=1e-10)
        longitudinal, _, _ = render(rho, temperature, v, b * [0, 0, 1], scale)
        tau = rho * CELL_LENGTH * KAPPA * scale / AREA
        reference = ordered(tau, temperature, v[:, 2], b[:, 2] * 1e9)
        compare(longitudinal[:, (0, 3)], reference, 1e-9)
        peak = (tau * np.exp(-.5 * ((CHANNEL[:, None] - v[:, 2]) / WIDTH)**2)).sum(1).max()
        # Differentiate native I,V with respect to log opacity at the
        # actual vector field, before fitting any single-field template.
        _, tangent = jax.jvp(spectrum, (scale,), (scale,))
        h = 1e-4
        fd = (spectrum(scale * np.exp(h)) - spectrum(scale * np.exp(-h))) / (2 * h)
        error = compare(tangent, fd, 2e-7)
        actual, control = diagnose(full), diagnose(longitudinal)
        assert abs(actual[0] - control[0]) < 1e-5
        print("CATS", scale, peak, "full", actual, "longitudinal", control, "JVP-FD", error)


if __name__ == "__main__":
    if not jax.config.x64_enabled or not __debug__:
        raise RuntimeError("enable x64 and assertions")
    slabs()
    cats()
