"""SI column checks for weak radio lines sharing a dust window."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, prepare_line_catalogs, render_forward


REST, A, C, H, K = 1.667359e9, 7.663e-11, 299792458., 6.62607015e-34, 1.380649e-23
SIGMA = REST * 100 / C
FIELD = np.array([2., 3., 4.]) * 1e-9


def reference(scale, dust):
    # Integrate two orthogonal normal modes of a homogeneous LTE column.
    x = np.arange(-3., 4.)
    nu = REST - x * SIGMA
    source = 2 * H * nu**3 / C**2 / np.expm1(H * nu / (K * 10.))
    bx, by, bz = FIELD / np.linalg.norm(FIELD)
    shift = 9.81e9 * np.linalg.norm(FIELD) / SIGMA
    pi, red, blue = [np.exp(-.5 * (x - d)**2) for d in (0., shift, -shift)]
    mean = (red + blue) / 2
    delta = (pi - mean) / 2
    strength = scale * 1e3 / (np.sqrt(2 * np.pi) * SIGMA)
    tau = strength * (mean + (1 - bz**2) * delta) + dust
    pol = strength * np.stack(((bx**2 - by**2) * delta, 2 * bx * by * delta, bz * (blue - red) / 2), axis=1)
    split = np.linalg.norm(pol, axis=1)
    plus, minus = [-source * np.expm1(-t) for t in (tau + split, tau - split)]
    triplet = np.column_stack(((plus + minus) / 2, pol * ((plus - minus) / (2 * split))[:, None]))
    # Equal upper/lower populations give spontaneous emission with zero line opacity.
    emitted = H * REST * A * 1e16 * scale * pi / (4 * np.pi * np.sqrt(2 * np.pi) * SIGMA)
    scalar = emitted if not dust else (source + emitted / dust) * -np.expm1(-dust)
    return np.column_stack((scalar, triplet))


@pytest.mark.parametrize("length,dust,x64", [
    (1e15, 0., False), (1e16, 0., False), (1e17, 0., False), (1e17, .2, False), (1e17, .2, True),
])
def test_radio_columns(tmp_path, length, dust, x64):
    with jax.enable_x64(x64):
        _check_columns(tmp_path, length, dust)


def _check_columns(tmp_path, length, dust):
    gas = tmp_path / "gas.dat"
    gas.write_text(f"OH\n17\n2\n1 0 5\n2 {REST/(100*C)} 5\n1\n3 2 1 {A} {REST/1e9}\n")
    line = dict(temperature_k=10., background_temperature_k=0., dust_kappa_i_m2_kg=dust / .01)
    precision = "float64" if jax.config.x64_enabled else "float32"
    cfg = config_from_mapping({
        "input": {"cell_size_m": length},
        "dust": {"temperature_k": 10., "kappa_i_m2_kg": .01},
        "lines": {"mol": dict(line, catalog=str(gas), mode="populations", transitions=[3],
                              micro_sigma_m_s=np.sqrt(100**2 - K * 10 / (17 * 1.66053906892e-27)))},
        "zeeman": dict(line, rest_frequency_hz=REST, coefficient_hz_per_t=9.81e9,
                       sigma_velocity_m_s=100., integrated_extinction_hz_m2_kg=1e5),
        "observation": dict(los_axis="-z", line_channels=7, line_velocity_min_m_s=-300.,
                            line_velocity_max_m_s=300., output_contrast=True, dust_frequencies_hz=[REST]),
        "run": {"precision": precision},
    })
    catalogs = prepare_line_catalogs(cfg)

    @jax.jit
    def render(p):
        scale = jnp.exp(p)
        fields = dict(density=np.full((1, 1, 1), .01 / length), velocity=np.zeros((1, 1, 1, 3)),
                      magnetic_field=FIELD, mol_populations_m3=jnp.ones((1, 1, 1, 2)) * (1e16 / length) * scale)
        out = render_forward(cfg, fields, line_catalogs=catalogs,
                             parameters={"zeeman": {"integrated_extinction_hz_m2_kg": 1e5 * scale}})
        return jnp.stack([jnp.column_stack((out["line_mol_" + key].reshape(7, 4)[:, 0],
                                            out["zeeman_" + key].reshape(7, 4)))
                          for key in ("iquv", "contrast_iquv")])

    zero = jnp.asarray(0., dtype=precision)
    y, tangent = jax.jvp(render, (zero,), (jnp.ones_like(zero),))
    assert y.dtype == np.dtype(precision)
    h = 1e-4
    fd = (reference(np.exp(h), dust) - reference(np.exp(-h), dust)) / (2 * h)
    for value, expected in ((y, reference(1., dust)), (tangent, fd)):
        error = np.max(abs(np.asarray(value) - expected), axis=(0, 1))
        relative = error / np.max(abs(expected), axis=0)
        print(precision, length, dust, error, relative)
        assert np.all(relative < (2e-5 if precision == "float32" else 1e-7))
    probe = np.sign(fd) / np.max(abs(fd), axis=0)
    adj = jax.grad(lambda p: (render(p)[0] * probe).sum())(zero)
    np.testing.assert_allclose(adj, (fd * probe).sum(), rtol=2e-5)


def test_zero_radio_segments():
    from jaxpolrt.coupled import render_lte_pair

    # A padded segment followed by a vacuum must transmit the boundary.
    with jax.enable_x64(False):
        lengths = jnp.array([0., 1e17])
        matrix = jnp.array([1e-15, 0.])[:, None, None] * jnp.eye(4)
        incident = jnp.array([2e-21, 1e-24, -2e-24, 3e-24])
        dust = (jnp.array([1e-15, 0.]), 12., 1., FIELD, .2, .01)
        absolute, contrast = render_lte_pair(matrix, REST, 10., lengths, incident, continuum=dust)
        np.testing.assert_array_equal(absolute, incident)
        np.testing.assert_array_equal(contrast, 0.)


def test_fp32_scalar_lte_absolute_column(tmp_path):
    gas = tmp_path / "gas.dat"
    gas.write_text(f"OH\n17\n2\n1 0 5\n2 {REST/(100*C)} 5\n1\n3 2 1 {A} {REST/1e9}\n")
    length = 1e19
    x = H * REST / (K * 10)
    lower_column = .01 * 1e-10 / (2.8 * 1.6735575e-27) / (1 + np.exp(-x))
    tau = A * (C / REST)**2 * lower_column * -np.expm1(-x) / (8 * np.pi * np.sqrt(2 * np.pi) * SIGMA)
    expected = 2 * H * REST**3 / C**2 / np.expm1(x) * -np.expm1(-tau)
    with jax.enable_x64(False):
        fields = dict(density=np.full((1, 1, 1), .01 / length), velocity=np.zeros((1, 1, 1, 3)))
        for direct in (False, True):
            cfg = config_from_mapping({
                "input": {"cell_size_m": length},
                "lines": {"mol": dict(mode="lte", catalog=str(gas), transitions=[3], abundance_per_h2=1e-10,
                                      temperature_k=10., background_temperature_k=0.,
                                      micro_sigma_m_s=np.sqrt(100**2 - K * 10 / (17 * 1.66053906892e-27)))},
                "observation": dict(los_axis="-z", line_channels=3, line_velocity_min_m_s=-100.,
                                    line_velocity_max_m_s=100., output_contrast=direct),
                "run": {"precision": "float32"},
            })
            out = render_forward(cfg, fields, line_catalogs=prepare_line_catalogs(cfg))
            np.testing.assert_allclose(out["line_mol_iquv"].reshape(3, 4)[1, 0], expected, rtol=2e-6)
