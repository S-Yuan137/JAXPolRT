"""File-backed Zeeman camera regressions with prescribed non-LTE populations."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import load_config, prepare_forward_illumination, prepare_line_catalogs, render_forward
from jaxpolrt.workflow import main


_C = 299792458.0
_H = 6.62607015e-34
_K = 1.380649e-23
_AMU = 1.66053906892e-27
_MU_B = 9.2740100657e-24
_MASS_PER_H2 = 2.8 * 1.6735575e-27


@dataclass(frozen=True)
class _Transition:
    identifier: int
    upper: int
    lower: int
    frequency_hz: float
    einstein_a_s: float
    lande_upper: float
    lande_lower: float
    weights: tuple


# Compact spectroscopy excerpts retain the measured rest frequencies, A
# coefficients and component tables of the pinned POLARIS OH and CN files
# (revision 03280f5a555952bd5c6c3dcd7c881454ed637c24). Level indices are remapped.
_OH = (_Transition(
    3, 1, 0, 1.667359e9, 7.663e-11, 0.700973560462, 0.700973560462,
    ((0.4, 0.1, 0., 0.1, 0.4), (0.1, 0.15, 0.15, 0.1), (0.1, 0.15, 0.15, 0.1)),
),)
_CN = (
    _Transition(
        14, 3, 1, 113.488142e9, 6.734e-6, 0.4888888888888889, -2 / 3,
        ((0.5, 0.5), (0.375, 0.125), (0.125, 0.375)),
    ),
    _Transition(
        15, 2, 0, 113.490985e9, 1.192e-5, 0.4, 2 / 3,
        ((0.2, 0.3, 0.3, 0.2), (0.25, 0.15, 0.075, 0.025), (0.025, 0.075, 0.15, 0.25)),
    ),
)


def _write_catalogs(directory, species, mass_amu, wavenumber, weights, lines):
    gas, zeeman = directory / "gas.dat", directory / "splitting.dat"
    entries = [species, str(mass_amu), str(len(weights))]
    entries.extend(f"{i} {energy:.17g} {weight}" for i, (energy, weight) in enumerate(
        zip(wavenumber, weights, strict=True), 1,
    ))
    entries.append(str(len(lines)))
    entries.extend(f"{line.identifier} {line.upper + 1} {line.lower + 1} {line.einstein_a_s:.17g} "
                   f"{line.frequency_hz / 1e9:.17g}" for line in lines)
    gas.write_text("\n".join(entries) + "\n", encoding="utf-8")
    entries = [species, "9.7e-11", str(len(lines))]
    for line in lines:
        entries.extend(map(str, (line.identifier, line.lande_upper, line.lande_lower,
                                 weights[line.upper], weights[line.lower])))
        entries.extend(str(value) for group in line.weights for value in group)
    zeeman.write_text("\n".join(entries) + "\n", encoding="utf-8")


def _projected_dipoles(field):
    inclination = np.arctan2(np.hypot(*field[:2]), field[2])
    azimuth = np.arctan2(field[1], field[0])
    radial = np.array([np.cos(azimuth), np.sin(azimuth)])
    tangent = np.array([-np.sin(azimuth), np.cos(azimuth)])
    linear = np.sin(inclination) * radial
    circular = (np.cos(inclination) * radial + 1j * tangent) / np.sqrt(2)
    ex, ey = np.array([linear, circular, circular.conj()]).T
    xx, yy, xy = abs(ex)**2, abs(ey)**2, ex * ey.conj()
    return np.column_stack((xx + yy, xx - yy, 2 * xy.real, -2 * xy.imag)) / 2


def _component_shifts(line, degeneracy):
    upper = np.arange(degeneracy[line.upper]) - (degeneracy[line.upper] - 1) / 2
    lower = np.arange(degeneracy[line.lower]) - (degeneracy[line.lower] - 1) / 2
    pairs = [(m, n) for m in upper for n in lower]
    return tuple(np.array([(_MU_B / _H) * (line.lande_upper * m - line.lande_lower * n)
                           for m, n in pairs if m - n == branch]) for branch in (0, 1, -1))


def _reference_spectrum(lines, degeneracy, mass, temperature, velocity, field, population, micro, ds, channels, incident,
                        *, dust=None, lte=False):
    wofz = pytest.importorskip("scipy.special").wofz
    layers = []
    lengths = np.broadcast_to(ds, (len(temperature),))
    for i, (t, v, b, levels) in enumerate(zip(temperature, velocity, field, population, strict=True)):
        angle = _projected_dipoles(b)
        opacity = np.zeros((len(channels), 4), complex)
        emissivity = np.zeros((len(channels), 4))
        for line in lines:
            frequency = line.frequency_hz
            upper, lower = line.upper, line.lower
            sigma = (frequency / _C) * np.sqrt(_K * t / mass + micro**2)
            detuning = (lines[0].frequency_hz - frequency) - (
                lines[0].frequency_hz * channels + frequency * v
            ) / _C
            # The compact fixture contains only the selected decay rates.
            # Natural damping sums the decay out of both participating levels.
            damping = sum(other.einstein_a_s for other in lines if other.upper in (upper, lower)) / (4 * np.pi)
            strengths = (np.asarray(line.weights[i]) for i in (0, 2, 1))
            profile = []
            for shifts, weights in zip(_component_shifts(line, degeneracy), strengths, strict=True):
                argument = (detuning[:, None] - shifts * np.linalg.norm(b) + 1j * damping) / (np.sqrt(2) * sigma)
                profile.append((wofz(argument) @ (weights / weights.sum())) / (np.sqrt(2 * np.pi) * sigma))
            projected = np.column_stack(profile) @ angle
            extinction = line.einstein_a_s * (_C / frequency)**2 / (8 * np.pi) * (
                degeneracy[upper] / degeneracy[lower] * levels[lower] - levels[upper]
            )
            spontaneous = _H * frequency / (4 * np.pi) * line.einstein_a_s * levels[upper]
            opacity += extinction * projected
            if lte:
                nu = lines[0].frequency_hz * (1 - channels / _C)
                thermal = 2 * _H * nu**3 / (_C**2 * np.expm1(_H * nu / (_K * t)))
                spontaneous = extinction * thermal[:, None]
            emissivity += spontaneous * projected.real
        if dust is not None:
            opacity += dust[i][0]
            emissivity += dust[i][1]
        layers.append((lengths[i], opacity, emissivity))
    return _ordered_reference(layers, incident)


def _ordered_reference(layers, incident):
    expm = pytest.importorskip("scipy.linalg").expm
    intensity_scale = np.max(incident[:, 0])
    state = np.column_stack((incident / intensity_scale, np.ones(len(incident))))
    depth = []
    for ds, opacity, emissivity in layers:
        for channel, (vector, emission) in enumerate(zip(opacity, emissivity, strict=True)):
            eta_i, eta_q, eta_u, eta_v = vector.real
            rho_q, rho_u, rho_v = vector.imag[1:]
            matrix = np.array([
                [eta_i, eta_q, eta_u, eta_v], [eta_q, eta_i, rho_v, -rho_u],
                [eta_u, -rho_v, eta_i, rho_q], [eta_v, rho_u, -rho_q, eta_i],
            ])
            generator = np.zeros((5, 5))
            generator[:4, :4] = -ds * matrix
            generator[:4, 4] = ds * emission / intensity_scale
            state[channel] = expm(generator) @ state[channel]
        depth.append(ds * opacity[:, 0].real)
    return state[:, :4] * intensity_scale - incident, np.stack(depth)


@pytest.mark.parametrize("species", ["OH", "CN"])
def test_nlte_zeeman_populations_camera_and_tangent(tmp_path, species):
    temperature = np.array([10., 18., 8.])
    if species == "OH":
        mass, lines, degeneracy = 17, _OH, (5, 5)
        wavenumber = (0., lines[0].frequency_hz / (100 * _C))
        # Equal populations give exactly zero net extinction in the centre
        # cell. Spontaneous polarized emission is still present there.
        population = np.array([[2900., 2300.], [1100., 1100.], [2100., 1950.]])
        direction = np.array([[61., -23.], [71., 71.], [-15., 32.]])
        field_scale, ranges, micro, ds = 2e-8, (-430., 560.), 53., 1.8e14
        velocity = np.array([42., -93., 134.])
    else:
        mass, lines, degeneracy = 26, _CN, (4, 2, 6, 4)
        wavenumber = (0., 0.0007, 3.78565177, 3.78625049)
        population = np.array([[405., 360., 384., 230.], [351., 185., 279., 132.], [250., 176., 293., 207.]])
        direction = np.array([[9., -6., -4., 3.], [7., 3., -2., 5.], [-9., 11., 5., -3.]])
        field_scale, ranges, micro, ds = 2e-6, (-8300., 950.), 330., 8e14
        blend_velocity = _C * (lines[1].frequency_hz - lines[0].frequency_hz) / lines[0].frequency_hz
        velocity = np.array([35., blend_velocity - 52., 120.])

    _write_catalogs(tmp_path, species, mass, wavenumber, degeneracy, lines)
    field = field_scale * np.array([[0.9, 0.45, -1.1], [-1.0, 1.4, 0.77], [1.6, 0.31, 0.44]])
    xyz = np.zeros((3, 3))
    xyz[:, 2] = velocity
    channels = np.linspace(*ranges, 41)
    nu = lines[0].frequency_hz * (1 - channels / _C)
    background = 2 * _H * nu**3 / (_C**2 * np.expm1(_H * nu / (_K * 6.3)))
    incident = background[:, None] * np.array([1., 0.12, -0.10, 0.06])
    fields = {
        "density": np.full((1, 1, 3), 2e-16),
        "gas_temperature_k": temperature[None, None, :],
        "velocity": xyz[None, None, :, :],
        "magnetic_field": field[None, None, :, :],
        "mol_populations_m3": population[None, None, :, :],
        "mol_boundary_iquv": incident,
    }
    np.savez(tmp_path / "scene.npz", **fields)
    source = tmp_path / "scene.toml"
    source.write_text(f"""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = {ds}
[observation]
los_axis = "-z"
line_velocity_min_m_s = {ranges[0]}
line_velocity_max_m_s = {ranges[1]}
line_channels = {len(channels)}
output_contrast = true
[lines.mol]
mode = "zeeman_populations"
catalog = "gas.dat"
zeeman_catalog = "splitting.dat"
transitions = {[line.identifier for line in lines]}
micro_sigma_m_s = {micro}
[run]
channel_batch_size = 4
output = "result.npz"
""", encoding="utf-8")
    config = load_config(source, ("lines.mol.axial_depth_block=2",))
    catalogs = prepare_line_catalogs(config)

    prepared, = catalogs
    original = prepared.catalog.transitions[0].component_weights
    if species == "OH":
        assert original.shape == (3, 5)
        assert prepared.shifts_hz_t.shape == (1, 3, 1)
        np.testing.assert_array_equal(prepared.weights, 1.)
    else:
        np.testing.assert_array_equal(prepared.weights[0], original)
        np.testing.assert_array_equal(prepared.shifts_hz_t[0], prepared.catalog.transitions[0].component_shifts_hz_t)

    def reference(value):
        return _reference_spectrum(
            lines, degeneracy, mass * _AMU, temperature, velocity, field,
            population + value * direction, micro, ds, channels, incident,
        )

    expected, depth = reference(0.)
    peak = np.max(abs(expected), axis=0)
    assert np.all(peak > 0.) and np.max(depth.sum(axis=0)) > 1.
    if species == "OH":
        np.testing.assert_array_equal(depth[1], 0.)
    else:
        assert np.max(np.minimum(depth[0], depth[1])) > 0.2

    main(["forward", "--config", str(source)])
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["products"]["line_mol_iquv"]["axes"] == ["channel", "x", "y", "stokes"]
        np.testing.assert_allclose(archive["line_mol_contrast_iquv"][:, 0, 0] / peak,
                                   expected / peak, rtol=0., atol=2e-10)
        np.testing.assert_allclose(archive["line_mol_iquv"][:, 0, 0] / peak,
                                   (expected + incident) / peak, rtol=0., atol=2e-10)

    @jax.jit
    def native(value):
        values = {**fields, "mol_populations_m3": (population + value * direction)[None, None, :, :]}
        images = render_forward(config, values, line_catalogs=catalogs)
        return images["line_mol_contrast_iquv"][:, 0, 0] / peak

    replayed, tangent = jax.jvp(native, (0.,), (1.,))
    np.testing.assert_allclose(replayed, expected / peak, rtol=0., atol=2e-10)
    step = 2e-3
    below2, below, above, above2 = [reference(multiple * step)[0] for multiple in (-2., -1., 1., 2.)]
    derivative = (below2 - above2 + 8 * (above - below)) / (12 * step * peak)
    np.testing.assert_allclose(tangent, derivative, rtol=0., atol=4e-9)
    sensitivity = np.linspace(0.63, 1.27, len(channels))[:, None] * np.array([0.5, 0.2, -0.1, 0.4])
    _, transpose = jax.vjp(native, 0.)
    np.testing.assert_allclose(transpose(jnp.asarray(sensitivity))[0], np.sum(sensitivity * derivative),
                               rtol=0., atol=4e-8)

    if species == "OH":
        # At line centre, an independently constructed thermal population
        # gives exactly B_nu times the extinction. Away from centre the
        # established LTE path evaluates its source at the channel frequency.
        line = lines[0]
        t = 12.
        ratio = np.exp(-_H * line.frequency_hz / (_K * t))
        total = 4e-8 * fields["density"] / _MASS_PER_H2
        lower = total / (1 + ratio)
        thermal = np.stack((lower, ratio * lower), axis=-1)
        thermal_fields = {**fields, "mol_populations_m3": thermal, "gas_temperature_k": t}
        compare_config = load_config(source, overrides=(
            "observation.line_velocity_min_m_s=-400.0", "observation.line_velocity_max_m_s=400.0",
        ))
        lte_config = load_config(source, overrides=(
            "observation.line_velocity_min_m_s=-400.0", "observation.line_velocity_max_m_s=400.0",
            'lines.mol.mode="zeeman"', "lines.mol.abundance_per_h2=4e-8",
        ))
        given = render_forward(compare_config, thermal_fields, line_catalogs=prepare_line_catalogs(compare_config))
        lte = render_forward(lte_config, thermal_fields, line_catalogs=prepare_line_catalogs(lte_config))
        given, lte = (products["line_mol_contrast_iquv"][:, 0, 0] for products in (given, lte))
        scale = np.max(abs(lte), axis=0)
        np.testing.assert_allclose(given[len(channels) // 2] / scale, lte[len(channels) // 2] / scale,
                                   rtol=0., atol=2e-12)
        np.testing.assert_allclose(given / scale, lte / scale, rtol=0., atol=3e-6)


def test_illuminated_oh_local_populations_and_stokes(tmp_path):
    brentq = pytest.importorskip("scipy.optimize").brentq
    line = _OH[0]
    nu, einstein_a = line.frequency_hz, line.einstein_a_s
    energy = _H * nu / _K
    _write_catalogs(tmp_path, "OH", 17, (0., nu / (100 * _C)), (5, 5), (line,))
    collision_coefficient = 3.0e-18
    with (tmp_path / "gas.dat").open("a", encoding="utf-8") as stream:
        stream.write(f"1\n1 H2\n1\n1\n10\n1 2 1 {collision_coefficient * 1e6:.17g}\n")

    ds, escape, abundance, micro = 2e14, 2.5e14, 1.5e-5, 42.
    density = np.array([1.8e-18, 3.7e-18])
    kinetic = np.array([9., 13.])
    velocity = np.array([-44., 93.])
    magnetic = np.array([[1.3, 0.6, 0.8], [-0.4, 1.2, -1.2]]) * 2e-8
    xyz = np.zeros((2, 3))
    xyz[:, 2] = velocity
    fields = {
        "density": density[None, None, :], "gas_temperature_k": kinetic[None, None, :],
        "velocity": xyz[None, None, :, :], "magnetic_field": magnetic[None, None, :, :],
    }
    np.savez(tmp_path / "scene.npz", **fields)
    bands = np.array([nu - 5e7, nu + 8e7])
    luminosity = np.array([3.6e9, 2.5e9])
    opacity = np.array([600., 1800.])
    radius = ds * np.array([1.3, 2.3])
    columns = ds * np.array([density[0] / 2, density[0] + density[1] / 2])
    config_path = tmp_path / "forward.toml"
    config_path.write_text(f"""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = {ds}
[illumination]
frequencies_hz = {bands.tolist()}
kappa_abs_m2_kg = {opacity.tolist()}
[illumination.sources.lamp]
position_m = {[ds / 2, ds / 2, -0.8 * ds]}
spectral_luminosity_w_hz = {luminosity.tolist()}
[lines.oh]
mode = "zeeman_escape_probability"
catalog = "gas.dat"
zeeman_catalog = "splitting.dat"
transitions = [3]
levels = 2
abundance_per_h2 = {abundance}
micro_sigma_m_s = {micro}
escape_length_m = {escape}
collider_fractions = {{ "1" = 1.0 }}
excitation_radiation = "illumination"
background_temperature_k = 3.4
[observation]
los_axis = "-z"
line_velocity_min_m_s = -350.0
line_velocity_max_m_s = 350.0
line_channels = 31
output_contrast = true
[run]
channel_batch_size = 4
output = "result.npz"
""", encoding="utf-8")
    nominal = 1.2
    override = f"illumination.sources.lamp.spectral_luminosity_w_hz={(nominal * luminosity).tolist()}"
    config = load_config(config_path, (override, "lines.oh.axial_depth_block=1"))
    catalogs = prepare_line_catalogs(config)
    paths = prepare_forward_illumination(config, fields)

    channels = np.linspace(-350., 350., 31)
    frequency = nu * (1 - channels / _C)
    incident = 2 * _H * frequency**3 / (_C**2 * np.expm1(_H * frequency / (_K * 3.4)))
    stokes_in = np.column_stack((incident, np.zeros((incident.size, 3))))
    width = np.sqrt(_K * kinetic / (17 * _AMU) + micro**2)
    hydrogen = density / _MASS_PER_H2
    molecules = hydrogen * abundance
    depth_factor = einstein_a * (_C / nu)**3 * molecules * escape / (8 * np.pi * np.sqrt(2 * np.pi) * width)
    band_mean = luminosity[:, None] * np.exp(-opacity[:, None] * columns) / (16 * np.pi**2 * radius**2)

    def reference(scale):
        intensity = scale * np.array([np.interp(nu, bands, band_mean[:, cell]) for cell in range(2)])
        photon = intensity / (2 * _H * nu**3 / _C**2)
        upper = []
        for occupation, down, t, factor in zip(photon, hydrogen * collision_coefficient, kinetic, depth_factor, strict=True):
            def imbalance(fraction):
                tau = factor * (1 - 2 * fraction)
                beta = -np.expm1(-tau) / tau if tau != 0 else 1.
                return ((1 - fraction) * (down * np.exp(-energy / t) + beta * einstein_a * occupation)
                        - fraction * (down + beta * einstein_a * (1 + occupation)))

            upper.append(brentq(imbalance, 0., 0.5, xtol=5e-16))
        fractions = np.column_stack((1 - np.asarray(upper), upper))
        spectrum, depth = _reference_spectrum(
            (line,), (5, 5), 17 * _AMU, kinetic, velocity, magnetic,
            fractions * molecules[:, None], micro, ds, channels, stokes_in,
        )
        return intensity, fractions, spectrum, depth

    intensity, fractions, spectrum, depth = reference(nominal)
    assert depth.sum(axis=0).max() > 1.
    scale = np.max(np.abs(spectrum), axis=0)
    main(["forward", "--config", str(config_path), "--set", override])
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        assert archive["line_oh_excitation_converged"].all()
        np.testing.assert_array_equal(archive["line_oh_excitation_transition_ids"], [3])
        np.testing.assert_array_equal(archive["line_oh_excitation_rest_frequency_hz"], [nu])
        np.testing.assert_allclose(archive["illumination_mean_intensity"][:, 0, 0], nominal * band_mean, rtol=2e-14)
        np.testing.assert_allclose(archive["line_oh_population_fraction"][0, 0], fractions, rtol=4e-11)
        np.testing.assert_allclose(archive["line_oh_contrast_iquv"][:, 0, 0] / scale, spectrum / scale, atol=3e-9)

    # Local rates see trace/3, while this axial polarized camera sees Czz.
    covariance = np.array([[100., 20., -50.], [20., 300., 70.], [-50., 70., 800.]])

    def broadened(**moments):
        return render_forward(config, {**fields, **moments}, line_catalogs=catalogs, illumination=paths)

    tensor = broadened(velocity_covariance_m2_s2=covariance)
    diagonal = broadened(velocity_variance_m2_s2=np.diag(covariance))
    isotropic = broadened(oh_micro_sigma_m_s=np.sqrt(micro**2 + 400.))
    np.testing.assert_allclose(tensor["line_oh_population_fraction"], isotropic["line_oh_population_fraction"],
                               rtol=2e-11)
    np.testing.assert_allclose(tensor["line_oh_contrast_iquv"], diagonal["line_oh_contrast_iquv"], rtol=2e-11)
    assert np.any(tensor["line_oh_contrast_iquv"] != isotropic["line_oh_contrast_iquv"])

    # Keep the camera boundary independent of the excitation field. A
    # prescribed per-transition array must give the same local populations.
    np.savez(tmp_path / "prescribed.npz", **fields, oh_excitation_mean_intensity=intensity[None, None, :, None])
    main([
        "forward", "--config", str(config_path), "--set", 'input.path="prescribed.npz"',
        "--set", "illumination=false", "--set", 'lines.oh.excitation_radiation="prescribed"',
        "--set", 'run.output="prescribed_result.npz"',
    ])
    with np.load(tmp_path / "prescribed_result.npz", allow_pickle=False) as given:
        np.testing.assert_allclose(given["line_oh_contrast_iquv"][:, 0, 0] / scale, spectrum / scale, atol=3e-9)

    @jax.jit
    def observe(value):
        arrays = {**fields, "illumination_source_luminosity_w_hz": value * luminosity[:, None]}
        return render_forward(config, arrays, line_catalogs=catalogs, illumination=paths)["line_oh_contrast_iquv"][:, 0, 0] / scale

    _, tangent = jax.jvp(observe, (nominal,), (1.,))
    step = 1e-4
    expected = (reference(nominal + step)[2] - reference(nominal - step)[2]) / (2 * step * scale)
    np.testing.assert_allclose(tangent, expected, rtol=2e-7, atol=4e-9)
    cotangent = np.broadcast_to([0.5, 0.2, -0.1, 0.4], expected.shape)
    reverse = jax.vjp(observe, nominal)[1](cotangent)[0]
    np.testing.assert_allclose(reverse, np.sum(cotangent * expected), rtol=2e-7, atol=4e-9)


def test_grouped_nonlocal_zeeman_cli_matches_explicit_chords(tmp_path, monkeypatch):
    """Polarized observation of unsplit two-level excitation on a mixed ray rule."""
    from jaxpolrt import config_from_mapping, config_to_mapping, prepare_nonlocal_geometry

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_oblique_grid import paths_for

    line = _OH[0]
    _write_catalogs(tmp_path, "OH", 17, (0., line.frequency_hz / (100 * _C)), (5, 5), _OH)
    with (tmp_path / "gas.dat").open("a", encoding="utf-8") as stream:
        stream.write("1\n1 H2\n1\n1\n10\n1 2 1 3e-12\n")

    shape = (2, 1, 3)
    fields = {
        "density": np.linspace(0., 4e-18, 6).reshape(shape),
        "gas_temperature_k": np.linspace(9., 13., 6).reshape(shape),
        "velocity": np.arange(18).reshape(*shape, 3) * 5.,
        "magnetic_field": np.broadcast_to([2e-8, 1e-8, -1e-8], (*shape, 3)),
        "velocity_covariance_m2_s2": np.array([[900., 0., 500.], [0., 400., 0.], [500., 0., 600.]]),
    }
    np.savez(tmp_path / "scene.npz", **fields)
    path = tmp_path / "scene.toml"
    path.write_text(f"""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = [1e14, 2e14, 3e14]
[lines.oh]
mode = "zeeman_nonlocal"
catalog = "gas.dat"
zeeman_catalog = "splitting.dat"
transitions = [3]
levels = 2
abundance_per_h2 = 1.5e-5
micro_sigma_m_s = 42.0
collider_fractions = {{ "1" = 1.0 }}
[lines.oh.nonlocal_excitation]
directions = [[0,0,1], [0,0,-1], [0.6,0,0.8], [-0.6,0,-0.8]]
weights_sr = {[float(np.pi)] * 4}
velocity_min_m_s = -700
velocity_max_m_s = 700
channels = 41
ray_batch_size = 5
chord_order = 2
[observation]
los_axis = "-z"
line_velocity_min_m_s = -350
line_velocity_max_m_s = 350
line_channels = 17
[run]
precision = "float64"
output = "result.npz"
""", encoding="utf-8")
    override = 'lines.oh.nonlocal_excitation.chord_layout="grouped"'
    main(["forward", "--config", str(path), "--set", override])
    config = load_config(path, (override, "lines.oh.axial_depth_block=2", "observation.output_contrast=true"))
    assert config_from_mapping(config_to_mapping(config)) == config
    geometry = prepare_nonlocal_geometry(config, fields)["oh"]
    directions, weights, paths = paths_for(geometry.shape, geometry.spacing, geometry.directions, geometry.weights, 2)
    catalogs = prepare_line_catalogs(config)

    explicit = replace(geometry, directions=directions, weights=weights, chord_paths=paths)
    expected = render_forward(config, fields, line_catalogs=catalogs, nonlocal_geometry={"oh": explicit})
    with np.load(tmp_path / "result.npz") as result:
        settings = json.loads(result["metadata_json"].item())["config"]["lines"]["oh"]["nonlocal_excitation"]
        assert (settings["chord_order"], settings["chord_layout"]) == (2, "grouped")
        assert result["line_oh_excitation_converged"].item()
        assert np.all(np.max(abs(result["line_oh_iquv"]), axis=(0, 1, 2)) > 0)
        for name in ("line_oh_population_fraction", "line_oh_iquv"):
            np.testing.assert_allclose(result[name], expected[name], rtol=1e-8, atol=1e-36)

    # Hold the geometry fixed. Perturb the xz covariance symmetrically
    # inside the positive definite cone. A -z camera has no direct xz
    # contribution, so this response must come through the oblique rates.
    def observe(scale):
        covariance = fields["velocity_covariance_m2_s2"]
        diagonal = np.diag(np.diag(covariance))
        scene = dict(fields, velocity_covariance_m2_s2=diagonal + scale * (covariance - diagonal))
        output = render_forward(config, scene, line_catalogs=catalogs, nonlocal_geometry={"oh": geometry})
        return output["line_oh_iquv"][:, 1, 0, 3].sum() * 1e24

    evaluate = jax.jit(observe)
    h = 1e-3
    fd = (evaluate(1. + h) - evaluate(1. - h)) / (2 * h)
    assert np.isfinite(fd) and abs(fd) > 0
    tangent = jax.jit(lambda s: jax.jvp(observe, (s,), (1.,))[1])(1.)
    adjoint = jax.jit(jax.grad(observe))(1.)
    np.testing.assert_allclose([tangent, adjoint], fd, rtol=1e-5)


def test_oblique_oh_material_derivatives(tmp_path):
    """Differentiate the native cube through nonlocal excitation and polarized transfer."""
    from jaxpolrt import prepare_forward_camera, prepare_nonlocal_geometry

    line = _OH[0]
    _write_catalogs(tmp_path, "OH", 17, (0., line.frequency_hz / (100 * _C)), (5, 5), _OH)
    # Illustrative temperature-dependent collision rates, away from table knots.
    with (tmp_path / "gas.dat").open("a", encoding="utf-8") as stream:
        stream.write("1\n1 H2\n1\n2\n5 20\n1 2 1 2e-12 5e-12\n")

    x, y, z = np.indices((2, 2, 3), dtype=float)
    fields = {
        "density": (1.5 + x + .4 * y + .3 * z) * 1e-18,
        "gas_temperature_k": 9 + 2 * x + y + z,
        "velocity": np.stack((40 * y - 30 * z, 45 * x - 20, 65 * z - 70), axis=-1),
        "magnetic_field": np.stack((2 - .3 * x, 1 + .5 * z, -.7 - .6 * y), axis=-1) * 1e-8,
    }
    np.savez(tmp_path / "scene.npz", **fields)
    path = tmp_path / "scene.toml"
    path.write_text(f"""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = [1e14, 2e14, 1.5e14]
[lines.oh]
mode = "zeeman_nonlocal"
catalog = "gas.dat"
zeeman_catalog = "splitting.dat"
transitions = [3]
levels = 2
abundance_per_h2 = 1.5e-5
micro_sigma_m_s = 42.0
collider_fractions = {{ "1" = 1.0 }}
[lines.oh.nonlocal_excitation]
directions = [[0,0,1], [0,0,-1], [0.36,0.48,0.8], [-0.36,-0.48,-0.8]]
weights_sr = {[float(np.pi)] * 4}
velocity_min_m_s = -800
velocity_max_m_s = 800
channels = 49
ray_batch_size = 8
chord_order = 2
chord_layout = "grouped"
tolerance = 1e-12
linear_tolerance = 1e-11
[observation]
line_velocity_min_m_s = -350
line_velocity_max_m_s = 350
line_channels = 17
[observation.oblique]
los_direction = [2, -1, 3]
sky_up = [0, 1, 0]
image_shape = [3, 3]
pixel_size_m = 1e14
ray_batch_size = 4
[run]
precision = "float64"
output = "result.npz"
""", encoding="utf-8")
    main(["forward", "--config", str(path)])
    config = load_config(path)
    camera = prepare_forward_camera(config, fields)
    geometry = prepare_nonlocal_geometry(config, fields)
    catalogs = prepare_line_catalogs(config)

    def observe(scene):
        result = render_forward(config, scene, camera=camera, line_catalogs=catalogs, nonlocal_geometry=geometry)
        return result["line_oh_iquv"], result["line_oh_excitation_converged"]

    evaluate = jax.jit(observe)
    cube, valid = evaluate(fields)
    assert valid
    with np.load(tmp_path / "result.npz") as products:
        np.testing.assert_allclose(cube, products["line_oh_iquv"], rtol=1e-8, atol=1e-36)

    def peak(a):
        return np.max(abs(np.asarray(a)), axis=(0, 1, 2))

    np.testing.assert_allclose(camera.camera.basis[2], -np.array([2., -1., 3.]) / np.sqrt(14.))
    assert cube.shape == (17, 3, 3, 4)
    assert np.all(peak(cube) > 1e-24)
    tangent = jax.jit(lambda scene, direction: jax.jvp(observe, (scene,), (direction,), has_aux=True)[1])
    zero = {key: np.zeros_like(value) for key, value in fields.items()}

    # A common active rotation of B about the photon axis leaves the
    # scalar rates, I and V unchanged and rotates Q+iU by twice the angle.
    photon = -np.array([2., -1., 3.]) / np.sqrt(14.)
    rotation = tangent(fields, dict(zero, magnetic_field=np.cross(photon, fields["magnetic_field"])))
    expected = np.zeros_like(cube)
    expected[..., 1] = -2 * cube[..., 2]
    expected[..., 2] = 2 * cube[..., 1]
    np.testing.assert_allclose(rotation, expected, rtol=1e-10, atol=1e-33)

    # One central pixel, all channels and all Stokes. Scale the SI signal
    # before taking the pullback to keep its contraction well resolved.
    seed = np.zeros_like(cube)
    seed[:, 1, 1] = np.linspace(-.5, 1., 17)[:, None] * np.array([1., -2., 3., .5]) * 1e24
    reverse = jax.jit(jax.grad(lambda scene: (observe(scene)[0] * seed).sum()))
    pullback = reverse(fields)

    def check(key, delta):
        derivative = tangent(fields, {**zero, key: delta})
        scale = peak(derivative)
        assert np.all(scale > 1e-25)
        contraction = np.vdot(seed, derivative)
        assert abs(contraction) > 1
        np.testing.assert_allclose(np.vdot(pullback[key], delta), contraction, rtol=1e-8)
        errors = []
        for h in (.004, .002):
            plus, minus = [evaluate({**fields, key: fields[key] + sign * h * delta}) for sign in (1, -1)]
            assert plus[1] and minus[1]
            fd = (plus[0] - minus[0]) / (2 * h)
            errors.append(peak(fd - derivative) / scale)
        np.testing.assert_allclose(np.vdot(seed, fd), contraction, rtol=1e-5)
        assert np.all(errors[1] < 1e-6)
        assert np.all(errors[1] < .35 * errors[0])

    check("density", fields["density"] * (1 - .4 * x + .2 * y))
    check("gas_temperature_k", 2 + y - x)
    check("velocity", np.stack((20 * z, 50 * x - 30, 40 * y - 20), axis=-1))
    check("magnetic_field", np.stack((1 + x, y - .4, .5 - z), axis=-1) * 1e-8)

    # An off-ray density change can reach this pixel through excitation.
    # An off-ray magnetic perturbation cannot enter the unsplit rates.
    local = np.zeros_like(x)
    local[0, 0, 2] = fields["density"][0, 0, 2]
    paths = camera.camera.paths
    cells = paths.cell_index[1, 1][paths.length[1, 1] > 0]
    assert not np.any(local.ravel()[cells])
    np.testing.assert_array_equal(pullback["magnetic_field"][0, 0, 2], 0.)
    check("density", local)

    # Reuse the same compiled kernels with inadmissible traced material.
    invalid = dict(fields, density=fields["density"] - 2 * local)
    bad, ok = evaluate(invalid)
    assert not ok and np.isnan(bad[:, 1, 1]).all()
    assert np.isnan(tangent(invalid, dict(zero, density=local))[:, 1, 1]).all()
    assert np.isnan(reverse(invalid)["density"][0, 0, 2])


def test_oblique_oh_with_aligned_dust(tmp_path):
    """One ordered ray through six cells, with a polarized camera boundary."""
    from jaxpolrt import prepare_forward_camera

    rest = _OH[0].frequency_hz
    _write_catalogs(tmp_path, "OH", 17, (0., rest / (100 * _C)), (5, 5), _OH)
    x, y, z = np.indices((3, 2, 3), dtype=float)
    channels = np.linspace(-350., 350., 9)
    frequency = rest * (1 - channels / _C)
    bath = 2 * _H * frequency**3 / (_C**2 * np.expm1(_H * frequency / (_K * 6.3)))
    incident = bath[:, None] * [1., .12, -.10, .06]
    fields = {
        "density": (1 + .4 * x + .2 * y + .1 * z) * 1e-15,
        "gas_temperature_k": 9 + 3 * x + y + z,
        "dust_temperature_k": 26 - 5 * z + 2 * y,
        "dust_alignment": .3 + .2 * x + .1 * y,
        "velocity": np.stack((50 * y - 10, 40 * x, 80 * z - 90), axis=-1),
        "magnetic_field": np.stack((1.5 - x, 1 + .4 * z, 1.2 - 2 * y), axis=-1) * 2e-8,
        "mol_populations_m3": np.stack((2500 + 200 * x, 2200 - 100 * y), axis=-1),
        "mol_boundary_iquv": incident,
    }
    np.savez(tmp_path / "scene.npz", **fields)
    path = tmp_path / "scene.toml"
    path.write_text(f"""
[input]
format = "npz"
path = "scene.npz"
cell_size_m = 1e14
[dust]
kappa_i_m2_kg = 1.2
kappa_p_m2_kg = 0.6
background_temperature_k = 6.3
[zeeman]
rest_frequency_hz = {rest}
coefficient_hz_per_t = 9.81e9
sigma_velocity_m_s = 85
integrated_extinction_hz_m2_kg = 1800
dust_kappa_i_m2_kg = 1.2
dust_kappa_p_m2_kg = 0.6
background_temperature_k = 6.3
[lines.mol]
mode = "zeeman_populations"
catalog = "gas.dat"
zeeman_catalog = "splitting.dat"
transitions = [3]
micro_sigma_m_s = 53
dust_kappa_i_m2_kg = 1.2
dust_kappa_p_m2_kg = 0.6
[observation]
line_velocity_min_m_s = -350
line_velocity_max_m_s = 350
line_channels = 9
dust_frequencies_hz = [{rest}]
output_contrast = true
[observation.oblique]
los_direction = [-2, -1, -3]
sky_up = [0, 1, 0]
image_shape = [1, 1]
subpixels = 1
[run]
precision = "float64"
channel_batch_size = 4
output = "result.npz"
""", encoding="utf-8")

    # Central ray x=2z/3, y=z/3. Intersections at z = ±3/4, ±1/2, 0
    # in cell units. Photon travels toward increasing z. +Q along sky x.
    cells = ([0, 1, 1, 1, 1, 2], [0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2])
    lengths = np.array([.75, .25, .5, .5, .25, .75]) * 1e14 * np.sqrt(14) / 3
    basis = np.array([[3, 0, -2], [-2, 13, -3], [2, 1, 3]]) / np.sqrt([[13], [182], [14]])
    scale = bath.max()

    field = fields["magnetic_field"][cells] @ basis.T
    velocity = fields["velocity"][cells] @ basis[2]
    temperature = fields["gas_temperature_k"][cells]
    density = fields["density"][cells]

    def planck(t):
        return 2 * _H * frequency**3 / (_C**2 * np.expm1(_H * frequency / (_K * t)))

    dust, triplet = [], []
    for i, b in enumerate(field):
        bx, by, _ = b / np.linalg.norm(b)
        pol = .6 * fields["dust_alignment"][cells][i]
        eta = density[i] * np.array([1.2, pol * (by**2 - bx**2), -2 * pol * bx * by, 0.])
        emission = planck(fields["dust_temperature_k"][cells][i])[:, None] * eta
        dust.append((eta, emission))

        # The normal triplet uses a Planck boundary and no dispersion.
        # Positive photon-frame Bz puts the +V component at higher frequency.
        sigma = 85 * rest / _C
        shifts = 9.81e9 * np.linalg.norm(b) * np.array([0., 1., -1.])
        offset = -(channels + velocity[i])[:, None] * rest / _C - shifts
        profiles = np.exp(-.5 * (offset / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
        line = 1800 * density[i] * (profiles @ _projected_dipoles(b))
        triplet.append((lengths[i], line + eta, line * planck(temperature[i])[:, None] + emission))

    def reference(order):
        return _reference_spectrum(
            _OH, (5, 5), 17 * _AMU, temperature[order], velocity[order], field[order],
            fields["mol_populations_m3"][cells][order], 53., lengths[order], channels, incident, dust=dust[order],
        )[0]

    expected = reference(slice(None))
    assert np.max(abs(expected - reference(slice(None, None, -1)))) > .01 * scale
    unpolarized = bath[:, None] * [1., 0., 0., 0.]
    normal, _ = _ordered_reference(triplet, unpolarized)
    dust_layers = [(length, eta[None], emission[4:5]) for length, (eta, emission) in zip(lengths, dust, strict=True)]
    continuum, _ = _ordered_reference(dust_layers, unpolarized[4:5])

    main(["forward", "--config", str(path)])
    with np.load(tmp_path / "result.npz", allow_pickle=False) as archive:
        for stem, contrast, boundary in (("line_mol", expected, incident), ("zeeman", normal, unpolarized),
                                         ("dust", continuum, unpolarized[4:5])):
            for suffix, target in (("_iquv", contrast + boundary), ("_contrast_iquv", contrast)):
                actual = archive[stem + suffix][:, 0, 0]
                np.testing.assert_allclose(actual / scale, target / scale, atol=2e-9, rtol=0)

    config = load_config(path)
    camera = prepare_forward_camera(config, fields)
    catalogs = prepare_line_catalogs(config)

    # Exercise mixed LTE blocks with a partial last block and a different
    # polarized boundary per channel. Use channel Planck sources in LTE.
    ratio = np.exp(-_H * rest / (_K * temperature))
    for abundance in (1e-10, 4e-7):
        lower = abundance * density / (_MASS_PER_H2 * (1 + ratio))
        populations = np.column_stack((lower, ratio * lower))
        target, _ = _reference_spectrum(
            _OH, (5, 5), 17 * _AMU, temperature, velocity, field, populations,
            53., lengths, channels, incident, dust=dust, lte=True,
        )
        lte = load_config(path, (
            'lines.mol.mode="zeeman"', f"lines.mol.abundance_per_h2={abundance}", "run.channel_batch_size=5",
        ))
        result = render_forward(lte, fields, camera=camera, line_catalogs=prepare_line_catalogs(lte))
        for suffix, value in (("_iquv", target + incident), ("_contrast_iquv", target)):
            actual = result["line_mol" + suffix][:, 0, 0]
            np.testing.assert_allclose(actual / scale, value / scale, atol=2e-9, rtol=0)

    def native(p):
        scene = dict(fields, dust_temperature_k=fields["dust_temperature_k"] + p[0] * (1 + z),
                     dust_alignment=fields["dust_alignment"] + p[1] * (y == 1),
                     magnetic_field=fields["magnetic_field"] + p[2] * 1e-8 * np.array([1., -.3, .7]))
        opacity = {"dust_kappa_i_m2_kg": 1.2 + p[3], "dust_kappa_p_m2_kg": .6 + p[4]}
        params = {"lines": {"mol": opacity}, "zeeman": opacity}
        images = render_forward(config, scene, line_catalogs=catalogs, camera=camera, parameters=params)
        return jnp.stack([images[stem + suffix][:, 0, 0]
                          for suffix in ("_iquv", "_contrast_iquv")
                          for stem in ("line_mol", "zeeman")]) / scale

    origin = jnp.zeros(5)
    evaluate = jax.jit(native)
    tangent = jax.jit(lambda d: jax.jvp(native, (origin,), (d,))[1])
    probe = jnp.sin(jnp.arange(4 * expected.size).reshape(4, *expected.shape) + .3)
    gradient = jax.jit(jax.grad(lambda p: jnp.sum(native(p) * probe)))(origin)
    for direction, adjoint in zip(np.eye(5), gradient, strict=True):
        response = tangent(direction)
        # Normalize each window and Stokes component by its own channel peak.
        peak = np.max(abs(response), axis=1, keepdims=True)
        assert np.min(peak) > 1e-4
        np.testing.assert_allclose(response[:2] / peak[:2], response[2:] / peak[:2], rtol=0, atol=1e-10)
        np.testing.assert_allclose(jnp.sum(probe * response), adjoint, rtol=1e-8, atol=1e-12)
        for h in (.002, .001):
            fd = (evaluate(h * direction) - evaluate(-h * direction)) / (2 * h)
            np.testing.assert_allclose(fd / peak, response / peak, rtol=0, atol=.2 * h**2)


@pytest.mark.parametrize("continuum, contrast", [(False, False), (False, True), (True, True)])
def test_fp32_weak_oh_segment_emission(tmp_path, continuum, contrast):
    """A representable Stokes column can have subnormal Q,U per metre."""
    from jaxpolrt import config_from_mapping

    rest = _OH[0].frequency_hz
    _write_catalogs(tmp_path, "OH", 17, (0., rest / (100 * _C)), (5, 5), _OH)
    channels = np.linspace(-480., 480., 9)
    ds = 8e14
    field = np.array([[2., -4., 8.]]) * 1e-9
    population = np.array([[950., 925.]])
    incident = np.zeros((len(channels), 4))
    incident[:, 0] = 2.3e-21
    line = dict(mode="zeeman_populations", transitions=[3], micro_sigma_m_s=170.,
                catalog=str(tmp_path / "gas.dat"), zeeman_catalog=str(tmp_path / "splitting.dat"))
    settings = {
        "input": {"cell_size_m": ds}, "lines": {"mol": line}, "run": {"precision": "float32", "channel_batch_size": 5},
        "observation": {"los_axis": "-z", "line_velocity_min_m_s": -480., "line_velocity_max_m_s": 480.,
                        "line_channels": 9, "output_contrast": contrast},
    }
    dust = None
    if continuum:
        settings["dust"] = {"temperature_k": 12., "kappa_i_m2_kg": 1.}
        line["dust_kappa_i_m2_kg"] = 1.
        nu = rest * (1 - channels / _C)
        eta = np.array([1e-16, 0., 0., 0.])
        planck = 2 * _H * nu**3 / (_C**2 * np.expm1(_H * nu / (_K * 12.)))
        dust = [(eta, planck[:, None] * eta)]
    config = config_from_mapping(settings)
    catalogs = prepare_line_catalogs(config)

    def render(scale, layers=1):
        fields = {"density": np.full((1, 1, layers), 1e-16), "gas_temperature_k": 24.,
                  "velocity": np.zeros((1, 1, layers, 3)), "magnetic_field": field[0],
                  "mol_populations_m3": np.broadcast_to(population, (1, 1, layers, 2)) * scale, "mol_boundary_iquv": incident}
        cfg = config
        if layers > 1:
            cfg = config_from_mapping({**settings, "input": {"cell_size_m": ds/layers},
                                       "lines": {"mol": dict(line, axial_depth_block=2)}})
        out = render_forward(cfg, fields, line_catalogs=catalogs)
        key = "line_mol_contrast_iquv" if contrast else "line_mol_iquv"
        return out[key][:, 0, 0]

    def reference(scale):
        delta, _ = _reference_spectrum(
            _OH, (5, 5), 17 * _AMU, [24.], [0.], field, population * scale, 170., ds, channels, incident, dust=dust,
        )
        return delta if contrast else delta + incident

    one = jnp.float32(1.)
    actual, tangent = jax.jvp(render, (one,), (one,))
    assert actual.dtype == jnp.float32
    fd = (reference(1.0001) - reference(.9999)) / .0002
    pairs = [(actual, reference(1.)), (tangent, fd)]
    if contrast:
        # Subdivide the identical column across a padded replay boundary.
        split, slope = jax.jvp(lambda x: render(x, 3), (one,), (one,))
        pairs.extend([(split, reference(1.)), (slope, fd)])
    for value, expected in pairs:
        relative = np.max(abs(np.asarray(value) - expected), axis=0) / np.max(abs(expected), axis=0)
        assert np.all(relative < .002), relative


def test_local_window_sharing_respects_independent_parameters(tmp_path, monkeypatch):
    from jaxpolrt import config_from_mapping, line_model

    rest = _OH[0].frequency_hz
    _write_catalogs(tmp_path, "OH", 17, (0., rest / (100 * _C)), (5, 5), _OH)
    with (tmp_path / "gas.dat").open("a") as stream:
        stream.write("1\n1 H2\n1\n1\n10\n1 2 1 3e-12\n")
    line = dict(mode="zeeman_escape_probability", catalog="gas.dat", zeeman_catalog="splitting.dat",
                transitions=[3], levels=2, abundance_per_h2=1.5e-5, temperature_k=12.,
                micro_sigma_m_s=42., escape_length_m=2.5e14, collider_fractions={"1": 1.})
    cfg = config_from_mapping({
        "input": {"cell_size_m": 2e14}, "lines": {"a": line, "b": dict(line, line_channels=5)},
        "observation": {"line_velocity_min_m_s": -300., "line_velocity_max_m_s": 300.,
                        "line_channels": 3, "output_contrast": True},
        "run": {"precision": "float64"},
    }, base_dir=tmp_path)
    catalogs = prepare_line_catalogs(cfg)
    fields = dict(density=np.full((1, 1, 1), 2e-18), velocity=np.zeros(3), magnetic_field=np.full(3, 1e-8))
    calls = []
    solve = line_model._local_populations

    def count(line, *args):
        calls.append(line.name)
        return solve(line, *args)

    monkeypatch.setattr(line_model, "_local_populations", count)

    def render(params, **extra):
        calls.clear()
        out = render_forward(cfg, {**fields, **extra}, line_catalogs=catalogs, parameters={"lines": params})
        return out, jnp.stack([out[f"line_{key}_population_fraction"][0, 0, 0, 1] for key in ("a", "b")])

    # Both windows include line centre. A dark ray in b still sees the
    # same isotropic excitation bath as a, even when the solve is shared.
    fields["b_boundary_iquv"] = np.zeros(4)
    out, shared = render({})
    assert calls == ["a"]
    np.testing.assert_array_equal(shared[0], shared[1])
    np.testing.assert_array_equal(out["line_b_boundary_iquv"], 0.)
    incident = out["line_a_boundary_iquv"][1, 0]
    # Identical material, so subtracting cancels emission. Positive
    # extinction transmits only part of the incident intensity.
    transmitted = out["line_a_iquv"][1, 0, 0, 0] - out["line_b_iquv"][2, 0, 0, 0]
    assert 0 < transmitted < incident
    for params, extra in (({"b": {"background_temperature_k": 6.}}, {}), ({}, {"b_escape_length_m": 0.})):
        separate, split = render(params, **extra)
        np.testing.assert_array_equal(separate["line_b_boundary_iquv"], 0.)
        assert calls == ["a", "b"]
        assert np.isfinite(split).all() and split[0] != split[1]

    def independent(p):
        _, fractions = render({key: {"abundance_per_h2": 1.5e-5 * jnp.exp(p[i])} for i, key in enumerate(("a", "b"))})
        return fractions

    jac = jax.jit(jax.jacfwd(independent))(jnp.zeros(2))
    assert calls == ["a", "b"]
    assert abs(jac[0, 0]) > 1e-8
    np.testing.assert_allclose(jac, jnp.eye(2) * jac[0, 0], atol=1e-14)


def test_fixed_gauss_receiver(tmp_path):
    from jaxpolrt import config_from_mapping, config_to_mapping, forward_parameters

    _write_catalogs(tmp_path, "OH", 17, (0., .0556), (5, 5), _OH)
    edges = np.array([-310., -62., 0., 244.])
    obs = dict(receiver_gauss_order=4, receiver_velocity_edges_m_s=edges.tolist(),
               beam_fwhm_arcsec=9., distance_m=4e18, beam_half_width=1, output_contrast=True)
    line = dict(mode="zeeman", catalog="gas.dat", zeeman_catalog="splitting.dat",
                temperature_k=11., abundance_per_h2=1e-6, transitions=[3])
    mapping = {"input": {"cell_size_m": 1e14}, "observation": obs, "lines": {"oh": line}}
    cfg = config_from_mapping(mapping, base_dir=tmp_path)
    assert config_from_mapping(config_to_mapping(cfg)) == cfg
    params = forward_parameters(cfg)
    assert "line_velocity_min_m_s" not in params["lines"]["oh"]
    assert "receiver_velocity_edges_m_s" not in params["observation"]
    fields = {"density": np.arange(1, 9).reshape(2, 2, 2)*1e-16, "velocity": np.zeros(3),
              "magnetic_field": np.array([2., 3., 4.])*1e-9}
    out = render_forward(cfg, fields, parameters=params, line_catalogs=prepare_line_catalogs(cfg))
    x, w = np.polynomial.legendre.leggauss(4)
    nodes = edges[:-1, None] + np.diff(edges)[:, None]*(1+x)/2
    np.testing.assert_allclose(out["line_oh_velocity_receding_m_s"], nodes.ravel())
    assert out["receiver_gauss_order"] == 4
    np.testing.assert_allclose(out["receiver_gauss_weights"], w/2)
    assert out["line_oh_iquv"].shape == (12, 2, 2, 4)
    beam = out["line_oh_beam_iquv"].reshape(3, 4, 2, 2, 4)
    np.testing.assert_allclose(out["line_oh_receiver_iquv"], np.einsum("q,bq...->b...", w/2, beam))
    for key, value in (("receiver_gauss_order", True), ("receiver_gauss_order", 129),
                       ("receiver_gauss_order", 1), ("line_channels", 8),
                       ("receiver_velocity_edges_m_s", None), ("receiver_velocity_edges_m_s", [1, 1]),
                       ("receiver_velocity_edges_m_s", [1, np.inf])):
        with pytest.raises(ValueError):
            config_from_mapping({**mapping, "observation": {**obs, key: value}})
    with pytest.raises(ValueError, match="unresolved"):
        config_from_mapping({**mapping, "run": {"precision": "float32"},
                             "observation": {**obs, "receiver_velocity_edges_m_s": [1e7, 1e7+1]}})
    with pytest.raises(ValueError, match="overrides"):
        config_from_mapping({**mapping, "lines": {"oh": {**line, "line_channels": 12}}})


def test_gauss_prescribed_windows_use_separate_fields(tmp_path):
    from jaxpolrt import config_from_mapping

    _write_catalogs(tmp_path, "OH", 17, (0., .0556), (5, 5), _OH)
    line = dict(mode="zeeman_populations", catalog="gas.dat", zeeman_catalog="splitting.dat",
                temperature_k=11., transitions=[3], micro_sigma_m_s=70.)
    obs = dict(receiver_gauss_order=6, receiver_velocity_edges_m_s=[-240., -30., 180.],
               beam_fwhm_arcsec=9., distance_m=4e18, beam_half_width=1)
    cfg = config_from_mapping({"input": {"cell_size_m": 1e14}, "observation": obs,
                               "lines": {"a": line, "b": line}}, base_dir=tmp_path)
    pop = np.broadcast_to([2500., 2100.], (2, 2, 2, 2))
    fields = {"density": np.ones((2, 2, 2))*1e-16, "velocity": np.zeros(3),
              "magnetic_field": np.array([2., 3., 4.])*1e-9,
              "a_populations_m3": pop, "b_populations_m3": pop*0}
    out = render_forward(cfg, fields, line_catalogs=prepare_line_catalogs(cfg))
    assert np.all(np.max(abs(out["line_a_receiver_iquv"]), axis=(0, 1, 2)) > 0)
    np.testing.assert_array_equal(out["line_b_receiver_iquv"], 0.)
    for name in ("a", "b"):
        stem = "line_" + name
        assert out[stem + "_velocity_receding_m_s"].shape == (12,)
        beam = out[stem + "_beam_iquv"].reshape(2, 6, 2, 2, 4)
        weights = np.polynomial.legendre.leggauss(6)[1]/2
        np.testing.assert_allclose(out[stem + "_receiver_iquv"], np.einsum("q,bq...->b...", weights, beam))


def test_axial_depth_replay_against_ordered_oh(tmp_path):
    """Two full blocks and one partial block with noncommuting layers."""
    from jaxpolrt import config_from_mapping, config_to_mapping

    rest = _OH[0].frequency_hz
    _write_catalogs(tmp_path, "OH", 17, (0., rest / (100 * _C)), (5, 5), _OH)
    ds = 1.e14
    line = dict(mode="zeeman", catalog="gas.dat", zeeman_catalog="splitting.dat", transitions=[3],
                micro_sigma_m_s=50., abundance_per_h2=2e-6, axial_depth_block=2)
    obs = dict(los_axis="-z", output_contrast=True, line_channels=7,
               line_velocity_min_m_s=-300., line_velocity_max_m_s=300.)
    cfg = config_from_mapping(dict(input=dict(cell_size_m=ds), observation=obs,
                                   lines=dict(oh=line)), base_dir=tmp_path)
    assert config_from_mapping(config_to_mapping(cfg)) == cfg
    catalogs = prepare_line_catalogs(cfg)
    for override in (dict(axial_depth_block=0), dict(dispersion=False), dict(axial_depth_block=True)):
        with pytest.raises(ValueError, match="axial_depth_block"):
            config_from_mapping(dict(observation=obs, lines=dict(oh={**line, **override})), base_dir=tmp_path)
    t = np.array([10., 19., 8., 11., 15.])
    v = np.array([-120., 0., 40., 140., 25.])
    b = np.array([[2., 1., -1.], [-1., 2., 1.], [1., -2., 2.], [1., 1., 1.], [1., -1., -1.]])*1e-8
    rho = np.array([.01, 1., .2, 3., .1])*1e-16

    def forward(x):
        data = dict(density=(rho*jnp.exp(x))[None, None], gas_temperature_k=(t+x)[None, None],
                    magnetic_field=(b*jnp.exp(-x))[None, None],
                    velocity=jnp.stack((jnp.zeros(5), jnp.zeros(5), v+30*x), -1)[None, None])
        out = render_forward(cfg, data, line_catalogs=catalogs)
        return out["line_oh_contrast_iquv"][:, 0, 0]*1e20

    def reference(x):
        ratio = np.exp(-_H*rest/(_K*(t+x)))
        populations = np.stack((np.ones(5), ratio), -1)*(rho*np.exp(x)*2e-6/_MASS_PER_H2/(1+ratio))[:, None]
        channels = np.linspace(-300., 300., 7)
        nu = rest*(1-channels/_C)
        incident = np.zeros((7, 4))
        incident[:, 0] = 2*_H*nu**3/(_C**2*np.expm1(_H*nu/(_K*2.725)))
        spectrum, depth = _reference_spectrum(
            _OH, (5, 5), 17*_AMU, t+x, v+30*x, b*np.exp(-x), populations, 50., ds,
            channels, incident, lte=True,
        )
        assert depth.max() > 1 and depth.min() < .001
        return spectrum*1e20

    value, tangent = jax.jit(lambda x: jax.jvp(forward, (x,), (1.,)))(0.)
    h = 1.e-5
    slope = (reference(h)-reference(-h))/(2*h)
    for actual, expected, tol in ((value, reference(0.), 2e-8), (tangent, slope, 2e-6)):
        scale = np.max(abs(expected), axis=0)
        np.testing.assert_allclose(actual/scale, expected/scale, atol=tol, rtol=0)
    weights = jnp.linspace(-1., 2., value.size).reshape(value.shape)
    reverse = jax.jit(jax.grad(lambda x: jnp.vdot(weights, forward(x))))(0.)
    np.testing.assert_allclose(reverse, jnp.vdot(weights, tangent), rtol=1e-9)
