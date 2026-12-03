import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import cell_center_ray_paths, prepare_line_catalogs, render_forward, solve_nonlocal_cartesian
from jaxpolrt.config import config_from_mapping


def test_local_prescribed_radiation_with_spatial_colliders_and_vacuum(tmp_path):
    # Levels 1 and 2 are both sinks in the dark radiative limit. Level 4
    # is radiatively disconnected. Collisions connect all four levels.
    catalog = tmp_path / "metastable.dat"
    catalog.write_text(
        "Test molecule\n28\n4\n1 0 1\n2 1 3\n3 4 5\n4 7 7\n"
        "2\n1 3 1 7e-8 119.9169832\n2 3 2 6e-8 89.9377374\n"
        "1\n1\n4\n1\n10\n1 2 1 8e-11\n2 3 1 8e-11\n3 4 1 1e-10\n4 3 2 8e-11\n",
        encoding="utf-8",
    )
    length = 2e14
    config = config_from_mapping({
        "input": {"cell_size_m": length},
        "observation": {
            "los_axis": "+z", "line_velocity_min_m_s": -160, "line_velocity_max_m_s": 160, "line_channels": 3,
        },
        "lines": {"mol": {
            "mode": "escape_probability", "catalog": str(catalog), "transitions": [1],
            "temperature_k": 15.0, "micro_sigma_m_s": 32.0, "abundance_per_h2": 2e-5,
            "escape_length_m": length, "collider_fractions": {"1": 1.0}, "excitation_radiation": "prescribed",
        }},
    })
    tables = prepare_line_catalogs(config)
    shape = (2, 2, 1)
    density = jnp.array([[0.0, 1.0], [1.0, 1.0]]).reshape(shape) * (1e8 * 2.8 * 1.6735575e-27)
    photon_occupation = jnp.array([[0.1, 0.0], [0.1, 0.1]]).reshape(*shape, 1)
    rest = jnp.array([119.9169832e9, 89.9377374e9])
    fields = {
        "density": density, "velocity": jnp.zeros(3), "mol_boundary_iquv": jnp.zeros(4),
        "mol_excitation_mean_intensity": photon_occupation * (2 * 6.62607015e-34 / 299792458.0**2) * rest**3,
    }

    @jax.jit
    def run(temperature, fraction):
        return render_forward(
            config, {**fields, "mol_temperature_k": temperature}, line_catalogs=tables,
            parameters={"lines": {"mol": {"collider_fractions": {"1": fraction}}}},
        )

    temperature = jnp.asarray(15.0)
    fraction = jnp.ones(shape)
    scalar = run(temperature, 1.0)
    grid = run(temperature, fraction)
    assert grid["line_mol_excitation_converged"].all()
    np.testing.assert_allclose(grid["line_mol_iquv"], scalar["line_mol_iquv"], rtol=2e-12, atol=0)

    def intensity(value):
        return jnp.sum(run(value, fraction)["line_mol_iquv"][..., 0]) * 1e20

    _, tangent = jax.jvp(intensity, (temperature,), (jnp.ones_like(temperature),))
    finite_difference = (intensity(temperature + 1e-4) - intensity(temperature - 1e-4)) / 2e-4
    assert abs(finite_difference) > 1e-4
    np.testing.assert_allclose(tangent, finite_difference, rtol=1e-7)
    np.testing.assert_allclose(jax.grad(intensity)(temperature), finite_difference, rtol=1e-7)


def test_nonlocal_profile_coverage_ignores_only_inactive_cells():
    shape = (2, 1, 1)
    angles = np.concatenate((np.eye(3), -np.eye(3)))
    paths = cell_center_ray_paths(shape, 2e14, angles)
    channels = jnp.linspace(-400.0, 400.0, 61)
    molecule_density = jnp.array([2e3, 0.0]).reshape(shape)
    rates = jnp.zeros((*shape, 2, 2)).at[0, 0, 0, 1, 0].set(1e-8)
    stationary = jnp.zeros((*shape, 3))
    shifted = stationary.at[1, 0, 0, 2].set(1000.0)

    @jax.jit
    def solve(density, collision, velocity):
        return solve_nonlocal_cartesian(
            [0.0, 5.53], [1.0, 3.0], [1], [0], [115.271e9], [7.2e-8], collision, density, 60.0, 15.0,
            velocity_m_s=velocity, channel_velocity_m_s=channels, directions=angles, angle_weights=np.ones(6), paths=paths,
        )

    reference = solve(molecule_density, rates, stationary)
    vacuum = solve(molecule_density, rates, shifted)
    assert reference.converged and vacuum.converged
    assert vacuum.minimum_profile_coverage == reference.minimum_profile_coverage
    assert vacuum.maximum_profile_coverage == reference.maximum_profile_coverage
    np.testing.assert_array_equal(vacuum.fractions, reference.fractions)
    np.testing.assert_array_equal(vacuum.mean_photon_occupation[:1], reference.mean_photon_occupation[:1])

    # A collisional rate means the local balance is solved even if the
    # molecular abundance is zero, so that cell still requires a resolved profile.
    unresolved = solve(molecule_density, rates.at[1, 0, 0, 1, 0].set(1e-8), shifted)
    assert not unresolved.converged
    assert unresolved.minimum_profile_coverage < 0.995

    empty = solve(jnp.zeros_like(molecule_density), jnp.zeros_like(rates), shifted)
    assert empty.converged
    assert empty.minimum_profile_coverage == empty.maximum_profile_coverage == 1
    assert jnp.all(empty.fractions == 0)
