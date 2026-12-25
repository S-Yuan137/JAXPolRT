"""Fixed-volume M23 regression without a network download or external line list."""

import json
from pathlib import Path

import numpy as np
from scipy.constants import c, h, k

from jaxpolrt.workflow import main


def test_cats_co_aperture_and_thermal_spectra(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from examples import cats_co_scene, nonlocal_cartesian_scene

    # Ensure coarsening retains the same gas and second moments before RT.
    for model in ("cats", "smooth"):
        moments = []
        for n in (4, 8, 16):
            fields = cats_co_scene.scene_fields(n, model=model)
            mass = fields["density"][..., None] * fields["cell_size_m"]**3
            velocity = fields["velocity"]
            second = velocity**2 + fields["velocity_variance_m2_s2"]
            moments.append(np.sum(
                mass * np.concatenate((np.ones_like(mass), velocity, second), axis=-1), axis=(0, 1, 2),
            ))
        np.testing.assert_allclose(moments[:2], np.broadcast_to(moments[2], (2, 7)), rtol=5e-13)

    # The bundled two-level tutorial surrogate makes a closed-form limit
    # available offline. The separate M23 benchmark uses the pinned CO file.
    nonlocal_cartesian_scene.make_scene(tmp_path / "catalog")
    cloud = cats_co_scene.make_scene(tmp_path)
    output = tmp_path / "thermal.npz"
    main([
        "forward", "--config", str(root / "examples/cats_co.toml"),
        "--set", f"input.path={json.dumps(str(cloud))}",
        "--set", f"run.output={json.dumps(str(output))}",
        "--set", f"lines.co.catalog={json.dumps(str(tmp_path / 'catalog/co_tutorial.dat'))}",
        "--set", "lines.co.levels=2", "--set", "lines.co.transitions=[1]",
        "--set", 'lines.co.collider_fractions={"1"=1.0}',
        "--set", "lines.co.background_temperature_k=10.0",
    ])
    rest, a = 115.2712018e9, 7.203e-8
    ratio = 3 * np.exp(-h * rest / (k * 10.))
    lower = 1 / (1 + ratio)
    strength = a * (c / rest)**3 * (3 - ratio) * lower / (8 * np.pi)

    def bath(nu):
        return 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * 10.))

    with np.load(cloud) as data, np.load(output) as products:
        assert products["line_co_excitation_converged"].item()
        np.testing.assert_allclose(products["line_co_population_fraction"][..., 0], lower, rtol=2e-10)
        column = 1e-4 * data["density"] / (2.8 * 1.6735575e-27) * data["cell_size_m"]
        for axis, name in enumerate("xyz"):
            key = f"view_m{name}__line_co_"
            channels = products[key + "velocity_receding_m_s"]
            offset = channels[:, None, None, None] + data["velocity"][..., axis]
            width = np.sqrt(k * 10 / (28 * 1.66053906892e-27) + 85**2 + data["velocity_variance_m2_s2"][..., axis])
            tau = column * strength * np.exp(-0.5 * (offset / width)**2) / (np.sqrt(2 * np.pi) * width)
            depth = tau.transpose(0, 1 + (axis + 1) % 3, 1 + (axis + 2) % 3, 1 + axis).sum(axis=-1)
            # Excitation uses the rest-frequency bath, the camera a channel-dependent boundary.
            contrast = (bath(rest) - bath(rest * (1 - channels / c)))[:, None, None] * (-np.expm1(-depth))
            cube = products[key + "contrast_iquv"][0, ..., 0]
            assert np.max(np.abs(contrast)) > 0 and depth.max() > 1
            assert np.max(np.abs(cube - contrast)) / np.max(np.abs(contrast)) < 1e-7


def test_nonlocal_uniform_cube_chord_average(monkeypatch):
    """Compare streamed excitation with the declared central-chord quadrature.

    A uniformly absorbing cube has an independent upstream-distance law.
    The axial control also agrees with the continuous volume average. An
    oblique chord tests the discrete operator, without treating the volume
    approximation as an exact identity or freezing its error as a target.
    """
    import jax
    import jax.numpy as jnp
    from jaxpolrt.nonlocal_transport import cartesian_excitation_transport

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_angular_control import central_chords, directional_volume

    n = 4
    x = np.linspace(-6., 6., 25)
    phi = np.exp(-0.5 * x**2)
    weights = phi.copy()
    weights[[0, -1]] *= 0.5
    weights /= weights.sum()
    tau0 = 40.
    oblique = np.array([2., -3., 5.]) / np.sqrt(38.)
    for direction in ([0., 0., 1.], [0.6, 0., 0.8], oblique):
        # Unit cube and unit velocity dispersion. Unit incident occupation,
        # no source. The profile-weighted response averages exp(-tau * D).
        density = jnp.full((n**3, 1), tau0 * np.sqrt(2 * np.pi))
        exchange, lo, hi, valid = cartesian_excitation_transport(
            jnp.asarray(x), jnp.array([direction]), jnp.ones(1), None, jnp.ones(n**3),
            jnp.zeros((n**3, 3)), None, density, jnp.ones(1),
            active_profiles=jnp.ones(n**3, dtype=bool), ray_batch_size=16, spectral_batch_size=32,
            grid_shape=(n, n, n), cell_size_m=jnp.ones(3) / n,
        )
        assert valid and 0.99999 < lo <= hi < 1.00001
        def response(scale):
            return exchange(jnp.zeros_like(density), scale * jnp.ones_like(density),
                            total_occupation=True).mean()

        result = jax.jvp(response, (1.,), (1.,))
        chords = weights @ np.array([central_chords(direction, tau, n) for tau in tau0 * phi])
        np.testing.assert_allclose(result, chords, rtol=2e-12, atol=0)
        if direction[0] == 0:
            volume = weights @ np.array([directional_volume(direction, tau) for tau in tau0 * phi])
            np.testing.assert_allclose(chords, volume, rtol=2e-12, atol=0)


def test_material_changes_leave_the_aperture_fixed(monkeypatch):
    """Verify XYZ lookup, moments in every block, physical lengths and sky averages."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_depth_report import check_moments
    from benchmarks.cats_co_p0 import geometry
    from examples.cats_co_scene import scene_fields

    edges = (np.linspace(0., 4., 17),) * 3
    for size in (4, 8, 16):
        _, _, _, lookup, lengths, aperture = geometry(edges, 1, 2., compact=True, material_size=size)
        for axis in range(3):
            np.testing.assert_array_equal(lookup[axis], np.repeat(np.arange(size), 16 // size))
            np.testing.assert_array_equal(lengths[axis], np.full(16, .5))
        for model in ("cats", "smooth"):
            check_moments(model, size)
            fields = scene_fields(size, model=model)
            rho = fields["density"][np.ix_(*lookup)]
            for axis in range(3):
                x, y = (axis + 1) % 3, (axis + 2) % 3
                column = rho.transpose(x, y, axis) @ lengths[axis]
                coarse = scene_fields(4, model=model)["density"].transpose(x, y, axis)
                np.testing.assert_allclose(aperture[x] @ column @ aperture[y].T,
                                           2. * coarse.sum(axis=-1), rtol=1e-13, atol=0)


def test_scale_sweep_obeys_isothermal_chord_solution(tmp_path, monkeypatch):
    """Same chord diagnostic as the size study, using an offline two-level line."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.cats_co_scale import coupled
    from examples import nonlocal_cartesian_scene
    from jaxpolrt import load_lamda_catalog

    nonlocal_cartesian_scene.make_scene(tmp_path)
    catalog = load_lamda_catalog(tmp_path / "co_tutorial.dat", levels=2)
    _, record = coupled(catalog, 4, "smooth", 32, 16, "sweep")
    assert record["checked_cells"] == 27
    np.testing.assert_array_less(record["peak_errors_occupation_jvp"], 1e-10)
