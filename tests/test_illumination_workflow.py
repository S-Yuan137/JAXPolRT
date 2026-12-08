"""End-to-end file-backed illumination against analytic absorption and pixel photometry."""

import hashlib
import json

import jax
import numpy as np
import pytest

from jaxpolrt import config_from_mapping, load_config, prepare_forward_illumination, render_forward, run_forward
from jaxpolrt.workflow import main


def test_file_backed_illumination_and_stellar_camera(tmp_path, monkeypatch, capsys):
    scene = tmp_path / "scene"
    source_dir = scene / "models" / "spectra"
    source_dir.mkdir(parents=True)
    data = scene / "data"
    data.mkdir()
    other_directory = tmp_path / "other"
    other_directory.mkdir()
    monkeypatch.chdir(other_directory)

    spacing = 1e14 * np.array([2., 3., 4.])
    origin = 1e14 * np.array([-11., 9., -7.])
    density = 1e-15 * np.array([[[1., 2.], [2.8, 0.5]], [[1.7, 0.9], [0.7, 3.2]]])
    np.savez(data / "cloud.npz", density=density)

    frequencies = 1e12 * np.array([1., 1.8])
    table_frequency = 1e12 * np.array([0.8, 1.2, 2.4])
    table_absorption = np.array([0.10, 0.40, 0.80])
    np.savez(
        data / "dust.npz", frequency_hz=table_frequency,
        kappa_abs_m2_kg=table_absorption, kappa_sca_m2_kg=np.zeros(3),
    )
    table_luminosity = 1e14 * np.array([1.5, 0.8, 2.1])
    np.savez(
        source_dir / "cluster_sed.npz", frequency_hz=table_frequency, spectral_luminosity_w_hz=table_luminosity,
    )
    # A different intensity on each face detects using the near face
    # instead of the upstream face. The fractional coordinates vary in
    # both transverse axes, with a non-symmetric far-face image.
    intensity_unit = 1e-16
    face_intensity = intensity_unit * np.linspace(0.3, 1.9, 18).reshape(3, 6)
    u_nodes, v_nodes = np.linspace(0., 1., 2), np.linspace(0., 1., 3)
    spatial_nodes = 1. + 0.7 * u_nodes[:, None] + 0.4 * v_nodes[None, :]
    np.savez(
        data / "boundary.npz", frequency_hz=table_frequency,
        specific_intensity=face_intensity[:, :, None, None] * spatial_nodes,
    )

    # Embedded and rear stars project onto the same pixel. The foreground
    # star reaches its pixel without crossing material. The last star
    # lies outside the camera aperture but still illuminates the cloud.
    positions = {
        "embedded": 1e14 * np.array([0.55, 1.1, 5.0]),
        "behind": 1e14 * np.array([0.85, 1.8, 9.2]),
        "foreground": 1e14 * np.array([2.57, 4.7, -1.1]),
        "off_aperture": 1e14 * np.array([5.1, 4.1, 6.]),
    }
    star_temperature = 4800.
    star_radius = 5e11
    source_tables = []
    for name, position in positions.items():
        properties = (
            f"temperature_k = {star_temperature}\nradius_m = 2e11"
            if name == "foreground" else 'spectrum = "spectra/cluster_sed.npz"'
        )
        source_tables.append(f"[sources.{name}]\nposition_m = {(origin + position).tolist()}\n{properties}\n")
    (scene / "models" / "cluster.toml").write_text("\n".join(source_tables), encoding="utf-8")

    config = scene / "forward.toml"
    config.write_text(
        f"""[input]
format = "npz"
path = "data/cloud.npz"
cell_size_m = {spacing.tolist()}

[illumination]
frequencies_hz = {frequencies.tolist()}
optical_model = "data/dust.npz"
boundary = "data/boundary.npz"
source_model = "models/cluster.toml"
grid_origin_m = {origin.tolist()}
temperature_k = 0.0
volume_geometry = "streamed"
ray_batch_size = 3

[observation]
los_axis = "+z"
output_contrast = true
""",
        encoding="utf-8",
    )
    radius_override = f"illumination.sources.foreground.radius_m={star_radius}"
    main([
        "forward", "--config", str(config), "--set", radius_override,
        "--set", 'run.output="products/illumination.npz"',
    ])

    # Analytic absorption through the two full cells for diffuse light.
    # Camera +x is world -x for this +z line of sight.
    absorption = np.interp(frequencies, table_frequency, table_absorption)
    tau = absorption[:, None, None] * density.sum(axis=-1) * spacing[2]
    u, v = np.array([0.25, 0.75]), np.array([0.25, 0.75])
    spatial_centres = 1. + 0.7 * u[:, None] + 0.4 * v[None, :]
    boundary = np.interp(frequencies, table_frequency, face_intensity[:, 5])[:, None, None] * spatial_centres
    diffuse = boundary * np.exp(-tau)

    # Orthographic unresolved stars conserve flux via projected pixel
    # area. The material path is the interval from z=0 to the star,
    # clipped independently to both z layers.
    direct_image = np.zeros_like(diffuse)
    direct_tangent = np.zeros_like(diffuse)
    density_rate = 0.23
    source_rates = {"embedded": -0.11, "behind": 0.31, "foreground": 0.45, "off_aperture": -0.2}
    luminosity = np.interp(frequencies, table_frequency, table_luminosity)
    h, k, c = 6.62607015e-34, 1.380649e-23, 299792458.
    blackbody_luminosity = (
        8 * np.pi**2 * h * frequencies**3 * star_radius**2
        / (c**2 * np.expm1(h * frequencies / (k * star_temperature)))
    )
    lower_faces = np.arange(2) * spacing[2]
    for name, position in positions.items():
        ix, iy = np.floor(position[:2] / spacing[:2]).astype(int)
        if not (0 <= ix < 2 and 0 <= iy < 2):
            continue
        widths = np.clip(position[2] - lower_faces, 0, spacing[2])
        star_tau = absorption * (density[ix, iy] @ widths)
        spectral_luminosity = blackbody_luminosity if name == "foreground" else luminosity
        intensity = spectral_luminosity * np.exp(-star_tau) / (4 * np.pi * np.prod(spacing[:2]))
        direct_image[:, ix, iy] += intensity
        direct_tangent[:, ix, iy] += intensity * (source_rates[name] - density_rate * star_tau)

    # Independently clip each whole star-to-centre link to every voxel.
    # This also checks that off-aperture stars contribute to cloud
    # illumination and that the configured origin is used in the volume.
    lower = np.indices(density.shape).reshape(3, -1).T * spacing
    centres = lower + spacing / 2
    star_positions = np.stack(list(positions.values()))[:, None, None, :]
    link = centres[None, :, None, :] - star_positions
    transverse = link == 0
    inside = (star_positions >= lower) & (star_positions <= lower + spacing)
    denominator = np.where(transverse, 1., link)
    first = (lower - star_positions) / denominator
    second = (lower + spacing - star_positions) / denominator
    entry = np.where(transverse, np.where(inside, 0., 1.), np.minimum(first, second))
    exit = np.where(transverse, np.where(inside, 1., 0.), np.maximum(first, second))
    fractions = np.clip(np.minimum(exit.min(axis=-1), 1.) - np.maximum(entry.max(axis=-1), 0.), 0., 1.)
    distance = np.linalg.norm(link[:, :, 0], axis=-1)
    columns = (fractions * distance[..., None]) @ density.ravel()
    stellar_bands = np.stack([
        blackbody_luminosity if name == "foreground" else luminosity for name in positions
    ], axis=1)
    mean = (
        stellar_bands[..., None] * np.exp(-absorption[:, None, None] * columns)
        / (16 * np.pi**2 * distance**2)
    ).sum(axis=1).reshape((2, *density.shape))

    def stokes(intensity):
        image = np.zeros((*intensity.shape, 4))
        image[..., 0] = intensity[:, ::-1]
        return image

    expected_images = {
        "illumination_iquv": stokes(diffuse + direct_image),
        "illumination_direct_iquv": stokes(direct_image),
        "illumination_diffuse_iquv": stokes(diffuse),
        "illumination_boundary_iquv": stokes(boundary),
        "illumination_contrast_iquv": stokes(diffuse + direct_image - boundary),
    }
    with np.load(scene / "products" / "illumination.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["illumination_frequency_hz"], frequencies)
        np.testing.assert_array_equal(archive["pixel_size_m"], spacing[:2])
        for name, expected in expected_images.items():
            np.testing.assert_allclose(archive[name] / intensity_unit, expected / intensity_unit, atol=5e-13, rtol=5e-12)
        np.testing.assert_allclose(archive["illumination_direct_mean_intensity"], mean, rtol=5e-12, atol=0)
        assert np.max(archive["illumination_relative_residual"]) < 1e-10
        assert np.all(archive["illumination_converged"])
        metadata = json.loads(archive["metadata_json"].item())
        assert metadata["los_axis"] == "+z"
        assert metadata["products"]["illumination_iquv"]["axes"] == ["frequency", "x", "y", "stokes"]
        assert metadata["products"]["illumination_contrast_iquv"]["intensity_datum"] == "boundary_subtracted"
        assert metadata["config"]["illumination"]["volume_geometry"] == "streamed"
        assert metadata["config"]["illumination"]["sources"]["foreground"]["radius_m"] == star_radius
        source_files = (
            data / "dust.npz", data / "boundary.npz",
            scene / "models" / "cluster.toml", source_dir / "cluster_sed.npz",
        )
        assert metadata["illumination_files"] == {
            str(path): {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in source_files
        }
    optics_snapshot = (data / "dust.npz").read_bytes()
    with pytest.raises(SystemExit) as collision:
        main([
            "forward", "--config", str(config), "--set", 'run.output="data/dust.npz"',
            "--set", "run.overwrite=true",
        ])
    assert collision.value.code == 2
    assert "run.output must differ from the illumination model files" in capsys.readouterr().err
    assert (data / "dust.npz").read_bytes() == optics_snapshot

    # For an aligned orthographic camera, averaging subpixel points
    # preserves the affine boundary map at the same aperture. Discrete
    # stellar flux is deposited once, independent of ray subdivision.
    aligned_oblique = (
        'observation.oblique={los_direction=[0,0,1], image_shape=[2,2], subpixels=2, '
        f'pixel_size_m={spacing[:2].tolist()}}}'
    )
    oblique = run_forward(load_config(config, (radius_override, "observation.los_axis=false", aligned_oblique)))
    for name, expected in expected_images.items():
        np.testing.assert_allclose(oblique[name] / intensity_unit, expected / intensity_unit, atol=5e-13, rtol=5e-12)

    # Directional illumination travels toward the +z-depth observer only.
    # Its unattenuated image and diffuse transmission vanish in the reverse view.
    beam = run_forward(load_config(config, (
        radius_override, "observation.los_axis=false", 'observation.los_axes=["+z","-z"]',
        "illumination.boundary_direction=[0,0,-1]", "illumination.boundary_half_angle_deg=25.0",
    )))
    np.testing.assert_allclose(beam["view_pz__illumination_iquv"] / intensity_unit,
                               expected_images["illumination_iquv"] / intensity_unit, atol=5e-13, rtol=5e-12)
    assert not np.any(beam["view_mz__illumination_boundary_iquv"])
    assert not np.any(beam["view_mz__illumination_diffuse_iquv"])

    # Use the same file-backed model and prepared geometry with traced
    # array overrides. Differentiating optical depth changes both diffuse
    # transmission and the direct stellar image.
    axis = load_config(config, (radius_override,))
    geometry = prepare_forward_illumination(axis, {"density": density})
    luminosity_rate = np.array(list(source_rates.values()))

    def native(parameter):
        fields = {
            "density": density * (1 + density_rate * parameter),
            "illumination_source_luminosity_w_hz": stellar_bands * (1 + luminosity_rate * parameter),
        }
        return render_forward(axis, fields, illumination=geometry)["illumination_iquv"]

    actual, tangent = jax.jvp(jax.jit(native), (0.,), (1.,))
    np.testing.assert_allclose(actual / intensity_unit, expected_images["illumination_iquv"] / intensity_unit,
                               atol=5e-13, rtol=5e-12)
    expected_tangent = stokes(direct_tangent - density_rate * tau * diffuse)
    np.testing.assert_allclose(tangent / intensity_unit, expected_tangent / intensity_unit, atol=5e-13, rtol=5e-12)


def test_directional_face_illumination_produces_scattered_polarization():
    spacing = np.array([2., 3., 4.])
    absorption, scattering = 0.30, 0.55
    config = config_from_mapping({
        "input": {"cell_size_m": spacing},
        "illumination": {
            "frequencies_hz": [3e11], "kappa_abs_m2_kg": absorption, "kappa_sca_m2_kg": scattering,
            "boundary_direction": [1, 0, 0], "boundary_half_angle_deg": 25.,
        },
        "observation": {"los_axis": "+z"},
    })
    # Only photons traveling along +x contribute to the diffuse solve.
    # The other faces have different intensities to detect a missing cone mask.
    face_intensity = np.linspace(0.5, 1.5, 6).reshape(1, 6, 1, 1)
    fields = {"density": np.ones((1, 1, 1)), "illumination_boundary_intensity": face_intensity}
    geometry = prepare_forward_illumination(config, fields)

    def model(sigma):
        return render_forward(config, fields, illumination=geometry, parameters={
            "illumination": {"kappa_sca_m2_kg": sigma},
        })["illumination_iquv"][0, 0, 0]

    def reference(sigma):
        chi = absorption + sigma
        # For six axial rays the y-y moment feeds back only into photons
        # traveling along x or z. Each weight is 4*pi/6 and the Rayleigh
        # source term contributes (3/2) sigma times the moment.
        half_escape = -np.expm1(-chi * spacing[[0, 2]] / 2) / chi
        moment_y = face_intensity[0, 0, 0, 0] * np.exp(-chi * spacing[0] / 2) / 12
        moment_y /= 1 - 0.5 * sigma * half_escape.sum()
        intensity = 1.5 * sigma * moment_y * (-np.expm1(-chi * spacing[2]) / chi)
        return intensity * np.array([1., -1., 0., 0.])

    actual, tangent = jax.jvp(jax.jit(model), (scattering,), (1.,))
    step = 1e-5
    np.testing.assert_allclose(actual, reference(scattering), rtol=2e-12, atol=2e-14)
    np.testing.assert_allclose(tangent, (reference(scattering + step) - reference(scattering - step)) / (2 * step),
                               rtol=3e-8, atol=2e-11)
