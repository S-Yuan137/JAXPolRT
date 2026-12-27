"""Local magnetic response of two native CATS tracers. Run from the checkout."""

import hashlib
from pathlib import Path
import subprocess
import tempfile

import jax
import numpy as np

from examples.cats_data import CATS_CROP, CELL_LENGTH, MAGNETIC_FIELD_UNIT
from examples.cats_scene import make_scene
from jaxpolrt import load_config, prepare_forward_camera, render_forward

TEMPLATE = CATS_CROP.parents[1] / "cats_forward.toml"
KEYS = ("dust_iquv", "zeeman_iquv")
VIEWS = ([1, 2, 3], [-3, 1, 2], [2, -3, 1])


def scene(root, los, up):
    # Keep the example's two independent transfer windows and all SI scales.
    lines = TEMPLATE.read_text().splitlines()
    text = "\n".join(line for line in lines if not line.startswith("los_axes"))
    path = root / "view.toml"
    path.write_text(text + f"""
[observation.oblique]
los_direction = {los}
sky_up = {up}
image_shape = [11, 11]
pixel_size_m = {CELL_LENGTH}
subpixels = 1
""")
    return load_config(path, ['input.path="cloud.npz"', 'run.output="image.npz"'])


def check_cli(root, expected):
    subprocess.run([
        "jaxpolrt", "forward", "--config", "view.toml",
        "--set", 'input.path="cloud.npz"', "--set", 'run.output="image.npz"',
    ], cwd=root, check=True)
    with np.load(root / "image.npz", allow_pickle=False) as products:
        for key, target in zip(KEYS, expected, strict=True):
            np.testing.assert_allclose(products[key], target, rtol=2e-10, atol=1e-34)


def check_basis(root, fields, basis, reference):
    # Only the central pencil sees identical material after arbitrary camera roll.
    angle = np.deg2rad(31.)
    up = np.cos(angle) * basis[1] - np.sin(angle) * basis[0]
    cfg = scene(root, VIEWS[0], up.tolist())
    camera = prepare_forward_camera(cfg, fields)
    rolled = render_forward(cfg, fields, camera=camera)
    for key, original in zip(KEYS, reference, strict=True):
        expected = np.array(original[:, 5, 5])
        q, u = expected[:, 1:3].T.copy()
        c, s = np.cos(2 * angle), np.sin(2 * angle)
        expected[:, 1] = c * q + s * u
        expected[:, 2] = -s * q + c * u
        np.testing.assert_allclose(rolled[key][:, 5, 5], expected, rtol=1e-8, atol=1e-34)


def check_view(root, fields, los):
    cfg = scene(root, los, [0, 0, 1])
    camera = prepare_forward_camera(cfg, fields)
    region = np.zeros(fields["density"].shape, bool)
    region[7:10, 6:9, 7:10] = True
    paths = camera.camera.paths
    hit = (region.ravel()[paths.cell_index] & (paths.length > 0)).any(axis=(-1, -2))
    assert hit.any() and not hit.all()
    delta = region[..., None] * MAGNETIC_FIELD_UNIT * np.array([.4, -.3, .7])
    field = fields["magnetic_field"]

    @jax.jit
    def render(b, velocity):
        data = dict(fields, magnetic_field=b, velocity=velocity)
        products = render_forward(cfg, data, camera=camera)
        return products["dust_iquv"], products["zeeman_iquv"], products["dust_contrast_iquv"]

    velocity = fields["velocity"]
    def for_difference(b):
        _, line, dust_contrast = render(b, velocity)
        # A fixed bath has zero magnetic derivative. Use the directly
        # propagated contrast to avoid cancellation in the weak dust I slope.
        return dust_contrast, line

    base, tangent = jax.jvp(lambda b: render(b, velocity)[:2], (field,), (delta,))
    # Fresh primal evaluations, recomputing all projected fields and profiles.
    for h in (2e-3, 1e-3):
        plus = for_difference(field + h * delta)
        minus = for_difference(field - h * delta)
        for key, dy, a, b in zip(KEYS, tangent, plus, minus, strict=True):
            dy = np.asarray(dy)
            np.testing.assert_array_equal(dy[:, ~hit], 0.)
            if key == "dust_iquv":
                np.testing.assert_array_equal(dy[..., 3], 0.)
            channels = 3 if key == "dust_iquv" else 4
            peak = abs(dy).max(axis=(0, 1, 2))[:channels]
            assert np.all(peak > 0)
            error = abs(dy - np.asarray(a - b) / (2 * h)).max(axis=(0, 1, 2))[:channels] / peak
            print(los, key, hit.sum(), h, "peak", peak, "relative FD error", error)
            limit = 5e-5 if key == "dust_iquv" else 5e-7
            assert np.all(error < limit), (los, key, h, error)

    reversed_field = render(-field, velocity)[:2]
    for y, flipped in zip(base, reversed_field, strict=True):
        np.testing.assert_allclose(flipped, y * np.array([1, 1, 1, -1]), rtol=1e-10, atol=1e-34)
    np.testing.assert_array_equal(base[0][..., 3], 0.)
    if los == VIEWS[0]:
        check_cli(root, base)
        check_basis(root, fields, camera.camera.basis, base)
        # For a constant longitudinal field the two circular modes are
        # scalar spectra with opposite bulk velocity shifts, even at finite tau.
        away = np.array(los) / np.linalg.norm(los)
        strength = 1e-9
        shift = 299792458. * cfg.zeeman.coefficient_hz_per_t * strength / cfg.zeeman.rest_frequency_hz
        uniform = np.broadcast_to(strength * away, field.shape)
        circular = render(uniform, velocity)[1][..., 3]
        zero = np.zeros_like(field)
        red = render(zero, velocity + shift * away)[1][..., 0]
        blue = render(zero, velocity - shift * away)[1][..., 0]
        np.testing.assert_allclose(circular, (red - blue) / 2, rtol=1e-8, atol=1e-34)


def main():
    if not jax.config.x64_enabled:
        raise RuntimeError("set JAX_ENABLE_X64=1")
    assert hashlib.sha256(CATS_CROP.read_bytes()).hexdigest() == (
        "b3c8aeac52580f10adf88be3a766fbffa3988efae6954237a212c7e1d13ffca8"
    )
    if not __debug__:
        raise RuntimeError("run without -O to enable numerical checks")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with np.load(make_scene(root), allow_pickle=False) as data:
            fields = dict(data)
        for los in VIEWS:
            check_view(root, fields, los)


if __name__ == "__main__":
    main()
