"""Compare beam measurements on a common angular footprint."""

import sys
from pathlib import Path

import numpy as np

from benchmarks.core_escape import LENGTH
from benchmarks.oh_receiver import EDGES
from jaxpolrt.instrument import convolve_stokes_beam, gaussian_beam_kernel

FOV = 42 * LENGTH / 4.32e18
SIGMA = np.deg2rad(np.array([45, 32]) / 3600) / np.sqrt(8 * np.log(2))
PA = np.deg2rad(27)


def gaussian(x, y):
    u = x * np.cos(PA) + y * np.sin(PA)
    v = y * np.cos(PA) - x * np.sin(PA)
    return np.exp(-0.5 * ((u / SIGMA[0]) ** 2 + (v / SIGMA[1]) ** 2)) / (2 * np.pi * SIGMA.prod())


def operator(n, half=None):
    # Analytically normalized sky Gaussian times one source sample's solid angle.
    coords = np.indices((n, n)).reshape(2, -1)
    x, y = coords[:, :, None] - coords[:, None, :]
    h = FOV / n
    matrix = gaussian(x * h, y * h) * h**2
    if half is not None:
        u, v = np.mgrid[-half : half + 1, -half : half + 1]
        matrix *= np.maximum(abs(x), abs(y)) <= half
        matrix /= gaussian(u * h, v * h).sum() * h**2
    return matrix


def apply(matrix, cube):
    return (matrix @ cube.reshape(len(cube), -1, 4)).reshape(cube.shape)


def bins(cube, n):
    m = cube.shape[1] // n
    return cube.reshape(len(cube), n, m, n, m, 4).mean((2, 4))


def error(a, b):
    peak = abs(b).max((0, 1, 2))
    return abs(a - b).max((0, 1, 2)) / np.where(peak > 0, peak, 1)


def controls(n):
    k = gaussian_beam_kernel(FOV / n, *SIGMA, PA, half_width=5)
    test = np.zeros((1, n, n, 4))
    test[..., 0] = 1
    test[0, n // 2, n // 2, 2] = 1e-12
    test[0, 0, 0, 3] = -1
    expected = apply(operator(n, 5), test)
    actual = np.asarray(convolve_stokes_beam(test, k))
    assert error(actual, expected).max() < 2e-6
    np.testing.assert_array_equal(actual[..., 1], 0)
    print(
        "flat centre/corner, central impulse gain",
        n,
        expected[0, n // 2, n // 2, 0],
        expected[0, 0, 0, 0],
        expected[..., 2].sum() * 1e12,
    )


def run(root):
    np.set_printoptions(precision=5)
    fine = operator(32)
    for n in (8, 16, 32):
        controls(n)

    def load(n, s=1, bits=64):
        tag = "" if n == 8 else f"p{n}_"
        return np.load(root / f"{tag}res_0_32_{s}_8_float{bits}.npz")

    data = {n: load(n) for n in (8, 16, 32)}
    nodes = np.polynomial.legendre.leggauss(8)[1] / 2
    for prefix in ("", "d_"):
        for stem in ("line_oh1665", "line_oh1667", "dust"):

            def raw(file, prefix=prefix, stem=stem):
                a = file[prefix + stem + "_contrast_iquv"]
                if stem == "dust":
                    return a
                # Fixed linear channel mean commutes with this achromatic beam.
                return np.einsum("q,bq...->b...", nodes, a.reshape(6, 8, *a.shape[1:]))

            def observed(file, prefix=prefix, stem=stem):
                return file[prefix + stem + ("_beam_iquv" if stem == "dust" else "_receiver_iquv")]

            high = raw(data[32])
            target = bins(apply(fine, high), 8)
            print(prefix + stem)
            for n, file in data.items():
                ref = raw(file)
                kernel = operator(n, 5)
                measured = observed(file)
                assert error(apply(kernel, ref), measured).max() < 1e-12
                with load(n, bits=32) as single:
                    precision = error(observed(single), measured)
                    print(n, "FP32", precision)
                    assert precision.max() < 0.002
                averaged = bins(high, n)
                projected = bins(apply(kernel, averaged), 8)

                # Evaluate the same fine source directly at coarse centres.
                def centers(m):
                    return ((np.indices((m, m)).reshape(2, -1) + 0.5) / m - 0.5) * FOV

                dx, dy = centers(n)[:, :, None] - centers(32)[:, None, :]
                direct = (gaussian(dx, dy) * (FOV / 32) ** 2 @ high.reshape(len(high), -1, 4)).reshape(
                    len(high), n, n, 4
                )
                wide = apply(operator(n, 12), averaged)
                print(n, "centre", error(wide, direct), "support", error(projected, bins(wide, 8)))
                reconstructed = averaged.repeat(32 // n, 1).repeat(32 // n, 2)
                area = bins(apply(fine, reconstructed), 8)
                print(
                    n,
                    "total",
                    error(bins(measured, 8), target),
                    "ray",
                    error(bins(measured, 8), projected),
                    "pitch",
                    error(projected, target),
                    "area",
                    error(area, target),
                )
                if stem.startswith("line"):

                    def flux(c):
                        return (np.diff(EDGES) @ c[:, 2:6, 2:6, 0].sum((1, 2))) * (FOV / 8) ** 2 * 1e23

                    print("Jy km/s", flux(bins(measured, 8)), flux(target))
            for s in (1, 2, 3):
                with load(8, s) as file:
                    a = raw(file)
                    if s == 2:
                        assert error(a, bins(raw(data[16]), 8)).max() < 1e-8
                    print("sub", s, error(observed(file), apply(operator(8, 5), bins(high, 8))))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
