"""Common-beam, leakage-free OH channel sensitivity. See oh_information.md."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag

from benchmarks.core_escape import LENGTH, LINES, check_tables
from benchmarks.oh_receiver import EDGES, LOS
from jaxpolrt import (
    load_config,
    prepare_forward_camera,
    prepare_line_catalogs,
    render_forward,
)

PITCH = 1.4 * LENGTH
N = len(EDGES) - 1


def measure(root, model, target, subpixels):
    if not jax.config.x64_enabled:
        raise ValueError("Run in FP64")
    opts = [
        f"observation.oblique.subpixels={subpixels}",
        "observation.oblique.image_shape=[11,11]",
        f"observation.oblique.pixel_size_m={PITCH}",
    ]
    for key in LINES:
        settings = ["abundance_per_h2=1e-7"]
        if model == "local":
            settings += [
                'mode="zeeman_escape_probability"',
                "levels=8",
                f"escape_length_m={LENGTH}",
                'collider_fractions={"2"=0.95,"3"=0.05}',
            ]
        elif model != "lte":
            raise ValueError(model)
        opts.extend(f"lines.{key}.{s}" for s in settings)
    cfg = load_config(root / "scene.toml", opts)
    check_tables(cfg.lines[0].catalog, cfg.lines[0].zeeman_catalog)
    data = dict(np.load(root / "cloud.npz"))
    data["gas_temperature_k"][:] = 18
    b = data.pop("magnetic_field") @ LOS * 1e10
    cam = prepare_forward_camera(cfg, data)
    cats = prepare_line_catalogs(cfg)
    np.testing.assert_allclose(-cam.camera.basis[2], LOS)
    np.testing.assert_array_equal(cfg.observation.receiver_velocity_edges_m_s, EDGES)

    def render(x):
        fields = dict(data, magnetic_field=x[..., None] * jnp.asarray(LOS * 1e-10))
        out = render_forward(cfg, fields, camera=cam, line_catalogs=cats)

        def stack(name):
            return jnp.stack([out[f"line_{key}_{name}"] for key in LINES])

        valid = stack("excitation_converged").all() if model == "local" else True
        return (
            stack("receiver_iquv")[:, :, 5, 5] / 1e-21,
            stack("contrast_iquv") / 1e-21,
            valid,
        )

    zero = jnp.zeros_like(b)

    def spectrum(x):
        return render(x)[0][..., 3].ravel()

    f = jax.jit(render)
    pull = jax.jit(lambda q: jax.vjp(spectrum, zero)[1](q)[0])
    push = jax.jit(lambda x: jax.jvp(spectrum, (zero,), (x,))[1])
    base, raw, valid = f(zero)
    assert valid and np.isfinite(base).all()
    K = np.stack([np.asarray(pull(q)).ravel() for q in np.eye(2 * N)])
    assert np.isfinite(K).all()
    print(model, "K norms", np.linalg.norm(K, axis=1))
    x, y = np.mgrid[-24:25, -24:25] * PITCH / 4.32e18 * 648000 / np.pi
    a = np.deg2rad(27)
    beam = np.exp(
        -4
        * np.log(2)
        * (
            ((x * np.cos(a) + y * np.sin(a)) / 45) ** 2
            + ((y * np.cos(a) - x * np.sin(a)) / 32) ** 2
        )
    )
    crop = beam[19:30, 19:30]
    print("pitch, discarded fraction", x[25, 24], 1 - crop.sum() / beam.sum())
    weights = np.polynomial.legendre.leggauss(8)[1] / 2

    def check_image(raw, image):
        direct = np.einsum(
            "lnqxyc,xy,q->lnc",
            np.asarray(raw).reshape(2, N, 8, 11, 11, 4),
            crop / crop.sum(),
            weights,
        )
        np.testing.assert_allclose(direct, image, rtol=1e-10, atol=1e-15)

    check_image(raw, base)
    for d in (np.ones_like(b), b / 20, np.random.default_rng(12).normal(size=b.shape)):
        tangent = np.asarray(push(d))
        np.testing.assert_allclose(tangent, K @ d.ravel(), rtol=1e-8, atol=1e-13)
        plus, raw, ok = f(0.25 * d)
        assert ok
        check_image(raw, plus)
        fd = np.asarray(plus[..., 3] - f(-0.25 * d)[0][..., 3]).ravel() / 0.5
        error = np.linalg.norm(fd - tangent) / np.linalg.norm(tangent)
        print("FD relative", error)
        assert error < 2e-5
    np.savez(
        target,
        K=K,
        I=np.asarray(base[..., 0]),
        B=b.ravel(),
        V=np.asarray(f(b)[0][..., 3]).ravel(),
    )


def noise(rho):
    channel = 0.3 ** np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    scales = np.array([1.0, 1.4]) * 1e-4
    return np.kron(np.outer(scales, scales) * [[1, rho], [rho, 1]], channel)


def outside(a, other):
    # Keep the part of each row of a orthogonal to every row of other.
    _, s, v = np.linalg.svd(other, full_matrices=False)
    basis = v[s > 1e-10 * s[0]]
    return a - (a @ basis.T) @ basis


def compare(K, I, B, V, rho):
    S = noise(rho)
    # Remove a separate constant fractional leakage in each window.
    leakage = block_diag(*I).T
    R = block_diag(*(np.linalg.qr(i[:, None], mode="complete")[0][:, 1:].T for i in I))
    L = np.linalg.cholesky(R @ S @ R.T)
    W = np.linalg.solve(L, R)
    np.testing.assert_allclose(W @ S @ W.T, np.eye(len(W)), atol=1e-12)
    np.testing.assert_allclose(W @ leakage, 0, atol=1e-9)
    # Independent GLS precision after profiling out both leakage amplitudes.
    P = np.linalg.inv(S)
    eq = P - P @ leakage @ np.linalg.solve(leakage.T @ P @ leakage, leakage.T @ P)
    np.testing.assert_allclose(W.T @ W, eq, rtol=1e-10, atol=1e-6)

    # One per-line amplitude calibrated on its own uniform-field JVP.
    templates = K.sum(axis=1).reshape(2, N)
    rows = []
    for j, (i, t) in enumerate(zip(I, templates)):
        sl = slice(N * j, N * (j + 1))
        design = np.stack([i, t], axis=1)
        z = np.linalg.solve(S[sl, sl], design)
        rows.append(np.linalg.solve(design.T @ z, z.T)[1])
    Q = block_diag(*rows)
    w = Q @ K
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-11)
    np.testing.assert_allclose(Q @ leakage, 0, atol=1e-10)
    cov = Q @ S @ Q.T
    difference = np.array([-1.0, 1.0])
    common = np.linalg.solve(cov, np.ones(2))
    common /= common.sum()
    modes = np.stack([common, difference])
    variances = modes @ cov @ modes.T
    assert abs(variances[0, 1]) < 1e-12
    print(
        "rho, marginal errors, common/difference sigma",
        rho,
        np.sqrt(cov.diagonal()),
        np.sqrt(variances.diagonal()),
    )
    print(
        "predicted, finite, difference S/N",
        w @ B,
        Q @ V,
        difference @ Q @ V / np.sqrt(variances[1, 1]),
    )

    first, second = np.split(R @ K, 2)
    novelty = outside(second, first)
    A, D = np.split(W @ K, 2)
    new = outside(D, A)
    # Conditional whitening can change shared signal strength. It cannot
    # introduce a response outside the first row space by mixing in line 1.
    np.testing.assert_allclose(
        new, np.linalg.solve(L[N - 1 :, N - 1 :], novelty), atol=1e-11
    )
    print(
        "w L1 diff, channel novelty, reverse",
        np.linalg.norm(w[1] - w[0], 1),
        np.linalg.norm(novelty) / np.linalg.norm(second),
        np.linalg.norm(outside(first, second)) / np.linalg.norm(first),
    )
    print(
        "conditional total, orthogonal, finite correction norms",
        np.linalg.norm(D @ B),
        np.linalg.norm(new @ B),
        np.linalg.norm((W @ (V - K @ B))[N - 1 :]),
    )
    print("orthogonal singular values", np.linalg.svd(new, compute_uv=False))
    # Predict line 2 from the shared part. Propagate both noise terms.
    mix = second @ np.linalg.pinv(first, rcond=1e-10)
    e = R[N - 1 :] - mix @ R[: N - 1]
    np.testing.assert_allclose(e @ K, novelty, atol=1e-15)
    contrast = np.linalg.solve(np.linalg.cholesky(e @ S @ e.T), e)
    np.testing.assert_allclose(contrast @ S @ contrast.T, np.eye(N - 1), atol=1e-11)
    print(
        "two-noise contrast linear, finite, mismatch",
        np.linalg.norm(contrast @ K @ B),
        np.linalg.norm(contrast @ V),
        np.linalg.norm(contrast @ (V - K @ B)),
    )
    # Exact channel-space null of the first line in the linearized model.
    # Test the strongest new direction under a bounded field amplitude.
    if np.linalg.norm(new) > 1e-10:
        _, _, vt = np.linalg.svd(new, full_matrices=False)
        mode = 10 * vt[0] / np.max(abs(vt[0]))
        assert np.linalg.norm(A @ mode) < 1e-9
        print(
            "bounded probe first and conditional",
            np.linalg.norm(A @ mode),
            np.linalg.norm(D @ mode),
        )
    else:
        mode = np.zeros_like(B)
    return w, mode, cov, (A, D), contrast


def controls():
    rng = np.random.default_rng(42)
    k = rng.normal(size=(N, 18)) * 1e-4
    b = rng.normal(size=18)
    i = rng.random(N)
    for rho in (0.0, 0.6):
        S = noise(rho)
        # Equal signals with unequal noise. Direct sum/difference is correlated.
        k2 = np.vstack([k, k])
        w, mode, cov, (A, D), contrast = compare(k2, np.stack([i, i]), b, k2 @ b, rho)
        assert np.linalg.norm(outside(D, A)) < 1e-11 and not mode.any()
        np.testing.assert_allclose(w[0], w[1])
        np.testing.assert_allclose(
            cov / cov[0, 0], [[1, 1.4 * rho], [1.4 * rho, 1.96]], atol=1e-12
        )
        draws = rng.standard_normal((50000, 2 * N)) @ np.linalg.cholesky(S).T
        np.testing.assert_allclose(np.cov(draws.T) / 1e-8, S / 1e-8, atol=0.05)
        np.testing.assert_allclose(
            np.cov((draws @ contrast.T).T), np.eye(N - 1), atol=0.025
        )
        # A disjoint set of cells contributes wholly new response.
        disjoint = block_diag(k, k)
        a, d = np.split(disjoint, 2)
        np.testing.assert_allclose(outside(d, a), d)


def audit(root):
    controls()
    lte = {}
    for model in ("lte", "local"):
        prior = None
        for s in (1, 2):
            print(model, s)
            with np.load(root / f"{model}{s}.npz") as data:
                for rho in (0.0, 0.6):
                    w, mode, _, (A, D), contrast = compare(**data, rho=rho)
                if model == "lte":
                    lte[s] = contrast, data["V"], data["B"]
                else:
                    fixed, reference, field = lte[s]
                    np.testing.assert_array_equal(field, data["B"])
                    leakage = 0.003 * data["I"].ravel()
                    np.testing.assert_allclose(contrast @ leakage, 0, atol=1e-10)
                    print(
                        "frozen LTE contrast on local: amplitude, change, leakage",
                        np.linalg.norm(fixed @ data["V"]),
                        np.linalg.norm(fixed @ (data["V"] - reference)),
                        np.linalg.norm(fixed @ leakage),
                    )
                if prior is not None:
                    old, probe, old_contrast, old_V = prior
                    # Aggregate signed weights before taking absolute differences.
                    # The gas grid and transport remain unchanged.
                    for size in (2, 4, 8):
                        n = 32 // size
                        delta = (
                            (w - old)
                            .reshape(2, n, size, n, size, n, size)
                            .sum((2, 4, 6))
                        )
                        print("block size, L1 change", size, abs(delta).sum((1, 2, 3)))
                    print(
                        "fixed contrast shift",
                        np.linalg.norm(old_contrast @ (data["V"] - old_V)),
                    )
                    print(
                        "sampling L1, field change, old probe first and conditional",
                        np.abs(w - old).sum(1),
                        (w - old) @ data["B"],
                        np.linalg.norm(A @ probe),
                        np.linalg.norm(D @ probe),
                    )
                prior = w, mode, contrast, data["V"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        audit(root)
    else:
        measure(root, sys.argv[2], sys.argv[3], int(sys.argv[4]))
