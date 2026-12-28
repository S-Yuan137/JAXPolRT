"""Run from the repository with PYTHONPATH=. and pinned CN and OH directories."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import roots_legendre

import cn_camera as cn
from benchmarks import oh_pair as oh
from jaxpolrt import load_config, prepare_forward_camera, prepare_line_catalogs, render_forward


def rule(edges, order):
    x, w = roots_legendre(order)
    return (edges[:-1, None] + np.diff(edges)[:, None]*(1+x)/2).ravel(), w/2


def cn_path(offset):
    """Sort exact box intersections from the far side toward the camera."""
    origin = np.array([1.5, 1., 1.5])*1e14 + offset*cn.BASIS[0]
    hits = []
    for cell in np.ndindex(3, 2, 3):
        near = (np.array(cell)*1e14-origin)/cn.BASIS[2]
        far = near + 1e14/cn.BASIS[2]
        length = far.min()-near.max()
        if length > 0.:
            hits.append((near.max(), cell, length))
    _, cells, lengths = zip(*sorted(hits))
    return tuple(np.array(cells).T), np.array(lengths)


def experiment(root, folder, molecule):
    is_cn = molecule == "cn"
    precision = "float64" if jax.config.x64_enabled else "float32"
    if is_cn:
        cn.setup(root, folder/"cn.dat", folder/"cn_zeeman.dat")
        path = root/"scene.toml"
        edges = np.arange(-63000, 9001, 9000)
        names, labels = ["cn"], cn.NAMES
        initial = np.r_[np.zeros(6), 1.]
        extra = "dust_kappa_i_m2_kg = 0.15\ndust_kappa_p_m2_kg = 0.0\n"
        tail = "[dust]\nkappa_i_m2_kg = 0.15\nkappa_p_m2_kg = 0.0\n"
        pixel = 4e13

        def inputs(p, xp):
            data = cn.cloud(p, xp)
            data["dust_temperature_k"] = xp.full_like(data["density"], 22.)
            return data, {}
    else:
        gas, split = folder/"oh@hfs.dat", folder/"oh@hfs_zeeman.dat"
        oh.check_tables(gas, split)
        path = oh.scene(root, gas, split)
        edges = np.array([-700, -310, -100, 90, 280, 700])
        names, labels = list(oh.LINES), oh.NAMES
        initial = np.zeros(5)
        extra = ""
        tail = f'[run]\nprecision = "{precision}"\noutput = "out.npz"\nchannel_batch_size = 8\n'
        pixel = 2.4e14

        def inputs(p, xp):
            t, a, mix, v, b = oh.material(p, xp)
            data = dict(density=oh.ref.DENSITY.reshape(1, 1, 2), gas_temperature_k=t[None, None],
                        velocity=v[None, None], magnetic_field=b)
            return data, {"lines": {n: dict(abundance_per_h2=a, collider_fractions=mix) for n in names}}

    text = "\n".join(s for s in path.read_text().splitlines()
                     if not s.startswith(("line_velocity_", "line_channels", "[observation]", "output_contrast")))
    obs = f"[observation]\nreceiver_gauss_order = 16\nreceiver_velocity_edges_m_s = {edges.tolist()}\n"
    text = text.replace("[observation.oblique]", obs+"[observation.oblique]")
    text = text.replace("image_shape = [1, 1]", f"image_shape = [3, 1]\npixel_size_m = {pixel}")
    path.write_text(text.replace("dispersion = true", extra+"dispersion = true")+"\n"+tail)
    data, _ = inputs(initial, np)
    np.savez(root/("scene.npz" if is_cn else "cloud.npz"), **data)
    config = load_config(path)
    camera = prepare_forward_camera(config, data)
    catalogs = prepare_line_catalogs(config)
    subprocess.run(["jaxpolrt", "forward", "--config", path.name], cwd=root, check=True)
    nodes, weights = rule(edges, 16)
    scale = 1e-17 if is_cn else 1e-21
    with np.load(root/"out.npz") as out:
        for name in names:
            stem = "line_"+name
            np.testing.assert_allclose(out[stem+"_velocity_receding_m_s"], nodes, rtol=1e-6)
            raw = out[stem+"_contrast_iquv"]
            assert raw.dtype == np.dtype(precision)
            incident = out[stem+"_boundary_iquv"][:, None, None, :]
            np.testing.assert_allclose(raw + incident, out[stem+"_iquv"], rtol=2e-5, atol=scale*2e-6)
            avg = np.einsum("q,bq...->b...", weights, raw.reshape(-1, 16, 3, 1, 4))
            np.testing.assert_allclose(avg, out[stem+"_receiver_iquv"], rtol=2e-5, atol=scale*1e-12)
        cli = np.stack([out[f"line_{n}_receiver_iquv"][:, :, 0] for n in names])/scale

    def forward(p):
        fields, params = inputs(p, jnp)
        out = render_forward(config, fields, camera=camera, line_catalogs=catalogs, parameters=params)
        return jnp.stack([out[f"line_{n}_receiver_iquv"][:, :, 0] for n in names])/scale

    fine, w = rule(edges, 48)
    if is_cn:
        paths = [cn_path(x) for x in (-pixel, 0., pixel)]
        np.testing.assert_array_equal(paths[1][0], cn.CELLS)
        np.testing.assert_allclose(paths[1][1], cn.DS)

        def reference(p):
            rays = [cn.reference(p, velocity=fine, dust_opacity=.15, cells=cells, ds=ds)[0][1]
                    for cells, ds in paths]
            return np.stack(rays, axis=1)[None]
    else:
        # Intersect each displaced line with the two boxes independently.
        solves = []
        for offset in (-pixel, 0., pixel):
            origin = offset*oh.BASIS[0]
            lengths = []
            for z in (-8e14, 0.):
                near = (np.array([-3e14, -3e14, z])-origin)/oh.LOS
                far = near + oh.ref.CELL_SIZE/oh.LOS
                lengths.append(max(0., far.min()-near.max()))
            solves.append(oh.reference(gas, channels=fine, length=lengths))

        def reference(p):
            y = np.stack([solve(p)[0] for solve in solves], axis=2)
            nu = np.array([1.665402e9, 1.667359e9])[:, None]*(1-fine/oh.ref.C)
            bath = 2*oh.ref.H*nu**3/oh.ref.C**2/np.expm1(oh.ref.H*nu/(oh.ref.K*2.73))
            y[..., 0] -= bath[..., None]
            return y/scale

    def bands(p):
        y = reference(p)
        return np.einsum("q,lbqrk->lbrk", w, y.reshape(len(names), -1, len(w), *y.shape[2:]))

    def error(y, target):
        return abs(y-target).max((1, 2))/abs(target).max((1, 2))

    run = jax.jit(forward)
    tangent = jax.jit(lambda p, d: jax.jvp(forward, (p,), (d,))[1])
    reverse = jax.jit(lambda p, g: jax.vjp(forward, p)[1](g)[0])
    single = precision == "float32"
    cases = [initial]
    if is_cn:
        cases.append(np.r_[np.log(.01), np.zeros(5), 1.])
    else:
        bad = initial.copy()
        bad[2] = 1.
        assert np.isnan(run(bad)[:, :, 1]).all()
        assert solves[1](bad, depths_only=True)[1, 12] < 0
    for p in cases:
        y = np.asarray(run(p))
        exact = bands(p)
        print(molecule, precision, "forward", error(y, exact))
        assert error(y, exact).max() < (1e-3 if single else 1e-7)
        if np.array_equal(p, initial):
            assert (abs(y-cli).max((1, 2))/abs(y).max((1, 2))).max() < (1e-3 if single else 1e-8)
        g = np.random.default_rng(17).normal(size=y.shape)/abs(y).max((1, 2), keepdims=True)
        grad = np.stack([reverse(p, g*m) for m in np.eye(4)])
        for i, label in enumerate(labels):
            d = np.eye(p.size)[i]
            step = .001
            fd = (bands(p+step*d)-bands(p-step*d))/(2*step)
            dy = np.asarray(tangent(p, d))
            product = g*dy
            adj = abs(grad[:, i]-product.sum((0, 1, 2)))/abs(product).sum((0, 1, 2))
            print(label, error(dy, fd), "adjoint", adj)
            assert error(dy, fd).max() < (.01 if single else 1e-4)
            assert adj.max() < (.001 if single else 1e-8)


if __name__ == "__main__":
    for species, directory in zip(("cn", "oh"), sys.argv[1:], strict=True):
        with TemporaryDirectory() as tmp:
            experiment(Path(tmp), Path(directory).resolve(), species)
