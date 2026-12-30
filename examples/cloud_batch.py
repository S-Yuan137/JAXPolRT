"""Fit a shared dust alignment law to five synthetic clouds with native JAX."""
import argparse

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from jaxpolrt import config_from_mapping, render_forward


def predict(params, cloud):
    """Return Q,U in 1e-17 SI units, ordered by x, y, band, Stokes."""
    config = config_from_mapping({
        "input": {"cell_size_m": 1e14},
        "dust": {"temperature_k": 14., "kappa_i_m2_kg": 1., "kappa_p_m2_kg": .2},
        "observation": {"los_axis": "+z", "dust_frequencies_hz": [230e9, 353e9]},
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32"},
    })
    feature = jnp.log(cloud["density"] / 1e-15)
    alignment = jax.nn.sigmoid(params["bias"] + params["slope"] * feature)
    image = render_forward(config, dict(cloud, dust_alignment=alignment))["dust_iquv"]
    return jnp.moveaxis(image[..., 1:3], 0, 2) * 1e17


def samples():
    rng = np.random.default_rng(14)
    shape = (5, 8, 6, 7)
    clouds = {"density": 1e-15 * np.exp(.6 * rng.normal(size=shape)),
              "magnetic_field": 1e-8 * rng.normal(size=(*shape, 3))}
    truth = {"bias": .6, "slope": -.8}
    target = jax.vmap(predict, in_axes=(None, 0))(truth, clouds)
    weights = rng.uniform(.1, 1., target.shape)
    weights[0, :6] = 0.  # fewer usable measurements in the first scene
    return clouds, target, weights


def place(batch, mesh):
    clouds, targets, weights = batch
    # Pad with a valid scene, never a vacuum or an invalid solve. Only
    # sample weights change. All real samples contribute to the denominator.
    missing = (-len(weights)) % mesh.shape["data"]

    def extend(a):
        return jnp.concatenate((a, jnp.repeat(a[-1:], missing, axis=0)))

    maps = NamedSharding(mesh, P("data", "sky"))
    return (jax.device_put(jax.tree.map(extend, clouds), maps),
            jax.device_put(extend(targets), maps),
            jax.device_put(np.pad(weights, [(0, missing)] + [(0, 0)]*(weights.ndim-1)), maps))


def loss(params, batch, *, microsteps=1):
    # Split within each data shard. Keep its leading data index mapped.
    def split(a):
        return a.reshape(-1, microsteps, *a.shape[1:]).swapaxes(0, 1)

    def accumulate(total, part):
        clouds, targets, weights = part
        signal = jax.vmap(predict, in_axes=(None, 0))(params, clouds)
        return total + jnp.sum(weights * (signal - targets)**2), None

    numerator, _ = jax.lax.scan(jax.checkpoint(accumulate), 0., jax.tree.map(split, batch))
    return numerator / jnp.sum(batch[2])


def update(params, batch, *, microsteps=1):
    value, grad = jax.value_and_grad(loss)(params, batch, microsteps=microsteps)
    updated = jax.tree.map(lambda p, g: p - .5*g, params, grad)
    return updated, value, grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sky", type=int, default=1, help="devices across the 8 independent sky rows")
    sky = parser.parse_args().sky
    if sky < 1 or 8 % sky or jax.device_count() % sky:
        parser.error("--sky must divide both 8 and the device count")
    mesh = Mesh(np.array(jax.devices()).reshape(-1, sky), ("data", "sky"))
    rep = NamedSharding(mesh, P())
    params = jax.device_put({"bias": 0., "slope": 0.}, rep)
    batch = place(samples(), mesh)
    count = batch[2].shape[0] // mesh.shape["data"]
    step = jax.jit(lambda p, b: update(p, b, microsteps=count), out_shardings=rep)
    for _ in range(4):
        proposal, value, grad = step(params, batch)
        if not all(np.isfinite(float(x)) for x in jax.tree.leaves((value, grad, proposal))):
            raise RuntimeError("reject nonfinite update")
        params = proposal
        print("pre-update loss", float(value), "updated parameters", params)


if __name__ == "__main__":
    main()
