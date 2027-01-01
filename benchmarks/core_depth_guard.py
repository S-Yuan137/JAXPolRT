"""Diagnostic only. Run in a fresh process with CoreFinder driver arguments."""

from dataclasses import replace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import jaxpolrt.forward as fw
import jaxpolrt.line_model as lm
from benchmarks import core_joint_camera as core
from jaxpolrt.dispersive import _formal_solve_lte_dispersive

prepare = fw.prepare_forward_camera
render = fw.render_forward
apply = fw._apply_observation


def prepare_sorted(*args, **kw):
    global sorted_camera, inverse
    geometry = prepare(*args, **kw)
    c = geometry.camera
    _, _, ns, depth = c.paths.length.shape
    sizes = np.count_nonzero(c.paths.length, axis=-1).max(axis=-1).ravel()
    order = np.argsort(sizes, kind="stable")
    inverse = np.argsort(order)
    paths = fw.RayPaths(*(a.reshape(-1, ns, depth)[order].reshape(a.shape) for a in c.paths))
    sorted_camera = replace(geometry, camera=replace(c, paths=paths))
    batch = geometry.settings.ray_batch_size
    lengths = np.pad(sizes[order], (0, -len(order) % batch)).reshape(-1, batch).max(1)
    print("tile depths", lengths, flush=True)
    return geometry


def restore(cfg, products, *args):
    for key, a in products.items():
        if key.endswith("iquv"):
            products[key] = a.reshape(*a.shape[:-3], -1, 4)[..., inverse, :].reshape(a.shape)
    return apply(cfg, products, *args)


def guarded(
    line, prepared, spectrum, velocity, field, ds, orient, temperature, sigma_v, batch, direct, continuum
):
    assert direct and continuum is None and prepared.emission is None and prepared.boundary is None
    assert line.dispersion is not False and len(line.transitions) == 1
    cat = prepared.catalog
    rest = spectrum["rest_frequency_hz"]
    dtype = rest.dtype
    shifts, weights, damping = [jnp.asarray(a, dtype) for a in (cat.shifts_hz_t, cat.weights, cat.damping_hz)]
    sigma = lm.radio_frequency_offset(rest, sigma_v[..., None])
    opacity = orient(prepared.extinction[0])[..., None]
    width = 5 if ds.shape[-1] % 5 == 0 else 4
    assert ds.shape[-1] % width == 0

    def chunks(x):
        flat = jnp.broadcast_to(x, ds.shape + x.shape[ds.ndim :])
        shape = (*ds.shape[:-1], -1, width, *flat.shape[ds.ndim :])
        return jnp.moveaxis(flat.reshape(shape), ds.ndim - 1, 0)

    parts = tuple(map(chunks, (ds, velocity, field, temperature, sigma, opacity)))
    present = jnp.any(parts[0] != 0, axis=tuple(range(1, ds.ndim + 1)))
    # Reversed paths have leading padding. Keep a block immediately
    # before the active suffix, including one block for an empty tile.
    keep = present | jnp.r_[present[1:], True]

    def image(inputs):
        nu, channel, incident = inputs
        shape = (nu.size,) + (1,) * ds.ndim
        nu, channel = nu.reshape(shape), channel.reshape(shape)
        initial = jnp.broadcast_to(incident.reshape(shape[:-1] + (4,)), (nu.size, *ds.shape[:-1], 4))
        carry = jnp.stack((initial, jnp.zeros_like(initial)))

        def step(state, inputs):
            active, (length, v, b, t, s, op) = inputs

            def advance():
                detuning = lm.radio_frequency_offset(rest, (v - channel)[..., None])
                matrix, _ = lm.zeeman_pattern_coefficients(
                    nu,
                    None,
                    s,
                    op,
                    b,
                    shifts,
                    weights,
                    t,
                    damping_hz=damping,
                    dispersion=True,
                    detuning_hz=detuning,
                )
                eta = matrix[..., :, 0]
                rho = jnp.stack((matrix[..., 2, 3], matrix[..., 3, 1], matrix[..., 1, 2]), axis=-1)
                sources = jnp.stack(
                    (lm.planck_nu(nu, t), lm.planck_nu_difference(nu, t, line.background_temperature_k))
                )
                return jax.vmap(lambda src, y: _formal_solve_lte_dispersive(eta, rho, src, length, y))(
                    sources, state
                )

            return lax.cond(active, advance, lambda: state), None

        result, _ = lax.scan(jax.checkpoint(step), carry, (keep, parts))
        return result[0], result[1]

    inputs = spectrum["frequency_hz"], spectrum["velocity_receding_m_s"], spectrum["boundary_iquv"]
    return lm._map_channels(image, inputs, batch, batched=True)


def wrapped(*args, **kwargs):
    kwargs["camera"] = sorted_camera
    with patch.object(fw, "_apply_observation", restore), patch.object(lm, "_render_overlapping", guarded):
        return render(*args, **kwargs)


def main():
    args = core.arguments()
    if args.group_by_depth or args.expanded:
        raise ValueError("Use the uniform, compact CoreFinder fixture")
    with (
        patch.object(core, "prepare_forward_camera", prepare_sorted),
        patch.object(core, "render_forward", wrapped),
    ):
        core.run(args)


if __name__ == "__main__":
    main()
