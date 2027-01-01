"""Compare native aligned or Mueller scattering and a global gradient across JAX devices."""
import argparse
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, make_single_device_sharding
import numpy as np

from jaxpolrt import config_from_mapping, prepare_forward_camera, prepare_forward_illumination, render_forward


def prepare(n, *, mueller=False, sweep=False, shard_basis=False):
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    model = {"phase_function": "aligned_dipole"}
    if mueller:
        model = dict(phase_function="mueller", kappa_abs_m2_kg=.04, kappa_sca_m2_kg=.08)
    if sweep:
        model["volume_geometry"] = "sweep"
        directions = (2*np.indices((2, 2, 2)).reshape(3, -1).T - 1)/np.sqrt(3.)
    config = config_from_mapping({
        "input": {"cell_size_m": 3e13/n},
        "illumination": {
            **model, "frequencies_hz": [230e9, 345e9],
            "directions": directions.tolist(), "weights_sr": [4*np.pi/len(directions)]*len(directions), "krylov_restart": 8,
            "temperature_k": 15.,
        },
        "observation": {"oblique": {"image_shape": [5, 3], "los_direction": [1, 2, 3],
                                    "pixel_size_m": [7e12, 9e12], "ray_batch_size": 4}},
        "run": {"precision": "float64" if jax.config.x64_enabled else "float32"},
    })
    fields = dict(density=np.linspace(1e-13, 3e-13, n**3).reshape(n, n, n),
                  illumination_absorption_tensor_m2_kg=np.diag([.075, .030, .047]),
                  illumination_retardance_tensor_rad_m2_kg=np.diag([.16, -.08, .02]),
                  illumination_scattering_jones_real_sqrt_m2_kg=np.diag([.29, .20, .24])[None],
                  illumination_scattering_jones_imag_sqrt_m2_kg=np.diag([.01, .04, -.02])[None])
    if mueller:
        # Reciprocal phase table with opposite relative phase at two
        # intermediate cosines to exercise conversion between U and V.
        fields = dict(density=fields["density"], illumination_scattering_cosine=np.array([-1., 0., .5, 1.]),
                      illumination_mueller_matrix=np.array([
                          np.diag([1., 1., -1., -1.]),
                          [[1., .6, 0., 0.], [.6, 1., 0., 0.], [0., 0., .48, .64], [0., 0., -.64, .48]],
                          [[1., .6, 0., 0.], [.6, 1., 0., 0.], [0., 0., .48, -.64], [0., 0., .64, .48]],
                          np.eye(4),
                      ]))
    camera = prepare_forward_camera(config, fields)
    illumination = prepare_forward_illumination(config, fields, camera=camera)

    def predict(scale, mesh):
        output = render_forward(config, dict(fields, density=scale*fields["density"]), camera=camera,
                                illumination=illumination, angle_mesh=mesh, ray_mesh=mesh,
                                shard_krylov_basis=shard_basis and mesh is not None)
        return (output["illumination_iquv"] * 1e17, output["illumination_relative_residual"],
                output["illumination_converged"], output["illumination_camera_valid"])

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=3)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--mueller", action="store_true", help="use a full Stokes ordinate field")
    parser.add_argument("--sweep", action="store_true", help="eight oblique Mueller directions (FP64)")
    parser.add_argument("--shard-basis", action="store_true", help="also distribute GMRES storage")
    args = parser.parse_args()
    if args.sweep and not (args.mueller and jax.config.x64_enabled):
        parser.error("--sweep requires --mueller and JAX_ENABLE_X64=1")
    if args.size < 1:
        parser.error("--size must be positive")
    if args.distributed:
        jax.distributed.initialize()
    predict = prepare(args.size, mueller=args.mueller, sweep=args.sweep, shard_basis=args.shard_basis)
    mesh = Mesh(np.array(jax.devices()), ("rt",))
    scale = np.array(1., np.float64 if jax.config.x64_enabled else np.float32)
    if jax.process_index() == 0:
        print(jax.default_backend(), mesh, scale.dtype, args.size)
    for layout in (None, mesh):
        # On multiple processes all ranks must participate in the reference.
        rep = NamedSharding(mesh, P())
        if layout is None and jax.process_count() == 1:
            rep = make_single_device_sharding(jax.devices()[0])
        p = jax.make_array_from_process_local_data(rep, scale)

        def loss(scale):
            result = predict(scale, layout)
            return jnp.mean(result[0]**2), result

        jax.block_until_ready(p)
        t = time.perf_counter()
        step = jax.jit(jax.value_and_grad(loss, has_aux=True), out_shardings=rep).lower(p).compile()
        compile_seconds = time.perf_counter() - t
        hlo = step.as_text() or ""
        timings = []
        for _ in range(3):
            t = time.perf_counter()
            result = jax.block_until_ready(step(p))
            timings.append(time.perf_counter() - t)
        (value, (image, residual, valid, camera)), grad = jax.tree.map(lambda a: np.asarray(a.addressable_data(0)), result)
        peaks = np.max(abs(image), axis=(0, 1, 2))
        if jax.process_index() == 0:
            print("RT mesh", layout, "compile_s", compile_seconds, "first_and_warm_s", timings,
                  "temp_bytes", getattr(step.memory_analysis(), "temp_size_in_bytes", None),
                  "all_reduce_sites", hlo.count(" all-reduce(") if hlo else None,
                  "all_to_all_sites", hlo.count(" all-to-all(") if hlo else None,
                  "all_gather_sites", hlo.count(" all-gather(") if hlo else None)
            print("loss", value, "gradient", grad, "peaks", peaks, "residual", residual, flush=True)
        if not (valid.all() and camera.all() and (peaks > 0).all() and np.isfinite([value, grad]).all()):
            raise RuntimeError("invalid solve, camera or gradient")
        if layout is None:
            reference = image, grad
        else:
            tol = 2e-8 if jax.config.x64_enabled else 2e-4
            np.testing.assert_allclose(image/peaks, reference[0]/peaks, rtol=0, atol=tol)
            np.testing.assert_allclose(grad, reference[1], rtol=tol)


if __name__ == "__main__":
    main()
