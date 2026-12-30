# Distribute a camera over a JAX mesh

The Python entry point on the development branch accepts
`render_forward(..., camera=camera, ray_mesh=mesh)` for oblique observations.
Omit the keyword for the usual single-program render. The TOML schema and
CLI do not select a mesh. Install this checkout, then run the
[training loss example](../examples/ray_mesh.py) from its root.

```sh
python -m pip install '.[test]'
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 JAX_ENABLE_X64=0 python examples/ray_mesh.py
python -m pytest -q tests/test_ray_mesh.py
```

The tests start fresh processes for FP32 and FP64. Four logical CPU
devices exercise SPMD execution on one host. They share cores and memory.
Use them for correctness, not as a GPU speed estimate.

## Placement and differentiation

Use a concrete one-dimensional `jax.sharding.Mesh` with the default Auto
axis type. Close over the mesh, catalogs, configuration and prepared
geometry in a function of dynamic field or parameter PyTrees. Rebuild
geometry for new viewing directions, grid or pixel settings. Compile the
whole loss and its gradient together. Pass replicated parameters with
`NamedSharding(mesh, PartitionSpec())`. The example differentiates a
log-density scale and a magnetic amplitude. Replace the zero target with
a calibrated observation in the same scaled units. A standard optimizer
can consume the resulting gradient tree directly.

* Each device scans a contiguous subset of complete pixel tiles using
  [jax.shard_map](https://docs.jax.dev/en/latest/_autosummary/jax.shard_map.html).
  All subpixels, channels and ordered segments of a pixel stay together.
  The ray batch cap is **per device**. For N pixels in a depth group and D
  devices, let L = ceil(N/D), T = ceil(L/cap). Each device scans T tiles
  of ceil(L/T) pixels. Excess slots carry zero length and are removed
  before observation or loss, including when N < D. Real missed rays
  still return the physical boundary. Depth grouping restores the original
  pixel order after each group has been trimmed.
* The result is one global image. Beam convolution uses a replicated
  complete image with the original exterior convention. No tile has an
  artificial beam edge. The receiver still integrates propagated spectra.
  This can require an all-gather and full cube storage on every device.
  Without a beam, request a divisible output layout via JIT out_shardings
  if needed. Reshaping or reordering can still incur communication.
* Take a single global sum or mean over the intended samples. For
  unequal weights divide the global weighted sum by the global weight
  sum. Do not psum or average the returned gradients again. JAX transposes
  the tiled computation and combines cotangents for replicated inputs.
  Scale SI signals before squaring in FP32. Preserve failed solves as
  failures through the objective.
* World fields, population solutions, host geometry preparation,
  illumination and column projection are not domain decomposed.
  Memory for the cloud must fit per device. Existing checkpoint replay
  bounds transport intermediates. Channel batching bounds local work.
  A nonlocal rate or scattering operator still sees the whole domain.
  Independent subcloud solves would change both the fixed point and its
  implicit gradient. Scaling these operators requires distributed angular
  or chord sums **inside** the residual and its transpose.

## Hardware acceptance

On a provisioned GPU machine follow [CUDA setup](cuda.md), verify
`jax.devices()` and run the example with `JAX_PLATFORMS=cuda` and
`JAX_ENABLE_X64=0`, then 1. Compare one and multiple devices on identical
inputs, checking every Stokes component, loss, JVP and gradient. Warm
up separately and synchronize with `jax.block_until_ready`. Record
peak memory, compilation, collective time and warm throughput.

For multiple processes follow the [JAX multi-controller guide](https://docs.jax.dev/en/latest/multi_process.html).
Call `jax.distributed.initialize()` before device discovery on every
process. Construct the same global mesh and execute calls in identical
order. Supply identical replicated data and geometry on every process,
using `jax.make_array_from_process_local_data` for global arrays. Inspect
addressable shards locally. Test cross-host reductions and communication
cost before relying on this deployment. Multi-host and CUDA performance
remain unverified.
