# Distribute cameras and nonlocal angular transport over a JAX mesh

The Python entry point on the development branch accepts
`render_forward(..., camera=camera, ray_mesh=mesh)` for oblique observations.
Omit the keyword for the usual single-program render. The TOML schema and
CLI do not select a mesh. Install this checkout, then run the
[training loss example](../examples/ray_mesh.py) from its root.

```sh
python -m pip install '.[test]'
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 JAX_ENABLE_X64=0 python examples/ray_mesh.py
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 JAX_ENABLE_X64=1 python examples/nonlocal_mesh.py
python -m pytest -q tests/test_ray_mesh.py tests/test_angle_mesh.py tests/test_distributed_forward.py
```

The tests start fresh processes for FP32 and FP64. Four logical CPU
devices exercise SPMD execution on one host. They share cores and memory.
Use them for correctness, not as a GPU speed estimate.

## Spatially distributed excitation

For one large cloud, pass a **1D** mesh to
`solve_nonlocal_cartesian(..., cell_mesh=mesh)` or use
`render_forward(..., column_mesh=mesh, nonlocal_geometry=geometry, ...)`.
Prepare excitation geometry on the physical grid. Use fixed directions,
regular scalar or XYZ spacing, and an explicit `krylov_restart`. Row basis
partitioning is automatic. Cell properties can vary freely. Different
widths within one coordinate axis are unsupported.
Leave `angle_mesh`, `ray_mesh` and `shard_krylov_basis` unset.
X, Y and the camera partition dimension must divide evenly across devices.
Do not pad the cloud with repeated cells. These would change the radiation.

Place XYZ material on X slabs with `NamedSharding(mesh, P("rt"))` for
a mesh axis named rt. Pin large diagnostic outputs and gradients to the
same layout with JIT output shardings. For axial rules, Y and Z sweeps already have whole
columns. For ±X, JAX redistributes profile tiles and coefficients to Y
slabs, then restores X ownership of the means. Each column sees the
external bath once. Weighted rates, convergence and the implicit linear
solve span the entire cloud. The camera takes the resulting populations
in its own slab layout. Keep oblique routes as dynamic JIT inputs.

For oblique quadrature each direction uses a permutation of complete
XY rows, with the larger absolute direction component in cell units as
the row coordinate. Subtracting the floored transverse drift from the
column index groups cells by ray intercept. Only storage wraps around.
The original open-grid path template still sets segment lengths and
terminates rays at the cloud surface. No interpolation or full path
table is required.

For a centre chord the transverse displacement from an upstream cell
centre is bounded by (1 + |slope|)/2 in cell units. An off-centre chord
adds at most the same displacement in the target. Since |slope| ≤ 1,
subtracting the two floored row shifts leaves an integer difference
of at most one or two columns respectively. A strip of width W thus
needs 2/W or 4/W extra field storage. Off-centre rules require at least
two cells per device in both X and Y.

For `chord_order > 1`, use `chord_layout="grouped"` to exchange halos once
per direction and spectral tile. Each chord keeps its own entry point,
half length, upstream segments and volume weight. The original
`"compact"` layout also works but repeats exchanges per chord. At the
low level pass the three outputs of `prepare_chord_quadrature` as
`directions`, `angle_weights`, `paths` and omit `cell_size_m`. Explicit
per-cell path tables remain unsupported with `cell_mesh`.

The [two-transition example](../examples/nonlocal_mesh.py) differentiates
a beam and receiver loss through an oblique camera with respect to both
log abundance and the full density grid. It prints compiled memory estimates,
collective site counts, first and repeated execution times and local shapes.

```sh
JAX_NUM_CPU_DEVICES=4 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/nonlocal_mesh.py --cells 8 --oblique-rule --chord-order 2
# Hardware acceptance on four visible GPUs
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 python examples/nonlocal_mesh.py --cells 8 --oblique-rule --chord-order 2
```

Check finite gradients, global balance, loss and gradient agreement with
one device and local slab shapes. Redistribution adds communication per
spectral tile and per iteration. Prefer angular parallelism if material
fits and this traffic dominates. Host preparation still uses the full grid.

### Rayleigh moments on spatial slabs

The low-level `solve_rayleigh_cartesian(..., cell_size_m=spacing, cell_mesh=mesh)`
uses the same centre-chord exchange for open, oblique angular rules
and the same complete-column redistribution for signed axial rules.
Use GMRES with the default tiled transport. Omit explicit paths,
`angle_mesh`, `shard_krylov_basis` and `oblique_sweep`. All six coherency
components, the incident term and the implicit transpose use the full
cloud. The returned moments and material gradients can use the same X
layout as the material.

For a standalone Rayleigh illumination model, supply `column_mesh` to
**rendering only**. Prepare the ordinary camera and lighting geometry on
the physical grid. In this mode material is partitioned on X for any
view. Use a 1D mesh dividing X and Y, without padding. Keep any fixed
source positions and grid spacing consistent with the prepared scene.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jaxpolrt import prepare_forward_camera, prepare_forward_illumination, render_forward

# cfg has a single oblique camera, a beam and standalone Rayleigh illumination.
mesh = Mesh(np.asarray(jax.devices()), ("rt",))
slabs = NamedSharding(mesh, P("rt"))
camera = prepare_forward_camera(cfg, fields)
lighting = prepare_forward_illumination(cfg, fields, camera=camera)

def loss(density, scene):
    out = render_forward(cfg, dict(scene, density=density), camera=camera, illumination=lighting, column_mesh=mesh)
    scaled = out["illumination_beam_iquv"] * 1e15  # choose a scale for the SI data
    ok = out["illumination_converged"].all() & out["illumination_camera_valid"].all()
    return jnp.mean(scaled**2), ok

scene = dict(fields)
rho = jax.device_put(scene.pop("density"), slabs)
(value, valid), density_grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(rho, scene)
```

Use floating material inputs. Place other large XYZ fields on the same
slabs and use `P(None, "rt")` for band-first volumes. Freeze geometry
when updating the model. Reject invalid images, solves or nonfinite
gradients before an update. Only the continuum bands enter this beam
loss. Velocity receivers belong to spectral lines.

Use GMRES with `volume_geometry="auto"` or FP64 `"streamed"`. Spatial
placement selects compact paths even for small clouds. FP32 supports
axial **volume** directions without stars, including oblique cameras.
Use FP64 for oblique volume directions and point sources. Each slab
sums its own stellar optical depths. A reduce-scatter delivers the
total to each target owner before attenuation and direct moment
injection. Direct detector light is added separately once. Set
`illumination.ray_batch_size` at least as large as the device count
when using stars. Material, moment and Krylov fields can stay sharded.
Camera paths and images can still be replicated, and host preparation
of spatial boundary stencils scales with angles times cells. Check
the compiled layout when retaining volume outputs. Mixed line or dust
models, aligned and Mueller illumination use other layouts.

On four logical CPU devices (JAX 0.12.1, FP64), a 16³ eight-direction
Rayleigh loss and material gradient with restart 8 used 1.97 MB of
compiler-estimated temporary storage per device versus 2.93 MB with
angular and basis sharding. Warm calls took 3.05–3.80 s versus
1.26–1.56 s. Use this layout for capacity. Measure compilation,
collective costs and peak memory on the intended hardware.

## Large axial clouds

Use `render_forward(config, fields, column_mesh=mesh, column_count=width, ...)`
for a single axial LOS with independent columns. It runs the existing
dust, LTE, prescribed population and local escape kernels on spatial
slabs. No cell along a column is split. The photon order, magnetic signs,
incident boundary and ordered segment updates are unchanged. For oblique cameras see below.
For standalone illumination see [Rayleigh slabs](#rayleigh-moments-on-spatial-slabs). Multiple independent column views require another layout. For nonlocal
excitation see [spatially distributed excitation](#spatially-distributed-excitation).

Partition the **second sky axis**, which is never reversed. For either
sign of X, Y or Z the corresponding world dimension is Z, X or Y,
respectively. For example, use `P(None, "rt")` on XYZ and XYZ-vector
arrays for a Z sightline. The mesh can be 1D or (data, rt) under
`vmap`. Use full XYZ spatial shapes, uniform scalars or uniform component
vectors. Supply scalar parameter leaves. A per-cell collider ratio in
the parameter tree is unsupported. Geometry and spectral boundary arrays
are replicated. The regular axial grid needs no path table.

The [column example](../examples/column_mesh.py) uses
`jax.make_array_from_callback` so the caller need not first materialize
a volume on one device. Replace a synthetic reader with e.g.
`columns(a.shape, 1, mesh, a.__getitem__)` for an SI XYZ field opened by
`a = np.load("density.npy", mmap_mode="r")`. Each process needs consistent
access to the same global data. Stage compressed inputs separately.
Pad the positive end to a multiple of RT size with copies of a valid
column, including on entirely padded shards. Supply the unpadded width as
`column_count` (default is the entire input width). The renderer trims
the sky images **before** convolution and receiver integration and trims
world-grid diagnostics on their original axis. Padded material must still
be physically valid. Avoid returning large uneven diagnostics from JIT
if only a scalar convergence check is needed, as uneven output layouts
can cause replication.

From an installed checkout run the two-level OH example with dust, a
Gaussian beam, three finite channels and gradients of the shared
parameters and all material arrays. Use `--los=-x` to change orientation.

```sh
python examples/oh_nonlocal_scene.py --output-dir build/columns
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_NUM_CPU_DEVICES=4 python examples/column_mesh.py build/columns --size 40
```

Compare with `--auto` on the same divisible grid and with one device.
For one GPU host set `JAX_PLATFORMS=cuda` instead and omit the CPU device
count. Verify losses, gradients, slab shapes and collective operand sizes.
On JAX 0.12.1 with four logical CPU devices, automatic placement gathered
full-volume intermediates including complex arrays of shape (4,40,40,40,1).
Explicit column placement gathered only images and reduced per-device
compiled temporary storage from 84.20 to 68.48 MB (273.90 MB on one
device). Input and gradient buffers were about 1.15 MB each per shard.
These compiler estimates exclude runtime allocator overhead. Complete
image planes for FFTs and local transport intermediates still need to fit.
These measurements do not establish a feasible 512³ training run.

### Axial camera memory

Set `[run]` → `axial_tile_rows = 4` in TOML or the corresponding
mapping key. Omit it for the original full-height camera. This positive
integer caps the first sky dimension of each line and dust transport
call, independently of `channel_batch_size` and second-axis sharding.
Oblique views already have ray batches and reject this option.
Illumination itself is unaffected.

The global excitation solve and its residual stay outside the tiles.
A checkpointed JAX map selects complete ordered columns and evaluates
the existing channel blocks, profiles and Stokes scans on demand.
Reverse mode replays a tile from the material and incident spectrum.
It never inverts an absorbing segment. Extra copies of the last row
are trimmed before the native-plane beam and channel response.
For training, reduce weighted errors on the physical output as
`sum(w * error**2) / sum(w)` with broadcast weights and positive total
weight. Do this once on global arrays. Do not average tile means.
The example uses separate weighted means for line and dust.

**Capacity plan.** The line and dust scans already checkpoint segment
responses. The large reverse workspace in axial Zeeman transport includes
channel-block propagation matrices over the whole local slab. Bound that
workspace first. The material, global populations, complete camera products
and requested voxel gradients can still dominate. In particular, gradients
of a compact law need less output storage but may still require volume
temporaries. Nonlocal transport already checkpoints frequency blocks and
uses an implicit root with partitioned Krylov storage. Keep both primal
and transpose checks. Do not truncate the cloud or differentiate a shorter
iteration to fit memory.

Run [the probe](../examples/gradient_memory.py) from an installed checkout
with the same devices and precision for both settings. It compares scalar
loss, shared parameter derivatives and derivatives of the material inputs.
The nonlocal example varies abundance or density and keeps its 5×3 oblique
camera fixed. Its cost is not a camera tiling comparison.

```bash
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4
python examples/gradient_memory.py --cells 32
python examples/gradient_memory.py --cells 32 --tile-rows 4
python examples/gradient_memory.py --cells 16 --nonlocal-line
```

JAX 0.12.1, four logical CPU devices, FP64, 32³ OH LTE plus dust,
12 Gauss nodes in blocks of four, 32² pixels. The two runs use the
same physical inputs and objective. XLA estimates below are bytes
per device. Timings are medians of three synchronized calls after
compilation and one first execution, in seconds.

| Signature | Arguments | Output | Temp default | Temp 4 rows | Warm default | Warm 4 rows |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 589840 | 8 | 8540504 | 1681312 | 0.106 | 0.117 |
| Two shared log scales | 589840 | 40 | 27276304 | 4700792 | 0.449 | 0.522 |
| All five material fields | 589840 | 589880 | 35083792 | 5808120 | 1.025 | 0.412 |

Aliased bytes were zero. The shared reverse HLO has a
`f64[4,32,8,32,4,4]` matrix buffer (4 MiB). With four rows it is
`f64[4,4,8,32,4,4]` (512 KiB). Loss was 0.3264367434138844 in both
runs. Small CPU timings vary and the shared gradient slowed down.
Use tiling for capacity and measure throughput on the target hardware.

The separate 16³ two-window nonlocal run used 13576 argument bytes,
zero alias bytes and 8/32/8216 output bytes (loss, abundance, density).
Temps were 1309800/2412744/2413000 bytes and warm medians
0.461/1.255/0.736 s. Both pullbacks retained seven [4096,2] and
four [4096,3] FP64 leaves, including captured inputs. These counts
are not additive memory estimates. Row tiling does not address this
global solve.

**Hardware acceptance.** On a single GPU host start with the small
case above using `unset JAX_NUM_CPU_DEVICES` and `export JAX_PLATFORMS=cuda`.
Confirm the printed backend and mesh. Repeat with `JAX_ENABLE_X64=0`.
Use `--residuals` on small inputs for AD residuals and XLA's
`XLA_FLAGS=--xla_dump_to=/path/to/private/directory` for optimized
buffer reports. Use `--signature material` (or `shared`, `forward`) to isolate device
peaks. Inspect allocator high-water marks and a device trace, including
collectives and any full-slab scatter in the transpose. A compiler
estimate is not peak HBM. Compare cold compile, first execution and
synchronized warm median separately.

Compare against untiled FP64 on the same grid. Check finite excitation
and gradients, every native and receiver Stokes component separately,
the JVP/VJP dot product and a centered directional difference over a
step-size plateau. For the small OH example aim for peak-normalized
component and gradient disagreement below 1e-8 in FP64 or 1e-4 against
same-precision untiled FP32. Check absolute error near nulls. Recheck
physical accuracy against FP64 before accepting FP32. Keep the existing
geometry restrictions. No half-precision transport is assumed.

Increase to 64³, 128³, 256³ and only then 512³, checking available
memory each time. `--compile-only` still builds the sharded inputs.
Compare time at matched accuracy including replay. Avoid donation when
reusing inputs for comparisons. Consider donation or host offload only
after profiling live buffers. This probe does not launch multiple hosts.

### Depth replay for long axial Zeeman columns

Set `axial_depth_block = 16` in a named `zeeman`, `zeeman_populations`,
`zeeman_escape_probability` or `zeeman_nonlocal` window. Omit it for
the original path. Use an axial view, dispersion and either direct
contrast or Gauss sampling. This positive integer caps consecutive
layers within a channel block and works with `run.axial_tile_rows` and
`column_mesh`. Local or globally coupled scalar populations are solved
before camera replay. The option does not reduce excitation storage.

A checkpointed scan carries absolute Stokes and contrast separately.
For pure LTE with a blackbody boundary it feeds the seven independent
coefficients directly into the Jones propagator. For prescribed or
solved populations, explicit Stokes boundaries or mixed dust, it uses
the existing matrix response with both source vectors. Every block
forms the shifted source against the original incident spectrum,
including the dust contribution. Separate dust bands are unaffected.
The physical boundary enters once, and contrast uses the original bath
throughout. A partial block repeats valid material with zero extra path.
Only the block inputs and carry are needed to replay the local solve.
No transmission is inverted. Global material, images and their gradients
can still dominate memory.

From the same environment as above, compare these commands in fresh
processes. Use the hardware acceptance settings above for CUDA.

```bash
python examples/gradient_memory.py --cells 16 --depth 128 --tile-rows 4
python examples/gradient_memory.py --cells 16 --depth 128 --tile-rows 4 --depth-block 16
```

Both LTE runs use a 16² camera and the same 5×10¹⁴ m box, 128 layers, 12 OH
nodes, beam, receiver, dust and weighted loss. On four logical CPU
devices in FP64 (JAX 0.12.1), the loss was 0.31928523565493455 in
both runs. XLA reported 589840 argument bytes per device and no
aliases. Output bytes were 8, 40 and 589880 respectively.

| Per-device temp bytes | Row tiles | Row tiles + 16 layers |
|---|---:|---:|
| Forward | 2586016 | 1042440 |
| Shared gradient | 7931384 | 2220800 |
| Material gradient | 9965496 | 3016768 |

In isolation, skipping matrix assembly without depth blocking used
7918648 material-gradient temp bytes. Passing pre-split rows as map
inputs removed six full-slab scatter-add sites from the optimized
material backward HLO, but only reduced the original 9965496 bytes
to 9850808 and increased forward temps. Combined with depth replay
it used 2874752 bytes. The extra field packing was not retained.
Revisit it if GPU traces show significant repeated gradient writes.

In a separate sequential run, warm medians of three synchronized calls
after the first were 0.086/0.412/0.391 s without and 0.172/0.430/0.489 s
with depth blocking. Compile times were 4.7/17.7/19.4 s versus
5.7/22.5/23.8 s. Prefer the original path when it fits unless your
hardware measurements favor replay. No GPU speedup is inferred.

The independent five-layer check in `test_nonlte_zeeman.py` uses
SciPy Voigt profiles and ordered 5×5 exponentials. For a hardware
comparison include nondivisible depths, an opaque foreground and
weak polarized channels. Check absolute and contrast products before
beam convolution, then receiver outputs and directional derivatives.

**Mixed camera acceptance.** From an installed checkout on one CUDA
device, run each variant in a fresh process. Repeat with x64 disabled.

```bash
unset JAX_NUM_CPU_DEVICES
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda JAX_ENABLE_X64=1
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --tile-rows 4 --signature material
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --tile-rows 4 --signature material --depth-block 8
```

This uses synthetic prescribed OH, polarized incident Stokes, mixed
dust and separate dust bands. Check the backend, loss and gradients
against the untiled run, then measure allocator peak separately from
compiler estimates. Use the same beam and channels at larger sizes.

In a separate four-logical-CPU stress check using the two CN transitions
from `test_nonlte_zeeman.py`, an 8×8×65 grid, four-row tiles and twelve
Gauss nodes, eight-layer replay reduced compiled per-device material
gradient temps from 3702232 to 1147288 bytes in FP64 and 1861200 to
581712 in FP32. FP64 argument/output/alias bytes stayed at
108192/108264/0. FP64 synchronized warm medians over three calls were
0.317 and 0.215 s respectively. Compilation took 27 and 31 s.
These timings are host dependent. In a receiver-only sensitivity check,
rounding just the magnetic field in units of 1e-8 T through FP16 before
FP64 transport changed a field-gradient component by about 5e-4 of
its peak. No lossy storage policy is enabled.

## Oblique cameras with distributed material

For a fixed orthographic view, `column_mesh` also supports independent
dust and molecular transport across XYZ slabs. Use the **physical**
grid shape at preparation. The camera chooses the axis with the highest
cell crossing rate, accounting for unequal spacing. Use `camera.axis`
to partition each material field and repeat valid edge cells at the
positive end to a multiple of RT size. The prepared rays only visit
physical cells. Omit `column_count`. Use the same mesh for both calls.

```python
physical = {"density": jax.ShapeDtypeStruct(shape_xyz, dtype)}
camera = prepare_forward_camera(config, physical, column_mesh=mesh)
# With cell_size_m in config, the density shape is sufficient above.
# Use the columns() reader from examples/column_mesh.py with camera.axis.

@jax.jit
def observe(padded_fields, camera):
    return render_forward(config, padded_fields, camera=camera,
                          line_catalogs=catalogs, column_mesh=mesh)
```

Pass the prepared camera as a dynamic PyTree argument so its path arrays
stay sharded. Keep it fixed under differentiation. Rebuild after changing
the physical grid, camera, precision or mesh. The host still constructs
the original ray table during preparation. Routing visits one tile
at a time for sizing and packing. Each process builds only its owned
send and lookup shards and supplies lengths by destination through
JAX callbacks. The returned camera retains
sharded routes and small static geometry, including the pixel permutation
when depth grouping is used.

For a fixed 48³ cloud on four logical CPU devices, a 128² FP64 camera
with nine subrays, depth 96 and 64 pixels per tile used 435 MiB peak
process RSS versus 663 MiB with full host staging. All three routing
arrays matched byte for byte. This concerns the slab camera, not the
ordinary illumination camera. The original path table still costs
pixels × subrays × depth × (index bytes + length bytes) per host.

For hardware acceptance, first compare a small scene and gradients
against one device. Scale the solver alone with the fixed 5×3 camera
in `nonlocal_mesh.py`, then hold the grid fixed and vary image shape
and subpixels. Record path sizes, preparation RSS, compiled memory,
allocator peak and collective costs before increasing both dimensions.
Check available memory before attempting 512³. For multiple hosts
initialize JAX before device discovery on each rank, as in
`nonlocal_batch.py --distributed`. The solver example does not initialize
a cluster. Use a shared, job-private `JAX_COMPILATION_CACHE_DIR` trusted
by all ranks. Separate cold compilation, a verified cache hit in fresh
processes, and synchronized in-process warm calls. Check every rank
and report the slowest.

Each tile requests unique cell indices from each slab. A JAX all-to-all
exchanges the requested coefficients in fixed-size buffers padded to
the largest pair in each depth group. The receiving device restores
the original far-to-near sequence for each subray. This preserves the
incident boundary, misses, zero-length slots, channel blocking and
noncommuting layer order without multiplying partial transfer matrices.
AD sends sensitivities back to cell owners and sums repeated visits.
Only after native transfer and subpixel averaging are pixels reassembled
for beam and channel response. Material and local excitation stay on
slabs. The restrictions for independent columns apply here too.
Conservative column-density projection and illumination are unsupported with this slab camera. Use `ray_mesh` when replicated material fits
and communication dominates.

After generating the catalogs above, compare with `--auto` (replicated
material with `ray_mesh` for this oblique case):

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_NUM_CPU_DEVICES=4 python examples/column_mesh.py build/columns --size 40 --oblique
```

In this 16×16 camera test on four logical CPU devices (JAX 0.12.1,
FP64), the compiled loss and material gradient used about 6.5 MB of
temporary memory per device versus 17.5 MB with replicated material.
The slab executable gathered images and exchanged tile buffers, with
no full-volume gather. The extra exchanges cost CPU time. Check actual
collective shapes and latency on target hardware, especially for large
meshes and small ray batches. Peak host preparation memory, spectral
images, and per-device material and AD buffers still bound problem size.

## Oblique placement with replicated material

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
* Beam FFTs require complete spatial planes. With at least D native
  samples per spectrum the renderer asks XLA to redistribute pixels
  onto the frequency axis before convolution. Shorter spectra stay
  replicated. This decision is independent for each window and dust.
  For fewer than D **bins**, a window can still have many Gauss nodes.
  With a bin count divisible by D, contiguous frequency shards keep
  complete Gauss bins together. Otherwise a bin can straddle shards.
  XLA handles uneven internal partitions. The global weighted reduction
  and general overlap matrix still use only real samples. Receiver bins
  have their own output layout. No beam leaves placement to JAX.
* To retain sharded outputs, give `jax.jit` matching `out_shardings`.
  For example, return just a beam cube with
  `NamedSharding(mesh, PartitionSpec("ray"))` for a divisible leading
  frequency count on the example mesh. For an extra leading transition
  axis use `PartitionSpec(None, "ray")`. Uneven internal partitions
  cannot be returned as uneven JAX arrays. Choose another divisible axis
  or reduce to the objective inside JIT. Returning all products replicated
  may still gather entire cubes. No tile has an artificial beam edge.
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

## Nonlocal angular reduction

Pass `angle_mesh=mesh` to `render_forward` to distribute nonlocal line
excitation, Rayleigh scattering, aligned dipole and tabulated Mueller scattering. Pass `ray_mesh=mesh` for the oblique
camera, including diffuse Mueller and dipole images. The two stages use the same
devices in sequence. You can use either keyword alone. With an axial
camera or a list of axial views, use only `angle_mesh`. Supplying it
without a supported volume solve raises an error.

The [training example](../examples/nonlocal_mesh.py) prepares geometry and
a three-level tutorial catalog outside JIT. Two transitions in one named
group share one population solution. The dynamic inputs are material
fields, a log abundance and a target array. Check convergence and finite
loss and gradients before an optimizer update. A different named group
still gets its own nonlocal solve, even if two groups share geometry.
Each can have distinct radiation, collisions and gradients.

For polarized `zeeman_nonlocal` windows, the [Gauss camera rule](forward.md#fixed-gauss-nodes-for-named-zeeman-windows)
is independent of the rate integration grid. The population problem
remains scalar. Neither the beam nor receiver affects level excitation.

The low-level solvers `solve_nonlocal_cartesian`, `solve_rayleigh_cartesian`
and `solve_aligned_cartesian` also take `angle_mesh`. Dipole transport
combines weighted coherency tensors in the thermal and boundary term and
each scattering operator application. The direct stellar term enters
once outside that sum. Its camera image and the Rayleigh local
preconditioner keep their previous placement. Aligned grains use nine
real components per Hermitian world coherency, including the imaginary
off-diagonals needed for circular polarization. Each direction applies
its own extinction and retardance along the ordered ray before projection
to that common basis. Keep the positive, energy-consistent quadrature
for the whole mesh. A valid rule must integrate the direction dyads.
Tabulated Mueller transport retains a coupled angular field, so this
coherency sum does not apply to it. Pass `angle_mesh` to
`solve_mueller_cartesian` or to the full-field illumination pipeline.
The last mesh axis distributes outgoing directions. Each phase row
already includes all incoming weights. Padded outgoing sweeps repeat
a valid row and are discarded before the next iteration. The global
residual and implicit transpose include every physical direction.
The compact camera-only solver keeps its existing placement.

With `oblique_sweep=True`, the phase matrix mixes complete angular
vectors at local cells. JAX redistributes the result for full XYZ
sweeps per outgoing direction. Explicit paths and streamed tiles keep
the one-row contraction and may replicate incoming fields. Optional
`shard_krylov_basis=True` partitions GMRES basis storage separately,
including active-cell and angular-rank restrictions. Material, geometry
and some working vectors can still be replicated.

Run the two-band camera loss and gradient comparison with

```sh
JAX_NUM_CPU_DEVICES=4 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/aligned_mesh.py --size 16 --mueller --sweep
```

On four logical CPU devices with JAX 0.12.1, this FP64 case reduced
compiled temporary storage from 22.43 to 7.90 MB per device. Two warm
calls took 3.07 and 2.92 s serially versus 1.04 and 1.26 s distributed.
The distributed executable still had 20 all-gather sites alongside
7 all-to-all and 42 all-reduce sites. These are static counts, not
communication volumes or GPU predictions. For the axial rule, replace
`--sweep` with `--shard-basis`. Its warm times overlapped in our test.

For a topology check with two hosts and two visible GPUs per process,
run `examples/nonlocal_batch.py` with identical inputs on both hosts
and one process per host. Compare `--distributed --rt 2 --rt-placement local`
with `--distributed --rt 2 --rt-placement cross`. Check the printed
process/device rows, local density slices and pooled update. Process
placement only describes host placement under this launch convention.

The line and continuum solvers share material fields as configured.
A joint objective does not introduce radiative feedback between them.
Mesh selection is Python-only.

For line excitation and dipole scattering, weights are normalized once globally. Each device scans a disjoint block
of directions with full upstream paths. A final partial block repeats a
valid direction with zero weight. The original positive-weight checks
and profile coverage use the unpadded rule. A JAX `psum` combines the
weighted contributions at every cell **inside** the fixed point and
residual, and in the final occupation calculation. The existing implicit
linear solve and its transpose therefore include remote coupling. The
sum order changes and can affect marginal convergence decisions.
Failure tolerances are unchanged.

Material, geometry preparation, coverage checks and Krylov vectors still
need room per device. The global reduction scales with cells and transitions
and recurs in the iterative solves. Use enough directions to amortize this
cost and measure the actual objective. A large device count with a small
angle rule can leave devices doing only padding.

## CPU checks and limits

With JAX 0.12.1 and four logical CPU devices, a 64×64 oblique dust
camera (32 bands, 7×7 Gaussian, FP64) used a pixel-to-frequency
all-to-all instead of the full-cube all-gather in commit `8103246`.
For a mean squared beam signal and its density-scale gradient, the
compiled temporary buffer estimate fell from 15.58 to 3.98 MB per
device. This is XLA `memory_analysis().temp_size_in_bytes`, not process
RSS or a general speedup. Inspect `lower(...).compile().as_text()`
for the actual collectives with your own shapes and returned products.

A separate 4³ two-level check with six oblique directions on four
logical devices reproduced the unsharded mean upper fraction and
temperature gradient. The compiled value-and-gradient temporary estimate
**increased** from 257 to 263 kB. Angular parallelism distributes work,
not the global state. Neither check establishes GPU scaling.

For the three-level example with an 8³ density field spanning the same
range on four logical CPU devices, the FP64 forward loss used 0.44 MB
of compiler-estimated temporary storage per device. Differentiating log
abundance raised this to 1.86 MB. Passing `restart=8` to the example's
`prepare` selected the existing row-stored Krylov implementation and
reduced this to 1.13 MB. The loss and gradient agreed to eight decimal
places. Restart affects convergence and iteration count. Check both
against a reference for your inputs. Defaults are unchanged.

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

## Independent clouds and a shared model

From a checkout with the package installed, run

```sh
JAX_NUM_CPU_DEVICES=4 JAX_PLATFORMS=cpu JAX_ENABLE_X64=0 python examples/cloud_batch.py --sky 2
JAX_NUM_CPU_DEVICES=4 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/nonlocal_mesh.py --shard-basis
```

The first example trains one two-parameter alignment law on five synthetic
dust cubes with unequal per-measurement weights. Use `--sky 1` for data
parallelism alone. With two sky partitions, each device owns four x rows
and complete z paths. This example assumes the axial dust camera with
independent columns. For coupled clouds use the following layout.

For fixed nonnegative weights of positive total mass, accumulate weighted
squared errors across all pixels, bands, Stokes Q/U and scenes. Divide
once by the global weight sum. A mean of scene means would overrepresent
partially masked images. JAX differentiates that global scalar once.
Do not sum replicated gradients again. The example pads with a valid scene
of zero weight and scans rematerialized microbatches. Masked targets must
also be finite. Reject failed physical solves before updating parameters,
even if their weights vanish. For a different batch size choose a microstep
count dividing the padded scenes per data shard.

## Partitioning GMRES storage

The second example enables `shard_krylov_basis=True` in `render_forward`
with an `angle_mesh` and explicit nonlocal `krylov_restart=8`. The same
keyword works on the Cartesian nonlocal, Rayleigh and aligned dipole
solvers. Use GMRES for scattering. Only the stored Arnoldi vectors are partitioned by unknown.
Orthogonalization, the physical residual and transpose remain global.
Budget for replicated material, geometry and working vectors.

On four logical CPU devices (JAX 0.12.1, FP64), using the nonlocal example
with 16³ cells over the same density range and restart 32 in **both** runs,
the compiled log-abundance loss and gradient used 10.56 versus 5.40 MB
temporary storage per device. HLO basis shape changed from (32,12288) to
(32,3072). All-gather sites rose from 11 to 32 and all-reduce sites from
29 to 43. A 16³ six-axis Rayleigh mean squared moment gradient at restart
24 used 7.70 versus 3.29 MB. These are compiler estimates. Extra communication
can cost more time, so this storage option defaults off.

## Independent scenes with coupled transport inside each scene

[nonlocal_batch.py](../examples/nonlocal_batch.py) trains one shared log
abundance on five synthetic clouds. It uses the first three CO levels
and two transitions from the pinned LAMDA file below, para-H₂ collisions,
10 K gas and a six-direction scalar nonlocal solve. Both lines use the
same populations. An oblique camera, beam and three unequal receiver bins
produce intensities in units of 1e-17 SI. Targets are illustrative.
This small angular rule and level truncation exercise training infrastructure.

```sh
curl -fL https://raw.githubusercontent.com/dullemond/radmc3d-2.0/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp -o molecule_co.inp
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=1 JAX_ENABLE_X64=1 python examples/nonlocal_batch.py molecule_co.inp
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 JAX_ENABLE_X64=1 python examples/nonlocal_batch.py molecule_co.inp --rt 2
```

The script verifies the file digest. Use `--rt 1` for data parallelism.
With two devices per scene and four total, the global Auto mesh has
shape (2,2) and names exactly `("data", "rt")`. Pass it as both
`angle_mesh` and `ray_mesh`. Only the last axis is manual inside
`shard_map`. JAX partitions ordinary `vmap` over the leading scene
dimension using `NamedSharding(mesh, P("data"))` inputs. Leave
`spmd_axis_name` unset. The angular sum stays within each scene group.
Each device still needs full material and working state for its local
scenes. The compiler can synchronize loop termination across scenes,
so benchmark data-only first. Identical shapes, geometry and line
selection are required within a batch.

The loss pools all fixed measurement weights before division. A sixth
valid cloud copy gets zero weight. Reject the whole update on any
failed excitation or nonfinite loss or proposal. For the default five
scenes the serial FP64 loss is about 0.013347607 and its derivative
is −0.003871319. Compare before changing the batch or physics.

For GPU acceptance use `JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 python examples/nonlocal_batch.py molecule_co.inp --rt 2`
and repeat with x64 enabled. On a configured Slurm cluster launch
`srun --ntasks=2 --ntasks-per-node=1 python examples/nonlocal_batch.py molecule_co.inp --distributed --rt 2`
with two visible GPUs per task and JAX cluster autodetection. All ranks
need the same file. Verify global device order, collectives and local
shards before timing. These are hardware validation commands.

### Tiling excitation profiles

With `angle_mesh`, `spectral_batch_size` now also works when smaller
than the number of excitation channels. Keep that channel count fixed
while varying the tile cap. The profile area uses all quadrature points.
A 16³ FP64 CO check on four logical CPU devices with JAX 0.12.1 used
`prepare(..., restart=8, collider="2", channels=129, spectral_batch_size=...)`
from the nonlocal mesh example, its linear density ramp and velocity,
and the receiver mean-square loss at zero log abundance. Changing the
cap from 129 to 33 reduced compiled loss-and-gradient temporary storage
from 11.64 to 8.31 MB per device. The extra scans can increase runtime.
This result concerns a single cloud and leaves material replication intact.

## Aligned scattering hardware check

Run [aligned_mesh.py](../examples/aligned_mesh.py) after installation.
It compares two bands, six angular sweeps, an oblique camera and the
gradient of the mean squared scaled Stokes vector with respect to a
shared density factor. It checks convergence and camera validity, then
compares each Stokes component against its own peak. Keep all ranks in
the same run. With multiple processes the reference is replicated.

```sh
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 JAX_ENABLE_X64=1 python examples/aligned_mesh.py --size 16
JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 python examples/aligned_mesh.py --size 16
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 srun --ntasks=2 --ntasks-per-node=1 python examples/aligned_mesh.py --distributed --size 16
```

Check the printed backend and mesh size before interpreting results.
The last command assumes Slurm cluster autodetection with visible GPUs
on each rank. Repeat in the other precision. Inspect communication and
peak device memory with a hardware profiler. Printed collective counts
are static HLO sites, which may run repeatedly within iterative solves.

On four logical CPU devices (JAX 0.12.1, FP64), the 16³ example took
6.79–7.82 s on one device and 4.41–4.79 s across four in two synchronized
warm calls after compilation and first execution. Compiled temporary
storage was about 18.8 MB per device in both cases. The distributed
executable had 25 all-reduce and seven all-gather sites. This layout
distributes sweep work while retaining the global coherency and material
on each device. It gives no GPU or interconnect performance estimate.
The same FP32 check took 8.29–8.69 s versus 8.08–8.58 s, with no clear
warm-time advantage. Compilation increased from 47 to 69 s in that run.

## Non-grey radiative equilibrium

The [thermal example](../examples/thermal_mesh.py) passes the same JAX mesh
to `solve_dust_equilibrium(..., angle_mesh=mesh)` and then to
`render_forward(..., ray_mesh=mesh)` with `dust_temperature_k` set to the
solved field. It differentiates a beam-image loss with respect to log
density, boundary temperature and deposited power. The eight-band scalar
absorption law sets the temperature. The four diagnostic camera bands
use separate prescribed polarized opacities without feedback. This is
absorption-only equilibrium. There is no scattering or alignment update.

Each RT shard sees the entire cloud and complete upstream paths for its
directions. The local frequency integral precedes a global sum of one
net exchange value per cell inside the residual. The temperature response
and final band means also use all directions. Supply deposited heat in
W/kg once, including any direct stellar deposition, without counting the
same light again in the incident bath. Keep geometry fixed. For independent
clouds use `vmap` with a (data, rt) mesh. Check convergence and finite
gradients before updating parameters. In particular, a dark cell can
have zero temperature and undefined sensitivity to added heat.

Run from a checkout with the package installed. On a single GPU host
replace the CPU settings with `JAX_PLATFORMS=cuda` and expose the desired
devices. Compare the printed losses, gradients, energy errors and memory
estimates. The script checks native and beam Stokes against one device.

```sh
JAX_NUM_CPU_DEVICES=4 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python examples/thermal_mesh.py --size 16
```

On four logical CPU devices with JAX 0.12.1 the 16³ FP64 example reduced
per-device compiled temporary storage from about 73 to 49 MB. Warm
calls were slower and more variable. This option targets capacity.
Material, the global temperature solve and some path preparation still
require full-volume storage. Default execution remains unsharded.
