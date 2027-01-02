# Temporary single-GPU acceptance handoff — gradopt

Updated 2027-01-02. For an agent with a real NVIDIA GPU (one RTX 4090 or similar is sufficient for the targeted small cases). This is a branch-local, temporary developer handoff, not public release documentation. Remove it before merging the development branch. Do not run the already accepted v0.2.0 suite again, or attempt multi-GPU, NCCL, multi-node or 512^3 on this ticket.

## 1. Pin the code and use a clean environment

Test **gradopt `fec886afcf9be698bd94c58ce304159afa5955b5`**, not the released PyPI wheel or the other development branch. CPU-verified axial row tiling and ordered depth replay including LTE, prescribed/local/nonlocal scalar-population Zeeman cameras, mixed dust and explicit Stokes boundary. 286 CPU tests passed; memory measurements are CPU compiler estimates, no GPU result yet. The experimental branch may report metadata version 0.1.2: use the exact Git SHA and import path, not the package version alone. This handoff's later documentation-only commit does not change the tested source. Use a fresh detached worktree (no edits to the user's checkout, no merge/push/release):

~~~sh
git fetch origin gradopt
git worktree add --detach ../jaxpolrt-gradopt-gpu fec886afcf9be698bd94c58ce304159afa5955b5
cd ../jaxpolrt-gradopt-gpu
~~~

In this worktree, create/activate a separate Python >=3.12 environment, then install from that worktree. Select cuda12 or cuda13 according to the actual driver (see [CUDA instructions](cuda.md)); never silently fall back to CPU.

~~~sh
python -m pip install -e '.[cuda12,test,prototype,benchmark]'
git rev-parse HEAD
git status --short
python -m pip freeze
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
unset JAX_NUM_CPU_DEVICES
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export JAX_DEFAULT_MATMUL_PRECISION=highest
python - <<'PY'
import jax, jaxpolrt, jax.numpy as jnp
print(jax.__version__, jaxpolrt.__file__, jax.devices(), jax.config.x64_enabled)
assert jax.default_backend() == "gpu" or jax.default_backend() == "cuda"
assert len(jax.devices()) == 1 and jax.config.x64_enabled
x = jax.jit(lambda t: t * t)(jnp.float64(2)).block_until_ready()
assert x.dtype == jnp.float64 and float(x) == 4.
print(x.device)
PY
python benchmarks/cuda_regression.py --probe-only
~~~

Record Python, JAX, jaxlib, CUDA plugin/runtime, driver, GPU model/VRAM, OS, host RAM, allocator settings, actual device/backend, x64 state, and imported module path. If the probe fails, stop CUDA tests and return the error; retain CPU/host diagnostics separately. Use one visible device and no other workload on that card if possible. Save logs and exit status for every command, including failures; do not label skipped jobs as passing. All commands below are run from the corresponding checkout root.

## 2. Identical physics, measured reverse-mode memory

The main question is whether exact replay reduces **real** reverse-mode memory enough to be useful without corrupting weak Stokes or field gradients. Do this first while GPU memory is available.

### 2.1. Correctness gates

Run actual FP64 replay tests on CUDA. The tests include prescribed, local, grouped nonlocal scalar populations, mixed continuum, nondivisible depth, explicit polarized boundary, opaque foreground, ordered independent SciPy references, JVP/VJP and invalid configurations.

~~~sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 python -m pytest -q tests/test_nonlte_zeeman.py
~~~

For a true x64-disabled FP32 check use a **fresh process**, not pytest: `tests/conftest.py` unconditionally enables x64. This standalone smoke checks narrow Zeeman frequency offsets and weak derivatives, but is not the replay test itself.

~~~sh
env -u JAX_DEFAULT_MATMUL_PRECISION JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 python tests/test_single_precision.py
~~~

Run the mixed replay workload below in both actual modes, printing/asserting the backend, x64 flag and floating dtypes. Keep the FP32 precision policy the same for its control and optimized variants. A hidden x64 promotion is not an FP32 pass.

### 2.2. Timing and compiler-memory comparisons

Start with the documented synthetic mixed OH case (prescribed populations, dust, polarized boundary, beam/receiver and **full material** gradient). At fixed 8 x 8 image and 65 LOS layers, compare no optimization, row tiling only, and row tiling + eight-layer replay:

~~~sh
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --signature material
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --tile-rows 4 --signature material
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --tile-rows 4 --depth-block 8 --signature material
~~~

Each command is a fresh process. Repeat for `JAX_ENABLE_X64=1` and `JAX_ENABLE_X64=0` (unset the global matrix precision override for the latter, unless deliberately testing a separate policy). For FP64 retain `JAX_DEFAULT_MATMUL_PRECISION=highest`. The driver prints compile, first call, three warm synchronized calls and XLA argument/temp/output/alias bytes. Repeat the three configurations for LTE on 16 x 16 x 128 with `--tile-rows 4` and `--depth-block 16` in place of 8, omitting `--mixed`. If time permits run `--signature forward` and `--signature shared` separately; these are not a substitute for the full-material gradient.

CPU reference (four logical CPU devices, not a GPU target): 16 x 16 x 128 LTE row-only -> row+depth full-gradient compiled temporary space 9.965 -> 3.017 MB per device. Separate two-CN-line mixed stress case 8 x 8 x 65 row-only -> row+depth: FP64 3.702 -> 1.147 MB, FP32 1.861 -> 0.582 MB per device. The standalone mixed example is OH, not that CN stress case. **Do not require the GPU to reproduce these CPU memory or speed ratios.**

### 2.3. Save signed arrays, not just peak gradient summaries

The existing driver only prints the maximum absolute value of each material gradient leaf; equal peaks do not prove parity. In an untimed diagnostic run reproduce exactly its `column_mesh.model`, synthetic cloud and weighted loss, and save every **signed** gradient leaf together with native/receiver line contrast IQUV and dust contrast IQUV. The following local companion mirrors the existing driver for mixed and LTE cases; it is a proposed diagnostic (not yet executed on CUDA) and does not require editing tracked source. Use the same checkout and environment as the timing runs.

~~~python
# Save outside the git checkout as gradopt_arrays.py, run with PYTHONPATH="$PWD/examples".
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import column_mesh
from oh_nonlocal_scene import make_scene

p = argparse.ArgumentParser()
p.add_argument("--cells", type=int, required=True)
p.add_argument("--depth", type=int, required=True)
p.add_argument("--tile-rows", type=int)
p.add_argument("--depth-block", type=int)
p.add_argument("--mixed", action="store_true")
p.add_argument("--out", required=True)
a = p.parse_args()
assert len(jax.devices()) == 1
print(jax.default_backend(), jax.devices(), "x64", jax.config.x64_enabled)
mesh = Mesh(np.array(jax.devices()), ("rt",))
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    make_scene(root)
    predict = column_mesh.model(
        root, "+z", a.cells, mesh, tile_rows=a.tile_rows, depth=a.depth,
        depth_block=a.depth_block, prescribed=a.mixed, mixed=a.mixed)
    cloud = column_mesh.synthetic(a.cells, "+z", mesh, depth=a.depth)
    if a.mixed:
        cloud["oh_populations_m3"] = (cloud["density"] * 1e18)[..., None] * jnp.array([200., 190.])
        cloud["oh_boundary_iquv"] = jnp.array([1., .03, -.02, .001]) * 1e-21
    params = jax.device_put(jnp.zeros(2), NamedSharding(mesh, P()))
    w = jnp.linspace(.5, 1.5, a.cells).reshape(1, a.cells, 1, 1)
    def loss(p, c):
        _, receiver, dust = predict(p, c, None)
        def mse(cube):
            weights = jnp.broadcast_to(w, cube.shape)
            return jnp.sum(weights * cube**2) / jnp.sum(weights)
        return mse(receiver) + mse(dust)
    value, (shared, material) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(params, cloud)
    native, receiver, dust = jax.jit(predict)(params, cloud, None)
    jax.block_until_ready((value, shared, material, native, receiver, dust))
    arrays = {"loss": np.asarray(value), "shared": np.asarray(shared),
              "native": np.asarray(native), "receiver": np.asarray(receiver),
              "dust": np.asarray(dust)}
    arrays.update({"grad_" + k: np.asarray(v) for k, v in material.items()})
    for key, v in arrays.items():
        print(key, v.shape, v.dtype, np.isfinite(v).all())
        assert np.isfinite(v).all(), key
    np.savez_compressed(a.out, **arrays)
~~~

For each dtype, generate three NPZs using the same arguments as section 2.2 (except `--signature`), with distinct `--out` names. The example returns native and receiver contrasts scaled by 10^20 and dust contrast scaled by 10^18; these are not raw SI values. Also use the existing FP64 independent test to verify absolute native Stokes/incident boundary; if diagnosing on a real cloud, save unscaled absolute and contrast products directly from `render_forward` as well. Avoid writing arrays during the timed interval.

Compare shapes, dtypes, finite masks, loss, every shared gradient and each full material gradient leaf. For Stokes compare each of I, Q, U, V individually along the last axis; report both peak-normalized and absolute error. For a signed array x relative to reference r compute max(|x-r|)/max(|r|), and relative L2 where defined. For a reference identically zero, report absolute leakage rather than dividing by zero; use its Stokes I peak as an additional scale for weak components. Include sign agreement above a physically relevant nonzero threshold, not arbitrary global relative errors at zeros. The same-dtype **untiled** run is the numerical control; row-only isolates incremental depth replay. Also compare FP32 against FP64 scientific output, not just FP32 against another FP32 path. Do not loosen existing test tolerances.

Suggested screening gates for these deterministic examples (not substitutes for scientific regression): same-dtype FP64 max per-leaf/per-component normalized error <= 5e-8, FP32 <= 2e-3. If any weak component or gradient exceeds the screen, report it and investigate with existing independent tests, a deterministic directional derivative contraction and central-difference step-size plateau. Preserve all failures; do not silently clamp, discard weak components, or assume FP16 is safe. FP16 magnetic-field storage was rejected in CPU exploration because it changed weak gradients. No lossy storage policy is enabled.

### 2.4. Real device memory and scaling

For section 2.2, log compiler bytes separately from actual GPU memory. Capture per-process/device allocator readings (JAX device memory_stats where exposed; include bytes_in_use/peak_bytes_in_use/pool values and the first phase at which peak was observed) and an external GPU trace or nvidia-smi sampling. Sampling can miss short peaks. Do not call a cumulative peak first reached during compilation an execution-only peak or subtract two high-water marks. Run fresh processes with identical allocator settings, distinguish host prep, compile, first synchronized execution and median warm time, and keep cold cache and warm cache separate. Report an OOM or compilation failure with phase, grid dimensions, channel/transition count, precision and derivative signature.

Only after small numerical parity, use the same full-material loss and progressively increase resolution, e.g. 32 x 32 x 128 then 64 x 64 x 128, then 64^3/128^3 if memory/time allows. Keep a paired feasible control; if the control OOMs, that is evidence of a capacity boundary, not a speed comparison. An efficient full-depth camera does not imply low memory for the global excitation solve. These replay options are axial and have specific dispersion/contrast/Gauss restrictions; do not label unsupported oblique or global-excitation memory as optimized. Do not attempt 512^3 or multi-GPU on this ticket.

Reference: [gradopt parallel and replay instructions (pinned)](https://github.com/S-Yuan137/JAXPolRT/blob/fec886afcf9be698bd94c58ce304159afa5955b5/docs/parallel.md#depth-replay-for-long-axial-zeeman-columns).

## 3. Return a decision-quality report

Send the owner `CUDA_GPU_HANDOFF_GRADOPT.json` and relevant raw logs/NPZs privately (not to public GitHub). Include:

- Exact SHA, imported package path, clean/dirty state, Python/JAX/jaxlib/CUDA plugin/driver, device and VRAM, host RAM, allocator settings and actual backend/x64/dtypes.
- Command, timestamps, runtime, exit status, passed/failed/skipped/expected-invalid and traceback per run. Preserve failures; do not lower tolerances or count skipped tests as passed.
- Grid, channels, transition and catalog/data hashes, units and physical closure, precision and derivative signature. Report finite masks, signed Stokes component-wise and gradient leaf comparisons (absolute, peak-normalized, relative L2 where defined) with reference names and thresholds. A CPU-GPU match alone is not independent scientific validation.
- For each memory run: dtype, dimensions, signature, row tile, depth block, compile seconds, first call, median warm seconds, XLA arg/temp/output/alias bytes, actual allocator peak and phase first observed, external peak/host RAM, status. Distinguish compiler estimates from actual GPU memory and full material vs shared parameter-only. Report largest feasible tested workload, numerical parity and measured memory/time trade-off; do not extrapolate to 512^3.
- Explicit conclusion: which checks are accepted, missing cases/failures, next test or fix needed. No claim of GPU acceptance for unrun checks. No merge or release without separate authorization.

If the GPU slot is short: probe -> targeted FP64 replay tests -> mixed small FP64 and actual x64-off FP32 material-gradient timing and signed arrays -> LTE and larger paired comparisons. Return partial evidence with exact missing cases instead of simulating or claiming a pass.
