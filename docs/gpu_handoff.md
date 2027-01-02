# Single-GPU acceptance handoff (after v0.2.0)

Updated 2027-01-02. Audience: an agent with access to a real NVIDIA GPU (preferably RTX 4090 or better). The purpose is to decide whether the two experimental branches are ready for further development/merge, **not** to repeat the released package's entire test matrix. Single GPU first; no second GPU, NCCL, or multi-node testing is required for this handoff.

## 1. Pin the code; do not merge or release

| Workload | Exact revision to test | Status before this handoff |
| --- | --- | --- |
| Released v0.2.0 | `fe873216f54ab576b685e8ac5fcb8b51f4c2f77e` (tag v0.2.0) | Previous 4090 report tested the identical numerical source at 112ef97; 283 CPU regression tests and single-card report passed. No need to rerun the old suite unless a new failure requires isolation. |
| Scientific changes, extreme | `eca5bae09a65f1edf5218690b8e10e811e06b715` | CPU-verified shared-spectrum line overlap/FIR pumping, multi-level strong-field CO alignment with variable field axes, population camera, matched feedback benchmark. 303 CPU tests at 21ca8e4; the final benchmark-only commit passed local full CPU and remote precision/lint. **No CUDA result yet.** |
| Reverse-memory changes, gradopt | `fec886afcf9be698bd94c58ce304159afa5955b5` | CPU-verified axial row tiling and ordered depth replay, including LTE, prescribed/local/nonlocal scalar-population Zeeman cameras and mixed dust/explicit Stokes boundary. 286 CPU tests; XLA memory estimates only. **No CUDA result yet.** |

These are independent branches from the older numerical baseline, not one combined build. Do not use the published wheel to test either experimental feature. Use separate clean checkouts/worktrees and separate Python environments; do not alter the user's working tree, merge, push, change tolerances, or publish. The experimental branches may still report package metadata version 0.1.2; import path and Git SHA, not the version string alone, identify the tested code. This handoff is a documentation-only change after the pinned extreme revision.

In an existing clone, fetch the three refs and make fresh detached worktrees at the exact SHAs. For example:

~~~sh
git fetch origin main extreme gradopt --tags
git worktree add --detach ../jaxpolrt-extreme-gpu eca5bae09a65f1edf5218690b8e10e811e06b715
git worktree add --detach ../jaxpolrt-gradopt-gpu fec886afcf9be698bd94c58ce304159afa5955b5
~~~

In each worktree, create/activate a separate Python >=3.12 environment, then install from that worktree. Select cuda12 or cuda13 according to the actual driver (see [CUDA instructions](cuda.md)); never silently fall back to CPU.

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

## 2. Priority A — gradopt: one GPU, identical physics, measured memory

The main question is whether exact replay reduces **real** reverse-mode memory enough to be useful without corrupting weak Stokes or field gradients. Do this first while GPU memory is available.

### A1. Correctness gates

Run actual FP64 replay tests on CUDA. The tests include prescribed, local, grouped nonlocal scalar populations, mixed continuum, nondivisible depth, explicit polarized boundary, opaque foreground, ordered independent SciPy references, JVP/VJP and invalid configurations.

~~~sh
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 python -m pytest -q tests/test_nonlte_zeeman.py
~~~

For a true x64-disabled FP32 check use a **fresh process**, not pytest: `tests/conftest.py` unconditionally enables x64. This standalone smoke checks narrow Zeeman frequency offsets and weak derivatives, but is not the replay test itself.

~~~sh
env -u JAX_DEFAULT_MATMUL_PRECISION JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 python tests/test_single_precision.py
~~~

Run the mixed replay workload below in both actual modes, printing/asserting the backend, x64 flag and floating dtypes. Keep the FP32 precision policy the same for its control and optimized variants. A hidden x64 promotion is not an FP32 pass.

### A2. Timing and compiler-memory comparisons

Start with the documented synthetic mixed OH case (prescribed populations, dust, polarized boundary, beam/receiver and **full material** gradient). At fixed 8 x 8 image and 65 LOS layers, compare no optimization, row tiling only, and row tiling + eight-layer replay:

~~~sh
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --signature material
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --tile-rows 4 --signature material
python examples/gradient_memory.py --mixed --cells 8 --depth 65 --tile-rows 4 --depth-block 8 --signature material
~~~

Each command is a fresh process. Repeat for `JAX_ENABLE_X64=1` and `JAX_ENABLE_X64=0` (unset the global matrix precision override for the latter, unless deliberately testing a separate policy). For FP64 retain `JAX_DEFAULT_MATMUL_PRECISION=highest`. The driver prints compile, first call, three warm synchronized calls and XLA argument/temp/output/alias bytes. Repeat the three configurations for LTE on 16 x 16 x 128 with `--tile-rows 4` and `--depth-block 16` in place of 8, omitting `--mixed`. If time permits run `--signature forward` and `--signature shared` separately; these are not a substitute for the full-material gradient.

CPU reference (four logical CPU devices, not a GPU target): 16 x 16 x 128 LTE row-only -> row+depth full-gradient compiled temporary space 9.965 -> 3.017 MB per device. Separate two-CN-line mixed stress case 8 x 8 x 65 row-only -> row+depth: FP64 3.702 -> 1.147 MB, FP32 1.861 -> 0.582 MB per device. The standalone mixed example is OH, not that CN stress case. **Do not require the GPU to reproduce these CPU memory or speed ratios.**

### A3. Save signed arrays, not just peak gradient summaries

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

For each dtype, generate three NPZs using the same arguments as A2 (except `--signature`), with distinct `--out` names. The example returns native and receiver contrasts scaled by 10^20 and dust contrast scaled by 10^18; these are not raw SI values. Also use the existing FP64 independent test to verify absolute native Stokes/incident boundary; if diagnosing on a real cloud, save unscaled absolute and contrast products directly from `render_forward` as well. Avoid writing arrays during the timed interval.

Compare shapes, dtypes, finite masks, loss, every shared gradient and each full material gradient leaf. For Stokes compare each of I, Q, U, V individually along the last axis; report both peak-normalized and absolute error. For a signed array x relative to reference r compute max(|x-r|)/max(|r|), and relative L2 where defined. For a reference identically zero, report absolute leakage rather than dividing by zero; use its Stokes I peak as an additional scale for weak components. Include sign agreement above a physically relevant nonzero threshold, not arbitrary global relative errors at zeros. The same-dtype **untiled** run is the numerical control; row-only isolates incremental depth replay. Also compare FP32 against FP64 scientific output, not just FP32 against another FP32 path. Do not loosen existing test tolerances.

Suggested screening gates for these deterministic examples (not substitutes for scientific regression): same-dtype FP64 max per-leaf/per-component normalized error <= 5e-8, FP32 <= 2e-3. If any weak component or gradient exceeds the screen, report it and investigate with existing independent tests, a deterministic directional derivative contraction and central-difference step-size plateau. Preserve all failures; do not silently clamp, discard weak components, or assume FP16 is safe. FP16 magnetic-field storage was rejected in CPU exploration because it changed weak gradients. No lossy storage policy is enabled.

### A4. Real device memory and scaling

For A2, log compiler bytes separately from actual GPU memory. Capture per-process/device allocator readings (JAX device memory_stats where exposed; include bytes_in_use/peak_bytes_in_use/pool values and the first phase at which peak was observed) and an external GPU trace or nvidia-smi sampling. Sampling can miss short peaks. Do not call a cumulative peak first reached during compilation an execution-only peak or subtract two high-water marks. Run fresh processes with identical allocator settings, distinguish host prep, compile, first synchronized execution and median warm time, and keep cold cache and warm cache separate. Report an OOM or compilation failure with phase, grid dimensions, channel/transition count, precision and derivative signature.

Only after small numerical parity, use the same full-material loss and progressively increase resolution, e.g. 32 x 32 x 128 then 64 x 64 x 128, then 64^3/128^3 if memory/time allows. Keep a paired feasible control; if the control OOMs, that is evidence of a capacity boundary, not a speed comparison. An efficient full-depth camera does not imply low memory for the global excitation solve. These replay options are axial and have specific dispersion/contrast/Gauss restrictions; do not label unsupported oblique or global-excitation memory as optimized. Do not attempt 512^3 or multi-GPU on this ticket.

Reference: [gradopt parallel and replay instructions (pinned)](https://github.com/S-Yuan137/JAXPolRT/blob/fec886afcf9be698bd94c58ce304159afa5955b5/docs/parallel.md#depth-replay-for-long-axial-zeeman-columns).

## 3. Priority B — extreme: new physical closures and signed observables

Use the extreme checkout's separate environment. All the new shared-frequency and rotor science tests require FP64; do not force them through x64-off. No need to validate speculative FP32 support. Targeted scientific regression:

~~~sh
export JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest
export JAX_PLATFORMS=cuda
python -m pytest -q tests/test_shared_spectrum.py tests/test_dipole.py tests/test_rotor.py tests/test_rotor_field.py tests/test_population_camera.py
~~~

Download the pinned reference catalogs as documented (scripts verify hashes). Do not change them to make a benchmark pass.

~~~sh
base=https://raw.githubusercontent.com/polaris-MCRT/POLARIS/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas
curl -fsSL "$base/oh%40hfs.dat" -o /tmp/oh.dat
curl -fsSL "$base/oh%40hfs_zeeman.dat" -o /tmp/split.dat
git clone https://github.com/ArisTr/PyRaTE.git /tmp/jaxpolrt-co-reference
git -C /tmp/jaxpolrt-co-reference checkout --detach cc7fe54679e55bc0e50787de91546492ed8a86fd
ref=/tmp/jaxpolrt-co-reference/PyRaTE
python -m pip install sympy==1.14.0 numba==0.68.1
~~~

First run these four benchmarks with `JAX_PLATFORMS=cuda`; repeat each in a fresh `JAX_PLATFORMS=cpu` process at the same SHA and exact FP64 settings. NumPy/SciPy independent references remain CPU calculations in either run.

~~~sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.shared_spectrum /tmp/oh.dat /tmp/split.dat
OPENBLAS_NUM_THREADS=1 python -m benchmarks.oh_camera /tmp/oh.dat /tmp/split.dat
OPENBLAS_NUM_THREADS=1 python -m benchmarks.rotor_field "$ref/lambda/co.dat"
OPENBLAS_NUM_THREADS=1 python -m benchmarks.rotor_feedback "$ref/lambda/co.dat"
~~~

If time permits, add:
~~~sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.oh_fir /tmp/oh.dat /tmp/split.dat
OPENBLAS_NUM_THREADS=1 python -m benchmarks.rotor_co "$ref/lambda/co.dat"
OPENBLAS_NUM_THREADS=1 python -m benchmarks.rotor_gradient "$ref/lambda/co.dat"
~~~

Keep all convergence/passivity/inversion flags, population balance and masks, and compare **signed** Stokes across channels (absolute and continuum-subtracted, native and receiver as appropriate). Save population fractions, directional derivative and spectra arrays where feasible; compare weak Q/U/V relative to their own peak and peak I. Check existing tolerances and no new nonfinite data. Do not replace the independent reference by CPU-GPU parity alone. In the feedback test use the existing common mask for line-only intensity and paired differences, including absolute Stokes. Suggested GPU-vs-CPU acceptance for CO feedback line-centre shifts is 0.01 ppm absolute. Reference benchmarks:

- Shared OH (full 24 levels, 95 transitions) has scalar unsplit excitation; camera may apply anomalous Zeeman patterns. The 119 micron blend peak-normalized independent discrepancy was <9.3e-13; separately propagating lines biases the result. Both 18 cm main lines have weak V; independent calculation agreed to 1e-16 K in that specific CPU case. Compare both line signs, not only integrated I. Inverted cases are **expected to reject**, never interpret an invalid solve as a physical maser.
- CO J=0–3, rapid magnetic precession, unresolved Zeeman splitting, no orientation, explicit assumed collision mixing: 10 groups, 15 branches, local quantization axes and ordered I/Q/U transport; V is zero. Static independent signed-state population comparison max relative error 5.34e-13 in the variable-field fixture; this is not an independent moving CATS result.
- Geometry-matched CATS crop line-centre CO 2->1 feedback Q/DeltaI shift -5.003 ppm, U/DeltaI +1.054 ppm, last paired angular refinement max 0.051 ppm. Controlled moderate-depth slab Q/I +983.01 ppm. These are CPU examples, not universal corrections or detectable polarization guarantees. The one-pass comparator is PORTAL-inspired, not an executed PORTAL comparison.
- Scope: no NH3 hyperfine closure, maser, weak-field coherences, self-consistent polarized Zeeman excitation, or distributed GPU acceptance. Do not infer production-size convergence from a 2^3 crop.

References: [shared spectrum](shared_spectrum.md), [OH FIR](oh_fir.md), [population camera](population_camera.md), [rotor](rotor.md), [feedback acceptance](rotor_feedback.md#acceptance-boundary). Pin the code as above, so any subsequent docs-only commit does not change numerical provenance.

## 4. Return a decision-quality handoff, not a pass-count alone

Send the owner a single compact `CUDA_GPU_HANDOFF_NEXT.json` plus a zip of relevant logs and NPZ data (send privately, no automatic upload to public GitHub). Include:

- Device and environment provenance, exact tested SHA for each branch, imported path, clean/dirty state, command, actual backend/x64/dtypes, timestamps, wall time, exit code, pass/fail/skip/expected-invalid and any traceback per run.
- Data/catalog hashes, grid and channels, physics/precision and derivative signature; compare arrays with reference names, units/scales, finite mask, per-component signed max/relative L2, gradients per leaf, tolerance and pass/fail. Record CPU vs GPU and replay vs same-dtype untiled separately. For feedback include paired ppm shifts and mask counts.
- For A2/A4 use a table (dtype, dimensions, signature, row tile, depth block, compile seconds, first seconds, median warm seconds, argument/temp/output/alias bytes, actual allocator peak and first phase, external peak/host RAM, status). No GPU-memory claim from XLA compiler estimates alone. Record full material vs shared parameter-only separately; no extrapolated 512^3 claim.
- Explicit conclusion per branch: numerical acceptance, measured memory/time trade-off, actual largest feasible workload, unresolved failures, recommended next test and whether more code work is justified. Do not mark a branch GPU-accepted if required numerical checks did not run. Do not merge extreme and gradopt or touch v0.2.0 unless separately authorized.

Order if the GPU window is short: environment probe -> A1/A2/A3 small true FP64 + FP32 mixed gradient -> targeted extreme FP64 tests and OH camera/CO feedback -> LTE and larger scale memory experiments -> optional deeper scientific benchmarks. Returning a partial report with exact missing cases is better than claiming a comprehensive pass. No additional hardware requirement.
