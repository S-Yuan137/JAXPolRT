# Temporary single-GPU acceptance handoff — extreme

Updated 2027-01-02. For an agent with a real NVIDIA GPU (one RTX 4090 or similar is sufficient for the targeted small cases). This is a branch-local, temporary developer handoff, not public release documentation. Remove it before merging the development branch. Do not run the already accepted v0.2.0 suite again, or attempt multi-GPU, NCCL, multi-node or 512^3 on this ticket.

## 1. Pin the code and use a clean environment

Test **extreme `eca5bae09a65f1edf5218690b8e10e811e06b715`**, not the released PyPI wheel or the other development branch. CPU-verified shared-spectrum line overlap/FIR pumping, multi-level strong-field CO alignment and variable magnetic field axes, population camera and geometry-matched feedback benchmark. 303 full CPU tests at 21ca8e4, final benchmark-only change passed local full CPU and remote precision/lint; no CUDA result yet. The experimental branch may report metadata version 0.1.2: use the exact Git SHA and import path, not the package version alone. This handoff's later documentation-only commit does not change the tested source. Use a fresh detached worktree (no edits to the user's checkout, no merge/push/release):

~~~sh
git fetch origin extreme
git worktree add --detach ../jaxpolrt-extreme-gpu eca5bae09a65f1edf5218690b8e10e811e06b715
cd ../jaxpolrt-extreme-gpu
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

## 2. New physical closures and signed observables

All the new shared-frequency and rotor science tests require FP64; do not force them through x64-off. No need to validate speculative FP32 support. Targeted scientific regression:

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

## 3. Return a decision-quality report

Send the owner `CUDA_GPU_HANDOFF_EXTREME.json` and relevant raw logs/NPZs privately (not to public GitHub). Include:

- Exact SHA, imported package path, clean/dirty state, Python/JAX/jaxlib/CUDA plugin/driver, device and VRAM, host RAM, allocator settings and actual backend/x64/dtypes.
- Command, timestamps, runtime, exit status, passed/failed/skipped/expected-invalid and traceback per run. Preserve failures; do not lower tolerances or count skipped tests as passed.
- Grid, channels, transition and catalog/data hashes, units and physical closure, precision and derivative signature. Report finite masks, signed Stokes component-wise and gradient leaf comparisons (absolute, peak-normalized, relative L2 where defined) with reference names and thresholds. A CPU-GPU match alone is not independent scientific validation.
- For the scientific benchmarks include converged/passivity/inversion masks, population residuals, signed OH radio contrasts and Zeeman V, CO I/Q/U and feedback paired ppm shifts and mask counts. Record actual physics assumptions and distinguish an independent reference, same-model CPU/GPU parity and an illustrative CATS crop.
- Explicit conclusion: which checks are accepted, missing cases/failures, next test or fix needed. No claim of GPU acceptance for unrun checks. No merge or release without separate authorization.

If the GPU slot is short: probe -> targeted FP64 tests -> OH camera and CO feedback -> shared spectrum and variable-field references -> optional FIR and rotor refinements. Return partial evidence with exact missing cases instead of simulating or claiming a pass.
