# Explicit path memory during differentiation

English · [简体中文](extreme_paths.zh-CN.md)

[Paired CPU measurements](results/extreme_paths_report.json) · [Scattering equations and references](../docs/references/scattering.md) · [Geometry controls](../docs/forward.md#illumination-memory-controls)

## What remains in memory

Rayleigh and tabulated Mueller scattering can reuse explicit long characteristics for each direction and target voxel. A path has segments ordered from the target toward its incoming boundary. For segment $i$ with length $s_i$ and extinction $\alpha_i$, the contribution of a constant emissivity $j_i$ to the target is $w_i j_i$, where

$$
\tau_i=\alpha_i s_i,\qquad
w_i=\exp\!\left(-\sum_{k<i}\tau_k\right)s_i\frac{1-\exp(-\tau_i)}{\tau_i}.
$$

The last factor has limit one at zero depth. Each path's boundary intensity is multiplied by $\exp(-\sum_i\tau_i)$. Rayleigh now adds this term during the corresponding directional transfer, using the same projection as for thermal radiation. Repeated crossings of the target cell contribute to its local preconditioner. The [implementation](../jaxpolrt/rayleigh_cartesian.py) retains the original full local blocks for oblique Rayleigh scattering.

Both solvers cache the weights for reuse in the linear solve. During differentiation [JAX checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html) recomputes the intermediate optical depths one direction at a time. The Rayleigh adjoint also regathers the six source components per segment on demand. With $A$ angles, $C$ cells and $L$ padded segments per ray, this avoids keeping a gathered $A\times C\times L\times6$ source tensor across the reverse pass. The explicit geometry and cached scalar weights still require $O(ACL)$ storage. The Mueller radiation field still has $4AC$ entries. For large open grids use FP64 with `illumination.volume_geometry = "streamed"` to bound path storage.

## Matched runs

The [resource driver](solver_resources.py) uses a nonuniform $12^3$ cloud, a 10×10 oblique camera, peak camera optical depth 2.86 and GMRES restart length 24. The pairs use the same JAX 0.12.1 CPU FP64 inputs as commit `4d04013`. Each runs in a fresh process on one core of a shared AMD EPYC 9V74. Timings can vary with contention. The archive gives separate tracing, compilation and execution measurements. The optimized snapshot preceded a move of the solver helper to [the common solver module](../jaxpolrt/_krylov.py). Both source hashes are recorded.

| Model, angles and operation | Compile (s) | Warm median (ms) | XLA temporary estimate (MB) | Process peak RSS (MB) |
| --- | --- | --- | --- | --- |
| Rayleigh, 8, forward | 1.99 → 2.19 | 43.57 → 37.28 | 10.57 → 8.13 | 429 → 435 |
| Rayleigh, 8, value and gradient | 3.93 → 3.34 | 82.75 → 71.18 | 53.36 → 13.73 | 527 → 535 |
| Rayleigh, 32, value and gradient | 3.77 → 3.77 | 431.88 → 378.68 | 264.41 → 52.68 | 797 → 590 |
| Mueller, 8, forward | 2.58 → 3.22 | 51.10 → 53.04 | 19.17 → 18.73 | 481 → 487 |
| Mueller, 8, value and gradient | 3.86 → 3.95 | 101.79 → 102.01 | 40.77 → 25.02 | 587 → 577 |
| Mueller, 32, value and gradient | 6.13 → 5.78 | 785.60 → 817.58 | 187.26 → 104.11 | 749 → 687 |

At 32 angles the Rayleigh temporary estimate fell by a factor of 5.02. The smaller cases show why RSS, including compilation, needs its own measurement. The 32-angle Mueller gradient took about 4% longer. GPU allocator measurements are pending for this change.

All six pairs passed the existing per-component Stokes and gradient checks. The largest difference relative to each nonzero Stokes peak was $1.07\times10^{-14}$ or less. The gradient of the weighted mean camera intensity with respect to log absorption, scattering and thermal scales differed by at most $8.75\times10^{-17}$ of its peak. The real Jones table used for timing produces zero V. The separate [Mueller benchmark](mueller_cartesian.py) tests nonzero circular polarization and its derivatives against a dense calculation. The [Rayleigh regression](../tests/test_scattering.py) compares against independently assembled coherency equations.

## Reproduction

Use the same driver at `4d04013` in both runs. Run from outside the two checkouts, substituting the package path and using separate output paths. Repeat with `--fixture mueller-cartesian`. For eight angles, use `--polar 2 --azimuth 4 --repeats 7` with each of `--operation forward` and `--operation gradient`. Compare the full camera arrays and gradient vectors with the driver's `_compare_cartesian`.

```sh
export PYTHONPATH=/path/to/package-checkout
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python /path/to/baseline/benchmarks/solver_resources.py \
  --fixture rayleigh-cartesian --size 12 --geometry explicit \
  --polar 4 --azimuth 8 --operation gradient --repeats 4 \
  --linear-solver gmres --krylov-restart 24 --report /tmp/rayleigh32.json
```
