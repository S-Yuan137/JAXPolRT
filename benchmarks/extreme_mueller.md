# Mueller scattering in thick and partially scattering clouds

English · [简体中文](extreme_mueller.zh-CN.md) · [Recorded results and source hashes](results/extreme_mueller_report.json) · [Equations and references](../docs/scattering_scalability.md#mueller-solver-controls)

JAX 0.12.1, CPU FP64 on a shared AMD EPYC 9V74 host, one pinned core and one OpenBLAS thread per process. All warm timings synchronize the results. Compilation excludes tracing and lowering. The report records both separately. Compiler temporary estimates and host process peak RSS measure different costs. The latter includes compilation. The CUDA target exports were produced on CPU. Hardware timing and VRAM are pending.

## High optical depth

The [independent test](mueller_thick.py) uses a heterogeneous 4³ cube, unit cell widths, cell depths 8–24, albedo 0.999860–0.999939 and a polarized incident field. The synthetic depolarizing phase law has only $P_{11}=1+0.45\mu$. The six signed axes integrate this law's normalization exactly. A NumPy ray sum and a dense 384×384 intensity matrix give the forward solution, a tangent at fixed extinction and the transpose solution. The per-path boundary VJP divided by its transmission recovers the adjoint. QUV in this fixture come only from transmission. This checks the discrete equations at fixed resolution. It does not establish spatial convergence or model an observed cloud.

| Converged run | Restart | maxiter | Compile (s) | Warm median (ms) | XLA temporaries (kB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diagonal GMRES | 24 | 48 | 6.57 | 87.30 | 488 |
| Isotropic GMRES | 24 | 48 | 6.31 | 2.70 | 464 |
| Isotropic GMRES | 4 | 48 | 7.14 | 3.79 | 208 |
| Accelerated source iteration | 24 | 512 | 5.43 | 45.24 | 132 |

Each sample includes the field, JVP and VJP. Five warm evaluations give a **32.3×** speedup for GMRES at equal restart, budget and solver tolerance $10^{-12}$. The independent relative residuals with the local correction were $4.88\times10^{-13}$, $2.45\times10^{-12}$ and $2.47\times10^{-12}$ respectively. The independent tangent RHS uses the dense field and includes propagated primal error. All three dense residuals must be below $10^{-10}$. During development a looser solver setting of $10^{-11}$ missed that gate for the diagonal tangent. Both solvers now use the tighter setting in this audit.

With just one 24-step cycle the diagonal solve failed at residual 0.0224 and invalidated all derivatives. The corrected solve passed within one cycle. At 1,152 sweeps plain source iteration failed at 0.0528. Accelerated iteration returned a valid field and adjoint but rejected the JVP. All passed with a budget of 12,288 sweeps. Budget limits are upper bounds. Diagnostic checks marked `accurate_or_rejected` accept an accurate result or explicit invalidation. Check each `invalidated` list.

A separate [unit bath test](../tests/test_thick_scattering.py) exposed false convergence before the precision guard. At centre-to-face depth 40 in one conservative cell the old diagonal solve gave 0.0375 instead of 1 with reported residual zero. The solver now rejects unresolved local escape. Refine the spatial grid.

## Reduced basis storage

The [paired fixture](solver_resources.py) confines scattering to a central sphere in normalized grid coordinates. All cells still emit and absorb. The physical coefficients, oblique sweep, 10×10 camera, diagonal GMRES with restart 24 and tolerance $10^{-10}$ are identical within each pair. The gradient covers absorption, scattering and thermal intensity log scales.

| Full → restricted | Compile (s) | Warm median (s) | XLA temporaries (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: |
| 8³, 8 directions, value and gradient | 7.96 → 10.97 | 0.031 → 0.028 | 4.98 → 2.76 | 609 → 682 |
| 20³, 32 directions, forward | 4.32 → 5.98 | 2.036 → 2.033 | 287.4 → 149.0 | 799 → 696 |
| 20³, 32 directions, value and gradient | 7.74 → 7.62 | 5.897 → 5.449 | 297.7 → 159.3 | 942 → 859 |

Each entry uses a separate process with five warm runs at 8³ and three at 20³. The smaller case used more RSS. In the larger case 912 of 8,000 cells scatter, reducing the basis from 196.61 to 22.41 MB. Full-grid transport and reconstruction remain. Differences in IQUV divided by peak I were at most $1.62\times10^{-12}$ at 20³. The gradient difference was $1.15\times10^{-12}$ of its peak. These timing cases have zero V.

The [separate polarized test](mueller_cartesian.py) uses an independent dense solution with two stars and four scattering cells out of eight. Peak camera depth is 1.58 and peak V is 0.00400. With both options enabled, maximum component-relative errors for the radiation, camera and camera JVP were $9.40\times10^{-9}$, $7.36\times10^{-10}$ and $3.33\times10^{-9}$ or less. Projected VJP errors were below $5.66\times10^{-11}$. The quadrature defect is 0.00346. [An additive vacuum test](../tests/test_scattering_integrity.py) also compares against a one-sided finite difference that activates an excluded cell.

## Reproduction

Use the test and prototype dependencies in a checkout. For the smaller case use `--size 8 --polar 2 --azimuth 4 --operation gradient --repeats 5`. [CUDA instructions](../docs/cuda.md#collect-paired-cpu-and-gpu-results)

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python benchmarks/mueller_thick.py --strict --report /tmp/mueller-thick.json
python -m benchmarks.mueller_cartesian --restricted --oblique-sweep --report /tmp/mueller-restricted.json
for mode in full restricted; do
  python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry sweep \
    --size 20 --polar 4 --azimuth 8 --scattering-core "$mode" --operation both --repeats 3 \
    --report "/tmp/core-$mode.json"
done
```
