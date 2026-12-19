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

## Dense angular fields and spatial acceleration

[New measurements and source hashes](results/extreme_dense_report.json) · [Derivation and references](../docs/scattering_scalability.md#dense-angular-fields-and-high-optical-depth) · [CLI example](../docs/tutorials/tabulated-mueller.md#7-keep-the-full-angular-field-with-a-smaller-gmres-basis)

Each row comes from one fresh CPU process. Synchronized warm medians use three runs at 20³ and five elsewhere. Other cores were running tests. MB are decimal. The full solve uses GMRES with at most 32 restarts and a relative residual limit of $10^{-10}$. Gradient runs include the 10×10 oblique camera and derivatives of a weighted Stokes mean with respect to three global log scales for absorption, scattering and thermal intensity. The timings include solver setup inside the executable. Compiler estimates cover temporary buffers. Measured RSS includes compilation and the JAX runtime.

| Case | Compile (s) | Warm median (s) | XLA temporaries (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: |
| 20³ forward, full, restart 24 | 5.51 | 2.823 | 287.4 | 806 |
| 20³ forward, rank 9, restart 24 | 7.14 | 4.584 | 105.8 | 636 |
| 20³ with gradient, full, restart 24 | 11.08 | 9.768 | 297.7 | 953 |
| 20³ with gradient, rank 9, restart 24 | 12.80 | 13.136 | 116.1 | 830 |
| 20³ with gradient, full, restart 4 | 13.21 | 9.854 | 133.8 | 755 |
| 16³ thick, forward, isotropic, restart 8 | 7.22 | 0.513 | 13.11 | 523 |
| 16³ thick, forward, diffusion, restart 8 | 7.09 | 0.105 | 12.98 | 522 |
| 16³ thick, with gradient, isotropic, restart 8 | 12.40 | 0.939 | 15.25 | 654 |
| 16³ thick, with gradient, diffusion, restart 8 | 11.86 | 0.272 | 14.92 | 658 |

**Dense cloud.** All 8,000 cells scatter into 32 directions. Peak camera optical depth is 2.79. At restart 24, projecting 128 angular Stokes components onto nine modes reduces the FP64 Arnoldi basis from 196.61 to 13.82 MB. The full field, residuals and other working arrays remain. Gradient execution took 34% longer with projection. Shortening the restart alone gave the lowest process RSS here. At 8³ with eight directions the rank option actually raised RSS from 611 to 657 MB. For both 20³ alternatives the maximum gradient differences were below $2.3\times10^{-11}$ of the reference gradient peak. The full solution has zero V in this timing scene.

**High optical depth.** The second synthetic cloud has $y$-cell depths 4–8, albedo 0.99986–0.99994 and six signed axes. The Jones amplitudes at right angles differ in modulus and phase. The incident field is polarized and the camera detects nonzero V. At 16³ the peak camera depth is 129.2. Spatial preconditioning reduced warm time by factors of 4.88 forward and 3.45 with gradients. Relative to each component's own peak, camera differences were below $5.63\times10^{-10}$. The maximum gradient difference was $3.72\times10^{-9}$ of its peak or less. The 12³ gradient times were 0.224 s for isotropic and 0.102 s for diffusion. Adding rank 9 or 16 to diffusion gave 0.141 or 0.161 s. At rank 9, the difference in weak V was $5.64\times10^{-9}$ of V or $7.72\times10^{-12}$ of I. This passes the existing combined tolerance $5\times10^{-9}\max|S|+5\times10^{-12}\max|I|$ per component $S$.

**Independent checks.** In the separate eight-cell, two-star [dense comparison](mueller_cartesian.py), rank 9 gave peak V of 0.00557. Maximum per-component relative errors for the full field, camera and camera JVP were $2.55\times10^{-9}$, $9.91\times10^{-11}$ and $2.41\times10^{-10}$ or less. All five projected VJP errors were below $1.73\times10^{-10}$. The angular conservation defect was 0.00346. In the 4³ [high-depth reference](mueller_thick.py), the diffusion runs at restart 4 and at rank 4 both gave independently evaluated forward, tangent and adjoint residuals below $3.47\times10^{-12}$. The limited-budget runs still rejected diagonal GMRES at one cycle, plain source iteration at 48 cycles and the tangent of isotropic source iteration at 48 cycles. These comparisons test the discrete equations at fixed resolution. They do not establish spatial or angular convergence.

### Reproduce the dense and high-depth runs

Run in a checkout with benchmark dependencies. Use `--size 8 --polar 2 --azimuth 4 --repeats 5` for the small dense case. For the smaller thick case change the size to 12. Add `--mueller-angular-rank 9` or `16` to the diffusion command to combine both options.

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python -m benchmarks.mueller_cartesian --oblique-sweep --angular-rank 9 --report /tmp/angular.json
python benchmarks/mueller_thick.py --strict --report /tmp/thick.json

measure() {
  label=$1
  shift
  python benchmarks/solver_resources.py --fixture mueller-cartesian \
    --report "/tmp/$label.json" "$@"
}
for op in forward gradient; do
  measure dense-$op --geometry sweep --size 20 --polar 4 --azimuth 8 --operation "$op" --repeats 3
  measure rank-$op --geometry sweep --size 20 --polar 4 --azimuth 8 --operation "$op" --repeats 3 \
    --mueller-angular-rank 9
  for pre in isotropic diffusion; do
    measure thick-$op-$pre --geometry streamed --cartesian-axes --thick-cloud --size 16 \
      --operation "$op" --repeats 5 --krylov-restart 8 --mueller-preconditioner "$pre"
  done
done
measure short-gradient --geometry sweep --size 20 --polar 4 --azimuth 8 --operation gradient \
  --repeats 3 --krylov-restart 4
```

## Single-view sparse camera

[CPU measurements, full comparisons and hashes](results/extreme_mueller_camera_report.json) · [Equations and scope](../docs/scattering_scalability.md#one-camera-with-localized-scattering) · [Tutorial](../docs/tutorials/tabulated-mueller.md#8-render-one-view-of-a-scattering-core)

The three modes solve the same finite-depth scattering core in an emitting and absorbing envelope. `full` uses the complete grid, `restricted` limits only the Arnoldi basis, and `camera` also eliminates the passive cells from the persistent angular state. All use FP64 GMRES with restart 24, up to 32 cycles and tolerance $10^{-10}$. The 20³ case has 912 scattering cells, 32 directions and peak camera depth 1.90. The angular iterate shrinks from 8.192 to 0.934 MB and the 24-vector basis from 196.61 to 22.41 MB. The 8³ case uses eight directions. Timings include the oblique 10×10 Stokes camera. Gradients are for global absorption, scattering and thermal intensity log scales.

| Grid | Operation | Mode | Compile (s) | Warm median (s) | XLA temporaries (MB) | Peak RSS (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 8³ | `gradient` | `full` | 11.19 | 0.0342 | 4.98 | 629.2 |
| 8³ | `gradient` | `restricted` | 14.63 | 0.0391 | 2.76 | 694.9 |
| 8³ | `gradient` | `camera` | 12.02 | 0.0368 | 1.11 | 747.2 |
| 20³ | `forward` | `full` | 4.38 | 2.7962 | 287.43 | 797.6 |
| 20³ | `forward` | `restricted` | 6.85 | 2.3429 | 149.05 | 695.1 |
| 20³ | `forward` | `camera` | 5.13 | 2.6707 | 31.83 | 583.7 |
| 20³ | `gradient` | `full` | 10.96 | 7.7901 | 297.67 | 946.5 |
| 20³ | `gradient` | `restricted` | 12.53 | 7.1971 | 159.29 | 839.5 |
| 20³ | `gradient` | `camera` | 10.05 | 9.9861 | 35.78 | 778.9 |

Each row used a fresh pinned process on the shared CPU host, with other tests running concurrently. Timings use three synchronized warm runs at 20³ and five at 8³. Compared with `restricted`, `camera` reduced estimated gradient temporaries by 77.5% at 20³. The extra sweeps cost 39% more time. At 8³ it increased peak RSS. These process measurements include JAX compilation. GPU memory and timings require separate hardware measurements.

At 20³ the maximum camera difference relative to peak I was $1.62\times10^{-12}$ or less and the maximum gradient difference was below $1.15\times10^{-12}$ of its peak. The timing scene has zero V. The [independent two-star reference](mueller_cartesian.py) has peak V of 0.00400. It checks both explicit paths and oblique sweeps against brute-force intersections and a dense solution. For an additive scattering perturbation in a passive cell, a fourth-order one-sided derivative at step 0.002 m⁻¹ checks the complete camera response. Three of four camera rays miss that cell. On those rays the relative JVP error for each Stokes component was below $6.48\times10^{-10}$. The [ten-direction test](../tests/test_scattering_integrity.py) covers the last partial angular block, vacuum, spare capacity, insufficient capacity and an exhausted iteration budget.

Reproduce from the repository root. For the smaller resource case use `--size 8 --polar 2 --azimuth 4 --operation gradient --repeats 5`.

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python -m benchmarks.mueller_cartesian --restricted --camera-only --oblique-sweep \
  --report /tmp/mueller-camera.json
python -m benchmarks.mueller_cartesian --restricted --camera-only \
  --report /tmp/mueller-camera-explicit.json
for mode in full restricted camera; do
  for op in forward gradient; do
    python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry sweep \
      --size 20 --polar 4 --azimuth 8 --operation "$op" --repeats 3 \
      --scattering-core "$mode" --report "/tmp/mueller-core-$mode-$op.json"
  done
done
```
