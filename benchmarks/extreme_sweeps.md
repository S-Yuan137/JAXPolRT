# Oblique and axial scattering sweeps

English · [简体中文](extreme_sweeps.zh-CN.md)

[Oblique measurements](results/extreme_sweep_report.json) · [Isolated axial measurements](results/extreme_axial_report.json) · [Transport equation, geometry and references](../docs/scattering_scalability.md#oblique-sweeps)

## Choosing a geometry

On a uniform open Cartesian grid, `sweep` advances all cell centres along a common sequence of crossed faces. It shifts the upstream field and masks every exterior face. For tabulated Mueller transport it forms all angular sources with one matrix product. `streamed` bounds the live ray batch and forms one outgoing Mueller source at a time. Use the latter when working memory is tight. Both keep the full Mueller radiation field. A spatially uniform incident boundary now needs only one input Stokes sample per direction in either mode.

The [resource fixture](solver_resources.py) uses a nonuniform cloud with peak camera optical depth 2.76–2.88, a 10×10 oblique camera and a real Jones table for Mueller. The gradient covers log scales of absorption, scattering and thermal intensity. Each pair runs the **same runtime** with the same physical inputs, angular samples and relative residual threshold of $10^{-10}$. Only the volume transport changes. GMRES uses restart 24. The 24³ case uses source iteration in both runs.

| CPU FP64, streamed → sweep | Compile (s) | Warm median (s) | Speedup | XLA temporary estimate (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mueller 8³, 8 directions, value and gradient | 8.39 → 10.04 | 0.119 → 0.052 | 2.28× | 4.81 → 4.98 | 596 → 637 |
| Mueller 14³, 32 directions, forward | 4.95 → 5.74 | 1.899 → 0.814 | 2.33× | 95.78 → 98.89 | 573 → 605 |
| Mueller 14³, 32 directions, value and gradient | 6.38 → 9.96 | 5.262 → 1.977 | 2.66× | 99.27 → 102.53 | 724 → 746 |
| Rayleigh 14³, 32 directions, value and gradient | 6.23 → 9.42 | 3.829 → 2.377 | 1.61× | 6.94 → 7.53 | 605 → 627 |
| Rayleigh 24³, 8 directions, value and gradient | 5.46 → 6.91 | 14.593 → 7.099 | 2.06× | 9.77 → 24.29 | 761 → 559 |

Each JAX 0.12.1 process ran on one pinned AMD EPYC 9V74 core with a single OpenBLAS thread. Other validation processes shared the host. Warm execution was synchronized, with five samples at 8³, four at 14³ and three at 24³. Compilation took longer with the sweep. Host RSS includes compilation. All five sweeps required more estimated CPU temporary space. Device speed and VRAM still need a [CUDA run](../docs/cuda.md#collect-paired-cpu-and-gpu-results).

## Numerical checks

All five pairs passed the existing component and derivative gates. Peak differences divided by each nonzero Stokes component's own peak were below $1.06\times10^{-14}$. The largest gradient difference was below $4.28\times10^{-17}$ of its peak. These timing cases have zero V.

The [independent dense reference](mueller_cartesian.py) generates nonzero V and checks the complete angular solution, camera, contrast, JVP and projected VJP. At peak optical depth 2.27 the largest component-relative errors were $4.20\times10^{-9}$ or less for the angular field and $2.78\times10^{-10}$ or less for the camera. The maximum camera JVP error was $9.06\times10^{-10}$ or less and the largest projected VJP error was below $4.97\times10^{-10}$. The quadrature defect was 0.00346. The independent calculation reproduces that defect to $5.56\times10^{-16}$. Increasing angular resolution remains a separate scientific check.

The [Rayleigh regression](../tests/test_scattering.py) compares 30 directions on an anisotropic 3×4×2 mesh against individually traced rays. It includes corner ties, varying boundary samples and an additive perturbation in vacuum. In the [two-band tutorial](../docs/tutorials/tabulated-mueller.md#4-refine-the-angles-and-compare-a-physical-model), 16-direction diffuse images agree within $5.22\times10^{-17}$ of the intensity peak.

## Axial half-cell composition

On signed axes two applications of one homogeneous half-cell transfer advance the solution by a cell. The [isolated comparison](results/extreme_axial_report.json) changed only this recurrence relative to `8476c22`. With six directions and nine warm samples, 12³ Rayleigh gradients took 14.93 → 11.51 ms and Mueller 32.37 → 26.25 ms. At 24³ Rayleigh took 116.43 → 106.80 ms. For 24³ Mueller two separate-process pairs slowed down, including 419 → 467 ms in the first pair. Alternating the two compiled versions in one process gave 459 → 426 ms. The speed effect at that size remains inconclusive.

## Reproduction

Run from the checkout with the test and prototype dependencies. The following commands save both geometries and the independent reference. For the other rows, match the model, operation, grid and sample count above. Eight directions use `--polar 2 --azimuth 4`. The 24³ case also needs `--linear-solver source_iteration`. Compare the two JSON objects for each operation with `solver_resources._compare_cartesian`.

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
for mode in streamed sweep; do
  python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry "$mode" \
    --size 14 --polar 4 --azimuth 8 --operation both --repeats 4 --ray-batch-size 64 \
    --report "/tmp/mueller-$mode.json"
done
python -m benchmarks.mueller_cartesian --oblique-sweep --report /tmp/mueller-dense-sweep.json
```
