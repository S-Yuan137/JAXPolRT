# M23 · Optical layers, material resolution and memory

English · [简体中文](cats_co_depth.zh-CN.md) · [Earlier surface study](cats_co_layers.md) · [Maps and residuals](results/cats_co_depth.json) · [Memory measurements](results/cats_co_memory.json)

**The placement tests pass on fixed gas. The material test passes for the smooth cloud and fails for CATS.** Both 16³ graded grids also disagree substantially with a uniform 16³ grid on the same 4³ gas. None of these finite grids establishes a continuum solution. For larger tests and hardware planning see the [size study](cats_co_scale.md).

## Two separate experiments

Use the [CATS crop and smooth cloud](../docs/tutorials/cats-co.md) over the same 0.125 pc aperture. The gas is at 10 K with 85 m/s microturbulence. The boundary is a 2.725 K blackbody. Each case solves the [non-local rate equations](../docs/references/excitation.md) with six CO levels, 16 directions, four volume quadrature chords per direction, 65 excitation samples and 129 camera channels. For CO/H₂ $=10^{-4}s$, compute $W=\int (I_\nu-I_{\nu,\mathrm{bg}})\,dv$ and $dW/ds$ at $s=1$. The LOS points from the observer into the cloud along −x, −y or −z. Photons travel toward the observer along the positive axis. Area-average the emerging intensity into the same 4×4 pixels in each view. All derivatives hold the grid fixed.

1. **Placement.** Keep 4³ material cells. Use the [same frozen LTE CO(2–1) line-centre estimate per face](cats_co_layers.md) for the placement of cuts. Both sequences start at 12³ with cuts at proxy depths 0.25, 1, 2 and 4. Add 0.5 then 0.125 near the surface, or 3 then 1.5 deeper inside. Each step adds two planes per axis. Equal cell counts need not imply equal solver work. Compare the two final grids and a uniform 16³ grid with the same 4³ gas.
2. **Material.** Keep the transfer grid uniform at 16³. Repeat the 4³, 8³ or 16³ gas fields onto it without interpolation. Re-solve the populations on **all 4096 cells** each time. For each parent check the native volume means of $\rho$, $\rho v_i$ and $\rho(v_i^2+\sigma^2_{i,\mathrm{unresolved}})$, for each Cartesian axis. The maximum error normalized by the peak of each field was $8.89\times10^{-16}$. These moments do not preserve velocity ordering, line shape or density-dependent collisional rates. The unresolved velocity model keeps only diagonal variances.

The [original M23 criteria](results/cats_co_report.json) apply to each of six maps, CO(1–0) and CO(2–1) in three views. Two successive steps must each change the mean by less than 1%, bright-pixel P95 by less than 3% and the abundance response by less than 3% of its earlier absolute peak. The bright mask is frozen at 1% of each 4³ central-chord map peak. Tables show the worst map for each metric independently. The **first** grid in each row supplies the denominator. Comparisons across grids of equal size do not count as successive refinements.

## Reference and results

The [analytic slab](cats_co_skin_control.py) exposes a failure mode of using only the last change. For $S(t)=1-0.8e^{-t}$, incident intensity 0.1 and $T=10,19,40$, compare the piecewise-constant source to the continuous [formal solution](cats_co_layers.md). At fixed cuts the worst relative errors in intensity and its opacity-scale derivative are 2.43% and 6.90% on the common grid, 1.33% and 2.01% on the surface sequence, 1.80% and 6.69% on the deeper sequence and 0.70% and 1.80% on the union. The extra cuts at 3 and 1.5 leave the derivative error large despite small changes between steps. Only the slab uses the union. Its prescribed source excludes excitation feedback.

**A fixed-budget alternative.** On the slab only, trial-bisect each current layer in optical depth. Score the changes by the larger of $|\Delta I|/(0.01|I|)$ and $|\Delta I'|/(0.03|I'|)$ for the current nonzero intensity and response. Keep the highest-scoring midpoint and repeat once. This uses five then six cheap trial evaluations, without the continuous solution. For all three depths it selects 0.625 then 1.5. On seven layers, the same count as the two sequences above, the worst errors against the continuous solution are 0.96% and 1.87%. This is an allocation heuristic, not a stopping rule. A 3D update would also change illumination in other cells. The [JAX test](../tests/test_cats_co_skin.py) differentiates the frozen grids and checks the discrete solutions separately.

| Comparison | CATS mean / P95 / response (%) | Smooth mean / P95 / response (%) |
| --- | ---: | ---: |
| tau4 → tau5 | 0.049 / 0.130 / 0.862 | 0.033 / 0.065 / 0.819 |
| tau5 → tau6 | 0.008 / 0.010 / 0.089 | 0.005 / 0.007 / 0.099 |
| tau4 → deep14 | 0.127 / 0.220 / 0.623 | 0.168 / 0.212 / 0.877 |
| deep14 → deep16 | 0.089 / 0.197 / 0.797 | 0.054 / 0.088 / 0.558 |
| tau5 → deep14 | 0.105 / 0.196 / 0.661 | 0.155 / 0.192 / 0.887 |
| tau6 → deep16 | 0.202 / 0.292 / 1.073 | 0.214 / 0.262 / 1.147 |
| deep16 → gas4 | 1.095 / 4.168 / 10.349 | 2.070 / 3.412 / 16.951 |
| gas4 → gas8 | 6.948 / 14.616 / 20.457 | 0.788 / 1.575 / 2.037 |
| gas8 → gas16 | 2.719 / 6.068 / 7.370 | 0.246 / 0.444 / 0.777 |

At 16³ the largest signed change going from surface to deeper cuts occurs in CO(2–1) along −z. For CATS pixel (2,1), the direct term and the population term contribute −0.556 and −0.517 percentage points. For smooth pixel (0,1) they contribute −0.427 and −0.720 points. Coordinates are zero-based in camera x,y order. The excitation contribution in the smooth case alone exceeds the last change along the deeper sequence.

The uniform grid on 4³ gas changes the response by 10.35% for CATS and 16.95% for the smooth cloud relative to the deeper 16³ grid. The difference includes relocating cells across the interior as well as the faces. Both distributions warrant further refinement before choosing a default. The smooth material sequence passes **conditional on the uniform 16³ transfer grid**. It does not overturn the [original joint spatial failures](cats_co_spatial.md).

Across the 18 cases (eight reused archives), the maximum relative rate residual was below $8.44\times10^{-11}$. Within the 16 non-central cases the largest independent camera discrepancy in $W$ or its tangent was below $1.29\times10^{-15}$. This checks propagation given the saved populations. It is not an independent validation of the excitation solver.

For the gas comparison let $F_{ij}$ denote the [independent NumPy camera](cats_co_camera.py) using gas $i$ and the solved populations **and their tangent** from case $j$. Complex-step propagation returns both $W$ and its response. With 0 for the earlier case and 1 for the later one, assign $(F_{10}-F_{00}+F_{11}-F_{01})/2$ to the direct gas change and the rest of $F_{11}-F_{00}$ to excitation. This averages both replacement orders, splitting their interaction equally. The mixed cases are diagnostic replays. Only the diagonal pairs solve statistical equilibrium for their own gas. For layer changes at fixed gas, zeroing the population tangent instead isolates the explicit abundance response. Signed terms are evaluated at the **same** pixel as the total change.

To decompose the direct gas term, update density, mean velocity and unresolved velocity variance in all six orders at each of the two population endpoints. Average each increment over those 12 paths. Verify that the three terms sum back to the direct change in **both** maps and tangents. The camera width for LOS axis $i$ is $\sigma_i^2=kT/m_{\rm CO}+(85\,\mathrm{m/s})^2+\sigma^2_{i,\mathrm{unresolved}}$. Replacing a Gaussian width by several resolved velocity components can preserve second moments while changing the transmitted spectrum through $e^{-\tau(v)}$. The signed allocation depends on this grouping. It does not measure the change from altering a single field in a newly equilibrated cloud.

The signed contributions below are percentage points relative to the earlier response-map peak. Each row is the pixel with the largest normalized response change. CATS selects the same pixel twice. Changes in the unresolved width dominate there. The two smooth-cloud extrema are more sensitive to excitation.

| Gas | LOS / CO / pixel | Total | Density | Velocity | Variance | Excitation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CATS 4³ → 8³ | −z / 1–0 / (0,1) | −20.457 | +0.037 | +3.058 | −23.230 | −0.323 |
| CATS 8³ → 16³ | −z / 1–0 / (0,1) | −7.370 | −0.045 | +1.414 | −8.499 | −0.239 |
| Smooth 4³ → 8³ | −y / 2–1 / (0,0) | −2.037 | +0.165 | +0.629 | −0.437 | −2.394 |
| Smooth 8³ → 16³ | −y / 1–0 / (0,0) | −0.777 | +0.073 | +0.218 | −0.143 | −0.924 |

## Cost and memory

JAX 0.12.1 CPU FP64, one logical CPU per process on a shared Xeon Platinum 8573C. Paired numbers give CATS / smooth. Decimal MB. Peak RSS covers the whole process including compilation. The two optical grids use the same translated path scheme as the previous study. Uniform cells can require different path lengths and more iterations. Elapsed times depend on concurrent load.

| Case | Iterations | Grid MB | XLA temp MB | Compile s | First W + JVP s | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deep14 | 52 / 54 | 3.17 | 27.80 | 94.1 / 99.2 | 2250.3 / 2278.0 | 801 / 804 |
| deep16 | 53 / 54 | 4.72 | 41.38 | 91.5 / 97.5 | 3409.8 / 4023.0 | 794 / 797 |
| gas4 | 84 / 102 | 5.12 | 41.39 | 78.2 / 69.3 | 2475.5 / 2265.6 | 763 / 792 |
| gas8 | 85 / 103 | 5.12 | 41.39 | 95.4 / 108.8 | 5213.3 / 5794.7 | 780 / 777 |
| gas16 | 85 / 103 | 5.12 | 41.39 | 100.5 / 92.8 | 5356.5 / 6390.8 | 773 / 786 |

The [tiled benchmark camera](cats_co_tiled_camera.py) integrates all 129 samples in order, processes at most 32 rays per tile and recomputes tile intermediates in reverse mode. A separate [optional solver setting](../docs/nonlocal_cartesian.md) uses row-stored, right-preconditioned [GMRES](https://doi.org/10.1137/0907058) for implicit derivatives. Here `krylov_restart=16` limits each Arnoldi cycle to 16 directions. Smaller bases may need more cycles. Forward tolerances and both physical linear residual checks are unchanged. The default remains JAX incremental GMRES with restart 32. The camera tiles are confined to this benchmark.

[FP64 CPU measurements](results/cats_co_memory.json) for CATS. Temporary MB are compiler estimates. Timing columns show full / tiled after synchronizing the outputs. Camera timings use the median of five warm samples. Coupled timings are single first executions with input data resident. Compilation and lowering times are separate in the JSON.

| Scope | Full MB | Tiled MB | Full / tiled seconds |
| --- | ---: | ---: | ---: |
| 16³ camera, W and JVP | 9.97 | 1.89 | 1.31 / 1.03 |
| 16³ camera, VJP | 18.72 | 3.10 | 4.28 / 1.74 |
| 8³ coupled, W and JVP | 6.01 | 3.80 | 178.8 / 165.4 |
| 16³ coupled, W and JVP | 41.38 | 27.62 | archived / 2730.7 |

For the camera, the largest peak-normalized differences were $4.69\times10^{-16}$ or less for $W$ and its tangent, and $1.23\times10^{-15}$ or less for the density and population adjoints under a signed sky probe. The coupled 8³ runs compared both paths with the same saved arrays. The 16³ run recompiled both paths for storage estimates and executed the optimized solve against the earlier `tau6` reference. Its $W$ and populations matched exactly. Peak-relative differences in $dW/ds$ and $df/ds$ were $1.79\times10^{-10}$ and $5.54\times10^{-10}$, within the $10^{-9}$ numerical parity gate. The earlier full execution ran under a different load. No end-to-end speed ratio follows from these timings. The ~33% reduction at 16³ concerns estimated temporary storage. Coupled VJP memory, CUDA runtime and peak VRAM remain unmeasured.

## Reproduce

Use the test and prototype extras with JAX 0.12.1. Start at the repository root. For a GPU run select a CUDA-enabled environment, set `JAX_PLATFORMS=cuda` and use a separate empty output directory. See the [CUDA guide](../docs/cuda.md). The first block computes the full study. Re-run only the report command to audit saved arrays.

```sh
set -e
python -m examples.cats_co_scene --fetch-catalog
out=benchmarks/results/local/cats-co-depth
for model in cats smooth; do
  for method in central tau4 tau5 tau6 deep14 deep16 gas4 gas8 gas16; do
    python -m benchmarks.cats_co_depth --model "$model" --method "$method" --output-dir "$out"
  done
done
python -m benchmarks.cats_co_depth_report --output-dir "$out"
```

For a shorter memory check use the 8³ case (`tau2`) first. The last three commands reuse the 16³ `tau6` archive from the first block. The `compile` mode performs no coupled solve. The `optimized` mode executes the low-memory case against the archived full result. To measure execution and validate both solutions at 16³, change `compile` to `coupled`. Each mode writes a separate JSON file in the selected directory. Retain the mode, device, tile and restart with any results.

```sh
set -e
out=benchmarks/results/local/cats-co-depth
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_layers --model cats --method tau2 --output-dir "$out"
python -m benchmarks.cats_co_memory --method tau2 --mode coupled --output-dir "$out"
python -m benchmarks.cats_co_memory --method tau6 --mode camera --output-dir "$out"
python -m benchmarks.cats_co_memory --method tau6 --mode compile --output-dir "$out"
python -m benchmarks.cats_co_memory --method tau6 --mode optimized --output-dir "$out"
```
