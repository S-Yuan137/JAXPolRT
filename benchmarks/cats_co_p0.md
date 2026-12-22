# M23 · Volume quadrature and surface refinement by optical depth

English · [简体中文](cats_co_p0.zh-CN.md) · [Previous spatial diagnosis](cats_co_spatial.md) · [Per-case data](results/cats_co_p0.json) · [Surface reference and multilayer grids](cats_co_layers.md)

**Combining both changes puts integrated intensity closest to both comparison meshes. For abundance sensitivity, surface refinement is the less expensive first step.** In the smooth cloud, quadrature alone brings mean intensity closer to the comparisons while moving the abundance response farther away. All four methods remain research benchmarks. The default solver retains its central chords.

![Differences from two comparison meshes and measured runtime on fixed gas](results/cats_co_p0.png)

## Four calculations

Use the [M23 CATS crop and smooth cloud](milestones.md#m23-co). Freeze each material field on 4³ parents covering 0.125 pc per side at 10 K, with CO/H₂ of 10⁻⁴ and a microturbulent standard deviation of 85 m/s. Children inherit the gas properties and unresolved velocity variance. Their excitation can differ. Hold six levels, 16 directions, 65 excitation samples, 129 camera channels and the 2.725 K boundary fixed. This isolates transfer discretization without introducing finer CATS structure or resampling the continuous smooth field.

- **Central** uses one central chord per target cell and direction. All four methods use the explicit path interface of the [same solver](../jaxpolrt/nonlocal_cartesian.py) to compare work. The standard TOML example uses streamed geometry.
- **Four chords** changes only the target volume integral in excitation. Average incident and local emission analytically along each chord and combine them with volume weights. The camera ray count stays fixed.
- **Surface** changes only the grid. Predict the normal CO(2–1) line-centre optical depth in each parent on each of the six outer faces using 10 K LTE and the projected velocity variance. For a face maximum above two, place a cut one estimated optical depth inward, at the parent width divided by that maximum. Extend the cut across the box. Both clouds yield 6³ rectangular cells. Keep one central chord per new cell.
- **Both** uses four chords on the identical 6³ grid. This is a static, face-adapted mesh. Freeze topology and cut positions before differentiation and keep them unchanged during iterations and perturbations. The grid does not follow a separate unit-depth surface for every ray or channel.

### Quadrature

The four M23 azimuths are cardinal, so each photon direction has only two nonzero components. The third coordinate factors out within a voxel. For a rectangle of widths $h_i,h_j$ and direction $(d_i,d_j)$, let the transverse coordinate be $q=-d_j x_i+d_i x_j$ relative to the centre. The projection of a uniform volume point is the sum of two uniform variates. Write $M,m$ for the larger and smaller of $|d_j|h_i$ and $|d_i|h_j$. On either side of the centre use tail probability $p=z^2/2$ with $0<z<1$. Inverting the trapezoidal distribution gives

$$
|q|=\begin{cases}
(M+m)/2-z\sqrt{Mm}, & Mz^2<m,\\
M(1-z^2)/2, & Mz^2\ge m.
\end{cases}
$$

Use two Gauss–Legendre nodes in $z$ on each side, multiplying their weights by $z$. The tail transform samples short chords more closely. Projected probability already includes chord length. [Geometry preparation](cats_co_p0_grid.py) sorts face crossings and stores half the entire target chord in the first segment as required by the solver. General directions with three nonzero components would require two transverse coordinates. This experiment covers only the stated angular rule.

## Accuracy

**Analytic control.** A pure absorber in a unit cube has side optical depth $s\tau$. For a uniformly distributed position, the distance $D$ to the upstream boundary obeys $P(D>t)=\prod_i\max(1-|d_i|t,0)$. Integrate $\exp(-s\tau D)$ and $-\tau D\exp(-s\tau D)$ over that law and apply the same angular weights to obtain the [continuous volume reference](cats_co_p0_control.py). Freeze the mesh at $s=1$. The table gives absolute relative errors in transmission and its derivative at unity.

| Side depth | Central | Four chords | Surface | Both |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.04% / 2.36% | 0.03% / 0.07% | 1.04% / 2.36% | 0.03% / 0.07% |
| 10 | 17.96% / 3.18% | 1.27% / 1.40% | 3.38% / 0.71% | 0.42% / 0.11% |
| 40 | 29.11% / 26.82% | 5.90% / 5.33% | 3.29% / 8.61% | 2.47% / 3.85% |

**Three-dimensional CO.** Use actual segment lengths and projected child areas. Average populations by parent volume and emerging intensities over the original 4×4 pixels. Compare integrated contrast $W$ and the response to a global CO abundance multiplier $s$ across three views and two lines. The graded comparison mesh places cuts 1/32, 1/8 and 3/8 of a parent width inward from each face, yielding 10³ cells. Omitting the 1/32 cuts gives 8³. Both use eight chords per direction.

The denominator below is the 10³ calculation. Mean changes are the largest absolute relative differences across the maps. Bright pixels use a fixed mask at 1% of each baseline absolute peak, with P95 computed separately per map. Responses use each comparison map's absolute derivative peak. Population entries give the maximum absolute fraction difference across parent cells and levels. The last row for each cloud compares the two graded meshes.

| Cloud | Method | Mean | Bright P95 | Response | Fraction difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| CATS | Central | 13.78% | 17.79% | 30.67% | 0.007105 |
| CATS | Four chords | 4.03% | 8.23% | 24.12% | 0.008607 |
| CATS | Surface | 6.93% | 8.33% | 9.79% | 0.005856 |
| CATS | Both | 1.06% | 1.85% | 6.94% | 0.005317 |
| CATS | 8³ comparison | 0.20% | 0.46% | 2.55% | 0.0007944 |
| Smooth | Central | 12.48% | 12.98% | 29.18% | 0.006592 |
| Smooth | Four chords | 5.67% | 7.20% | 31.58% | 0.007768 |
| Smooth | Surface | 6.30% | 7.95% | 8.92% | 0.005124 |
| Smooth | Both | 2.37% | 2.85% | 8.94% | 0.003568 |
| Smooth | 8³ comparison | 0.49% | 0.87% | 7.35% | 0.0008794 |

**How stable is the response ranking?** Using the 8³ comparison, the smooth cloud shows response discrepancies of 12.76% for surface refinement and 6.97% for both. They become 8.92% and 8.94% against 10³. The two comparison responses differ by 7.35% themselves, so these data cannot establish a benefit from combining both methods for that response. In CATS the combination gives the closest response to both comparisons, but remains 6.94% from 10³. The next check should refine the comparison surface layers, especially around pixels with large response changes.

**Isolating quadrature.** Holding the surface mesh fixed, compare four chords against twelve, using the latter as denominator. Mean discrepancies for CATS and the smooth cloud are 0.79% and 0.67%, with response discrepancies of 0.74% and 1.39%. Both are smaller than when changing the spatial comparison grid. The methods interact. Taking the combination minus the two individual results plus the baseline, peak intensity differences reach 3.55% and 3.05% of the respective baseline map peaks. Adding the gains of the individual methods would miss this term.

These comparisons share the rate equations, angular and spectral samples. They measure differences between specified meshes. They do not establish a continuum error bound or meet the original requirement for two successive refinements. Both original spatial failures remain recorded.

## Derivatives and cost

The maximum relative rate residual at the nominal abundance over all 16 cases is 6.08e-11. For each candidate check the JAX forward derivative (JVP) by independently re-solving populations at centred abundance steps of 0.002 and 0.001. The maximum peak-normalized discrepancy in the W and parent population responses at the smaller step is 5.89e-07. For the combined method a signed linear combination of all six maps gives a maximum relative difference of 1.46e-11 between forward and reverse derivatives. These checks cover fixed meshes. They do not establish spatial convergence.

| Cloud | Method | Forward (s) | Forward + JVP (s) | Time ratio | Compile (s) | Temp (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CATS | Central | 0.411 | 1.060 | 1.0× | 9.82 | 1.16 | 736.2 |
| CATS | Four chords | 2.062 | 5.267 | 5.0× | 9.49 | 1.16 | 731.9 |
| CATS | Surface | 2.613 | 7.177 | 6.8× | 10.57 | 2.93 | 757.7 |
| CATS | Both | 10.936 | 29.765 | 28.1× | 11.12 | 2.93 | 695.2 |
| Smooth | Central | 0.255 | 0.737 | 1.0× | 8.09 | 1.16 | 736.4 |
| Smooth | Four chords | 1.397 | 3.271 | 4.4× | 8.10 | 1.16 | 725.8 |
| Smooth | Surface | 1.680 | 4.709 | 6.4× | 8.31 | 2.93 | 753.6 |
| Smooth | Both | 7.051 | 18.660 | 25.3× | 8.75 | 2.93 | 764.5 |

Geometry arrays grow from 0.075 MB for central chords to 1.50 MB for both. These sizes are distinct from temporary storage estimated by XLA.

JAX 0.12.1 CPU FP64 on one Intel Xeon Platinum 8573C host. Each method ran in a fresh process. The four timed cases per cloud used the same logical CPU, with other processes running on different logical CPUs. Inputs were resident. Times are medians of three synchronized calls after the first. Ratios use central forward plus JVP on the same cloud. Compile time and estimated XLA temporary storage refer to forward plus JVP. Compilation excludes tracing and lowering. Peak process RSS includes the compiler and both executables. MB are decimal. The JSON separates geometry preparation, first call, warm runs and compilation. GPU time and VRAM are unmeasured.

The [driver](cats_co_p0.py) precomputes geometry on the host and passes fixed-shape paths, mesh and physical inputs to JAX as arrays. Iterations run on device. Explicit paths require approximately $O(N^4)$ storage with grid side length $N$, multiplied by directions and chords. Larger problems need tiled or streamed paths. The production solver and defaults remain unchanged.

## Reproduction

Use Python 3.12 and JAX 0.12.1 at the checkout root. The full study runs four methods and four controls per cloud in fresh processes and checks the combined transpose. Omit `--run` to summarize complete outputs from the same revision and device.

```sh
python -m pip install -e '.[test,prototype]'
python -m examples.cats_co_scene --fetch-catalog
python -m pytest -q tests/test_cats_co_p0.py tests/test_cats_co.py
python -m benchmarks.cats_co_p0_report --run
```

The default directory is `benchmarks/results/local/cats-co-p0/`. The [single-case driver](cats_co_p0.py) accepts a cloud, method, catalog path and output directory. For [CUDA](../docs/cuda.md), use the following commands for one combined case and its derivatives. Use a separate directory per device.

```sh
out=benchmarks/results/local/p0-cuda
JAX_PLATFORMS=cuda python -m benchmarks.cats_co_p0 --model cats --method combined --output-dir "$out"
JAX_PLATFORMS=cuda python -m benchmarks.cats_co_p0 --model cats --method combined --output-dir "$out" --adjoint
```
