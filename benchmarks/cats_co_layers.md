# M23 · Resolving the molecular cloud surface

English · [简体中文](cats_co_layers.zh-CN.md) · [Previous controls](cats_co_p0.md) · [Numerical report](results/cats_co_layers.json) · [Interior layers and gas resolution](cats_co_depth.md)

**Integrated intensity and its abundance derivative meet the two-step criteria at 16³ on both fixed clouds.** The 10³→12³ step passes for intensity and fails for the derivative. Treat 12³ as a candidate for further tests. Keep 16³ for verification.

## What is held fixed?

Use the [CATS crop and smooth control](../docs/tutorials/cats-co.md) at **fixed 4³ material resolution**. Each child inherits the gas, velocity and unresolved variance of its parent. Re-solve [six-level statistical equilibrium](../docs/references/excitation.md) on every mesh with the original 16 directions, 65 excitation samples, 129 camera channels and 2.725 K boundary. Compare intrinsic velocity-integrated contrast $W$ and $dW/ds$ at CO/H₂ $=10^{-4}s$, $s=1$. The sightlines into the cloud are −x, −y and −z. Photons reach the observer along +x, +y and +z, respectively. Each camera sees the high-index face first. Average emerging intensities by child area on the same 4×4 sky grid.

Use the [original M23 targets](results/cats_co_report.json) on both CO(1–0) and CO(2–1). Each of the last two refinements must keep the largest absolute mean change below 1%, bright-pixel P95 below 3% and maximum response change below 3% of the earlier response peak, separately for all six maps. The brightness mask stays anchored to the central-chord 4³ maps. A step uses the earlier mesh as denominator. Comparisons **to** a particular mesh use that mesh as denominator. These tests concern transfer discretization at fixed gas and quadrature. The original CATS and smooth material refinement failures remain open.

## An independent surface reference

For a nonuniform slab let $t$ increase inward from the near face. Scale both emissivity and extinction by $s$, with a prescribed source $S(t)=1-0.8e^{-t}$, incoming intensity 0.1 and total baseline depth $T$. The formal solution is

$$
I(s)=1-0.9e^{-sT}-0.8\frac{s}{s+1}(1-e^{-(s+1)T}).
$$

[Differentiate this expression](cats_co_skin_control.py) at unity. Separately replace $S$ by its exact unattenuated average in each layer and difference transmissions at successive faces. [The regression](../tests/test_cats_co_skin.py) checks JAX intensity and JVP against the latter discrete solution. Its continuum comparison tests spatial error. This prescribed-source problem has no population feedback.

Across $T=10,19,40$ the maximum absolute relative errors in intensity and derivative are **1.32% and 2.05%** with logarithmic cuts starting at 1/8 and one interval per doubling of depth. Two intervals give **0.35% and 0.61%**, four give **0.10% and 0.24%**. A five-cut budget at depths 0.25, 0.5, 1, 2 and 4 gives **1.43% and 2.59%**. At $T=40$, adding a 1/16 fractional cut to the original three cuts reduces the intensity error while increasing the response error from 27.92% to 30.31%.

## Three-dimensional comparisons

**Fractional cuts.** Start with eight chords per direction and cuts at 1/32, 1/8 and 3/8 of each outer parent width. Add 1/128 near the surface or 1/16 farther in, giving two 12³ meshes of the same cost in cells. Keep both cuts for 14³. The two orders test whether refining only a very thin skin hides a larger discrepancy farther in. A separate 12³ control adds just 1/4 to the 10³ grid to probe an interval unchanged by either sequence. Even 14³ leaves the same unsplit interiors.

**Optical cuts.** Use the peak normal LTE CO(2–1) line-centre optical depth $D$ of each face at the nominal abundance. On faces with $D>2$, place a cut at fraction $t/D$ for each $t<D$. The sequence adds **1, 4, 0.25, 2, 0.5** in that order, retaining previous cuts. This gives 6³ through 14³ with four volume chords per direction. After the smooth 10³→12³ response missed the limit, extend both clouds to 16³ by adding 0.125. This completes the doublings up to 4. Report the original stopping point separately. Repeat 10³ with eight chords to separate quadrature sensitivity. These are planar cuts tied to the initial fields. Neither the angular grid nor the mesh moves during excitation or abundance perturbations. The derivative holds the mesh fixed. No derivative through the refinement decision is implied.

**Verification.** For adaptive grids, [replay the ordered camera](cats_co_layers_report.py) independently with NumPy and a complex abundance step. Supply the JAX child fractions and tangents. Repeating with zero population tangent isolates the direct response. Subtract it from the total for the population contribution. Compare both signed changes at the same pixel. Track changes in volume-averaged fractions and tangents within near-face proxy depth bands [0,1] and [1,4] by exact interval overlap. These are face estimates. Individual rays and channels can have very different optical depths. On the first two-cut mesh independently re-solve at $s=1\pm0.002$ and $1\pm0.001$ and compare a signed map probe in forward and reverse mode.

## What the extra cuts reveal

The following response changes use the 10³ graded grid as denominator. Each of the first three columns adds a **single** cut per outer face. The last adds both 1/128 and 1/16. The maximum can move to another line, view or pixel.

| Cloud | 1/128 | 1/16 | 1/4 | Both, 14³ |
| --- | ---: | ---: | ---: | ---: |
| CATS | 0.12% | 1.41% | 2.27% | 1.34% |
| Smooth | 0.55% | 2.48% | 1.77% | 2.44% |

For the earlier smooth 8³ to 10³ step, the response change is 7.23% using 8³ as denominator, or 7.35% with the previously reported 10³ denominator. Both orders of reaching 14³ pass their last two steps for both clouds. The separate 1/4 probe shows why the 14³ mesh is a **finite comparison**. The error from a shared coarse interval can be larger than the last change near the boundary.

![Mean, bright-pixel and response changes scaled by each M23 limit](results/cats_co_layers.png)

The added depth-2 plane (10³→12³) changes the mean by only 0.64% and 0.45%, yet both responses miss the 3% target. For CO(2–1), the largest CATS change is −3.26% at −z pixel (1,1). The direct and population contributions are −2.53 and −0.73 percentage points. For the smooth cloud it is −3.07% at −y pixel (1,2), split into −1.94 and −1.13 points. Indices start at zero in camera x,y order. At fixed 10³ optical cuts, four chords differ from eight by 0.70% and 0.72% in response. This comparison only measures chord sensitivity on that mesh.

| Optical refinement | CATS mean / P95 / response (%) | Smooth mean / P95 / response (%) |
| --- | ---: | ---: |
| 6³ → 8³ | 1.166 / 2.138 / 6.031 | 2.168 / 2.600 / 6.760 |
| 8³ → 10³ | 0.119 / 0.236 / 1.470 | 0.086 / 0.158 / 1.693 |
| 10³ → 12³ | 0.641 / 1.138 / 3.256 | 0.451 / 0.649 / 3.073 |
| 12³ → 14³ | 0.049 / 0.130 / 0.862 | 0.033 / 0.065 / 0.819 |
| 14³ → 16³ | 0.008 / 0.010 / 0.089 | 0.005 / 0.007 / 0.099 |
| 16³ relative to graded 14³ | 0.777 / 1.110 / 1.980 | 0.331 / 0.601 / 1.129 |

**Both clouds fail the two-step rule when stopping at 14³. Both pass through 16³.** Those last two cuts refine only the first estimated optical depth. Small changes there give no bound on errors deeper in. CATS at 10³ even has smaller discrepancies from the graded 14³ comparison than at 16³. Further work should resolve the deeper intervals independently and repeat the test with changing material resolution before selecting defaults.

All 32 discrete cases passed the rate and coverage checks. Eight use saved arrays from the previous study. The largest relative rate residual was $7.21\times10^{-11}$ or less. The largest relative discrepancy in the camera replay was below $1.3\times10^{-15}$. At 8³ the maximum discrepancy at the smaller centred step was $5.83\times10^{-7}$ or less across the maps and parent populations. Signed JVP and VJP probes agreed to $1.91\times10^{-11}$. This checks one global abundance direction.

## Geometry and cost

Each [M23 quadrature direction](cats_co_p0_grid.py) has one zero component. Trace one plane, sort rows by the number of upstream segments and translate each path by an integer stride along that inactive axis. Expand only one tile of 64 targets in [JAX](../jaxpolrt/nonlocal_transport.py). Skip an upstream step only when all lengths in the tile vanish. Every copy samples its own material and populations. The solver restores XYZ order before summing over angles. This reduces path storage from $O(N^4)$ to $O(N^3)$ at fixed chord and angle counts. It does not reduce the number of nonempty ray segments. The benchmark uses equal x and y cell counts. Compare both representations on the 6³ and 8³ meshes, including population and map tangents. General three-component directions and the public TOML defaults are unchanged.

On the 6³ and 8³ controls all compared arrays agreed element for element, including 8³ child fractions and their tangents. At 16³ the geometry input falls from a calculated 75.50 MB to 4.72 MB. Temporary storage still dominates this part of the calculation.

| Mesh | Grid MB | XLA temp MB | Compile s | First forward + JVP s | Peak RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8³ full | 4.72 | 6.01 | 19.7 / 18.9 | 128.9 / 114.9 | 723 / 726 |
| 8³ translated | 0.59 | 6.01 | 21.1 / 14.5 | 55.9 / 37.1 | 793 / 751 |
| 12³ translated | 1.99 | 17.96 | 22.1 / 15.4 | 149.2 / 191.3 | 790 / 758 |
| 14³ translated | 3.17 | 27.80 | 22.2 / 20.0 | 517.0 / 538.0 | 771 / 770 |
| 16³ translated | 4.72 | 41.38 | 22.7 / 11.7 | 581.0 / 429.2 | 760 / 775 |

Entries are CATS / smooth. Four chords, JAX 0.12.1 CPU FP64, one logical CPU per process on a shared Xeon Platinum 8573C. Calls use resident inputs and synchronized outputs. Timings exclude tracing, compilation and transfers. Concurrent load and CPU placement varied. The faster smooth 16³ call than 14³ illustrates the limits of single-call timing. At 6³, medians of three warm calls changed from 29.77 to 30.45 s for CATS and 18.66 to 15.92 s for smooth, using the previous full-path runs as baselines. The new runs also return child populations. There is no universal speedup. XLA temporary bytes are compiler estimates. Peak RSS includes compilation and, for translated 8³, the stand-alone forward executable for finite differences. MB are decimal. CUDA runtime and device peak memory remain unmeasured.

## Reproduce

Run from a checkout with the test and prototype extras and JAX 0.12.1. A quick CUDA probe uses the [CUDA environment](../docs/cuda.md) and a distinct directory per device. The first command after setup includes the finite differences.

```sh
python -m examples.cats_co_scene --fetch-catalog
python -m pytest -q tests/test_cats_co_skin.py
out=benchmarks/results/local/layers-cuda
JAX_PLATFORMS=cuda python -m benchmarks.cats_co_layers --model cats --method tau2 --output-dir "$out"
JAX_PLATFORMS=cuda python -m benchmarks.cats_co_layers --model cats --method tau2 --output-dir "$out" --adjoint
```

Full study in fresh processes. Allow substantial compute time on CPU. To recheck saved outputs run only the last command.

```sh
set -e
for cloud in cats smooth; do
  for grid in central combined ref8 ref10 ref12 ref12mid ref14 ref12deep tau1 tau2 tau3 tau4 tau5 tau6 tau3q8 tau2full; do
    python -m benchmarks.cats_co_layers --model "$cloud" --method "$grid"
  done
  python -m benchmarks.cats_co_layers --model "$cloud" --method tau2 --adjoint
done
python -m benchmarks.cats_co_layers_report
```
